
#include <hip/hip_runtime.h>
#ifndef EP16_GDA_DEVICE_ONLY
#include <infiniband/verbs.h>
extern "C" {
#include <infiniband/fic2dv.h>
}
#endif

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <vector>

#ifndef MN_GDA_MESH_WINDOW
// GDA-mesh : 32 in-flight descriptors per QP. kWindow only bounds
// posted-retired, so the GPU ring (4096 SQE) is never recycled early.
#define MN_GDA_MESH_WINDOW 32
#endif
#ifndef MN_GDA_MESH_SLICE
#define MN_GDA_MESH_SLICE (128u * 1024u)
#endif
#ifndef MN_GDA_MESH_OPCODE
#define MN_GDA_MESH_OPCODE 1u
#endif
#ifndef MN_GDA_POST_NOINLINE
#define MN_GDA_POST_NOINLINE 1
#endif
#if MN_GDA_POST_NOINLINE
#define MN_GDA_POST_ATTR __attribute__((noinline))
#else
#define MN_GDA_POST_ATTR
#endif

namespace mn_gda_mesh {

using U64 = unsigned long long;
constexpr int kMaxRanks = 16;

// Provider AH layout observed by the validated manual-WRITE loopback.
// Keep this a local view so the transport header can compile and be audited
// without pulling in the production kernel's private type declarations.
struct AhView {
    uint8_t pad[0x18];
    uint32_t cid;
    uint8_t pad2[0x1c];
    uint32_t ports[4];
};

// Independent RC queues per peer.  DISPATCH and RETURN reuse the same queues
// in different megakernel phases; the all-CTA barriers between the phases
// guarantee that every WR from the previous phase has retired.
#ifndef EP16_GDA_CHANNELS
#define EP16_GDA_CHANNELS 4
#endif
enum Channel : unsigned {
    CHANNEL0 = 0, CHANNEL1 = 1, CHANNEL2 = 2, CHANNEL3 = 3,
    CHANNEL4 = 4, CHANNEL5 = 5, CHANNEL6 = 6, CHANNEL7 = 7,
};
constexpr unsigned CHANNELS = EP16_GDA_CHANNELS;
static_assert(CHANNELS == 1u || CHANNELS == 2u || CHANNELS == 4u ||
              CHANNELS == 8u, "GDA mesh channels must be 1, 2, 4, or 8");
enum TracePhase : unsigned { DISPATCH = 0, RETURN = 1, TRACE_PHASES = 2 };
constexpr unsigned kWindow = MN_GDA_MESH_WINDOW;
constexpr uint32_t kTags = 65535u;
constexpr unsigned kCopies = 2u;

// Cross-wave report stamps must share a device-wide time base.  clock64()
// counts are wave-local here and cannot be compared across posting CTAs.
// s_memrealtime() advances at 100 MHz; scale it by 18.5 so existing report
// tooling can keep interpreting these fields at 1.85 GHz-equivalent ticks.
__device__ __forceinline__ U64 trace_stamp_1p85ghz() {
    return static_cast<U64>(__builtin_amdgcn_s_memrealtime()) * 37ull / 2ull;
}
static_assert((kWindow & (kWindow - 1u)) == 0 && kWindow > 0,
              "GDA mesh window must be a power of two");
static_assert(kWindow < kTags / 2u, "GDA mesh active tags must be unambiguous");
static_assert(MN_GDA_MESH_SLICE == 128u * 1024u,
              "production GDA transport is validated only for 128 KiB split WRs");

struct alignas(64) Queue {
    volatile uint32_t* sq;
    volatile uint8_t* cq;
    volatile uint64_t* sq_db;
    volatile uint32_t* cq_db;
    uint32_t sq_count;
    uint32_t cq_count;
    uint32_t qpid;
    uint32_t lkey;
    uint32_t rkey;
    uint32_t lkey_chunks[16];
    uint32_t rkey_chunks[16];
    uint32_t cid;
    uint32_t sq_tail;
    uint32_t cq_head;
    uint32_t cq_tail;
    uint32_t cq_phase;
    uint32_t osn;
    uint32_t error;
    uint32_t reserved;
    U64 posted;
    U64 retired;
    U64 unique_cqes;
    U64 duplicate_cqes;
    uint8_t copies[kWindow];
    uint8_t pad[64 - (kWindow & 63u)];
    uint32_t sqe[32];
    uint32_t first_cqe[kWindow][16];
    uint32_t last_cqe[16];
    // Per-direction batch timestamps sampled by the posting lane.  These are
    // report-only: correctness and backpressure use posted/retired/copies.
    U64 trace_drain_start[TRACE_PHASES];
    U64 trace_first_post[TRACE_PHASES];
    U64 trace_last_post[TRACE_PHASES];
    U64 trace_flag_post[TRACE_PHASES];
    // Doorbell timestamps are sampled immediately after the SQ tail store.
    // first_doorbell..all_cqe is the exact per-peer network interval requested
    // by the peertrace diagnostics; last_post is retained for older reports.
    U64 trace_first_doorbell[TRACE_PHASES];
    U64 trace_last_doorbell[TRACE_PHASES];
    U64 trace_flag_doorbell[TRACE_PHASES];
    U64 trace_first_cqe[TRACE_PHASES];
    U64 trace_all_cqe[TRACE_PHASES];
    // Diagnostic-only cumulative clocks.  They separate SQE construction from
    // the SQ doorbell store without changing the posting order.
    U64 trace_sqe_cycles[TRACE_PHASES];
    U64 trace_doorbell_cycles[TRACE_PHASES];
    // Actual WR payload bytes posted by the GPU in each phase.  The flag is a
    // separate 8-byte control WR; begin_trace resets both counters per launch.
    U64 tx_payload_bytes[TRACE_PHASES];
    U64 tx_flag_bytes[TRACE_PHASES];
};

struct alignas(64) Peer {
    Queue q[CHANNELS];
};

struct alignas(64) Runtime {
    uint32_t magic;
    uint32_t enabled;
    int rank;
    int npr;
    int ranks;
    int channels;
    U64 arena_base;
    U64 arena_bytes;
    U64 tx_flags;
    U64 peer_arena[kMaxRanks];
    U64 failed;
    Peer peer[kMaxRanks];
};

struct PeerSpec {
    int peer;
    Channel channel;
    struct ibv_qp* qp;
    struct ibv_cq* cq;
    AhView* ah;
    uint32_t* sq_ring;
    uint8_t* cq_ring;
    void* sq_tail_reg;
    void* cq_tail_reg;
    uint32_t sq_count;
    uint32_t cq_count;
    uint32_t initial_sq_tail;
    U64 peer_arena;
    uint32_t peer_rkey;
    uint32_t lkey_chunks[16];
    uint32_t rkey_chunks[16];
};

struct HostResources {
    Runtime* runtime = nullptr;
    int rank = -1;
    int gpu = -1;
};

// Each owner CTA calls this once at the start of a DISPATCH/RETURN phase.
// Without the reset, first_post/first_cqe/all_cqe retain the first warmup
// launch while drain_start/flag_post move with later graph replays, producing
// a nonsensical mixed-generation cycle interval.
__device__ __forceinline__ void begin_trace(
        const void* opaque_rt, int d, Channel channel, TracePhase phase) {
    if (!opaque_rt || d < 0 || d >= kMaxRanks || channel >= CHANNELS ||
        phase >= TRACE_PHASES)
        return;
    Runtime& rt = *const_cast<Runtime*>(
        reinterpret_cast<const Runtime*>(opaque_rt));
    Queue& q = rt.peer[d].q[channel];
    q.trace_drain_start[phase] = 0ull;
    q.trace_first_post[phase] = 0ull;
    q.trace_last_post[phase] = 0ull;
    q.trace_flag_post[phase] = 0ull;
    q.trace_first_doorbell[phase] = 0ull;
    q.trace_last_doorbell[phase] = 0ull;
    q.trace_flag_doorbell[phase] = 0ull;
    q.trace_first_cqe[phase] = 0ull;
    q.trace_all_cqe[phase] = 0ull;
    q.trace_sqe_cycles[phase] = 0ull;
    q.trace_doorbell_cycles[phase] = 0ull;
    q.tx_payload_bytes[phase] = 0ull;
    q.tx_flag_bytes[phase] = 0ull;
}

__host__ __device__ inline uint32_t tag_for(U64 sequence) {
    return static_cast<uint32_t>((sequence - 1u) % kTags) + 1u;
}

__host__ __device__ inline U64 sequence_for(const Queue& q, uint32_t id) {
    if (!q.posted || !id || id > kTags) return 0;
    const uint32_t back = (tag_for(q.posted) + kTags - id) % kTags;
    return back < q.posted ? q.posted - back : 0;
}

__host__ __device__ inline bool can_post(const Queue& q) {
    return q.posted != UINT64_MAX && q.posted - q.retired < kWindow;
}

__host__ __device__ inline U64 allocate_sequence(Queue& q) {
    if (!can_post(q)) return 0;
    const U64 sequence = ++q.posted;
    q.copies[(sequence - 1u) & (kWindow - 1u)] = 0;
    return sequence;
}

__host__ __device__ inline int complete_tag(Queue& q, uint32_t id) {
    const U64 sequence = sequence_for(q, id);
    if (!sequence || sequence <= q.retired || q.posted - sequence >= kWindow) return -1;
    const unsigned index = static_cast<unsigned>((sequence - 1u) & (kWindow - 1u));
    if (q.copies[index] >= kCopies) return -2;
    const bool first = q.copies[index]++ == 0u;
    while (q.retired < q.posted && q.copies[q.retired & (kWindow - 1u)] == kCopies)
        ++q.retired;
    return first ? 1 : 0;
}

__device__ __forceinline__ uint32_t cqe_word(const volatile uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ void publish_single_lane() {
    __threadfence_system();
    __builtin_amdgcn_s_waitcnt(0);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx942__)
    asm volatile("buffer_wbl2 sc0 sc1" ::: "memory");
    __builtin_amdgcn_s_waitcnt(0);
#endif
}

__device__ __forceinline__ void set_failure(
        Runtime& rt, Queue& q, int* d_err, int code) {
    q.error = static_cast<uint32_t>(-code);
    rt.failed = 1;
    if (d_err) atomicCAS(d_err, 0, code);
}

// Consume at most one physical 64-byte CQ record. fic2 emits two identical
// records per logical WR in the validated provider configuration. Return 1
// when a record was consumed, 0 when the current slot is not yet valid, and
// -1 on a transport/protocol failure.
__device__ __forceinline__ int poll_cq_once(
        Runtime& rt, Queue& q, int* d_err) {
    const volatile uint8_t* c = q.cq + static_cast<size_t>(q.cq_head) * 64u;
    if ((c[63] & 1u) == q.cq_phase) return 0;
    __threadfence_system();
    uint32_t words[16];
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 16; ++i) words[i] = cqe_word(c + i * 4);
    const uint32_t status = words[0] & 255u;
    const uint32_t qpid = words[0] >> 8;
    const uint32_t id = words[1] & 65535u;
    const uint32_t opcode = (words[1] >> 16) & 255u;
    if (status || qpid != q.qpid || opcode != MN_GDA_MESH_OPCODE) {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i) q.last_cqe[i] = words[i];
        set_failure(rt, q, d_err, -7101);
        return -1;
    }
    const U64 sequence = sequence_for(q, id);
    if (!sequence || sequence <= q.retired || q.posted - sequence >= kWindow) {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i) q.last_cqe[i] = words[i];
        set_failure(rt, q, d_err, -7102);
        return -1;
    }
    const unsigned index = static_cast<unsigned>((sequence - 1u) & (kWindow - 1u));
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 16; ++i) {
        const uint32_t word = words[i] & (i == 15 ? ~(1u << 24) : ~0u);
        if (!q.copies[index]) q.first_cqe[index][i] = word;
        else if (q.first_cqe[index][i] != word) {
            #pragma clang loop unroll(disable)
            for (int j = 0; j < 16; ++j) q.last_cqe[j] = words[j];
            set_failure(rt, q, d_err, -7103);
            return -1;
        }
    }
    const int accepted = complete_tag(q, id);
    if (accepted < 0) {
        set_failure(rt, q, d_err, -7102);
        return -1;
    }
    if (accepted) ++q.unique_cqes;
    else ++q.duplicate_cqes;
    q.cq_head = (q.cq_head + 1u) & (q.cq_count - 1u);
    q.cq_tail = (q.cq_tail + 1u) & (q.cq_count - 1u);
    if (!q.cq_head) q.cq_phase ^= 1u;
    __threadfence_system();
    *q.cq_db = q.cq_tail;
    __builtin_amdgcn_s_waitcnt(0);
    return 1;
}

__device__ __forceinline__ bool drain(
        Runtime& rt, int d, Channel channel, int* d_err) {
    Queue& q = rt.peer[d].q[channel];
    const long long start = clock64();
    while (q.retired != q.posted) {
        const int rc = poll_cq_once(rt, q, d_err);
        if (rc < 0) return false;
        if (!rc) {
            if (clock64() - start > 120000000000LL) {
                set_failure(rt, q, d_err, -7104);
                return false;
            }
            __builtin_amdgcn_s_sleep(6);
        }
    }
    return true;
}

__device__ __forceinline__ void wave_join() {
    __builtin_amdgcn_s_waitcnt(0);
    __builtin_amdgcn_wave_barrier();
}

// 128-byte FIC2 RC RDMA_WRITE descriptor.  The layout was validated by capturing
// a successful CPU SQE, replacing only GPU-owned fields, and diffing the resulting
// GPU WQE against it (zero-byte expected/actual difference), with a successful CQE
// and 64 KiB full-byte verification in both directions.  That probe's receipt is not
// shipped with this repository.  For a non-inline one-SGE write:
// word0 byte1 is the SGE count (1), word1 has ctrl=0 followed by the 24-bit
// local cid, word3 carries OSN in bits 31:16, and word4 bit24 is SE.  Word 0
// bits 31:16 carry our completion request tag in the provider request-id field.
__device__ __forceinline__ uint32_t sqe_word(
        const Queue& q, uint32_t word, uint32_t id, uint32_t osn,
        U64 src, U64 dst, uint32_t bytes, uint32_t slot) {
    switch (word) {
    case 0:  return (MN_GDA_MESH_OPCODE & 0xffu) | (1u << 8u) |
                    ((id & 0xffffu) << 16u);
    case 1:  return (q.cid & 0x00ffffffu) << 8u;
    case 2:  return static_cast<uint32_t>(dst);
    case 3:  return static_cast<uint32_t>((dst >> 32) & 0xffffu) |
                    ((osn & 0xffffu) << 16u);
    case 4:  return (q.rkey & 0x00ffffffu) | (1u << 24u);
    case 7:  return (slot & 0xffffu) << 16;   // debug_order_id is the SQ slot
    case 8:  return static_cast<uint32_t>(src);
    case 9:  return static_cast<uint32_t>((src >> 32) & 0xffffu) |
                    ((q.lkey & 0xffffu) << 16);
    case 10: return (bytes << 1u) | ((q.lkey >> 16) & 1u);
    default: return 0u;
    }
}

__device__ __forceinline__ void ring_sq_doorbell(Queue& q) {
    *q.sq_db = (static_cast<uint64_t>(q.sq_tail) << 32u) |
               static_cast<uint64_t>(q.qpid & 0x00ffffffu);
}

