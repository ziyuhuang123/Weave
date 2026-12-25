struct __attribute__((packed)) V983Ov1Ext {
  uint64_t peer_payload_ready_table;
  uint64_t recv_payload_ready;
  uint64_t peer_return_payload_table;
  uint64_t return_recv_payload;
  uint64_t peer_home_arrival_table;
  uint64_t home_arrival;
  uint64_t home_expected;
  uint64_t home_slots;
  uint64_t plan_flags;
  uint64_t a_tile_ready;
  uint64_t a_tile_rows_done;
  uint64_t stage1_tile_done;
  uint64_t row_n_done;
  uint64_t bucket_done;
  uint64_t bucket_route_rows;
  uint64_t bucket_sent;
  uint64_t row_route_id;
  uint64_t stage2_weights;
  uint64_t final_output;
  uint64_t gemm2_output;
  uint64_t ck_w2;
  uint64_t ck_w2_scale;
  uint64_t trace;
  uint64_t byte_counters;
  uint64_t scatter_time;
  uint64_t dispatch_time;
  uint64_t home_done;
  uint64_t post_control;            // local V1988PostControl, followed by its ready queue
  uint64_t gemm_width;              // 128 selects N128, 256 selects N256
  uint64_t peer_post_state_table;   // uint64 [2][world]: peer controls, peer home_expected
  uint32_t hidden;
  uint32_t intermediate;
  uint32_t n1_blocks;
  uint32_t n2_blocks;
  uint32_t mode;
  uint32_t block_m;
  uint32_t comm_chunk_rows;
  uint32_t role_config;             // 0=64/16, 1=72/8, 2=76/4
};
static_assert(sizeof(V983Ov1Ext) == 272, "V983Ov1Ext ABI changed");
struct __attribute__((packed)) V983Envelope {
  WeaveDispatchExt base;
  V983Ov1Ext ov1;
};
static_assert(sizeof(V983Envelope) == 800, "V1864 envelope ABI changed");

#include "m16_packet_support.hpp"

// v1988 post-work ready queue. Producers reserve one slot with a system-scope
// atomic, then publish a nonzero encoded task into that slot with release
// semantics. Resident waves dynamically reserve disjoint ticket ranges through
// the existing claimed cursor, then acquire-load every unpublished slot in
// their range until ready. The queue is per destination rank; remote scatter
// producers publish home tokens into the destination rank's IPC-shared
// control block directly.
#define V1988_POST_TOKEN_TAG 0x80000000u
#define V1988_POST_BUCKET_TAG 0x40000000u
#define V1988_POST_INDEX_MASK 0x3fffffffu
#define V1988_POST_BATCH 4u
#define V1988_POST_WORKERS 640u
#define V1988_POST_HEADER_BYTES 128u
#define V1988_POST_WAIT_TICKS 20000000ull
struct alignas(64) V1988PostControl {
  // Remote producers publish with system scope, while local waves claim with
  // agent scope.  Keep the two hot counters on separate cache lines so those
  // traffic classes do not invalidate each other's line.
  uint64_t tail;                    // system-scope reserved queue slots
  uint64_t reserved0[7];
  uint64_t claimed;                 // ABI-stable dynamic next-ticket cursor
  uint64_t reserved1[7];
};
static_assert(sizeof(V1988PostControl) == V1988_POST_HEADER_BYTES,
              "V1988 post control header changed");

// Runtime M selects the official M32/M64/M128 GEMM2 body. M128 also selects
// its native N128 tile; M32/M64 use N256. The full forward remains one CO.

struct V1864Roles {
  unsigned compute_ctas;
  unsigned comm_base;
  unsigned comm_ctas;
};

// Public names used by the unified WEAVE_* documentation and launchers.
using WeaveWaveRoles = V1864Roles;
using WEAVE_WAVE_ROLES = WeaveWaveRoles;

__device__ __forceinline__ bool v1864_decode_roles(unsigned config, V1864Roles& r) {
  switch(config) {
    case V1864_ROLE_64_16: r = {64u, 64u, 16u}; return true;
    case V1864_ROLE_72_8:  r = {72u, 72u,  8u}; return true;
    case V1864_ROLE_76_4:  r = {76u, 76u,  4u}; return true;
    default: return false;
  }
}

__device__ __forceinline__ unsigned long long v983_clock() {
  return (unsigned long long)__builtin_amdgcn_s_memrealtime();
}
__device__ __forceinline__ void v983_error(unsigned int* error, unsigned code) {
  (void)atomicCAS(error, 0u, code);
}
__device__ __forceinline__ unsigned v983_load_system(const unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void v983_store_system(unsigned* p, unsigned value) {
  __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void v983_store_system64(unsigned long long* p,
                                                     unsigned long long value) {
  __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void v983_sleep(unsigned backoff) {
  if (backoff <= 512u) {
    asm volatile("s_nop 0" ::: "memory");
  } else {
    __builtin_amdgcn_s_sleep(1);
  }
}
__device__ __forceinline__ unsigned* v1988_post_queue(V1988PostControl* control) {
  return (unsigned*)((unsigned char*)control + V1988_POST_HEADER_BYTES);
}
__device__ __forceinline__ unsigned v1988_post_bucket(unsigned key) {
  return V1988_POST_BUCKET_TAG | key;
}
__device__ __forceinline__ unsigned v1988_post_token(unsigned token) {
  return V1988_POST_TOKEN_TAG | token;
}
// Exactly one producer calls this for each ready bucket/token.  The nonzero
// payload doubles as the slot-ready bit; consumers do not trust `tail` alone.
__device__ __forceinline__ void v1988_post_publish(V1988PostControl* control,
                                                    unsigned item) {
  // EP16 has a dedicated bucket scanner; the EP8 ready queue is not consumed.
  (void)control; (void)item;
}
__device__ __forceinline__ unsigned long long v983_divmod_u32(unsigned value,
                                                               unsigned divisor) {
  divisor = __builtin_amdgcn_readfirstlane(divisor);
  asm volatile("" : "+v"(value), "+s"(divisor));
  const unsigned q = value / divisor;
  const unsigned r = value - q * divisor;
  return ((unsigned long long)q << 32) | (unsigned long long)r;
}

// v1895 diagnostic: every cross-role readiness wait is bounded.  The limit is
// deliberately far above a correct launch's wait time; timeout encodes the
// wait code in the existing per-CTA trace word and publishes a sticky device
// error so the host can return compact state instead of hanging the cell.
#define V1895_WAIT_SPINS 1048576u
#define V1895_TIMEOUT_TAG 0x1895000000000000ull
__device__ __forceinline__ bool v983_wait_ge(const unsigned* p, unsigned target,
                                              unsigned long long* spin,
                                              unsigned* error, unsigned code) {
  unsigned backoff = 1u, spins = 0u;
#if WEAVE_OPT_RELAXED_SPIN
  // relaxed 轮询：不带 acquire 语义，因此不会每圈作废 L1/L2；
  // 条件满足后在函数返回前补一次 acquire 栅栏，保证后续读到的 payload 是新的。
  while(__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
#else
  while(v983_load_system(p) < target) {
#endif
    v983_sleep(backoff);
    if(spin && ((spins & 255u) == 0u)) atomicAdd(spin, 1ull);
    ++spins;
    if(spins >= V1895_WAIT_SPINS) {
      const unsigned observed = v983_load_system(p);
      if(spin) spin[0] = V1895_TIMEOUT_TAG | ((unsigned long long)code << 32) |
                         (unsigned long long)observed;
      v983_error(error, code);
      return false;
    }
    if (backoff <= 512u) ++backoff;
  }
#if WEAVE_OPT_RELAXED_SPIN
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#endif
  return true;
}
__device__ __forceinline__ uint16_t v983_weight_bits(float value, bool fp16) {
  if(fp16) return __half_as_ushort(__float2half_rn(value));
  const unsigned u = __float_as_uint(value);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float v983_weight_value(uint16_t bits, bool fp16) {
  if(fp16) return __half2float(__ushort_as_half(bits));
  return __uint_as_float((unsigned)bits << 16);
}
__device__ __forceinline__ uint16_t v983_bf16(float value) {
  const unsigned u = __float_as_uint(value);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float v983_bf16_value(uint16_t bits) {
  return __uint_as_float((unsigned)bits << 16);
}
__device__ __forceinline__ void v983_mark(unsigned long long* trace,
                                           unsigned cta, unsigned slot) {
  if(threadIdx.x == 0u) trace[16u + cta * 16u + slot] = v983_clock();
}

// Wave-local wait.  Lane zero performs the bounded system-scope probe and the
// wave reconverges without involving any other wave in the CTA.
__device__ __forceinline__ bool v1864_wave_wait_ge(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code) {
  unsigned ok = 1u;
  if((threadIdx.x & 63u) == 0u)
    ok = v983_wait_ge(p, target, spin, error, code) ? 1u : 0u;
  ok = __builtin_amdgcn_readfirstlane(ok);
  __syncwarp();
  return ok != 0u;
}

// ===========================================================================
// WEAVE v4 MegaMoE integration headers (w1 GEMM, w3 gather/tiles, w4 comm,
// w5 6-model generalization).  The carrier already declares g_v1262_phase_arena
// via v1262_subwave_barrier.hpp, so suppress the winner's redeclaration.
// ===========================================================================
#define WEAVE_BK64_ARENA_DECLARED 1
#include "gemm_bk64.hpp"
#define WEAVE_STAGE1_GATHER_IDS(env) \
  (reinterpret_cast<int*>((env).ck.ck_sorted_token_ids))
#include "direct_gather_and_greedy_tiles.hpp"
#include "weave_comm_4wave.hpp"
// EP16-only: let v1864_validate_envelope_general accept num_shared_experts in
// ck_flags[3:0] (v59).  The EP8 TU includes the same header without this macro
// and therefore keeps the original `ck.ck_flags != 0u` fail-closed check.
#define MI308X_EP16_CK_SHARED_EXPERTS 1
#include "sub6_6models_generalize.hpp"

// Communication waves 4..7 execute this routine concurrently with compute
// waves 0..3.  Each of the 320 (CTA, communication-wave) units independently
// claims destination metadata and payload keys.  There is deliberately no CTA
// barrier in this function: a slow communicator cannot hold a GEMM wave, and
// GEMM retirement never gates an unrelated communicator.

#ifndef WEAVE_CO_PROFILE
#define WEAVE_CO_PROFILE 0
#endif
#ifndef WEAVE_TH_BM64
#define WEAVE_TH_BM64 16u
#endif
#ifndef WEAVE_TH_BM128
#define WEAVE_TH_BM128 96u
#endif

struct __attribute__((packed)) WeaveTrackSlot64B {
  unsigned long long t_open;
  unsigned long long t_close;
  unsigned hw_packed;
  unsigned short cta_id;
  unsigned char role;
  unsigned char flags;
  unsigned acc_ticks[8];
  unsigned short count_a;
  unsigned short count_b;
  unsigned short post_scatter_n;
  unsigned short post_home_n;
};
static_assert(sizeof(WeaveTrackSlot64B) == 64, "WeaveTrackSlot64B size");

struct __attribute__((packed)) WeaveSpanRec32B {
  unsigned long long t_start;
  unsigned dur_ticks;
  unsigned short site_id;
  unsigned short expert_id;
  unsigned tile_id;
  unsigned tile_m;
  unsigned short tile_n;
  unsigned short sub_wait_ticks;
  unsigned aux;
};
static_assert(sizeof(WeaveSpanRec32B) == 32, "WeaveSpanRec32B size");

__device__ __forceinline__ unsigned weave_read_hw_packed() {
#if WEAVE_CO_PROFILE
  const unsigned hw_id = __builtin_amdgcn_s_getreg((4 << 0) | (0 << 6) | ((32 - 1) << 11));
  const unsigned xcc_id = __builtin_amdgcn_s_getreg((20 << 0) | (0 << 6) | ((4 - 1) << 11));
  const unsigned cu = (hw_id >> 8) & 0xfu;
  const unsigned simd = (hw_id >> 4) & 0x3u;
  const unsigned se = (hw_id >> 13) & 0x3u;
  const unsigned xcc = xcc_id & 0xfu;
  return cu | (simd << 4) | (se << 8) | (xcc << 12);
#else
  return 0u;
#endif
}

__device__ __forceinline__ WeaveTrackSlot64B* weave_prof_slot(
    unsigned long long* trace, unsigned cta, unsigned role) {
  return reinterpret_cast<WeaveTrackSlot64B*>(trace + 1312u + (cta * 2u + role) * 8u);
}

__device__ __forceinline__ void weave_prof_record_span(
    unsigned long long* trace, unsigned long long t_start, unsigned dur_ticks,
    unsigned short site_id, unsigned short expert_id, unsigned tile_id,
    unsigned tile_m, unsigned short tile_n, unsigned short sub_wait_ticks,
    unsigned cta) {
#if WEAVE_CO_PROFILE
  const unsigned idx = (unsigned)__hip_atomic_fetch_add(
      trace + 1304u, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  if (idx < 76u) {
    auto* sp = reinterpret_cast<WeaveSpanRec32B*>(trace + 2592u + idx * 4u);
    sp->t_start = t_start;
    sp->dur_ticks = dur_ticks;
    sp->site_id = site_id;
    sp->expert_id = expert_id;
    sp->tile_id = tile_id;
    sp->tile_m = tile_m;
    sp->tile_n = tile_n;
    sp->sub_wait_ticks = sub_wait_ticks;
    sp->aux = (cta & 0xffu) << 16;
  }
#else
  (void)trace; (void)t_start; (void)dur_ticks; (void)site_id; (void)expert_id;
  (void)tile_id; (void)tile_m; (void)tile_n; (void)sub_wait_ticks; (void)cta;
#endif
}

// ===========================================================================
// WEAVE v4 4-wave (tid < 256) compute-side GEMM drivers.
// Tile claim / wait / completion rendezvous use the 4-wave LDS barrier only;
// no __syncthreads() is ever issued while comm waves 4..7 are running.
// LDS broadcast slots: 65472 tile, 65476 wait, 65480 completion (65440..65455
// are the monotone barrier counters; 65484 route fail; 65504 wait context).
// ===========================================================================
__device__ __forceinline__ unsigned weave_v4_next_tile(
    unsigned long long* cursor, unsigned char* arena) {
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh)); (void)arena;
  weave_4wave_barrier_65440(arena);
  if ((threadIdx.x & 255u) == 0u)
    sh[0] = (unsigned)__hip_atomic_fetch_add(
        cursor, 1ull, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  weave_4wave_barrier_65440(arena);
  return sh[0];
}

__device__ __forceinline__ bool weave_v4_wait_ge_4wave(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code, unsigned char* arena) {
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh)); (void)arena;
  weave_4wave_barrier_65440(arena);
  if ((threadIdx.x & 255u) == 0u)
    sh[0] = v983_wait_ge(p, target, spin, error, code) ? 1u : 0u;
  weave_4wave_barrier_65440(arena);
  return sh[0] != 0u;
}

__device__ __forceinline__ bool weave_v4_wait_eq1_4wave(
    const unsigned* p, unsigned long long* spin,
    unsigned* error, unsigned code, unsigned char* arena) {
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh)); (void)arena;
  weave_4wave_barrier_65440(arena);
  if ((threadIdx.x & 255u) == 0u) {
    const bool ok = v983_wait_ge(p, 1u, spin, error, code) &&
                    (__hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 1u);
    sh[0] = ok ? 1u : 0u;
  }
  weave_4wave_barrier_65440(arena);
  return sh[0] != 0u;
}

__device__ __forceinline__ bool weave_v4_group_no_error(
    const unsigned* err_ptr, unsigned char* arena) {
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh)); (void)arena;
  weave_4wave_barrier_65440(arena);
  if ((threadIdx.x & 255u) == 0u)
    sh[0] = (__hip_atomic_load(err_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) ? 1u : 0u;
  weave_4wave_barrier_65440(arena);
  return sh[0] != 0u;
}

// Stage-1 gather IDs live in the unused ck_stage1_output buffer; Stage-2 row
// IDs live in ck_m64_sorted_ids.  Small (<64) greedy tiles are padded to a
// 64-row BM64 launch in a per-CTA scratch carved from the ck_a tail; padding
// rows carry the out-of-bounds sentinel so the GEMM gathers zeros and never
// writes their output.
__device__ __forceinline__ int32_t* weave_v4_small_tile_scratch(
    const WeaveCkExt& ck, unsigned total_m_tiles, unsigned cta) {
  const unsigned desc_bytes = (total_m_tiles * 16u + 255u) & ~255u;
  return reinterpret_cast<int32_t*>(ck.ck_a + 64u + desc_bytes +
                                    static_cast<uint64_t>(cta) * 256u);
}

