#include <deep_gemm/scheduler/weave_knobs.cuh>
// MI308X_EP16_KNOB_GATE_BEGIN
// Fail-closed support gate for the unified WEAVE_* knobs on the MI308X EP16
// kernel (stage_ep16_turbo_overlap).  weave_knobs.cuh supplies the defaults
// (all 0u, WEAVE_V_HEAD = 0xffffffffu = auto), which never trigger an #error
// below; only a non-default, unsupported value does.
#ifndef WEAVE_DISPATCH_ACTIVE_SMS
#define WEAVE_DISPATCH_ACTIVE_SMS 0u
#endif
#ifndef WEAVE_SCATTER_ACTIVE_SMS
#define WEAVE_SCATTER_ACTIVE_SMS 0u
#endif
#ifndef WEAVE_SM0_STREAM_SCHED
#define WEAVE_SM0_STREAM_SCHED 0u
#endif
#ifndef WEAVE_CU_WAVE_SPLIT
#define WEAVE_CU_WAVE_SPLIT 0u
#endif
#ifndef WEAVE_BLOCK_M_L1
#define WEAVE_BLOCK_M_L1 0u
#endif
#ifndef WEAVE_BLOCK_M_L2
#define WEAVE_BLOCK_M_L2 0u
#endif
#ifndef WEAVE_COMBINE_SYNC_CHUNK
#define WEAVE_COMBINE_SYNC_CHUNK 0u
#endif
#ifndef WEAVE_REDUCE_WARPS
#define WEAVE_REDUCE_WARPS 0u
#endif
#ifndef WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT
#define WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT 0
#endif
// WEAVE_DISPATCH_ACTIVE_SMS = D: 0 = all 48 dispatch-capable CTAs (32..79);
// 0 < D < 48 = only CTAs 32..32+D-1 dispatch; D in [48, 80] = documented no-op
// (EP16 has only 48 dispatch-capable CTAs).
#if WEAVE_DISPATCH_ACTIVE_SMS > 80
#error "MI308X EP16: WEAVE_DISPATCH_ACTIVE_SMS must be in [0, 80] (0 = all 48 dispatch CTAs; values >= 48 are a no-op)"
#endif
// WEAVE_SCATTER_ACTIVE_SMS = K: 0 = every CTA may help ep16_scatter_reclaim;
// 0 < K < 80 = only CTAs < K (assist only; ep16_combine on CTAs 0..31 drains
// every bucket on its own); K == 80 = no-op.
#if WEAVE_SCATTER_ACTIVE_SMS > 80
#error "MI308X EP16: WEAVE_SCATTER_ACTIVE_SMS must be in [0, 80] (0 = all 80 CTAs may run scatter reclaim)"
#endif
#if WEAVE_CU_WAVE_SPLIT < 0 || WEAVE_CU_WAVE_SPLIT > 3
#error "MI308X EP16: WEAVE_CU_WAVE_SPLIT must be 0 (auto), 1 (0-8), 2 (4-4) or 3 (8-0)"
#endif
#if WEAVE_SM0_STREAM_SCHED != 0
#error "MI308X EP16: WEAVE_SM0_STREAM_SCHED=1 is not supported; the CTA-0 comm waves are statically bound to GDA (wave 4) and combine (waves 5..7)"
#endif
#if WEAVE_BLOCK_M_L1 != 0 && WEAVE_BLOCK_M_L1 != 16 && WEAVE_BLOCK_M_L1 != 32 && \
    WEAVE_BLOCK_M_L1 != 64 && WEAVE_BLOCK_M_L1 != 128
#error "MI308X EP16: WEAVE_BLOCK_M_L1 must be 0 (auto), 16, 32, 64 or 128"
#endif
#if WEAVE_BLOCK_M_L2 != 0 && WEAVE_BLOCK_M_L2 != 16 && WEAVE_BLOCK_M_L2 != 32 && \
    WEAVE_BLOCK_M_L2 != 64 && WEAVE_BLOCK_M_L2 != 128
#error "MI308X EP16: WEAVE_BLOCK_M_L2 must be 0 (auto), 16, 32, 64 or 128"
#endif
#if WEAVE_COMBINE_SYNC_CHUNK != 0
#error "MI308X EP16: WEAVE_COMBINE_SYNC_CHUNK is not supported; ep16_combine already releases per bucket (streams each (src,slot) bucket as soon as bucket_done == nexp) and has no chunked release"
#endif
#if WEAVE_REDUCE_WARPS != 0
#error "MI308X EP16: WEAVE_REDUCE_WARPS is not supported; ep16_combine waves 5..7 (node reduce + home) cannot be re-carved into 1/2/4/8 dedicated Reduce warps"
#endif
// MI308X EP16 always merges multi-expert hits locally in fp32 -> bf16 before the
// send (one return slot per (src,token)).  Only an explicit request for per-hit
// scatter (WEAVE_LOCAL_SCATTER_DEDUP=0 passed by the user) is rejected; the
// header default of 0u coming from weave_knobs.cuh must keep compiling.
#if WEAVE_LOCAL_SCATTER_DEDUP != 0 && WEAVE_LOCAL_SCATTER_DEDUP != 1
#error "MI308X EP16: WEAVE_LOCAL_SCATTER_DEDUP must be 0 or 1"
#endif
#if WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT && WEAVE_LOCAL_SCATTER_DEDUP == 0
#error "MI308X EP16 always merges multi-expert hits locally before send (one return slot per (src,token)); per-hit scatter (WEAVE_LOCAL_SCATTER_DEDUP=0) is not supported"
#endif
// MI308X_EP16_KNOB_GATE_END
// MEGA_OPT_OPTIONS_BEGIN
#ifndef WEAVE_OPT_RELAXED_SPIN
#define WEAVE_OPT_RELAXED_SPIN 0
#endif
#ifndef WEAVE_OPT_LOCAL_SCOPE
#define WEAVE_OPT_LOCAL_SCOPE 0
#endif
#if (WEAVE_OPT_RELAXED_SPIN != 0 && WEAVE_OPT_RELAXED_SPIN != 1)
#error WEAVE_OPT_RELAXED_SPIN must be 0 or 1
#endif
#if (WEAVE_OPT_LOCAL_SCOPE != 0 && WEAVE_OPT_LOCAL_SCOPE != 1)
#error WEAVE_OPT_LOCAL_SCOPE must be 0 or 1
#endif
#if WEAVE_OPT_LOCAL_SCOPE
#define WEAVE_LOCAL_FENCE()  __threadfence()
#define WEAVE_LOCAL_SCOPE_V  __HIP_MEMORY_SCOPE_AGENT
#else
#define WEAVE_LOCAL_FENCE()  __threadfence_system()
#define WEAVE_LOCAL_SCOPE_V  __HIP_MEMORY_SCOPE_SYSTEM
#endif
// MEGA_OPT_OPTIONS_END
// PARALLEL_ROUTE_PLAN_OPTIONS_BEGIN
#ifndef WEAVE_PARALLEL_ROUTE_PLAN
#define WEAVE_PARALLEL_ROUTE_PLAN 0
#endif
#ifndef WEAVE_TILE_TRACE_ONLY
#define WEAVE_TILE_TRACE_ONLY 0
#endif
#if (WEAVE_PARALLEL_ROUTE_PLAN != 0 && WEAVE_PARALLEL_ROUTE_PLAN != 1) || (WEAVE_TILE_TRACE_ONLY != 0 && WEAVE_TILE_TRACE_ONLY != 1)
#error Route-plan and tile-trace switches must be0 or1
#endif
// PARALLEL_ROUTE_PLAN_OPTIONS_END
// ADAPTIVE_POST_TIMEOUT_OPTIONS_BEGIN
#ifndef WEAVE_ADAPTIVE_POST_TIMEOUT
#define WEAVE_ADAPTIVE_POST_TIMEOUT 0
#endif
#if WEAVE_ADAPTIVE_POST_TIMEOUT
#define WEAVE_POST_QUEUE_BUDGET(e) (((e).t_local > 8u) ? 200000000ull : V1988_POST_WAIT_TICKS)
#else
#define WEAVE_POST_QUEUE_BUDGET(e) V1988_POST_WAIT_TICKS
#endif
// ADAPTIVE_POST_TIMEOUT_OPTIONS_END
// SMALLS16_STAGE_OPTIONS_BEGIN
#ifndef WEAVE_S16_PLAN_CAP
#define WEAVE_S16_PLAN_CAP 0
#endif
#ifndef WEAVE_S16_STATIC_DISPATCH
#define WEAVE_S16_STATIC_DISPATCH 0
#endif
#ifndef WEAVE_S16_MAX_LOCAL_TOKENS
#define WEAVE_S16_MAX_LOCAL_TOKENS 8u
#endif
#if (WEAVE_S16_PLAN_CAP != 0 && WEAVE_S16_PLAN_CAP != 1) || (WEAVE_S16_STATIC_DISPATCH != 0 && WEAVE_S16_STATIC_DISPATCH != 1)
#error S16 scheduling switches must be 0 or 1
#endif
// SMALLS16_STAGE_OPTIONS_END
// Independent CPU-only candidate derived from source_1556/work/post_fix_stage_ov1_current.hip.
// Dynamic global payload-key claims use the existing bucket_cursor scratch word;
// post work uses the existing V1988PostControl::claimed ABI word. Not compiled
// or measured. Merge only after the independent raw-barrier repair lands.
// v1864 runtime-role single-launch OV1 kernel.
// One compiled 80x512 body selects 64/16, 72/8, or 76/4 compute/communication
// CTAs from the 800-byte kernarg. GEMM, dispatch, owner-sum return, and home
// sum bodies are byte-for-byte inherited from v988; only the role bounds and
// loop strides are runtime parameters. No whole-grid barrier exists.
//
// This child version starts from the v964-named v941 integration source, uses
// the v940 route-directory producer for the dispatch->GEMM1 seam, and replaces
// the older 32 B LDS ingress staging with the audited v943 per-source global
// staging.  The route directory is finalized first; a grid barrier publishes
// it to all CTAs; one workgroup then consumes each source, seals every source,
// and one worker finishes the ingress generation.
//
// Inputs are the real router outputs (global expert ids and f32 weights), the
// local FP8/scale (or BF16, with scale_groups=0) token rows, and a packed
// expert map whose value is (destination_rank << 16) | local_expert_id.
//
// The kernel builds one bucket per (token,destination), writes the compact
// metadata locally, then streams payload rows directly into each destination
// rank's IPC receive pool.  A per-source progress region exposes:
//   meta_ready   : destination has the bucket header and all metadata slots
//   payload_rows : number of contiguous bucket rows whose payload and scale
//                  have landed and are visible at system scope
//   chunk_done[] : producer-side chunk acknowledgements used to advance the
//                  contiguous payload_rows value
//
// The object is deliberately single-launch and host-prezeroes plan/progress
// state.  v918 appends a receiver-side, per-local-expert counting sort to the
// accepted v809 dispatch body.  Route IDs use the v67 receiver encoding
// g2p | (k << 24), where g2p = source * (capacity + 1) + source_slot.  It uses the weave 80 workgroups x 512 threads envelope, 65,536 B
// static LDS (one workgroup per CU), SGPR<=112, VGPR+AGPR<=512, no private
// memory, no scratch, no spills.  world<=16 is a compile-time ABI bound; the
// active intra-node transport used here is EP8 IPC.  EP16 will need a separate
// transport.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "v1262_subwave_barrier.hpp"
#include "official_m16_m32_configs_v1262.hpp"
#include "weave_ck_512_configs.hpp"
#include "gemm2_configs_v1010_hip.hpp"
#include "v956_stage1_body.hpp"
#include "fi_lite_hip.h"
extern "C" {
__device__ FiBuf fi_lite_global;
}

// fast-instrument post-scheduler timeline.  Group 0 is the low-volume core
// path (claim/wait/task/participation), group 1 adds nested task diagnostics,
// and group 2 covers the communication/GEMM preamble.
enum : uint32_t {
  V1988_EV_ENTER_POST = 1,
  V1988_EV_POST_PLAN_WAIT = 2,
  V1988_EV_POST_SCHED = 3,
  V1988_EV_TICKET_CLAIM = 4,
  V1988_EV_TICKET_BASE = 5,
  V1988_EV_QUEUE_WAIT = 6,
  V1988_EV_SCATTER = 7,
  V1988_EV_SCATTER_READY_WAIT = 8,
  V1988_EV_SCATTER_COPY = 9,
  V1988_EV_HOME_REDUCE = 10,
  V1988_EV_HOME_READY_WAIT = 11,
  V1988_EV_HOME_COMPUTE = 12,
  V1988_EV_LOCAL_PLAN = 13,
  V1988_EV_DISPATCH_WAIT_PLAN = 14,
  V1988_EV_DISPATCH_META = 15,
  V1988_EV_DISPATCH_PAYLOAD = 16,
  V1988_EV_ROUTE_PLAN = 17,
  V1988_EV_ROUTE_WAIT_META = 18,
  V1988_EV_DENSE_A = 19,
  V1988_EV_DENSE_A_WAIT_PLAN = 20,
  V1988_EV_DENSE_A_TILE_WAIT = 21,
  V1988_EV_DENSE_A_TILE_COPY = 22,
  V1988_EV_GEMM1 = 23,
  V1988_EV_GEMM1_WAIT_ROUTE = 24,
  V1988_EV_GEMM1_TILE_WAIT = 25,
  V1988_EV_GEMM1_TILE = 26,
  V1988_EV_GEMM2 = 27,
  V1988_EV_GEMM2_TILE_WAIT = 28,
  V1988_EV_GEMM2_TILE = 29,
  V1988_EV_POST_JOIN = 30,
  V1988_EV_KERNEL_DONE = 31,
  V1988_EV_DISPATCH = 32,
};
#define V1988_FI_CORE 0u
#define V1988_FI_DETAIL 1u
#define V1988_FI_PHASE 2u

#define V809_MAX_WORLD 16u
#define V809_MAX_TOPK 12u
#define V809_META_STRIDE 64u
#define V809_META_HEADER 4096u
#define V809_CHUNK_ROWS 8u
#define V809_MAX_CHUNKS 512u
#define V809_PROGRESS_MAGIC 0x44385052u  /* "D8PR" */
#define V918_SORT_BLOCK 32u
#define V1864_CTAS 80u
#define V1864_ROLE_64_16 0u
#define V1864_ROLE_72_8 1u
#define V1864_ROLE_76_4 2u
#define V1867_TIMEOUT_TICKS 2000000ull

struct __attribute__((packed)) V964DispatchExt {
  uint64_t x;                       // local token rows
  uint64_t x_scale;                 // local scale rows; ignored if scale_groups=0
  uint64_t topk_ids;                // int32 [t_local][topk], global expert ids
  uint64_t topk_weights;            // f32  [t_local][topk]
  uint64_t expert_map;              // uint32 [n_experts], (dst<<16)|lid

  // Every table has [world] uint64 entries.  The peer tables contain the
  // destination-rank VA at which this source rank's receive slice starts.
  uint64_t local_meta_table;        // local send metadata regions
  uint64_t peer_meta_table;         // destination recv metadata regions
  uint64_t peer_payload_table;      // destination recv hidden regions
  uint64_t peer_scale_table;        // destination recv scale regions
  uint64_t peer_progress_table;     // destination SourceProgress regions

  uint64_t bucket_count;            // u32 [world]
  uint64_t bucket_cursor;           // u32 [world]
  uint64_t bucket_prefix;           // u32 [world+1]
  uint64_t chunk_prefix;            // u32 [world+1]
  uint64_t total_chunks;            // u32 [1]
  uint64_t error;                   // u32 [1], sticky first error
  uint64_t sync_state;              // u32 barriers, host-prezeroed
  uint64_t reserved0;               // must be zero

  uint32_t t_local;
  uint32_t topk;
  uint32_t capacity;                // bucket slots available per destination
  uint32_t payload_bytes;           // bytes per hidden row, multiple of 16
  uint32_t scale_groups;            // float scales per row; 0 disables scale
  uint32_t world;
  uint32_t rank;
  uint32_t flags;                   // bit0=include_self, bit1=weight bits are FP16 (else BF16)
  uint32_t n_experts;
  uint32_t max_chunks;              // == V809_MAX_CHUNKS

  // v918 receiver-side route table.  All arrays are on the destination rank.
  // recv_meta points at the local [world][META_HEADER + capacity*META_STRIDE]
  // receive area; source s starts at recv_meta + s*meta_region_bytes.
  uint64_t recv_meta;
  uint64_t expert_counts;           // u32 [local_experts], actual valid routes
  uint64_t expert_offsets;          // u32 [local_experts+1], 32-row padded prefix
  uint64_t expert_cursors;          // u32 [local_experts], host-prezeroed scatter cursors
  uint64_t sorted_ids;              // u32 [sort_capacity], v67 route IDs + raw padding
  uint64_t sorted_weights;          // f32 [sort_capacity], expanded from metadata bits
  uint64_t sorted_expert_ids;       // u32 [ceil(sort_capacity/32)]
  uint64_t num_valid_ids;           // u32 [2] = {padded_rows, physical_route_span}
  uint64_t sort_stats;              // u32 [4] = {total_routes, padded_rows, route_span, local_experts}

  // v964 immutable route-directory publication.  All pointers are on the
  // destination rank.  route_generation points to a host-managed nonzero u32
  // that changes once per logical layer generation; inverse_generation is
  // host-zeroed before the first generation and is never cleared afterwards.
  uint64_t route_header;            // RouteDirectoryHeader[1]
  uint64_t source_bucket_rows;      // u32 [world], terminal recv metadata counts
  uint64_t padded_bases;            // u32 [local_experts]
  uint64_t block_prefix;            // u32 [3][local_experts+1]
  uint64_t inverse_generation;      // u32 [world*(capacity+1)*topk]
  uint64_t inverse_row;             // u32 [world*(capacity+1)*topk]
  uint64_t route_entries;           // RouteDirectoryEntry[padded_rows]
  uint64_t route_generation;        // u32 [1], host nonzero generation
  uint32_t sort_capacity;           // total rows available including 32-row padding
  uint32_t sort_block;              // must be V918_SORT_BLOCK

  // v964 ExpertIngress publication.  block_states contains
  // max_blocks+1 entries; the final entry is the inactive-lane sentinel.
  uint64_t ingress_header;          // IngressHeader[1]
  uint64_t ingress_source_states;   // SourceIngressState[world]
  uint64_t ingress_block_states;    // BlockIngressState[max_blocks+1]
  uint32_t ingress_max_blocks;
  uint32_t ingress_block_m;         // 32, 64, or 128
};
static_assert(sizeof(V964DispatchExt) == 360, "V964DispatchExt ABI changed");

// weave fail-closed CK stage1 attachment.  The first 360 bytes above are kept
// byte-for-byte identical to v964.  The suffix is 168 bytes and starts on an
// eight-byte boundary, so one 528-byte kernarg carries both the accepted
// ingress contract and the exact v956 GEMM1 body.
struct __attribute__((packed)) WeaveCkExt {
  uint64_t ck_a;                    // dense FP8 route rows, CK p_a_grid
  union {
    uint64_t ck_a_scale;            // legacy ABI name; unused by direct gather
    uint64_t ck_sorted_token_ids;   // Stage-1 phys_slot gather IDs
  };
  uint64_t ck_b;                    // expert-major pre-shuffled gate/up FP8
  uint64_t ck_b_scale;              // expert-major gate/up F32 scales
  uint64_t ck_dense_a;              // provenance alias of ck_a
  uint64_t ck_dense_a_scale;        // provenance alias of ck_a_scale
  uint64_t ck_stage1_output;        // F32 [dense_row_capacity][intermediate]
  uint64_t ck_quant_output;         // FP8 [dense_row_capacity][intermediate]
  uint64_t ck_quant_scale;          // F32 [dense_row_capacity][groups_per_row]
  uint64_t ck_m64_sorted_ids;       // i32 [route_row_capacity]
  uint64_t ck_m64_expert_ids;       // i32 [ceil(route_row_capacity/64)]
  uint64_t ck_m64_offsets;          // u32 [local_experts+1], 64-row padded
  uint64_t ck_m64_cursors;          // u32 [local_experts+1], exact route prefix
  uint64_t ck_max_token_id;         // i32 [local_experts+2]
  uint64_t ck_diagnostics;          // u64 [8], optional but non-null

  uint32_t ck_route_rows;           // host capacity for the runtime-M route table
  uint32_t ck_num_tokens;           // exact upper bound on real received routes
  uint32_t ck_dense_row_capacity;   // physical rows including one sentinel
  uint32_t ck_hidden;               // K, multiple of 128
  uint32_t ck_intermediate;         // N, multiple of 128
  uint32_t ck_local_experts;
  uint32_t ck_topk;                 // must be 1: route ids carry no high k bits
  uint32_t ck_groups_per_row;       // ck_hidden / 128
  uint32_t ck_m64_block_rows;       // must be 64
  uint32_t ck_n_block_cols;         // must be 128
  uint32_t ck_route_sentinel;       // must equal the actual M64 row count at runtime
  uint32_t ck_flags;                // bits [3:0] = num_shared_experts (v59), other bits zero
};
static_assert(sizeof(WeaveCkExt) == 168, "WeaveCkExt ABI changed");

struct __attribute__((packed)) WeaveDispatchExt {
  V964DispatchExt base;
  WeaveCkExt ck;
};
static_assert(sizeof(WeaveDispatchExt) == 528, "WeaveDispatchExt ABI changed");

struct alignas(64) V809Meta {
  uint32_t home;                    // local source token index
  uint32_t nexp;                    // valid [0,topk] entries
  uint16_t lid[V809_MAX_TOPK];      // destination-local expert ids
  uint16_t wbits[V809_MAX_TOPK];    // BF16 bits for v67; FP16 bits for official baseline
  uint8_t  _reserved[8];            // pad to exact 64 B stride (6-model generalization)
};
static_assert(sizeof(V809Meta) == 64, "V809Meta stride must stay 64");
#define V809_META_STRUCT_DEFINED 1

struct alignas(64) V809SourceProgress {
  uint64_t meta_ready;
  uint64_t payload_rows;
  uint32_t chunk_done[V809_MAX_CHUNKS];
};
static_assert(sizeof(V809SourceProgress) == 2112, "progress header layout changed");




// v1864 runtime OV1 roles: compute CTAs [0,compute_ctas) and communication
// CTAs [comm_base,80). Every CTA is 512T, so all eight waves in a communication
// CTA execute dispatch, owner-sum return, and home-sum work. No whole-grid
// barrier is used; fine-grained acquire/release flags and s_sleep backoff carry
// every producer-consumer dependency.
