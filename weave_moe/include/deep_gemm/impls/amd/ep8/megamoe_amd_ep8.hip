#include <deep_gemm/scheduler/weave_knobs.cuh>

// MI308X per-CU 8-wave split: 0 = auto, 1 = 0-8, 2 = 4-4, 3 = 8-0.
#ifndef WEAVE_CU_WAVE_SPLIT
#define WEAVE_CU_WAVE_SPLIT 0
#endif
#if WEAVE_CU_WAVE_SPLIT < 0 || WEAVE_CU_WAVE_SPLIT > 3
#error "MI308X WEAVE_CU_WAVE_SPLIT must be 0 (auto), 1 (0-8), 2 (4-4) or 3 (8-0)"
#endif
// Legacy internal auto threshold fallback.
#ifndef WEAVE_AMD_8WAVE_MIN_TOK
#define WEAVE_AMD_8WAVE_MIN_TOK WEAVE_DUALGROUP_MIN_TOKENS
#endif

// Unified AMD knob subset.  Locality domains are XCDs on gfx942 (4 x 20 CUs).
#ifndef WEAVE_LOCALITY_DOMAINS
#define WEAVE_LOCALITY_DOMAINS 0
#endif
#ifndef WEAVE_SCATTER_ACTIVE_SMS
#define WEAVE_SCATTER_ACTIVE_SMS 0
#endif
// Per-CTA scatter (post-GEMM2 drain) wave count: 0 = all 8 waves of a CTA may
// claim buckets, 4/8 = cap the drain at that many waves.  The drain work is
// claimed from the V1988 per-source cursors with atomics, so any non-empty
// subset of waves finishes the whole queue; capping trades push concurrency
// for fewer waves polling the peers' post queues.
#ifndef WEAVE_SCATTER_WARPS
#define WEAVE_SCATTER_WARPS 0
#endif
#if (WEAVE_SCATTER_WARPS) != 0 && (WEAVE_SCATTER_WARPS) != 4 && (WEAVE_SCATTER_WARPS) != 8
#error "MI308X EP8 WEAVE_SCATTER_WARPS must be 0 (all waves), 4 or 8"
#endif
#ifndef WEAVE_SM0_STREAM_SCHED
#define WEAVE_SM0_STREAM_SCHED 0
#endif
#ifndef WEAVE_L2_KBLOCK_DEP
#define WEAVE_L2_KBLOCK_DEP 0
#endif
#ifndef WEAVE_RING_BLOCKS
#define WEAVE_RING_BLOCKS 0
#endif
#ifndef WEAVE_EARLY_STREAM_REDUCE
#define WEAVE_EARLY_STREAM_REDUCE 0
#endif
#ifndef WEAVE_LOCAL_SCATTER_DEDUP
#define WEAVE_LOCAL_SCATTER_DEDUP 0
#endif
#if WEAVE_LOCALITY_DOMAINS != 0 && WEAVE_LOCALITY_DOMAINS != 1 && WEAVE_LOCALITY_DOMAINS != 4
#error "MI308X WEAVE_LOCALITY_DOMAINS must be 0, 1 or 4"
#endif
// ---------------------------------------------------------------------------
// MI308X EP8 compile-time wiring of the unified WEAVE_* knobs.  Every branch
// folds at compile time (#if / constexpr): zero extra VGPRs, zero extra
// s_barrier, and the default values reproduce the validated build.
//   WEAVE_DISPATCH_ACTIVE_SMS = D, 0 < D < 80 : only CTAs [0, D) run the
//       register-direct dispatch (meta copy + dynamic payload claims).
//   WEAVE_SCATTER_ACTIVE_SMS  = K, 0 < K < 80 : only CTAs [0, K) drain the
//       post-GEMM2 scatter queue; the static home-sum stays on every CTA.
//   WEAVE_SM0_STREAM_SCHED = 1 : CTA 0 comm waves (4..7) form a dedicated
//       route/ingress stream: they copy the route metadata to every
//       destination, take no payload tokens, never join GEMM group 1, and
//       pre-validate every M tile's ingress (a_tile_ready) for the GEMM CUs.
//   WEAVE_CU_WAVE_SPLIT = 3 (8-0) : the last V1864_8_0_COMM_CTAS CTAs are
//       dedicated 8-wave comm CUs (waves 0..3 run only the mandatory 80-CTA
//       route plan, then dispatch); every other CTA is an 8-wave compute CU.
//   WEAVE_V_HEAD = N, 0 < N < 64 : head local-plan claim quota (tokens per
//       atomic claim; shrink-only, same rule as the EP16 policy rail).
//   WEAVE_BLOCK_M_L1 / WEAVE_BLOCK_M_L2 = C : independent Stage-1 / Stage-2
//       execution blockM cap; plan tiles with bm > C run as ceil(rows / C)
//       chunks of the BM=C kernel (the shared tile plan is unchanged).
//   WEAVE_SCATTER_OWNER with WEAVE_SCATTER_OWNER_EXPLICIT=1 (set by the build
//       scripts only when the user names an owner): strict owner of every
//       remote FC2 push, 0 = epilogue_only (GEMM waves 0..3), 1 = comm_only
//       (comm waves 4..7).  Unset keeps the validated mixed drain.
// ---------------------------------------------------------------------------
#ifndef WEAVE_SCATTER_OWNER_EXPLICIT
#define WEAVE_SCATTER_OWNER_EXPLICIT 0
#endif
#ifndef WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT
#define WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT 0
#endif
#if (WEAVE_DISPATCH_ACTIVE_SMS) < 0 || (WEAVE_DISPATCH_ACTIVE_SMS) > 80
#error "MI308X EP8 WEAVE_DISPATCH_ACTIVE_SMS must be in [0, 80]"
#endif
#if (WEAVE_SCATTER_ACTIVE_SMS) < 0 || (WEAVE_SCATTER_ACTIVE_SMS) > 80
#error "MI308X EP8 WEAVE_SCATTER_ACTIVE_SMS must be in [0, 80]"
#endif
#if (WEAVE_SM0_STREAM_SCHED) != 0 && (WEAVE_SM0_STREAM_SCHED) != 1
#error "MI308X EP8 WEAVE_SM0_STREAM_SCHED must be 0 or 1"
#endif
#if (WEAVE_SM0_STREAM_SCHED) != 0 && (WEAVE_CU_WAVE_SPLIT == 3)
#error "MI308X EP8: WEAVE_SM0_STREAM_SCHED=1 conflicts with WEAVE_CU_WAVE_SPLIT=8-0 (CTA 0 is a compute CU in 8-0)"
#endif
#if (WEAVE_SM0_STREAM_SCHED) != 0 && (WEAVE_DISPATCH_ACTIVE_SMS) == 1
#error "MI308X EP8: WEAVE_SM0_STREAM_SCHED=1 needs WEAVE_DISPATCH_ACTIVE_SMS == 0 or >= 2 (CTA 0 takes no payload tokens)"
#endif
#if (WEAVE_BLOCK_M_L1) != 0 && (WEAVE_BLOCK_M_L1) != 16 && (WEAVE_BLOCK_M_L1) != 32 && \
    (WEAVE_BLOCK_M_L1) != 64 && (WEAVE_BLOCK_M_L1) != 128
#error "MI308X EP8 WEAVE_BLOCK_M_L1 must be 0 (plan blockM), 16, 32, 64 or 128"
#endif
#if (WEAVE_BLOCK_M_L2) != 0 && (WEAVE_BLOCK_M_L2) != 16 && (WEAVE_BLOCK_M_L2) != 32 && \
    (WEAVE_BLOCK_M_L2) != 64 && (WEAVE_BLOCK_M_L2) != 128
#error "MI308X EP8 WEAVE_BLOCK_M_L2 must be 0 (plan blockM), 16, 32, 64 or 128"
#endif
#if (WEAVE_SCATTER_OWNER) != 0 && (WEAVE_SCATTER_OWNER) != 1
#error "MI308X EP8 WEAVE_SCATTER_OWNER must be 0 (epilogue_only) or 1 (comm_only)"
#endif
#if WEAVE_SCATTER_OWNER_EXPLICIT && ((WEAVE_SCATTER_OWNER) == 0) && \
    defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)
#error "MI308X EP8: WEAVE_SCATTER_OWNER=epilogue_only needs WEAVE_ALL_WAVE_COMBINE=1 (GEMM waves 0..3 must reach the combine)"
#endif
// The wave cap must leave at least one wave able to drain: with the comm-only
// owner (or with WEAVE_ALL_WAVE_COMBINE=0) only waves 4..7 reach the drain, so
// capping at 4 would starve the V1988 post queue entirely.
#if ((WEAVE_SCATTER_WARPS) == 4) && \
    ((WEAVE_SCATTER_OWNER_EXPLICIT && ((WEAVE_SCATTER_OWNER) == 1)) || \
     (defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)))
#error "MI308X EP8: WEAVE_SCATTER_WARPS=4 leaves no drain wave with comm_only / WEAVE_ALL_WAVE_COMBINE=0; use 8"
#endif
#if (WEAVE_COMBINE_SYNC_CHUNK) != 0
#error "MI308X EP8: WEAVE_COMBINE_SYNC_CHUNK != 0 is not implemented (the V1988 post queue releases every completed (src,token) bucket individually; there is no chunked release)"
#endif
#if (WEAVE_REDUCE_WARPS) != 0
#error "MI308X EP8: WEAVE_REDUCE_WARPS != 0 is not implemented (dedicated 2/4/8 Reduce waves cannot be carved out of the 4-wave comm group)"
#endif
#if (WEAVE_LOCAL_SCATTER_DEDUP) != 0 && (WEAVE_LOCAL_SCATTER_DEDUP) != 1
#error "MI308X EP8 WEAVE_LOCAL_SCATTER_DEDUP must be 0 or 1"
#endif
#if WEAVE_LOCAL_SCATTER_DEDUP_EXPLICIT && ((WEAVE_LOCAL_SCATTER_DEDUP) == 0)
#error "MI308X EP8 always merges multi-expert hits locally (fp32 -> bf16) before the push (one return slot per (src,token)); per-hit scatter (WEAVE_LOCAL_SCATTER_DEDUP=0) is not supported"
#endif
#define V1864_DISPATCH_CTAS \
  ((((WEAVE_DISPATCH_ACTIVE_SMS) > 0) && ((WEAVE_DISPATCH_ACTIVE_SMS) < 80)) \
       ? (unsigned)(WEAVE_DISPATCH_ACTIVE_SMS) : 80u)
#define V1864_8_0_COMM_CTAS \
  ((((WEAVE_DISPATCH_ACTIVE_SMS) > 0) && ((WEAVE_DISPATCH_ACTIVE_SMS) < 80)) \
       ? (unsigned)(WEAVE_DISPATCH_ACTIVE_SMS) : 16u)
#define V1864_GEMM_CTAS ((WEAVE_CU_WAVE_SPLIT == 3) ? (80u - V1864_8_0_COMM_CTAS) : 80u)
#define V1988_SCATTER_CTAS \
  ((((WEAVE_SCATTER_ACTIVE_SMS) > 0) && ((WEAVE_SCATTER_ACTIVE_SMS) < 80)) \
       ? (unsigned)(WEAVE_SCATTER_ACTIVE_SMS) : 80u)
// Preprocessor-evaluable: 1 iff the post-queue drain participation is gated.
#define V1988_DRAIN_GATED \
  ((((WEAVE_SCATTER_ACTIVE_SMS) > 0) && ((WEAVE_SCATTER_ACTIVE_SMS) < 80)) || \
   (WEAVE_SCATTER_OWNER_EXPLICIT != 0) || ((WEAVE_SCATTER_WARPS) != 0))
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
  uint32_t ck_flags;                // must be zero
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

// Per-rank 128-byte scatter control header (ABI-stable layout).
// Cache line 0 holds 16 per-source scatter claim cursors (scat_cur[0..15]);
// cache line 1 holds 16 per-source scatter completion counters (scat_done[0..15]).
#define V1988_POST_HEADER_BYTES 128u
#define V1988_POST_WAIT_TICKS 20000000ull
struct alignas(64) V1988PostControl {
  uint64_t tail;
  uint64_t reserved0[7];
  uint64_t claimed;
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
__device__ __forceinline__ void v983_sleep(unsigned backoff) {
  if (backoff <= 512u) {
    asm volatile("s_nop 0" ::: "memory");
  } else {
    __builtin_amdgcn_s_sleep(1);
  }
}
__device__ __forceinline__ unsigned long long v983_divmod_u32(unsigned value,
                                                               unsigned divisor) {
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
__device__ __forceinline__ bool v983_wait_ge_agent(const unsigned* p, unsigned target,
                                                   unsigned long long* spin,
                                                   unsigned* error, unsigned code) {
  if (__hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= target) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return true;
  }
  unsigned spins = 0u;
  while(__hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
    if (spins < 64u) {
      asm volatile("s_nop 0" ::: "memory");
    } else {
      __builtin_amdgcn_s_sleep(1);
    }
    if(spin && ((spins & 255u) == 0u)) atomicAdd(spin, 1ull);
    ++spins;
    if(spins >= V1895_WAIT_SPINS) {
      const unsigned observed = __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
      if(spin) spin[0] = V1895_TIMEOUT_TAG | ((unsigned long long)code << 32) |
                         (unsigned long long)observed;
      v983_error(error, code);
      return false;
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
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


// ===========================================================================
// WEAVE v4 MegaMoE integration headers (w1 GEMM, w3 gather/tiles, w4 comm,
// w5 6-model generalization).  The carrier already declares g_v1262_phase_arena
// via v1262_subwave_barrier.hpp, so suppress the winner's redeclaration.
// ===========================================================================
#ifndef WEAVE_CO_PROFILE
#define WEAVE_CO_PROFILE 0
#endif
#define WEAVE_EP8_KERNEL 1
#define WEAVE_BK64_ARENA_DECLARED 1
#include "gemm_bk64.hpp"
#define WEAVE_STAGE1_GATHER_IDS(env) \
  (reinterpret_cast<int*>((env).ck.ck_sorted_token_ids))
#include "direct_gather_and_greedy_tiles.hpp"
#include "weave_ep8_agpr_gemm.hpp"
#include "weave_ep8_r2x_gemm.hpp"
#include "weave_comm_4wave.hpp"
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

__device__ __forceinline__ bool weave_v4_wait_ge_agent_4wave(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code, unsigned char* arena) {
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh)); (void)arena;
  weave_4wave_barrier_65440(arena);
  if ((threadIdx.x & 255u) == 0u)
    sh[0] = v983_wait_ge_agent(p, target, spin, error, code) ? 1u : 0u;
  weave_4wave_barrier_65440(arena);
  return sh[0] != 0u;
}

__device__ __forceinline__ bool weave_v4_wait_eq1_agent_4wave(
    const unsigned* p, unsigned long long* spin,
    unsigned* error, unsigned code, unsigned char* arena) {
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh)); (void)arena;
  weave_4wave_barrier_65440(arena);
  if ((threadIdx.x & 255u) == 0u) {
    const bool ok = v983_wait_ge_agent(p, 1u, spin, error, code) &&
                    (__hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 1u);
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
    sh[0] = (__hip_atomic_load(const_cast<unsigned*>(err_ptr), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) ? 1u : 0u;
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

// Lightweight zero-vmcnt 4-wave LDS barrier reusing g_v1262_phase_arena[65440/65456].
__device__ __forceinline__ void weave_r2x_group_bar() {
  const unsigned raw_tid = threadIdx.x;
  const uint32_t bar_addr = (raw_tid >= 256u) ? 65456u : 65440u;
  const uint32_t wn = (raw_tid >> 6u) & 3u;
  const uint32_t lane = raw_tid & 63u;
  weave_r2x::sw_lds_barrier_4wave(bar_addr, wn, lane);
}

// Hardware physical XCD index (0..15) for per-XCD coherency masks & work queues.
__device__ __forceinline__ unsigned weave_hw_xcc_raw() {
  return __builtin_amdgcn_s_getreg((20 << 0) | (0 << 6) | ((4 - 1) << 11)) & 15u;
}

// Agent-scope relaxed spin for local-GPU producer-consumer handoff (GEMM1 -> GEMM2)
// followed by a single XCD L2 acquire fence (buffer_inv).
__device__ __forceinline__ bool weave_v4_wait_ge_agent_lane0(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code) {
  unsigned backoff = 1u, spins = 0u;
  while (__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
    v983_sleep(backoff);
    if (spin && ((spins & 255u) == 0u)) atomicAdd(spin, 1ull);
    ++spins;
    if (spins >= V1895_WAIT_SPINS) {
      const unsigned observed = __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
      if (spin) spin[0] = V1895_TIMEOUT_TAG | ((unsigned long long)code << 32) |
                          (unsigned long long)observed;
      v983_error(error, code);
      return false;
    }
    if (backoff <= 512u) ++backoff;
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return true;
}

__device__ __forceinline__ void weave_v4_gemm1_direct(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, bool split_128 FI_CTX_PARAM) {
  (void)split_128;
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x & 255u;
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  const uint32_t bar_addr = (threadIdx.x >= 256u) ? 65456u : 65440u;
  weave_r2x::LdsU8* const lds_grp = reinterpret_cast<weave_r2x::LdsU8*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + ((threadIdx.x >= 256u) ? 32768u : 0u)));
  auto* trace = (unsigned long long*)o.trace;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  auto* xcd_plan = reinterpret_cast<WeaveXcdPlan*>(ck.ck_a + WEAVE_XCD_PLAN_OFFSET);
  if (plan->total_m_tiles == 0u || plan->total_padded_rows == 0u) return;
  const unsigned n1_blocks = __builtin_amdgcn_readfirstlane(ck.ck_intermediate / 128u);
  const unsigned num_tokens = __builtin_amdgcn_readfirstlane(e.world * e.capacity);
  const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
  const unsigned pad_gather = __builtin_amdgcn_readfirstlane(plan->pad_gather_slot);
  const unsigned xcc_raw = __builtin_amdgcn_readfirstlane(weave_hw_xcc_raw());
  const unsigned my_xcd = (xcd_plan->num_domains == 1u) ? 0u : (xcc_raw & 3u);
  const unsigned my_xcd_bit = 1u << xcc_raw;
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
  const unsigned* recv_ready = reinterpret_cast<const unsigned*>(o.recv_payload_ready);
  const unsigned char* recv_payload = reinterpret_cast<const unsigned char*>(
      reinterpret_cast<const uint64_t*>(e.peer_payload_table)[e.rank]) -
      static_cast<uint64_t>(e.rank) * e.capacity * e.payload_bytes;
  const float* recv_scale = reinterpret_cast<const float*>(
      reinterpret_cast<const uint64_t*>(e.peer_scale_table)[e.rank]) -
      static_cast<uint64_t>(e.rank) * e.capacity * e.scale_groups;
  volatile WeaveBk64LocalU32* sh_mt  = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));
  volatile WeaveBk64LocalU32* sh_n1  = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
  volatile WeaveBk64LocalU32* sh_rdy = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65488u + grp_sh));

  // Drain any prior caller's broadcast read (e.g. weave_v4_group_no_error at 65476)
  // before tid==0 writes sh_mt/sh_n1/sh_rdy.
  weave_r2x_group_bar();

  // Explicit finite induction bound keeps LLVM 22 AMDGPU StructurizeCFG at Depth=1
  // (avoids spurious nested structurized loop around break + early return).
  // BM=128/256 already runs 2-4 consecutive BM=64 chunks per claim on the same CU (4x in-CU B reuse),
  // so chunk_mt=1 (mt-outer, n1-inner) finishes each M-tile immediately for zero GEMM1->GEMM2 stall!
  const unsigned max_s1_iters = __builtin_amdgcn_readfirstlane(plan->total_m_tiles) * n1_blocks + 1u;
  for (unsigned _s1_it = 0u; _s1_it < max_s1_iters; ++_s1_it) {
    if (tid == 0u) {
      unsigned c_mt = 0xffffffffu, c_n1 = 0u, c_rdy = 0u;
      if (weave_xcd_claim_work(xcd_plan, xcd_plan->s1_cur, my_xcd, n1_blocks, 1u, c_mt, c_n1)) {
        c_rdy = __hip_atomic_load(reinterpret_cast<unsigned*>(o.a_tile_ready) + c_mt,
                                  __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      *sh_mt = c_mt;
      *sh_n1 = c_n1;
      *sh_rdy = c_rdy;
    }
    weave_r2x_group_bar();
    const unsigned mt = __builtin_amdgcn_readfirstlane(*sh_mt);
    if (mt == 0xffffffffu) break;
    const unsigned n1 = __builtin_amdgcn_readfirstlane(*sh_n1);
    const unsigned rdy_mask = __builtin_amdgcn_readfirstlane(*sh_rdy);
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);

    // Per-XCD coherency protocol: each XCD invalidates its L2 at most ONCE per M-tile
    // (after remote payload has landed); A/sa loads use sc0=1 (L1 bypass, L2 cached).
    if ((rdy_mask & my_xcd_bit) == 0u) {
      auto* cached_ready = reinterpret_cast<unsigned*>(o.a_tile_ready) + mt;
      if ((rdy_mask & 0x80000000u) != 0u) {
        // Another XCD or SM0 already confirmed recv_payload_ready; only invalidate this XCD's L2.
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        asm volatile("" ::: "memory");
        if (tid == 0u)
          __hip_atomic_fetch_or(cached_ready, my_xcd_bit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      } else {
        FI_BG(V1988_FI_DETAIL, V1988_EV_GEMM1_TILE_WAIT, mt);
        const bool rdy_ok = weave_wait_tile_payload_ready(recv_ready, stage1_ids, d, pad_gather,
                                           trace + 16u + cta * 16u + 14u,
                                           reinterpret_cast<unsigned*>(e.error));
        FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM1_TILE_WAIT, mt);
        if (!rdy_ok) return;
        asm volatile("" ::: "memory");
        if (tid == 0u)
          __hip_atomic_fetch_or(cached_ready, 0x80000000u | my_xcd_bit,
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }

    const unsigned g1_aux = ((unsigned)d.bm << 16u) | (unsigned)d.valid_rows;
    FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
    const int32_t* ids = stage1_ids + d.row_start;
#if (WEAVE_BLOCK_M_L1) == 16 || (WEAVE_BLOCK_M_L1) == 32
    if (d.valid_rows > (WEAVE_BLOCK_M_L1)) {
      #pragma clang loop unroll(disable)
      for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += (WEAVE_BLOCK_M_L1)) {
        if (r_off > 0u) weave_r2x_group_bar();
        const unsigned r_rem = d.valid_rows - r_off;
        const unsigned chunk = (r_rem > (WEAVE_BLOCK_M_L1)) ? (WEAVE_BLOCK_M_L1) : r_rem;
        weave_r2x::body<(WEAVE_BLOCK_M_L1) / 16, 1, 1, 256, 0, 0, 1>(
            lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, nullptr,
            d.row_start + r_off, static_cast<int>(chunk), static_cast<int>(n1),
            static_cast<int>(d.expert_id), recv_payload,
            reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
            reinterpret_cast<const float*>(ck.ck_b_scale),
            reinterpret_cast<uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<float*>(ck.ck_quant_scale),
            num_tokens, ck.ck_hidden, ck.ck_intermediate, run);
      }
    } else
#endif
    if (d.valid_rows > 64u) {
      #pragma clang loop unroll(disable)
      for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
        if (r_off > 0u) weave_r2x_group_bar();
        const unsigned r_rem = d.valid_rows - r_off;
        const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
        weave_r2x::unit<1, 1, 256, 0, 0, 1>(
            lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, nullptr,
            d.row_start + r_off, static_cast<int>(chunk), static_cast<int>(n1),
            static_cast<int>(d.expert_id), recv_payload,
            reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
            reinterpret_cast<const float*>(ck.ck_b_scale),
            reinterpret_cast<uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<float*>(ck.ck_quant_scale),
            num_tokens, ck.ck_hidden, ck.ck_intermediate, run);
      }
    } else if (d.bm == 16u) {
      weave_dispatch_stage1_bk64<16u>(ids, (int32_t)d.expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start, d.valid_rows, n1,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else {
      weave_r2x::unit<1, 1, 256, 0, 0, 1>(
          lds_grp, bar_addr, static_cast<int>(tid), ids, nullptr,
          d.row_start, static_cast<int>(d.valid_rows), static_cast<int>(n1),
          static_cast<int>(d.expert_id), recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale),
          num_tokens, ck.ck_hidden, ck.ck_intermediate, run);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    weave_r2x_group_bar();
    FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
    if (tid == 0u) {
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.stage1_tile_done) + mt,
                             1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

__device__ __forceinline__ void weave_v4_gemm2_direct(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, bool split_128 FI_CTX_PARAM) {
  (void)split_128;
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x & 255u;
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  const uint32_t bar_addr = (threadIdx.x >= 256u) ? 65456u : 65440u;
  weave_r2x::LdsU8* const lds_grp = reinterpret_cast<weave_r2x::LdsU8*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + ((threadIdx.x >= 256u) ? 32768u : 0u)));
  auto* trace = (unsigned long long*)o.trace;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  auto* xcd_plan = reinterpret_cast<WeaveXcdPlan*>(ck.ck_a + WEAVE_XCD_PLAN_OFFSET);
  if (plan->total_m_tiles == 0u || plan->total_padded_rows == 0u) return;
  const unsigned n1_blocks = __builtin_amdgcn_readfirstlane(ck.ck_intermediate / 128u);
  const unsigned n2_blocks = __builtin_amdgcn_readfirstlane(o.hidden / 128u);
  const unsigned init_m_tiles = __builtin_amdgcn_readfirstlane(plan->total_m_tiles);
  const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
  const unsigned xcc_raw = __builtin_amdgcn_readfirstlane(weave_hw_xcc_raw());
  const unsigned my_xcd = (xcd_plan->num_domains == 1u) ? 0u : (xcc_raw & 3u);
  const unsigned my_xcd_bit = 1u << xcc_raw;
  const int32_t* stage2_ids = reinterpret_cast<const int32_t*>(ck.ck_m64_sorted_ids);
  const float* weights = reinterpret_cast<const float*>(o.stage2_weights);
  const unsigned* row_route_id = reinterpret_cast<const unsigned*>(o.row_route_id);
  (void)e.recv_meta;
  volatile WeaveBk64LocalU32* sh_mt   = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));
  volatile WeaveBk64LocalU32* sh_nb   = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
  volatile WeaveBk64LocalU32* sh_done = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65480u + grp_sh));
  volatile WeaveBk64LocalU32* sh_ok   = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65488u + grp_sh));

#if WEAVE_BN2_MODE == 64
  const bool use_bn64 = true;
#elif WEAVE_BN2_MODE == 128
  const bool use_bn64 = false;
#else
  const bool use_bn64 = (init_m_tiles >= 16u) && (init_m_tiles * n2_blocks <= 320u);
#endif
  const bool use_bn256 = (!use_bn64) && ((n2_blocks & 1u) == 0u) && (WEAVE_BN2_MODE != 128);
  // Pair 2 consecutive BN2=256 tiles (512 N-cols) per claim when >= 320 claims exist (>=2 waves/group);
  // halves row_n_done buffer_wbl2 L2 flushes while preventing tail stragglers on smaller hidden dims (35B).
  const unsigned s2_bn256_pair = (use_bn256 && ((n2_blocks & 3u) == 0u) &&
                                  (init_m_tiles * (n2_blocks >> 2u) >= 320u)) ? 2u : 1u;
  const unsigned n2_claims_per_mt = use_bn64 ? (n2_blocks * 2u)
                                             : (use_bn256 ? ((n2_blocks >> 1u) / s2_bn256_pair) : n2_blocks);
  const unsigned n2_blocks_eff = n2_claims_per_mt;
  uint16_t* const c_out_base = reinterpret_cast<uint16_t*>(o.gemm2_output);

  // Drain any prior caller's broadcast read (e.g. weave_v4_group_no_error at 65476)
  // before tid==0 writes sh_mt/sh_nb/sh_ok.
  weave_r2x_group_bar();

  const unsigned max_s2_iters = init_m_tiles * n2_claims_per_mt + 1u;
  for (unsigned _s2_it = 0u; _s2_it < max_s2_iters; ++_s2_it) {
    if (tid == 0u) {
      unsigned c_mt = 0xffffffffu, c_nb = 0u, c_ok = 1u;
      // chunk_mt=1 (mt-outer, n2-inner within each XCD's experts): every M-tile finishes all n2
      // blocks in one wave and publishes bucket_done immediately for full GEMM2->Combine overlap!
      if (weave_xcd_claim_work(xcd_plan, xcd_plan->s2_cur, my_xcd, n2_claims_per_mt, 1u, c_mt, c_nb)) {
        auto* xcd_s2_rdy = reinterpret_cast<unsigned*>(o.a_tile_rows_done) + c_mt;
        const unsigned mask = __hip_atomic_load(xcd_s2_rdy, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if ((mask & my_xcd_bit) == 0u) {
          // Wait at AGENT scope for all Stage-1 n1_blocks of this M-tile, invalidate this XCD's L2 once,
          // then cache my_xcd_bit so all subsequent n2 tiles on this XCD skip wait & buffer_inv.
          c_ok = weave_v4_wait_ge_agent_lane0(
              reinterpret_cast<const unsigned*>(o.stage1_tile_done) + c_mt, n1_blocks,
              trace + 16u + cta * 16u + 14u, reinterpret_cast<unsigned*>(e.error), 207u) ? 1u : 0u;
          if (c_ok != 0u) {
            asm volatile("" ::: "memory");
            __hip_atomic_fetch_or(xcd_s2_rdy, my_xcd_bit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          }
        }
      }
      *sh_mt = c_mt;
      *sh_nb = c_nb;
      *sh_ok = c_ok;
    }
    weave_r2x_group_bar();
    const unsigned mt = __builtin_amdgcn_readfirstlane(*sh_mt);
    if (mt == 0xffffffffu) break;
    if (__builtin_amdgcn_readfirstlane(*sh_ok) == 0u) return;
    const unsigned nb_claim = __builtin_amdgcn_readfirstlane(*sh_nb);
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);


    const unsigned g2_aux = ((use_bn64 && d.bm <= 64u) ? 0x80000000u : 0u) |
                            ((use_bn256 ? 2u : 1u) << 28u) |
                            (((unsigned)d.bm & 0xfffu) << 16u) |
                            ((unsigned)d.valid_rows & 0xffffu);
    FI_BG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
    const int32_t* ids = stage2_ids + d.row_start;
    if (use_bn64 && d.bm <= 64u) {
#if (WEAVE_BLOCK_M_L2) == 16 || (WEAVE_BLOCK_M_L2) == 32
      if (d.bm > (WEAVE_BLOCK_M_L2)) {
        #pragma clang loop unroll(disable)
        for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += (WEAVE_BLOCK_M_L2)) {
          if (r_off > 0u) weave_r2x_group_bar();
          const unsigned r_rem = d.valid_rows - r_off;
          const unsigned chunk = (r_rem > (WEAVE_BLOCK_M_L2)) ? (WEAVE_BLOCK_M_L2) : r_rem;
          const unsigned rs_c = d.row_start + r_off;
          weave_ep8_s2_agpr_bn64<(WEAVE_BLOCK_M_L2)>(ids + r_off, (int32_t)d.expert_id,
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale), weights + rs_c,
              c_out_base, rs_c, chunk, nb_claim, run,
              o.hidden, ck.ck_intermediate, arena);
        }
      } else
#endif
      if (d.bm == 16u) {
        weave_s2_small_1x4_bn64<16u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            c_out_base, d.row_start, d.valid_rows, nb_claim, run,
            o.hidden, ck.ck_intermediate, arena);
      } else if (d.bm == 32u) {
        weave_ep8_s2_agpr_bn64<32u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            c_out_base, d.row_start, d.valid_rows, nb_claim, run,
            o.hidden, ck.ck_intermediate, arena);
      } else {
        weave_ep8_s2_agpr_bn64<64u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            c_out_base, d.row_start, d.valid_rows, nb_claim, run,
            o.hidden, ck.ck_intermediate, arena);
      }
    } else if (use_bn256) {
      #pragma clang loop unroll(disable)
      for (unsigned p = 0u; p < s2_bn256_pair; ++p) {
        if (p > 0u) weave_r2x_group_bar();
        const unsigned nb256 = nb_claim * s2_bn256_pair + p;
#if (WEAVE_BLOCK_M_L2) == 16 || (WEAVE_BLOCK_M_L2) == 32
        if (d.valid_rows > (WEAVE_BLOCK_M_L2)) {
          #pragma clang loop unroll(disable)
          for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += (WEAVE_BLOCK_M_L2)) {
            if (r_off > 0u) weave_r2x_group_bar();
            const unsigned r_rem = d.valid_rows - r_off;
            const unsigned chunk = (r_rem > (WEAVE_BLOCK_M_L2)) ? (WEAVE_BLOCK_M_L2) : r_rem;
            const unsigned rs_c = d.row_start + r_off;
            weave_r2x::body<(WEAVE_BLOCK_M_L2) / 16, 0, 1, 256, 0, 0, 0>(
                lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, weights + rs_c,
                rs_c, static_cast<int>(chunk), static_cast<int>(nb256),
                static_cast<int>(d.expert_id),
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale),
                c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
          }
        } else
#endif
        if (d.valid_rows > 64u) {
          #pragma clang loop unroll(disable)
          for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
            if (r_off > 0u) weave_r2x_group_bar();
            const unsigned r_rem = d.valid_rows - r_off;
            const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
            const unsigned rs_c = d.row_start + r_off;
            weave_r2x::unit<0, 1, 256, 0, 0, 0>(
                lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, weights + rs_c,
                rs_c, static_cast<int>(chunk), static_cast<int>(nb256),
                static_cast<int>(d.expert_id),
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale),
                c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
          }
        } else if (d.bm == 16u) {
          #pragma clang loop unroll(disable)
          for (unsigned h = 0u; h < 2u; ++h) {
            weave_dispatch_stage2_bk64<16u>(ids, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
                c_out_base, d.row_start, d.valid_rows, nb256 * 2u + h, run,
                o.hidden, ck.ck_intermediate, arena);
          }
        } else {
          weave_r2x::unit<0, 1, 256, 0, 0, 0>(
              lds_grp, bar_addr, static_cast<int>(tid), ids, weights + d.row_start,
              d.row_start, static_cast<int>(d.valid_rows), static_cast<int>(nb256),
              static_cast<int>(d.expert_id),
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale),
              c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
        }
      }
    } else {
      // BN2=128 fallback (explicit WEAVE_BN2_MODE=128 or odd hidden/128)
      const unsigned n2 = use_bn64 ? (nb_claim >> 1u) : nb_claim;
      if (!use_bn64 || (nb_claim & 1u) == 0u) {
        #pragma clang loop unroll(disable)
        for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
          if (r_off > 0u) weave_r2x_group_bar();
          const unsigned r_rem = d.valid_rows - r_off;
          const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
          const unsigned rs_c = d.row_start + r_off;
          weave_r2x::unit<0, 1, 128, 0, 0, 0>(
              lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, weights + rs_c,
              rs_c, static_cast<int>(chunk), static_cast<int>(n2),
              static_cast<int>(d.expert_id),
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale),
              c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    weave_r2x_group_bar();
    FI_EG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
    const unsigned done_mt = mt;
    if (tid == 0u)
      sh_done[0] = __hip_atomic_fetch_add(
          reinterpret_cast<unsigned*>(o.row_n_done) + done_mt, 1u,
          __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    weave_r2x_group_bar();
    const unsigned completed = sh_done[0];
    if (completed == n2_blocks_eff) {
      const WeaveMTileDesc done_desc = tiles[done_mt];
      // Every n2 block of done_mt already flushed gemm2_output to MALL via
      // row_n_done RELEASE (buffer_wbl2) above, and scatter reads gemm2_output directly from
      // MALL with SC0|SC1. Increment bucket_done with RELAXED AGENT scope
      // (zero buffer_wbl2, no post-queue publish).
      for (unsigned r = tid; r < done_desc.valid_rows; r += 256u) {
        const unsigned row = done_desc.row_start + r;
        const unsigned id = row_route_id[row];
        if (id == 0xffffffffu) continue;
        const unsigned g2p = id & 0xffffffu;
        const unsigned long long divmod = v983_divmod_u32(g2p, e.capacity + 1u);
        const unsigned src = (unsigned)(divmod >> 32);
        const unsigned slot = (unsigned)divmod;
        const unsigned bucket_key = src * e.capacity + slot;
        (void)__hip_atomic_fetch_add(
            reinterpret_cast<unsigned*>(o.bucket_done) + bucket_key, 1u,
            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

#if WEAVE_SM0_STREAM_SCHED
// WEAVE_SM0_STREAM_SCHED=1: CTA 0 comm waves (Group 1, waves 4..7) stream the
// ingress side.  In M-tile order they wait until every row of the tile has
// landed in the receive pool and publish the per-launch a_tile_ready bit, so
// the GEMM groups find the cached bit and skip their own system-scope spin.
// This is exactly the producer half of the cached-ready protocol in
// weave_v4_gemm1_direct (validated wait -> agent-scope release of 1); every
// thread of the group always takes the same path, so the 4-wave LDS barrier
// inside weave_wait_tile_payload_ready stays convergent.
__device__ __forceinline__ void v1864_sm0_ingress_stream(
    const WeaveDispatchExt& env, const V983Ov1Ext& o) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  const unsigned total_m_tiles = __builtin_amdgcn_readfirstlane(plan->total_m_tiles);
  const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
  if (total_m_tiles == 0u || run == 0u) return;
  const unsigned pad_gather = __builtin_amdgcn_readfirstlane(plan->pad_gather_slot);
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
  const unsigned* recv_ready = reinterpret_cast<const unsigned*>(o.recv_payload_ready);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  #pragma clang loop unroll(disable)
  for (unsigned mt = 0u; mt < total_m_tiles; ++mt) {
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);
    if (!weave_wait_tile_payload_ready(recv_ready, stage1_ids, d, pad_gather,
                                       trace ? trace + 16u + 14u : nullptr,
                                       reinterpret_cast<unsigned*>(e.error))) {
      return;
    }
    if ((threadIdx.x & 255u) == 0u) {
      const unsigned sm0_xcd_bit = 1u << weave_hw_xcc_raw();
      __hip_atomic_fetch_or(reinterpret_cast<unsigned*>(o.a_tile_ready) + mt,
                            0x80000000u | sm0_xcd_bit,
                            __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}
#endif

extern "C" __global__ void __launch_bounds__(512,1)
v1864_ov1_runtime_roles(V983Envelope envelope) {
  // ABI-preserving on-demand kernarg access: the by-value parameter keeps the
  // frozen 800-byte kernarg layout, but fields are read through the kernarg
  // segment pointer so uniform values lower to s_load (SGPR) on demand instead
  // of being eagerly copied into VGPRs.  This frees VGPRs for the fused GEMM.
  (void)envelope;
  const V983Envelope* envp =
      reinterpret_cast<const V983Envelope*>(__builtin_amdgcn_kernarg_segment_ptr());
  const WeaveDispatchExt& env = envp->base;
  const V983Ov1Ext& o = envp->ov1;
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  auto* phase_arena = g_v1262_phase_arena;
  auto* trace = (unsigned long long*)o.trace;
  // 8-0: CTAs [0, V1864_GEMM_CTAS) are 8-wave compute CUs, the last
  // V1864_8_0_COMM_CTAS CTAs (16 unless WEAVE_DISPATCH_ACTIVE_SMS names the
  // count) are dedicated 8-wave comm CUs.
  const V1864Roles roles = (WEAVE_CU_WAVE_SPLIT == 3)
      ? V1864Roles{V1864_GEMM_CTAS, V1864_GEMM_CTAS, V1864_8_0_COMM_CTAS}
      : V1864Roles{80u, 0u, 80u};
  // Fix K5: strictly enforce 80x512 persistent grid geometry BEFORE any trace access!
  if (gridDim.x != 80u || gridDim.y != 1u || gridDim.z != 1u ||
      blockDim.x != 512u || blockDim.y != 1u || blockDim.z != 1u) {
    if (cta == 0u && tid == 0u && e.error != 0u) v983_error((unsigned*)e.error, 99u);
    return;
  }
  // 6-model generalized entry guard (w5): %128 geometry, E_local<=64, K<=12.
  if(!v1864_validate_envelope_general(env, o, tid)) {
    if(tid == 0u && e.error != 0u) v983_error((unsigned*)e.error, 100u);
    return;
  }
  const unsigned long long t_entry = v983_clock();
  if(tid == 0u && trace != nullptr) trace[16u + cta * 16u + 0u] = t_entry;

  // Reset the 4-wave LDS barrier counters on EVERY CTA: all compute waves
  // (0..3) use them for the GEMM tile rendezvous.  Done while all eight waves
  // are still synchronized at entry, before the single entry s_barrier.
  weave_4wave_barrier_reset_65440(phase_arena);
  if (tid == 0u) {
    if (cta == 0u) weave_comm_st_agent_release(reinterpret_cast<unsigned*>(trace + 15u), 0u);
    v1262_publish_wait_context((unsigned*)e.error, e.rank, 1u);
#if WEAVE_CO_PROFILE
    auto* sc = weave_prof_slot(trace, cta, 0u);
    sc->t_open = t_entry;
    sc->hw_packed = weave_read_hw_packed();
    sc->cta_id = (unsigned short)cta;
    sc->role = 0u;
#endif
  }
#if WEAVE_CO_PROFILE
  if (tid == 256u) {
    auto* sm = weave_prof_slot(trace, cta, 1u);
    sm->t_open = t_entry;
    sm->hw_packed = weave_read_hw_packed();
    sm->cta_id = (unsigned short)cta;
    sm->role = 1u;
  }
#endif
  __syncthreads();  // the ONLY s_barrier in the kernel (entry rendezvous)

  const unsigned fi_wave = wave;
  FI_OPEN(fi_wave);

  // =========================================================================
  // Per-CU wave split (WEAVE_CU_WAVE_SPLIT: 0=auto, 1=0-8, 2=4-4, 3=8-0):
  //   * 0-8: 0 comm + 8 compute waves (waves 4..7 join dual-group GEMM)
  //   * 4-4: 4 comm + 4 compute waves (waves 0..3 Compute, waves 4..7 Comm)
  //   * 8-0: 8 comm + 0 compute waves on dedicated communication CUs
  // =========================================================================
  const bool is_comm_only_cu = (WEAVE_CU_WAVE_SPLIT == 3) && (cta >= roles.compute_ctas);
  // 8-0: compute CUs run 8 compute waves (waves 4..7 join GEMM right after the
  // local plan); the dedicated comm CUs never enter GEMM.
  const bool use_8wave = (WEAVE_CU_WAVE_SPLIT == 1) ? true
      : ((WEAVE_CU_WAVE_SPLIT == 3) ? !is_comm_only_cu
         : ((WEAVE_CU_WAVE_SPLIT == 2) ? false
            : (e.t_local >= ((WEAVE_AMD_8WAVE_MIN_TOK == 64) ? 8u : WEAVE_AMD_8WAVE_MIN_TOK))));
  if (wave < 4u && !is_comm_only_cu) {
    // COMPUTE half (Group 0, waves 0..3): 80-CTA parallel route plan then direct-gather GEMM1 + GEMM2.
    FI_BG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
    const bool rp_ok = v983_route_plan_parallel_80cta(env, o, phase_arena);
    FI_EG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
    if (!rp_ok) {
      FI_CLOSE();
      return;
    }
#if WEAVE_OVERLAP_PIPELINE == 0
    // Bulk-synchronous (-S-T ablation): wait for all local dispatch waves (320) across all 8 ranks
    // by waiting for all source slots in recv_payload_ready before starting GEMM1!
    {
      const auto* srows = reinterpret_cast<const unsigned*>(e.source_bucket_rows);
      const auto* rready = reinterpret_cast<const unsigned*>(o.recv_payload_ready);
      for (unsigned s = 0u; s < e.world; ++s) {
        const unsigned n_s = srows[s];
        if (n_s > 0u && tid == 0u) {
          (void)v983_wait_ge(rready + s * e.capacity + (n_s - 1u), 1u,
                             trace ? trace + 16u + cta * 16u + 14u : nullptr,
                             reinterpret_cast<unsigned*>(e.error), 203u);
        }
      }
      weave_4wave_barrier_65440(phase_arena);
    }
#endif
    if (tid == 0u && trace != nullptr) trace[16u + cta * 16u + 5u] = v983_clock();
    if (!weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
      FI_CLOSE();
      return;
    }
    weave_v4_gemm1_direct(env, o, phase_arena, use_8wave FI_CTX_ARG);
    if (tid == 0u && trace != nullptr) trace[16u + cta * 16u + 6u] = v983_clock();
    if (!weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
      FI_CLOSE();
      return;
    }
    weave_v4_gemm2_direct(env, o, phase_arena, use_8wave FI_CTX_ARG);
    if (tid == 0u && trace != nullptr) trace[16u + cta * 16u + 8u] = v983_clock();
#if WEAVE_OVERLAP_PIPELINE == 0
    if (tid == 0u) {
      // acq_rel RMW below publishes gemm2's output rows.
      (void)__hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.plan_flags) + 7u, 1u,
                                   __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
#endif
  } else {
    // COMM half (Group 1, waves 4..7): ballot local plan + register-direct dispatch,
    // then dynamically transition into Group-1 Compute when use_8wave == true!
#if WEAVE_CU_WAVE_SPLIT == 3
    // 8-0 dedicated comm CU, waves 0..3: the 80-CTA route plan needs every CTA,
    // then these waves join the dispatch payload stream (no GEMM on this CU).
    if (wave < 4u) {
      FI_BG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
      const bool rp_ok_comm = v983_route_plan_parallel_80cta(env, o, phase_arena);
      FI_EG(V1988_FI_PHASE, V1988_EV_ROUTE_PLAN, cta);
      if (!rp_ok_comm) {
        FI_CLOSE();
        return;
      }
    }
#endif
    v983_local_plan_4wave(env, o, roles FI_CTX_ARG);
    v983_dispatch_4wave(env, o, roles FI_CTX_ARG);
#if WEAVE_SM0_STREAM_SCHED
    // CTA 0 comm waves: dedicated ingress stream instead of GEMM group 1.
    if (cta == 0u) {
      if (weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena) &&
          weave_v4_wait_eq1_agent_4wave(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                  trace ? trace + 16u + 15u : nullptr,
                                  reinterpret_cast<unsigned*>(e.error), 211u, phase_arena)) {
        v1864_sm0_ingress_stream(env, o);
      }
    } else
#endif
    if (use_8wave && weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
      if (weave_v4_wait_eq1_agent_4wave(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                  trace ? trace + 16u + cta * 16u + 15u : nullptr,
                                  reinterpret_cast<unsigned*>(e.error), 211u, phase_arena)) {
        weave_v4_gemm1_direct(env, o, phase_arena, true FI_CTX_ARG);
        if (weave_v4_group_no_error(reinterpret_cast<const unsigned*>(e.error), phase_arena)) {
          weave_v4_gemm2_direct(env, o, phase_arena, true FI_CTX_ARG);
        }
      }
    }
  }

#if WEAVE_OVERLAP_PIPELINE == 0
  // Bulk-synchronous (-S-T ablation): wait for every GEMM CTA (80, or the
  // compute CUs under 8-0) to complete GEMM2 before Combine
  if (!weave_comm_wave_wait_ge_agent(reinterpret_cast<const unsigned*>(o.plan_flags) + 7u, V1864_GEMM_CTAS,
                               trace ? trace + 16u + cta * 16u + 14u : nullptr,
                               reinterpret_cast<unsigned*>(e.error), 214u)) {
    FI_CLOSE();
    return;
  }
#endif

  // Both halves join the hoisted/batched Combine scheduler independently.
  if (!weave_comm_wave_wait_eq1_agent(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                      trace ? trace + 16u + cta * 16u + 14u : nullptr,
                                      reinterpret_cast<unsigned*>(e.error), 211u) ||
      weave_comm_ld_agent_relaxed((const unsigned*)e.error) != 0u) {
    FI_CLOSE();
    return;
  }
  if (!v1988_epilogue_finish_4wave(env, o, phase_arena FI_CTX_ARG)) {
    FI_CLOSE();
    return;
  }
  const unsigned long long t_done = v983_clock();
  if (tid == 0u) {
    trace[16u + cta * 16u + 9u] = t_done;
    trace[16u + cta * 16u + 10u] = t_done;
  }
  FI_CLOSE();
}
