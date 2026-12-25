
// ============================================================================
// Public H20 compile-time knobs. WEAVE_* is primary; archived SM90_MOE_* spellings
// remain source-level aliases for byte-compatible old launch scripts.
// ============================================================================
#ifndef WEAVE_MCAST
#  ifdef SM90_MOE_MCAST
#    define WEAVE_MCAST SM90_MOE_MCAST
#  else
#    define WEAVE_MCAST 0
#  endif
#endif
#ifndef SM90_MOE_MCAST
#define SM90_MOE_MCAST WEAVE_MCAST
#endif

#ifndef WEAVE_SWIZZLE_TILES
#  ifdef SM90_MOE_SWIZZLE_TILES
#    define WEAVE_SWIZZLE_TILES SM90_MOE_SWIZZLE_TILES
#  else
#    define WEAVE_SWIZZLE_TILES 0
#  endif
#endif
#ifndef SM90_MOE_SWIZZLE_TILES
#define SM90_MOE_SWIZZLE_TILES WEAVE_SWIZZLE_TILES
#endif

#ifndef WEAVE_HOT_COLD_MODE
#  ifdef SM90_MOE_HOT_COLD_L1
#    define WEAVE_HOT_COLD_MODE SM90_MOE_HOT_COLD_L1
#  else
#    define WEAVE_HOT_COLD_MODE 0
#  endif
#endif

// Verified architectural knobs consumed by the SM90 translation unit.
#ifndef WEAVE_DISPATCH_WARPS
#define WEAVE_DISPATCH_WARPS 0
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
#ifndef WEAVE_HEAD_PULL_CHUNK
#define WEAVE_HEAD_PULL_CHUNK 0
#endif
// Retired v10 A/B switch (work-overlapped before-combine barrier).  The fused SMEM
// streaming engine has no before-combine barrier any more; the macro is no longer
// read by the kernel body and is only kept so external -D overrides still parse.
#ifndef WEAVE_OVERLAP_BAR2
#define WEAVE_OVERLAP_BAR2 1
#endif
// v10: WEAVE_COMBINE_SYNC_CHUNK on the SMEM streaming engine (published by the
// host only when the knob is set): 0 = global barrier only (no mid-kernel
// streaming Reduce, every item is reduced by the post-barrier whole-CTA tail);
// C > 0 = streaming Reduce with C-token ownership chunks (column-major inside a
// chunk).  Unset (0xFFFFFFFF) keeps the token-major v9 partition.
#ifndef WEAVE_SMEM_COMB_CHUNK
#define WEAVE_SMEM_COMB_CHUNK 0xFFFFFFFFu
#endif
// v11: lag-W expert task queue (WEAVE_CU_WAVE_SPLIT=7-W).  The whole layer is
// one flat, statically interleaved task stream in exec order
//   L1(0..W-1), L2(0), L1(W), L2(1), L1(W+1), ..., L2(E-W..E-1)
// claimed by every SM with one atomicAdd; no expert-wave boundary, no grid sync.
#ifndef WEAVE_TASKQ_LAG
#define WEAVE_TASKQ_LAG 4u
#endif
// v11: gap-Reduce budget on the comm warps (WEAVE_REDUCE_WARPS > 0 on the
// comm_only SMEM engine): at most this many ready (token, column-block) items are
// reduced per scatter gap, the scatter ready barrier is re-polled after every
// item.  0 = unlimited (the v10 behaviour).
#ifndef WEAVE_GAP_REDUCE_BUDGET
#define WEAVE_GAP_REDUCE_BUDGET 0u
#endif
#ifndef WEAVE_LOCAL_SCATTER_DEDUP
#define WEAVE_LOCAL_SCATTER_DEDUP 0
#endif
#ifndef WEAVE_BLOCK_M_L1
#define WEAVE_BLOCK_M_L1 0
#endif
#ifndef WEAVE_BLOCK_M_L2
#define WEAVE_BLOCK_M_L2 0
#endif
#ifndef WEAVE_STORE_BLOCK_M_L1
#define WEAVE_STORE_BLOCK_M_L1 0
#endif
#ifndef SM90_MOE_HOT_COLD_L1
#define SM90_MOE_HOT_COLD_L1 WEAVE_HOT_COLD_MODE
#endif

#ifndef WEAVE_DEDUP_DISPATCH
#  ifdef SM90_MOE_DEDUP_DISP
#    define WEAVE_DEDUP_DISPATCH SM90_MOE_DEDUP_DISP
#  else
#    define WEAVE_DEDUP_DISPATCH 0
#  endif
#endif
#ifndef SM90_MOE_DEDUP_DISP
#define SM90_MOE_DEDUP_DISP WEAVE_DEDUP_DISPATCH
#endif

#ifndef WEAVE_DEDUP_SCATTER
#  ifdef SM90_MOE_DEDUP_SCAT
#    define WEAVE_DEDUP_SCATTER SM90_MOE_DEDUP_SCAT
#  else
#    define WEAVE_DEDUP_SCATTER 0
#  endif
#endif
#ifndef SM90_MOE_DEDUP_SCAT
#define SM90_MOE_DEDUP_SCAT WEAVE_DEDUP_SCATTER
#endif

#ifndef WEAVE_REG_COMBINE
#  ifdef SM90_MOE_REG_COMB
#    define WEAVE_REG_COMBINE SM90_MOE_REG_COMB
#  else
#    define WEAVE_REG_COMBINE 0
#  endif
#endif
#ifndef SM90_MOE_REG_COMB
#define SM90_MOE_REG_COMB WEAVE_REG_COMBINE
#endif

#ifndef WEAVE_ALL_IDLE_COMBINE
#  ifdef SM90_MOE_ALL_IDLE_COMB
#    define WEAVE_ALL_IDLE_COMBINE SM90_MOE_ALL_IDLE_COMB
#  else
#    define WEAVE_ALL_IDLE_COMBINE 0
#  endif
#endif
#ifndef SM90_MOE_ALL_IDLE_COMB
#define SM90_MOE_ALL_IDLE_COMB WEAVE_ALL_IDLE_COMBINE
#endif

#ifndef WEAVE_DYN_SCHED
#  ifdef SM90_MOE_DYN_SCHED
#    define WEAVE_DYN_SCHED SM90_MOE_DYN_SCHED
#  else
#    define WEAVE_DYN_SCHED 0
#  endif
#endif
#ifndef SM90_MOE_DYN_SCHED
#define SM90_MOE_DYN_SCHED WEAVE_DYN_SCHED
#endif

#ifndef WEAVE_INTERLEAVE_L1_L2
#  ifdef SM90_MOE_INTERLEAVE_L1_L2
#    define WEAVE_INTERLEAVE_L1_L2 SM90_MOE_INTERLEAVE_L1_L2
#  else
#    define WEAVE_INTERLEAVE_L1_L2 0
#  endif
#endif
#ifndef SM90_MOE_INTERLEAVE_L1_L2
#define SM90_MOE_INTERLEAVE_L1_L2 WEAVE_INTERLEAVE_L1_L2
#endif

#ifndef WEAVE_SCATTER_ROLE_DISP
#  ifdef SM90_MOE_SCATTER_ROLE_DISP
#    define WEAVE_SCATTER_ROLE_DISP SM90_MOE_SCATTER_ROLE_DISP
#  else
#    define WEAVE_SCATTER_ROLE_DISP 0
#  endif
#endif
#ifndef SM90_MOE_SCATTER_ROLE_DISP
#define SM90_MOE_SCATTER_ROLE_DISP WEAVE_SCATTER_ROLE_DISP
#endif

#ifndef WEAVE_HETERO_MASK_MODE
#  ifdef SM90_MOE_D_MASK_MODE
#    define WEAVE_HETERO_MASK_MODE SM90_MOE_D_MASK_MODE
#  else
#    define WEAVE_HETERO_MASK_MODE 0
#  endif
#endif

// Global HBM/L2 dedup scatter queue.  WEAVE_SCATTER_ACTIVE_SMS>0 also enables
// this path implicitly and selects how many SMs run the Dispatch/Comm drain.
#ifndef WEAVE_HBM_SCATTER_QUEUE
#  ifdef SM90_MOE_HBM_SCAT
#    define WEAVE_HBM_SCATTER_QUEUE SM90_MOE_HBM_SCAT
#  else
#    define WEAVE_HBM_SCATTER_QUEUE 0
#  endif
#endif
#ifndef SM90_MOE_HBM_SCAT
#define SM90_MOE_HBM_SCAT WEAVE_HBM_SCATTER_QUEUE
#endif
#ifndef WEAVE_SCATTER_ACTIVE_SMS
#  ifdef SM90_MOE_SCATTER_ACTIVE_SMS
#    define WEAVE_SCATTER_ACTIVE_SMS SM90_MOE_SCATTER_ACTIVE_SMS
#  else
#    define WEAVE_SCATTER_ACTIVE_SMS 0
#  endif
#endif
#ifndef SM90_MOE_SCATTER_ACTIVE_SMS
#define SM90_MOE_SCATTER_ACTIVE_SMS WEAVE_SCATTER_ACTIVE_SMS
#endif
#ifndef SM90_MOE_D_MASK_MODE
#define SM90_MOE_D_MASK_MODE WEAVE_HETERO_MASK_MODE
#endif

#ifndef WEAVE_PIPE_WGMMA
#  ifdef SM90_MOE_PIPE_WGMMA
#    define WEAVE_PIPE_WGMMA SM90_MOE_PIPE_WGMMA
#  else
#    define WEAVE_PIPE_WGMMA 0
#  endif
#endif
#ifndef SM90_MOE_PIPE_WGMMA
#define SM90_MOE_PIPE_WGMMA WEAVE_PIPE_WGMMA
#endif

#ifndef WEAVE_SWAP_PIPE
#  ifdef SM90_MOE_SWAP_PIPE
#    define WEAVE_SWAP_PIPE SM90_MOE_SWAP_PIPE
#  else
#    define WEAVE_SWAP_PIPE 0
#  endif
#endif
#ifndef SM90_MOE_SWAP_PIPE
#define SM90_MOE_SWAP_PIPE WEAVE_SWAP_PIPE
#endif

#ifndef WEAVE_FAST_PULL
#  ifdef SM90_MOE_FAST_PULL
#    define WEAVE_FAST_PULL SM90_MOE_FAST_PULL
#  else
#    define WEAVE_FAST_PULL 0
#  endif
#endif
#ifndef SM90_MOE_FAST_PULL
#define SM90_MOE_FAST_PULL WEAVE_FAST_PULL
#endif

// WEAVE_REG_PULL_BYTES: per-warp chunk width (bytes) of the zero-SMEM
// register-direct remote Dispatch pull.  0 keeps the TMA SMEM staging pull;
// 1024 / 2048 / 4096 B per warp = 2 / 4 / 8 uint4 registers per lane.
#ifndef WEAVE_REG_PULL_BYTES
#define WEAVE_REG_PULL_BYTES 0u
#endif
// WEAVE_SCATTER_WARPS: number of CTA communication (dispatch) warps that own the
// comm-side FC2 scatter (SMEM handoff loop / HBM queue drain).  0 = all of them.
#ifndef WEAVE_SCATTER_WARPS
#define WEAVE_SCATTER_WARPS 0u
#endif

#ifndef WEAVE_ADAPT_BM
#  ifdef SM90_MOE_ADAPT_BM
#    define WEAVE_ADAPT_BM SM90_MOE_ADAPT_BM
#  else
#    define WEAVE_ADAPT_BM 0
#  endif
#endif
#ifndef SM90_MOE_ADAPT_BM
#define SM90_MOE_ADAPT_BM WEAVE_ADAPT_BM
#endif

#ifndef WEAVE_HOT_COLD_L2
#  ifdef SM90_MOE_HOT_COLD_L2
#    define WEAVE_HOT_COLD_L2 SM90_MOE_HOT_COLD_L2
#  else
#    define WEAVE_HOT_COLD_L2 WEAVE_HOT_COLD_MODE
#  endif
#endif
#ifndef SM90_MOE_HOT_COLD_L2
#define SM90_MOE_HOT_COLD_L2 WEAVE_HOT_COLD_L2
#endif



#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm89.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/algorithm/cooperative_gemm.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/comm/barrier_sm90.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/nv_moe_workspace.cuh>
#include <deep_gemm/impls/sm90_mega_moe_math.cuh>
#include <deep_gemm/layout/sm90_mega_moe.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/scheduler/sm90_mega_moe.cuh>
#include <deep_gemm/scheduler/weave_knobs.cuh>
#include <deep_gemm/scheduler/weave_policy_runtime.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/impls/sm90_weave_profiler.cuh>

#ifndef WEAVE_INLINE_ROLES
#define WEAVE_INLINE_ROLES 0
#endif

namespace deep_gemm {

// Keep V0 Hopper combine accumulation (`__bfloat1622float2`, lowered to PRMT on
// SM90) private to the SM90 MegaMoE kernel so the shared upstream `ptx/math.cuh`
// snapshot stays verbatim while preserving exact V0 cubin/SASS parity on H20.
CUTLASS_DEVICE void sm90_v0_accumulate(float2& a, nv_bfloat162 b) {
    const auto [x, y] = __bfloat1622float2(b);
    a.x += x, a.y += y;
}

// Scoped compile-time policy structs keep SM90 scheduling, strict binary
// scatter ownership, partial-SM dispatch/scatter, and chunked dedup combine
// sync cleanly factored so ptxas dead-eliminates inactive branches.
template <uint32_t kActiveSmsReq, uint32_t kNumSMs>
struct Sm90PartialSmPolicy {
    static constexpr uint32_t kActiveSms =
        (kActiveSmsReq > 0u and kActiveSmsReq < kNumSMs) ? kActiveSmsReq : kNumSMs;
    static constexpr bool kThrottled = kActiveSms < kNumSMs;

    // SM0-inclusive evenly-spaced subset of exactly kActiveSms SMs.
    CUTLASS_DEVICE static bool is_active(const uint32_t sm_idx) {
        if constexpr (not kThrottled) {
            return true;
        } else {
            return sm_idx == 0u or
                   ((sm_idx * kActiveSms) / kNumSMs != ((sm_idx - 1u) * kActiveSms) / kNumSMs);
        }
    }

    // Dense rank in [0, kActiveSms) for any active SM.
    CUTLASS_DEVICE static uint32_t active_rank(const uint32_t sm_idx) {
        if constexpr (not kThrottled) {
            return sm_idx;
        } else {
            return (sm_idx * kActiveSms) / kNumSMs;
        }
    }
};

template <uint32_t kOwnerKnob, uint32_t kStagingKnob, bool kLegacyDispRole,
          bool kHbmQueueKnob, bool kLocalDedupKnob, uint32_t kScatterSmsKnob,
          bool kRunsLinear2, bool kIsFused>
struct Sm90ScatterPolicy {
    static constexpr bool kHbmRequested =
        kHbmQueueKnob or kLocalDedupKnob or (kStagingKnob == 2u) or
        (kScatterSmsKnob > 0u and kStagingKnob != 1u and not kLegacyDispRole);
    static constexpr bool kSmemRequested =
        (kStagingKnob == 1u) or (kLegacyDispRole and not kHbmRequested);
    static constexpr bool kCommOwned =
        (kOwnerKnob == 1u) or kHbmRequested or kSmemRequested;
    static constexpr uint32_t kStagingMode =
        kHbmRequested ? 2u : (kSmemRequested ? 1u : 0u);
    static constexpr bool kScatDispActive = kCommOwned and kRunsLinear2;
    static constexpr bool kHbmQueueActive = kHbmRequested and kScatDispActive and kIsFused;
    static constexpr bool kSmemHandoffActive = kScatDispActive and not kHbmQueueActive;
    // Strict binary guarantee: under comm_only, Epilogue never issues remote NVLink stores.
    static constexpr bool kEpilogueRemoteScatterAllowed = (not kCommOwned) and kRunsLinear2;

    static_assert(not (kOwnerKnob == 0u and kStagingKnob != 0u),
                  "WEAVE_SCATTER_OWNER=epilogue_only requires WEAVE_SCATTER_STAGING=reg_2stage");
    // Host and device must agree on the staging mode (the host sizes the L2
    // SMEM tile from it): an explicit smem staging may not be combined with
    // the HBM queue / local dedup switches that force hbm_dedup here.
    static_assert(not (kStagingKnob == 1u and (kHbmQueueKnob or kLocalDedupKnob)),
                  "WEAVE_SCATTER_STAGING=smem conflicts with WEAVE_HBM_SCATTER_QUEUE / WEAVE_LOCAL_SCATTER_DEDUP");
    static_assert(not (kOwnerKnob == 1u and kStagingMode == 0u),
                  "WEAVE_SCATTER_OWNER=comm_only requires smem or hbm_dedup staging");
    static_assert(not (kCommOwned and kEpilogueRemoteScatterAllowed),
                  "Mixed Epilogue+Comm scatter is strictly forbidden");
};

template <uint32_t kChunkG, bool kHbmQueueActive, bool kIsFused>
struct Sm90CombineSyncPolicy {
    static constexpr uint32_t kChunkTokens = kChunkG;
    static constexpr bool kActive = (kChunkG > 0u) and kHbmQueueActive and kIsFused;
    static_assert(kChunkG == 0u or kChunkG == 16u or kChunkG == 32u or
                  kChunkG == 64u or kChunkG == 128u,
                  "WEAVE_COMBINE_SYNC_CHUNK must be 0, 16, 32, 64, or 128");
    static_assert(kChunkG == 0u or kHbmQueueActive,
                  "WEAVE_COMBINE_SYNC_CHUNK>0 requires hbm_dedup local scatter dedup");
};

