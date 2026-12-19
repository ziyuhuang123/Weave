#pragma once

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

// Pipeline (cluster=1, no TMA multicast):
//   * Dispatch warps: pull tokens (FP8) and SF (per-128 channel float) from
//     remote ranks via NVLink into the local L1 pool.
//   * One A+SFA producer warp and one B producer warp feed the pipeline.
//   * Math warpgroups consume each
//     stage with WGMMA, accumulate into registers, then run the epilogue:
//       - L1 (Linear1): SwiGLU with gate/up granularity-8 interleaved layout,
//         per-row amax over the 64 post-SwiGLU columns of this block, FP8 e4m3
//         quantize, STSM into SMEM, TMA store to local L1 output buffer.
//         The per-row SF is written as a *float* into the L2-acts SF buffer at
//         per-64 K granularity (one SF per L1 N block), so each block is fully
//         self-contained and no cross-CTA amax synchronisation is needed.
//       - L2 (Linear2): BF16 cast of the GEMM output, STSM into SMEM, then
//         NVLink scatter to remote combine buffers.
//   * After all GEMM blocks, the math warps run the COMBINE step using the
//     same BF16 top-k reduction scheme as the SM100 path.

enum class MegaMoEPhaseKind {
    Linear1,
    Linear2,
    Fused
};

template <uint32_t kNumExpertsPerRank, uint32_t kNumRanks = 1, bool kHasRankCounts = false>
struct alignas(16) WeaveSm90ExpertCache {
    uint32_t recv_tokens[kNumExpertsPerRank];
    uint32_t m_blocks[kNumExpertsPerRank];
    uint32_t expert_bm[kNumExpertsPerRank];
    uint32_t pool_block_offset[kNumExpertsPerRank + 1];
    uint32_t l1_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t l2_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t exec_expert[kNumExpertsPerRank];
    uint32_t dyn_tile_ring[8];
    uint32_t dyn_aux_ring[8];

    CUTLASS_DEVICE void set_rank_count(const uint32_t&, const uint32_t&, const uint16_t&) {}
    CUTLASS_DEVICE uint16_t get_rank_count(const uint32_t&, const uint32_t&) const { return 0u; }
};

template <uint32_t kNumExpertsPerRank, uint32_t kNumRanks>
struct alignas(16) WeaveSm90ExpertCache<kNumExpertsPerRank, kNumRanks, true> {
    uint32_t recv_tokens[kNumExpertsPerRank];
    uint32_t m_blocks[kNumExpertsPerRank];
    uint32_t expert_bm[kNumExpertsPerRank];
    uint32_t pool_block_offset[kNumExpertsPerRank + 1];
    uint32_t l1_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t l2_tile_prefix[kNumExpertsPerRank + 1];
    uint32_t exec_expert[kNumExpertsPerRank];
    uint32_t dyn_tile_ring[8];
    uint32_t dyn_aux_ring[8];
    uint16_t recv_by_rank[kNumExpertsPerRank][kNumRanks];

    CUTLASS_DEVICE void set_rank_count(const uint32_t& e, const uint32_t& r, const uint16_t& v) {
        recv_by_rank[e][r] = v;
    }
    CUTLASS_DEVICE uint16_t get_rank_count(const uint32_t& e, const uint32_t& r) const {
        return recv_by_rank[e][r];
    }
};

struct alignas(16) WeaveSm90DedupDeferredEntry {
    uint32_t pool_token_idx;
    uint32_t leader_pool_idx;
    uint32_t src_rank_idx;
    uint32_t src_token_idx;
    uint32_t packed_topk_meta;
    uint32_t weight_bits;
    uint32_t m_block_pool_idx;
    uint32_t pad0;
};

__forceinline__ __device__ void sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
    const float2& amax, float2& sf, float2& sf_inv) {
    constexpr float kScale = 1.0f / 448.0f;
    const auto scaled = make_float2(
        __fmul_rn(amax.x, kScale), __fmul_rn(amax.y, kScale));
    const auto exp_x = sm90_moe_math::fast_log2_ceil(scaled.x);
    const auto exp_y = sm90_moe_math::fast_log2_ceil(scaled.y);
    sf.x = sm90_moe_math::fast_pow2(exp_x), sf_inv.x = sm90_moe_math::fast_pow2(-exp_x);
    sf.y = sm90_moe_math::fast_pow2(exp_y), sf_inv.y = sm90_moe_math::fast_pow2(-exp_y);
}

__forceinline__ __device__ void sm90_fp8_mega_moe_scat_bar_arrive(
    cutlass::arch::ClusterTransactionBarrier* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n\t"
                 :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar)))
                 : "memory");
}

__forceinline__ __device__ void sm90_fp8_mega_moe_scat_bar_wait(
    cutlass::arch::ClusterTransactionBarrier* bar, uint32_t& phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "SM90_MOE_SCAT_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n\t"
        "@!P1 bra SM90_MOE_SCAT_WAIT_%=;\n\t"
        "}\n\t"
        :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(phase)
        : "memory");
    phase ^= 1u;
}

template <MegaMoEPhaseKind kKind,
          bool kNMajorScheduleRequested,
          bool kDirectL2ScatterRequested = false,
          bool kOneWarpCleanupRequested = false,
          bool kL1NMajorScheduleRequested = false>
struct MegaMoEPhasePolicy {
    static constexpr bool is_fused = kKind == MegaMoEPhaseKind::Fused;
    static constexpr bool runs_linear1 = (kKind == MegaMoEPhaseKind::Linear1) or is_fused;
    static constexpr bool runs_linear2 = (kKind == MegaMoEPhaseKind::Linear2) or is_fused;
    static constexpr bool nmajor_schedule = kNMajorScheduleRequested;
    static constexpr bool l1_nmajor_schedule =
        is_fused ? kL1NMajorScheduleRequested
                 : (kKind == MegaMoEPhaseKind::Linear1 and kNMajorScheduleRequested);
    static constexpr bool l2_nmajor_schedule =
        runs_linear2 and kNMajorScheduleRequested;
    static constexpr bool direct_l2_scatter =
        runs_linear2 and kDirectL2ScatterRequested;
    static constexpr bool one_warp_cleanup =
        runs_linear2 and kOneWarpCleanupRequested;

    template <typename Scheduler, typename Func>
    CUTLASS_DEVICE static void for_each_selected_block(Scheduler& scheduler, Func&& func) {
        if constexpr (runs_linear1 and not is_fused) {
            scheduler.template for_each_phase_block<sched::SM90BlockPhase::Linear1>(
                [&](const uint32_t& local_expert_idx, const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    func(true, local_expert_idx, num_k_blocks, m_block_idx, n_block_idx,
                         scheduler.get_current_pool_block_offset() + m_block_idx,
                         scheduler.template get_valid_m<false>());
                });
        } else if constexpr (runs_linear2 and not is_fused) {
            scheduler.template for_each_phase_block<sched::SM90BlockPhase::Linear2>(
                [&](const uint32_t& local_expert_idx, const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    func(false, local_expert_idx, num_k_blocks, m_block_idx, n_block_idx,
                         scheduler.get_current_pool_block_offset() + m_block_idx,
                         scheduler.template get_valid_m<false>());
                });
        }
    }
};

#define DG_SM90_FP8_MOE_TEMPLATE_PARAMS \
    uint32_t kNumMaxTokensPerRank, \
    uint32_t kHidden, uint32_t kIntermediateHidden, \
    uint32_t kNumExperts, uint32_t kNumTopk, \
    uint32_t kNumExpertsPerWave, \
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K, \
    uint32_t kNumMaxPoolTokens, \
    uint32_t kNumPaddedSFPoolTokens, \
    uint32_t kSFPoolStrideTokens, \
    uint32_t kNumStages, \
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads, \
    uint32_t kNumEpilogueThreads, \
    uint32_t kNumSMs, uint32_t kNumRanks, \
    float kActivationClamp, \
    bool kFastMath, \
    bool kFP8SwapAB = false, \
    bool kBF16ScaledAccumRequested = false

#define DG_SM90_FP8_MOE_KERNEL_ARGS_DECL \
    void* y, \
    int* cumulative_local_expert_recv_stats, \
    const uint32_t num_tokens, \
    const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer, \
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts, \
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf, \
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights, \
    const float* __restrict__ l1_weights_sf, \
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output, \
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts, \
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf, \
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights, \
    const float* __restrict__ l2_weights_sf \
    SM90_MOE_PROF_KERNEL_ARG_DECL

#define DG_SM90_FP8_MOE_CORE_ARGS_DECL \
    void* y, \
    int* cumulative_local_expert_recv_stats, \
    const uint32_t num_tokens, \
    const layout::SymBuffer<kNumRanks>& sym_buffer, \
    const cute::TmaDescriptor& tensor_map_l1_acts, \
    const cute::TmaDescriptor& tensor_map_l1_acts_sf, \
    const cute::TmaDescriptor& tensor_map_l1_weights, \
    const float* __restrict__ l1_weights_sf, \
    const cute::TmaDescriptor& tensor_map_l1_output, \
    const cute::TmaDescriptor& tensor_map_l2_acts, \
    const cute::TmaDescriptor& tensor_map_l2_acts_sf, \
    const cute::TmaDescriptor& tensor_map_l2_weights, \
    const float* __restrict__ l2_weights_sf \
    SM90_MOE_PROF_CORE_ARG_DECL

#define DG_SM90_FP8_MOE_KERNEL_ARGS \
    y, cumulative_local_expert_recv_stats, num_tokens, sym_buffer, \
    tensor_map_l1_acts, tensor_map_l1_acts_sf, tensor_map_l1_weights, \
    l1_weights_sf, tensor_map_l1_output, tensor_map_l2_acts, \
    tensor_map_l2_acts_sf, tensor_map_l2_weights, l2_weights_sf \
    SM90_MOE_PROF_KERNEL_ARG_PASS

#define DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS \
    kNumMaxTokensPerRank, kHidden, kIntermediateHidden, kNumExperts, kNumTopk, \
    kNumExpertsPerWave, BLOCK_M, BLOCK_N, BLOCK_K, kNumMaxPoolTokens, \
    kNumPaddedSFPoolTokens, kSFPoolStrideTokens, kNumStages, kNumDispatchThreads, \
    kNumNonEpilogueThreads, kNumEpilogueThreads, kNumSMs, kNumRanks, \
    kActivationClamp, kFastMath, kFP8SwapAB, kBF16ScaledAccumRequested

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
struct SM90MegaMoECoreRunner {
    template <int kRoleMode>
    __device__ __noinline__ static void
    role3_noinline(DG_SM90_FP8_MOE_CORE_ARGS_DECL) {
        run<kRoleMode>(DG_SM90_FP8_MOE_KERNEL_ARGS);
    }

    template <int kRoleMode>
    CUTLASS_DEVICE static void
    run(DG_SM90_FP8_MOE_CORE_ARGS_DECL) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    constexpr uint32_t L1_SHAPE_N = kIntermediateHidden * 2;
    constexpr uint32_t L1_SHAPE_K = kHidden;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    constexpr uint32_t kNumDispatchWarps = kNumDispatchThreads / 32;
    constexpr uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32;
    constexpr uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4;
    constexpr uint32_t kNumTokensPerWarp = 32 / kNumTopk;
    constexpr uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads == 64 or kNumDispatchThreads == 192 or kNumDispatchThreads % 128 == 0,
                     "Invalid number of dispatch threads");
    DG_STATIC_ASSERT((not MegaMoEPhase::runs_linear1) or WEAVE_BLOCK_M_L1 == 0 or WEAVE_BLOCK_M_L1 == BLOCK_M,
                     "L1 BLOCK_M disagrees with WEAVE_BLOCK_M_L1");
    DG_STATIC_ASSERT((not MegaMoEPhase::runs_linear2) or WEAVE_BLOCK_M_L2 == 0 or WEAVE_BLOCK_M_L2 == BLOCK_M,
                     "L2 BLOCK_M disagrees with WEAVE_BLOCK_M_L2");
    DG_STATIC_ASSERT(WEAVE_STORE_BLOCK_M_L1 == 0 or WEAVE_STORE_BLOCK_M_L1 == BLOCK_M,
                     "H20 stores the full block M in one pass");
    DG_STATIC_ASSERT(WEAVE_ADAPT_BM <= 1, "WEAVE_ADAPT_BM must be 0 or 1");
    // Common expert-pool padding granularity of a decoupled split L1/L2 launch.
    constexpr uint32_t kPoolBlockM =
        (static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) > BLOCK_M) ? static_cast<uint32_t>(WEAVE_POOL_BLOCK_M) : BLOCK_M;
    DG_STATIC_ASSERT(kPoolBlockM % BLOCK_M == 0, "WEAVE_POOL_BLOCK_M must be a multiple of BLOCK_M");
    DG_STATIC_ASSERT(kPoolBlockM == BLOCK_M or (not MegaMoEPhase::is_fused and WEAVE_ADAPT_BM == 0),
                     "Decoupled pool granularity is only supported by the split L1/L2 kernels");
    // l1_full_count is incremented by the L1 Dispatch pull in WEAVE_BLOCK_M_L1 units;
    // the split L2 kernel clears it, so it must convert its pool offsets.
    constexpr uint32_t kL1CountBlockM =
        (MegaMoEPhase::runs_linear1 or WEAVE_BLOCK_M_L1 == 0) ? BLOCK_M : static_cast<uint32_t>(WEAVE_BLOCK_M_L1);
    DG_STATIC_ASSERT(kPoolBlockM % kL1CountBlockM == 0, "L1 count granularity must divide the pool granularity");
    DG_STATIC_ASSERT(WEAVE_LOCAL_SCATTER_DEDUP == 0 or WEAVE_HBM_SCATTER_QUEUE != 0 or WEAVE_SCATTER_STAGING == 2,
                     "WEAVE_LOCAL_SCATTER_DEDUP requires the HBM scatter queue");
    DG_STATIC_ASSERT(WEAVE_DISPATCH_WARPS == 0 or WEAVE_DISPATCH_WARPS == kNumDispatchWarps,
                     "WEAVE_DISPATCH_WARPS disagrees with the launch thread layout");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 64 or kNumNonEpilogueThreads == 128,
                     "Invalid number of GEMM TMA warps (2 or 4 warps expected)");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of math/epilogue threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    DG_STATIC_ASSERT((BLOCK_M % 64 == 0) or (kFP8SwapAB and (BLOCK_M == 32 or BLOCK_M == 16)),
                     "BLOCK_M must be a multiple of WGMMA::M (64), or 16/32 under swapAB");
    DG_STATIC_ASSERT(BLOCK_N == 64 or BLOCK_N == 128 or BLOCK_N == 256 or
                     BLOCK_N == 512,
                     "BLOCK_N must be 64/128/256/512 for this SM90 path");
    DG_STATIC_ASSERT(BLOCK_K == 128 or BLOCK_K == 256,
                     "BLOCK_K must be 128 or 256");
    DG_STATIC_ASSERT(kHidden % BLOCK_K == 0 and kIntermediateHidden % BLOCK_K == 0,
                     "GEMM K dimensions must be divisible by BLOCK_K");
    DG_STATIC_ASSERT(BLOCK_K % 128 == 0,
                     "BLOCK_K must comprise whole BK128 TMA tiles");
    DG_STATIC_ASSERT(BLOCK_N <= 512,
                     "BLOCK_N exceeds the two-box TMA staging contract");

    // Thread / warp identification
    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx   = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx   = ptx::get_lane_idx();

    if constexpr (kRoleMode <= 1) {
        SM90_MOE_PROF_CTA_ENTRY(MegaMoEPhase, sm_idx, thread_idx, num_tokens);
        // Prefetch the TMA descriptors used by this split phase.
        if (warp_idx == 0 and cute::elect_one_sync()) {
            if constexpr (MegaMoEPhase::runs_linear1) {
                cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
                cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
                cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
                cute::prefetch_tma_descriptor(&tensor_map_l1_output);
            }
            if constexpr (MegaMoEPhase::runs_linear2) {
                cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
                cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
                cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
            }
        }
    }

    // L2 activation SFs use per-64 K granularity in the nv_dev workspace.
    const auto workspace = layout::nv_moe::Workspace(
        sym_buffer.get_base_ptr(), kNumRanks, kNumExperts, kNumMaxTokensPerRank,
        kNumTopk, kNumMaxPoolTokens, kHidden);

    // The policy header is appended after all existing workspace offsets.
    auto* const weave_control = workspace.get_weave_policy_control_ptr();

    constexpr auto fp8_token_layout              = layout::Data(kHidden);
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden);
    // MN-major pool SFs keep a TMA-aligned 128-token outer stride even when
    // one logical token's SF byte count is not 16-byte aligned.
    constexpr auto fp8_sf_layout = layout::Data(kHidden / 32, false);
    constexpr auto fp8_intermediate_sf_layout = layout::Data(kIntermediateHidden / 16, false);
    constexpr auto input_topk_idx_layout         = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout     = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout        = layout::Data(sizeof(float), false);

    // Registered input area
    const auto input_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxTokensPerRank, workspace.get_end_ptr());
    const auto input_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumMaxTokensPerRank, input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer     = layout::Buffer(input_topk_idx_layout, 1, kNumMaxTokensPerRank, input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(input_topk_weights_layout, 1, kNumMaxTokensPerRank, input_topk_idx_buffer.get_end_ptr());

    // L1 input area
    const auto l1_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxPoolTokens, input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumPaddedSFPoolTokens, l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(l1_topk_weights_layout, 1, kNumMaxPoolTokens, l1_sf_buffer.get_end_ptr());

    // L2 input area
    const auto l2_token_buffer = layout::Buffer(fp8_intermediate_token_layout, 1, kNumMaxPoolTokens, l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer    = layout::Buffer(fp8_intermediate_sf_layout, 1, kNumPaddedSFPoolTokens, l2_token_buffer.get_end_ptr());
    DG_STATIC_ASSERT(kSFPoolStrideTokens <= kNumPaddedSFPoolTokens,
                     "Logical SF pool stride must fit in the allocated SF pool capacity");

    // Combine input area stores BF16 L2 contributions for the final reduction.
    constexpr uint32_t kCombineElementBytes = sizeof(nv_bfloat16);
    constexpr auto combine_token_layout = layout::Data(kHidden * kCombineElementBytes);
    const auto combine_token_buffer = layout::Buffer(
        combine_token_layout, kNumTopk, kNumMaxTokensPerRank, l2_sf_buffer.get_end_ptr());

    // GEMM data types and shape constants
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr auto kWarpgroupLayout = layout::get_sm90_moe_warpgroup_layout(
        BLOCK_M, BLOCK_N, kNumEpilogueWarpgroups);
    constexpr bool kSplitNWarpgroups = kWarpgroupLayout.split_n;
    constexpr uint32_t kWarpgroupSplitM = kWarpgroupLayout.split_m;
    constexpr uint32_t kWarpgroupSplitN = kWarpgroupLayout.split_n_count;
    constexpr uint32_t WG_BLOCK_M = kWarpgroupLayout.block_m;
    constexpr uint32_t WG_BLOCK_N = kWarpgroupLayout.block_n;
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;       // post-SwiGLU tile N
    constexpr uint32_t WG_L1_OUT_BLOCK_N = WG_BLOCK_N / 2; // post-SwiGLU per-WG N
    constexpr bool kSwapABActive =
        kFP8SwapAB and kSplitNWarpgroups and (BLOCK_M == 64 or BLOCK_M == 32 or BLOCK_M == 16) and
        WG_BLOCK_N == 64 and
        (kNumEpilogueWarpgroups == 2 or kNumEpilogueWarpgroups == 4);
    constexpr uint32_t kSwapABTokenChunks = BLOCK_M / 8;
    DG_STATIC_ASSERT(not kSwapABActive or (BLOCK_M % 8 == 0),
                     "swapAB epilogue token chunks assume BLOCK_M is a multiple of 8");
#if defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)
    constexpr int kWeaveSm90InterleaveMode = SM90_MOE_INTERLEAVE_L1_L2;
#elif WEAVE_L2_KBLOCK_DEP
    // Mode 5 is the 64-bit XOR L2KBlockDependency schedule with a tight
    // 1 L2 <-> 1 L1 alternating wave order.
    constexpr int kWeaveSm90InterleaveMode = 5;
#else
    constexpr int kWeaveSm90InterleaveMode = 0;
#endif
    DG_STATIC_ASSERT(kWeaveSm90InterleaveMode >= 0 and kWeaveSm90InterleaveMode <= 7,
                     "SM90_MOE_INTERLEAVE_L1_L2 must be 0..7 (4 = epw L1/L2, 5 = B300 epw + L2KBlockDependency, 6 = wave-lagged epw, 7 = lag-W expert task queue)");
    // Modes 5/6/7 share the per-(pool block) K-block readiness bitmap between the
    // L1 epilogue (red.release.gpu.or) and the L2 TMA-A producer (l2_ready_cache).
    constexpr bool kWeaveSm90KbDepInterleave =
        (kWeaveSm90InterleaveMode == 5 or kWeaveSm90InterleaveMode == 6 or kWeaveSm90InterleaveMode == 7);
    constexpr bool kInterleaveReq = (kWeaveSm90InterleaveMode > 0) and MegaMoEPhase::is_fused;
#if defined(SM90_MOE_SCATTER_ROLE_DISP) && SM90_MOE_SCATTER_ROLE_DISP
    constexpr bool kWeaveSm90ScatterRoleDispReq = true;
#else
    constexpr bool kWeaveSm90ScatterRoleDispReq = false;
#endif
    using ScatterPol = Sm90ScatterPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_OWNER),
        static_cast<uint32_t>(WEAVE_SCATTER_STAGING),
        kWeaveSm90ScatterRoleDispReq,
        (WEAVE_HBM_SCATTER_QUEUE != 0),
        (WEAVE_LOCAL_SCATTER_DEDUP != 0),
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS),
        MegaMoEPhase::runs_linear2,
        MegaMoEPhase::is_fused>;
    using DispatchSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS), kNumSMs>;
    using ScatterSmPol = Sm90PartialSmPolicy<
        static_cast<uint32_t>(WEAVE_SCATTER_ACTIVE_SMS), kNumSMs>;
    using CombineSyncPol = Sm90CombineSyncPolicy<
        static_cast<uint32_t>(WEAVE_COMBINE_SYNC_CHUNK),
        ScatterPol::kHbmQueueActive,
        MegaMoEPhase::is_fused>;
    constexpr bool kHbmScatQueueReq = ScatterPol::kHbmRequested;
    constexpr bool kScatterOwnerComm = ScatterPol::kCommOwned;
    constexpr bool kWeaveSm90ScatterRoleDisp = ScatterPol::kCommOwned;
    constexpr bool kScatDispActive = ScatterPol::kScatDispActive;
    constexpr bool kHbmScatQueueActive = ScatterPol::kHbmQueueActive;
    constexpr bool kCombineSyncChunkActive = CombineSyncPol::kActive;
    // WEAVE_REDUCE_WARPS on the fastest comm_only + SMEM-handoff engine.  The
    // scatter warps publish a per-token NVLink arrival count the moment every
    // hidden-column block of a (dst_rank, token) row has landed on the peer, so
    // the Reduce warps can claim ready tokens in the middle of the kernel
    // instead of idling until the whole-grid before-combine barrier.  The warp
    // count alone selects this path: no extra knob, and the hbm_dedup chunked
    // protocol above is left untouched.
    // Zero-grid_sync form: the per-(token, item) arrival counters are ALWAYS
    // published on the fused comm_owned SMEM engine, also with
    // WEAVE_REDUCE_WARPS == 0, because the tail Combine no longer sits behind a
    // before-combine grid/NVLink barrier: every tail warp waits on the arrival
    // counter of each item it owns (ready-gated tail, see run_stream_smem_tail_combine).
    constexpr bool kSmemStreamCombineActive =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive) and
        (not kCombineSyncChunkActive);
    // Fused comm_owned SMEM handoff: the L2 scatter staging tile lives in the
    // CTA-private dispatch scratch region smem_buffer[0, SMEM_DISPATCH_TOTAL_SIZE)
    // (expert-count words + per-warp pull send buffers), which this CTA stops
    // using once ALL of its own dispatch warps have finished Notify + Pull (a
    // dispatch-wide bar.sync before the first scat_free_bar arrive, see the
    // fused dispatch tail).  Other SMs' pulls never touch this CTA's SMEM.  The
    // region is padded to the full L2 staging tile, so the comm-side Scatter
    // (smem_buffer) and the Math WG L1/L2 epilogues (smem_cd_base) are disjoint:
    // the next L1 epilogue never waits for the previous L2 tile's scatter.
    constexpr bool kScatStagingInDispatch =
        MegaMoEPhase::is_fused and kScatDispActive and (not kHbmScatQueueActive);
    // WEAVE_REDUCE_WARPS: dedicated streaming Reduce warps (the last R dispatch
    // warps).  They need per-token readiness counters, which exist either in the
    // fused kernel with the HBM scatter queue (chunked) or on the comm-owned SMEM
    // handoff (per-token arrival counts published by the scatter warps).
    constexpr uint32_t kNumReduceWarps =
        (MegaMoEPhase::is_fused and
         ((kCombineSyncChunkActive and kHbmScatQueueActive) or kSmemStreamCombineActive))
            ? static_cast<uint32_t>(WEAVE_REDUCE_WARPS) : 0u;
    DG_STATIC_ASSERT(kNumReduceWarps <= kNumDispatchWarps,
                     "WEAVE_REDUCE_WARPS exceeds the CTA dispatch warp count");
    // WEAVE_SCATTER_WARPS: dispatch warps [0, kNumScatWarps) own the comm-side
    // scatter (SMEM handoff loop / HBM queue drain); reduce warps are excluded
    // (they drain the HBM queue cooperatively while reducing).
    constexpr uint32_t kReqScatWarps =
        (WEAVE_SCATTER_WARPS == 0u or WEAVE_SCATTER_WARPS > kNumDispatchWarps)
            ? kNumDispatchWarps : static_cast<uint32_t>(WEAVE_SCATTER_WARPS);
    // SMEM streaming engine (7.2a): the Reduce warps are a subset of the scatter
    // warps.  Every dispatch warp keeps its share of the L2 NVLink scatter, and
    // the last kNumReduceWarps of them additionally reduce ready items in the
    // tile gaps (non-blocking mbarrier.try_wait poll on scat_ready_bar) and in
    // the post-terminate rank-skew window.  Losing a scatter warp to a dedicated
    // Reduce role halved the R=1 scatter bandwidth.  An explicit
    // WEAVE_SCATTER_WARPS < dispatch warps keeps the dedicated-Reduce-warp form.
    constexpr bool kStreamGapReduce =
        kSmemStreamCombineActive and (kReqScatWarps == kNumDispatchWarps) and (kNumReduceWarps > 0u);
    constexpr uint32_t kNumScatWarps = kStreamGapReduce ? kReqScatWarps :
        ((kReqScatWarps + kNumReduceWarps > kNumDispatchWarps) ? (kNumDispatchWarps - kNumReduceWarps) : kReqScatWarps);
    DG_STATIC_ASSERT((not kStreamGapReduce) or kNumScatWarps >= kNumReduceWarps,
                     "Gap-Reduce warps must be scatter warps");
    DG_STATIC_ASSERT(kNumScatWarps >= 1u or kNumReduceWarps > 0u,
                     "Comm-side scatter needs at least one scatter warp");
    DG_STATIC_ASSERT(kHbmScatQueueActive or kNumScatWarps >= 1u,
                     "SMEM scatter handoff needs at least one scatter warp");
    // Post-terminate Dispatch<->Epilogue rendezvous (kDispatchWithEpilogueBarrierIdx)
    // orders the comm warps' last NVLink scatter stores before the epilogue hands
    // the CTA to the tail (on the SMEM streaming engine: scat_meta.w = 2, then the
    // CTA-local all-warp barrier; no cross-rank barrier).  The Reduce warps issue
    // no scatter stores, so they are NOT part of it: they keep streaming until
    // scat_meta.w == 2 and join the CTA at the tail rendezvous instead.  Every other path keeps the
    // full Dispatch + Epilogue width.
    constexpr uint32_t kScatHandoffSyncThreads = (kSmemStreamCombineActive and not kStreamGapReduce)
        ? (kNumDispatchWarps - kNumReduceWarps) * 32u + kNumEpilogueThreads
        : kNumDispatchThreads + kNumEpilogueThreads;
    // Streaming Reduce participants: every epilogue warp of every SM, followed by
    // the dedicated WEAVE_REDUCE_WARPS warps (they own the ids after them).
    constexpr uint32_t kTotalStreamWarps = kNumSMs * (kNumEpilogueWarps + kNumReduceWarps);
    constexpr uint32_t kCombineSyncChunk = CombineSyncPol::kChunkTokens > 0u ? CombineSyncPol::kChunkTokens : 32u;
    constexpr uint32_t kScatterActiveSms = ScatterSmPol::kActiveSms;
    constexpr uint32_t kDispatchActiveSms = DispatchSmPol::kActiveSms;
    constexpr bool kDirectL2Scatter =
        (!kSwapABActive) && (!kScatterOwnerComm) && MegaMoEPhase::direct_l2_scatter && WG_BLOCK_N == 128;
    constexpr bool kBF16ScaledAccum = kBF16ScaledAccumRequested;
    using L1WGMMA = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
    static_assert(L1WGMMA::M == 64 and L1WGMMA::N == WG_BLOCK_N and L1WGMMA::K == 32,
                  "Unexpected WGMMA shape");
    DG_STATIC_ASSERT((!kSplitNWarpgroups) or
                     ((BLOCK_M == 64 or (kSwapABActive and (BLOCK_M == 32 or BLOCK_M == 16))) and
                      (WG_BLOCK_N == 64 or WG_BLOCK_N == 128)),
                     "Split-N path expects M64N64/M64N128 or swapAB M16/M32N64 consumers");

    // SM90 MegaMoE uses one CTA per work item; A and B are CTA-local.
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t kSwizzleAMode   = 128;
    constexpr uint32_t kSwizzleBMode   = 128;
    constexpr uint32_t kGranK          = 128;          // L1 acts SF, weights SF
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    constexpr uint32_t kTMATileK       = 128;
    constexpr uint32_t kNumTMATilesPerStage = BLOCK_K / kTMATileK;
    constexpr uint32_t kTMATileN = BLOCK_N > 256 ? 256 : BLOCK_N;
    constexpr uint32_t kNumTMANTilesPerStage = BLOCK_N / kTMATileN;
    DG_STATIC_ASSERT(BLOCK_N % kTMATileN == 0,
                     "BLOCK_N must comprise whole TMA N boxes");

    // Shared memory layout
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Combine reuses the pre-barrier SMEM region, so split L2 keeps this
    // dispatch scratch capacity even though it does not run dispatch pull.
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    // SFA holds one aligned BLOCK_M-float vector per 64 channels. L1 uses every
    // other vector (per-128); L2 uses all of them (per-64).
    constexpr uint32_t kL2SFAHalfStride =
        math::constexpr_align<uint32_t>(BLOCK_M * sizeof(float), 128u) / sizeof(float);
    constexpr uint32_t kNumL2SFAKGroups = BLOCK_K / kL2ActsSFGranK;
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE =
        kNumL2SFAKGroups * kL2SFAHalfStride * sizeof(float);
    // CD output: max of L1 FP8 (BLOCK_M * (BLOCK_N/2) * 1 byte * num_wg) and
    // L2 BF16 contribution.
#if defined(SM90_MOE_FAST_SWAP_L2) && SM90_MOE_FAST_SWAP_L2
    constexpr bool kWeaveSm90FastSwapL2 = true;
#else
    constexpr bool kWeaveSm90FastSwapL2 = false;
#endif
#if defined(SM90_MOE_L2_OMIT_DISPATCH_SMEM) && SM90_MOE_L2_OMIT_DISPATCH_SMEM
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        MegaMoEPhase::runs_linear1
            ? (SMEM_EXPERT_COUNT_SIZE > SMEM_SEND_BUFFER_SIZE ? SMEM_EXPERT_COUNT_SIZE : SMEM_SEND_BUFFER_SIZE)
            : 0u;
#elif defined(SM90_MOE_ALIAS_DISPATCH_SMEM) && SM90_MOE_ALIAS_DISPATCH_SMEM
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        SMEM_EXPERT_COUNT_SIZE > SMEM_SEND_BUFFER_SIZE ? SMEM_EXPERT_COUNT_SIZE : SMEM_SEND_BUFFER_SIZE;
#else
    constexpr uint32_t SMEM_DISPATCH_BASE_SIZE =
        SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE;
#endif
    constexpr uint32_t kL2SmemStrideN =
        (kWeaveSm90FastSwapL2 and kSwapABActive and not kWeaveSm90ScatterRoleDisp) ? (WG_BLOCK_N + 8u) : WG_BLOCK_N;
    constexpr uint32_t SMEM_CD_L1_SIZE = MegaMoEPhase::runs_linear1 ?
        kNumEpilogueWarpgroups * WG_BLOCK_M * WG_L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t) : 0u;
    constexpr uint32_t kScatL2RawBytes =
        kNumEpilogueWarpgroups * WG_BLOCK_M * kL2SmemStrideN * kCombineElementBytes;
    // Fused comm_owned SMEM handoff: dispatch scratch padded to the whole L2
    // staging tile (the tile is NOT in the CD region; see kScatStagingInDispatch).
    constexpr uint32_t SMEM_DISPATCH_TOTAL_SIZE = kScatStagingInDispatch
        ? cute::max(SMEM_DISPATCH_BASE_SIZE,
                    math::constexpr_align<uint32_t>(kScatL2RawBytes, kSharedMemoryAlignment))
        : SMEM_DISPATCH_BASE_SIZE;
    // The HBM queue path reuses the ordinary inline L2 SMEM staging tile before
    // publishing it to local HBM, so it needs the full tile allocation even when
    // scat_disp would otherwise alias it with the dispatch scratch region.
    constexpr bool kFullL2SmemStaging =
        (not kWeaveSm90ScatterRoleDisp) or (kHbmScatQueueReq and MegaMoEPhase::is_fused);
    constexpr uint32_t SMEM_CD_L2_SIZE = (!MegaMoEPhase::runs_linear2 || kDirectL2Scatter) ? 0u :
        (kFullL2SmemStaging
            ? kScatL2RawBytes
            : (kScatL2RawBytes > SMEM_DISPATCH_TOTAL_SIZE ? (kScatL2RawBytes - SMEM_DISPATCH_TOTAL_SIZE) : 0u));
    DG_STATIC_ASSERT(not kScatStagingInDispatch or
                     (SMEM_CD_L2_SIZE == 0u and SMEM_DISPATCH_TOTAL_SIZE >= kScatL2RawBytes),
                     "Fused comm-owned L2 staging must sit entirely in the dispatch scratch region");
    constexpr uint32_t SMEM_CD_SWAP_L1_FP32_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(float) : 0u;
    constexpr uint32_t SMEM_CD_SWAP_L1_FP8_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t) : 0u;
    constexpr uint32_t SMEM_CD_SWAP_L1_SIZE =
        kSwapABActive ? (SMEM_CD_SWAP_L1_FP32_SIZE + SMEM_CD_SWAP_L1_FP8_SIZE) : 0u;
    constexpr uint32_t SMEM_CD_OUTPUT_BASE_SIZE =
        SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
    constexpr uint32_t SMEM_CD_OUTPUT_WITH_SWAP_SIZE =
        SMEM_CD_OUTPUT_BASE_SIZE > SMEM_CD_SWAP_L1_SIZE ?
            SMEM_CD_OUTPUT_BASE_SIZE : SMEM_CD_SWAP_L1_SIZE;
    constexpr uint32_t SMEM_CD_OUTPUT_SIZE = math::constexpr_align(
        SMEM_CD_OUTPUT_WITH_SWAP_SIZE, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_CD_SIZE = SMEM_CD_OUTPUT_SIZE;
    DG_STATIC_ASSERT(not (kWeaveSm90FastSwapL2 and kSwapABActive) or
                     SMEM_CD_L2_SIZE <= SMEM_CD_SWAP_L1_SIZE,
                     "Padded SwapAB L2 SMEM slice must fit inside SwapAB L1 staging region");

#if defined(SM90_MOE_COMPACT_NOTIFY) && SM90_MOE_COMPACT_NOTIFY
    constexpr bool kWeaveSm90CompactNotify = true;
#else
    constexpr bool kWeaveSm90CompactNotify = false;
#endif
#if defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0)
    constexpr int kWeaveSm90HotColdMode = SM90_MOE_HOT_COLD_L1;
#else
    constexpr int kWeaveSm90HotColdMode = 0;
#endif
    // Warp-local bitonic permutation: one warp holds kNumExpertsPerRank keys in
    // registers, kWeaveSm90HotColdKeys of them per lane, laid out contiguously per lane
    // so a compare distance below kWeaveSm90HotColdKeys stays inside the lane.
    constexpr uint32_t kWeaveSm90HotColdKeys =
        kNumExpertsPerRank >= 32u ? (kNumExpertsPerRank / 32u) : 1u;
    constexpr bool kWeaveSm90HotColdSortable =
        (kNumExpertsPerRank == 32u * kWeaveSm90HotColdKeys) and
        (kWeaveSm90HotColdKeys == 1u or kWeaveSm90HotColdKeys == 2u or kWeaveSm90HotColdKeys == 4u) and
        ((kNumExpertsPerRank & (kNumExpertsPerRank - 1u)) == 0u);
    constexpr bool kWeaveSm90HotColdActive = (kWeaveSm90HotColdMode > 0) and kWeaveSm90HotColdSortable;
#if defined(SM90_MOE_ALL_IDLE_COMB) && SM90_MOE_ALL_IDLE_COMB
    constexpr bool kWeaveSm90AllIdleCombReq = true;
#else
    constexpr bool kWeaveSm90AllIdleCombReq = false;
#endif
#if (defined(SM90_MOE_DYN_SCHED) && SM90_MOE_DYN_SCHED) || (defined(SM90_MOE_INTERLEAVE_L1_L2) && (SM90_MOE_INTERLEAVE_L1_L2 > 0)) || (defined(SM90_MOE_HOT_COLD_L1) && (SM90_MOE_HOT_COLD_L1 > 0))
    constexpr bool kWeaveSm90DynSched = true;
#else
    constexpr bool kWeaveSm90DynSched = false;
#endif
    constexpr bool kWeaveSm90InterleaveActive =
        (kWeaveSm90InterleaveMode > 0) and MegaMoEPhase::is_fused and kWeaveSm90DynSched;
    // The fused kernel has exactly ONE L1/L2 execution path: the barrier-free
    // K-block-bitmap interleave (modes 5/6/7).  There is no "all L1 ->
    // all-SM grid barrier -> all L2" fallback; the host always emits
    // WEAVE_INTERLEAVE_L1_L2 for a fused launch.
    DG_STATIC_ASSERT(not MegaMoEPhase::is_fused or (kWeaveSm90InterleaveActive and kWeaveSm90KbDepInterleave),
                     "Fused SM90 MegaMoE requires the barrier-free L1<->L2 interleave "
                     "(WEAVE_INTERLEAVE_L1_L2 = 5/6/7 + WEAVE_DYN_SCHED)");
#if defined(SM90_MOE_CACHE_RANK_COUNTS) && SM90_MOE_CACHE_RANK_COUNTS
    constexpr bool kWeaveSm90CacheRankCountsReq = true;
#else
    constexpr bool kWeaveSm90CacheRankCountsReq = false;
#endif
    constexpr bool kWeaveSm90CacheRankCountsSmem =
        kWeaveSm90CacheRankCountsReq and MegaMoEPhase::runs_linear1;
    constexpr bool kWeaveSm90CacheRankCounts =
        kWeaveSm90CacheRankCountsSmem and (kNumMaxTokensPerRank <= 65535u);
    constexpr bool kWeaveSm90UseExpertCache =
        kWeaveSm90CompactNotify or kWeaveSm90DynSched or kWeaveSm90CacheRankCountsSmem;
#if defined(SM90_MOE_ADAPT_BM) && SM90_MOE_ADAPT_BM
    constexpr bool kWeaveSm90AdaptBmReq = true;
#else
    constexpr bool kWeaveSm90AdaptBmReq = false;
#endif
    constexpr bool kWeaveSm90AdaptBm =
        kWeaveSm90AdaptBmReq and kSwapABActive and (BLOCK_M == 64u) and kSplitNWarpgroups and kWeaveSm90UseExpertCache;
    // v10: under hot/cold the GEMM consumes experts in exec_expert[] order, so the
    // Dispatch pull (and the all-warp head) must walk the SAME order, otherwise the
    // first (hottest) GEMM tiles wait for tokens that are pulled last (measured
    // +300 us at S=1024 with the raw-order pull).  Pool slots are per expert
    // (pool_block_offset[e], adaptive BM), so only the visit order changes.
    constexpr bool kPullExecOrder = kWeaveSm90HotColdActive and kWeaveSm90AdaptBm;
#if defined(SM90_MOE_FAST_CLEAN) && SM90_MOE_FAST_CLEAN
    constexpr bool kWeaveSm90FastClean = true;
#else
    constexpr bool kWeaveSm90FastClean = false;
#endif
#if defined(SM90_MOE_STATIC_STRIDE) && SM90_MOE_STATIC_STRIDE
    constexpr bool kWeaveSm90StaticStride = true;
#else
    constexpr bool kWeaveSm90StaticStride = false;
#endif
#if defined(SM90_MOE_MCAST) && (SM90_MOE_MCAST == 2)
    constexpr uint32_t kWeaveSm90Mcast =
        (MegaMoEPhase::is_fused and kWeaveSm90DynSched and (kNumSMs % 2u == 0u) and
         ((L1_SHAPE_N / BLOCK_N) % 2u == 0u) and ((L2_SHAPE_N / BLOCK_N) % 2u == 0u)) ? 2u : 1u;
#else
    constexpr uint32_t kWeaveSm90Mcast = 1u;
#endif

#if defined(SM90_MOE_PIPE_WGMMA) && SM90_MOE_PIPE_WGMMA
    constexpr bool kWeaveSm90PipeWgmma = true;
#else
    constexpr bool kWeaveSm90PipeWgmma = false;
#endif
    constexpr bool kHybridTailEligible =
        (not kSwapABActive) and (BLOCK_M == 64u) and (BLOCK_K == 128u) and
        (WG_BLOCK_M == 64u) and (WG_BLOCK_N == 128u) and kSplitNWarpgroups;
#if defined(SM90_MOE_HYBRID_TAIL) && (SM90_MOE_HYBRID_TAIL > 0)
    constexpr uint32_t kHybridTailMax =
        kHybridTailEligible ? static_cast<uint32_t>(SM90_MOE_HYBRID_TAIL) : 0u;
#else
    constexpr uint32_t kHybridTailMax = 0u;
#endif
#if defined(SM90_MOE_TAIL_FUSE_MAX) && (SM90_MOE_TAIL_FUSE_MAX > 0)
    constexpr uint32_t kTailFuseMax =
        (kHybridTailEligible and kWeaveSm90UseExpertCache and (kWeaveSm90Mcast == 1u))
            ? static_cast<uint32_t>(SM90_MOE_TAIL_FUSE_MAX) : 0u;
#else
    constexpr uint32_t kTailFuseMax = 0u;
#endif
#if defined(SM90_MOE_FP32_PIPE) && (SM90_MOE_FP32_PIPE > 0)
    constexpr int kWeaveSm90Fp32Pipe =
        (kHybridTailEligible and not kBF16ScaledAccum) ? SM90_MOE_FP32_PIPE : 0;
#else
    constexpr int kWeaveSm90Fp32Pipe = 0;
#endif
#if defined(SM90_MOE_DEFER_L1_TMA) && SM90_MOE_DEFER_L1_TMA
    constexpr bool kWeaveSm90DeferL1Tma =
        (not MegaMoEPhase::is_fused) and MegaMoEPhase::runs_linear1 and kSplitNWarpgroups and not kSwapABActive;
#else
    constexpr bool kWeaveSm90DeferL1Tma = false;
#endif
    constexpr uint32_t SMEM_TAIL_A_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_A_SIZE_PER_STAGE) : 0u;
    constexpr uint32_t kTailSFAHalfStride = kL2SFAHalfStride;
    constexpr uint32_t SMEM_TAIL_SFA_SIZE =
        (kTailFuseMax > 0u) ? (2u * SMEM_SFA_SIZE_PER_STAGE) : 0u;
#if defined(SM90_MOE_SWAP_PIPE) && SM90_MOE_SWAP_PIPE
    constexpr bool kWeaveSm90SwapPipe = true;
#else
    constexpr bool kWeaveSm90SwapPipe = false;
#endif
#if defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP
    constexpr bool kWeaveSm90DedupDispReq = true;
#else
    constexpr bool kWeaveSm90DedupDispReq = false;
#endif
    constexpr bool kWeaveSm90DedupDisp =
        kWeaveSm90DedupDispReq and ((3u * (kNumMaxPoolTokens / 8u)) >= kNumRanks * kNumMaxTokensPerRank);
    constexpr uint32_t kRegPullBytes = static_cast<uint32_t>(WEAVE_REG_PULL_BYTES);
    DG_STATIC_ASSERT(kRegPullBytes == 0u or kRegPullBytes == 1024u or kRegPullBytes == 2048u or kRegPullBytes == 4096u,
                     "WEAVE_REG_PULL_BYTES must be 0, 1024, 2048 or 4096");
    constexpr uint32_t kRegPullVecsPerLane = kRegPullBytes == 0u ? 1u : kRegPullBytes / (32u * 16u);
    constexpr uint32_t kRegPullChunkVecs = 32u * kRegPullVecsPerLane;
    constexpr uint32_t kRegPullTokenVecs = kHidden / 16u;
    DG_STATIC_ASSERT(kHidden % 16u == 0u, "Register-direct pull moves whole uint4 vectors");
#if (defined(SM90_MOE_FAST_PULL) && SM90_MOE_FAST_PULL) || (defined(SM90_MOE_DEDUP_DISP) && SM90_MOE_DEDUP_DISP)
    constexpr bool kWeaveSm90FastPull = (kNumRanks >= 2u);
#else
    constexpr bool kWeaveSm90FastPull = false;
#endif
#if defined(SM90_MOE_DEDUP_SCAT) && SM90_MOE_DEDUP_SCAT
    constexpr bool kWeaveSm90DedupScatReq = true;
#else
    constexpr bool kWeaveSm90DedupScatReq = kHbmScatQueueReq;
#endif
    constexpr bool kDedupScatActive =
        kHbmScatQueueActive or
        ((not kWeaveSm90InterleaveActive) and (not kWeaveSm90ScatterRoleDisp) and
         kWeaveSm90DedupScatReq and (not kDirectL2Scatter) and
         (kNumMaxPoolTokens >= 2u * kNumRanks * kNumMaxTokensPerRank) and
         ((L2_SHAPE_N / WG_BLOCK_N) <= kNumExpertsPerRank * 6u));
#if defined(SM90_MOE_D_MASK_MODE) && SM90_MOE_D_MASK_MODE
    constexpr int kWeaveSm90DMaskMode = SM90_MOE_D_MASK_MODE;
#else
    constexpr int kWeaveSm90DMaskMode = 0;
#endif
    DG_STATIC_ASSERT(kWeaveSm90DMaskMode >= 0 and kWeaveSm90DMaskMode <= 5,
                     "Invalid SM90_MOE_D_MASK_MODE (expected 0..5)");
    constexpr bool kWeaveSm90HeteroD8D4 =
        (kWeaveSm90DMaskMode > 0) and
        (kNumDispatchWarps == 2u or kNumDispatchWarps == 6u or kNumDispatchWarps == 8u) and
        MegaMoEPhase::runs_linear1;
    // Zero-grid_sync Notify -> Pull handoff on the fused compact-notify engine:
    // per-expert local SM completion counters + per-expert cross-rank readiness
    // (high 32 bits of expert_recv_count_sum == kNumRanks) replace the Notify
    // grid_sync and the before-dispatch-pull NVLink barrier.
    constexpr bool kGridFreeNotify =
        MegaMoEPhase::is_fused and kWeaveSm90CompactNotify and kWeaveSm90UseExpertCache and
        (not kWeaveSm90HeteroD8D4) and (not kCombineSyncChunkActive);
    constexpr uint32_t kNumCTAWarpsHead =
        (kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads) / 32u;
    constexpr uint32_t kHeadSlots = kDispatchActiveSms * kNumCTAWarpsHead - 1u;
    constexpr uint32_t kHeadEPL = (kNumExpertsPerRank + 31u) / 32u;
    constexpr uint32_t kVHeadKnob =
        (static_cast<uint32_t>(WEAVE_V_HEAD) == 0xffffffffu) ? 0u : static_cast<uint32_t>(WEAVE_V_HEAD);
    constexpr bool kAllWarpHead =
        MegaMoEPhase::is_fused and MegaMoEPhase::runs_linear1 and kWeaveSm90UseExpertCache and
        (kNumNonEpilogueThreads == 64u) and (kNumEpilogueThreads % 128u == 0u) and kWeaveSm90FastPull and kWeaveSm90CacheRankCounts and
        (not kWeaveSm90HeteroD8D4) and (WEAVE_SM0_STREAM_SCHED == 0) and
        (kDispatchActiveSms > 0u and kDispatchActiveSms <= kNumSMs) and
        (WEAVE_HEAD_PULL_CHUNK == 0) and (kHeadEPL <= 8u) and (kNumRanks <= 32u) and
        (kHidden % (32u * 16u) == 0u) and (kHidden / 128u) % 4u == 0u and (kHidden / 128u) / 4u <= 32u;
    constexpr uint32_t kHeadQuota = kVHeadKnob > 0u ? kVHeadKnob : (kHeadSlots + 1u) / 2u;
    constexpr bool kNeedCta0Policy =
        (not kAllWarpHead) or (kNumReduceWarps > 0u and not kSmemStreamCombineActive) or kCombineSyncChunkActive;
    const uint32_t weave_epoch_base = kNeedCta0Policy
        ? *reinterpret_cast<volatile uint32_t*>(&weave_control->published_epoch) : 0u;
    const auto await_policy_epoch = [&]() -> bool {
        if constexpr (not kNeedCta0Policy) {
            return false;
        } else {
            uint32_t ok = 0u;
            if (lane_idx == 0u) {
                ok = weave::wait_policy_epoch(weave_control, weave_epoch_base + 1u) ? 1u : 0u;
            }
            return __shfl_sync(0xffffffffu, ok, 0) != 0u;
        }
    };
#if defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB
    constexpr int kWeaveSm90RegCombMode = SM90_MOE_REG_COMB;
#else
    constexpr int kWeaveSm90RegCombMode = 0;
#endif
    constexpr bool kWeaveSm90RegComb = kWeaveSm90RegCombMode > 0;
#if (defined(SM90_MOE_FAST_COMB) && SM90_MOE_FAST_COMB) || (defined(SM90_MOE_REG_COMB) && SM90_MOE_REG_COMB)
    constexpr bool kWeaveSm90FastComb = true;
#else
    constexpr bool kWeaveSm90FastComb = false;
#endif
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
    constexpr bool kWeaveSm90FastSwapEpi = true;
#else
    constexpr bool kWeaveSm90FastSwapEpi = false;
#endif
#if defined(SM90_MOE_SWIZZLE_TILES) && SM90_MOE_SWIZZLE_TILES
    constexpr bool kWeaveSm90SwizzleTiles = true;
#else
    constexpr bool kWeaveSm90SwizzleTiles = false;
#endif
#if defined(SM90_MOE_GROUP_M)
    constexpr uint32_t kWeaveSm90GroupMDefault = static_cast<uint32_t>(SM90_MOE_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90GroupMDefault = 4u;
#endif
#if defined(SM90_MOE_L1_GROUP_M)
    constexpr uint32_t kWeaveSm90L1GroupM = static_cast<uint32_t>(SM90_MOE_L1_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L1GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif
#if defined(SM90_MOE_L2_GROUP_M)
    constexpr uint32_t kWeaveSm90L2GroupM = static_cast<uint32_t>(SM90_MOE_L2_GROUP_M);
#else
    constexpr uint32_t kWeaveSm90L2GroupM = kWeaveSm90SwizzleTiles ? kWeaveSm90GroupMDefault : 0u;
#endif

    constexpr bool kWeaveSm90AllIdleCombActive =
        kWeaveSm90AllIdleCombReq and MegaMoEPhase::is_fused and kWeaveSm90FastComb and kWeaveSm90RegComb and
        (not kCombineSyncChunkActive) and (not kSmemStreamCombineActive) and
        (not kHbmScatQueueActive) and ((kHidden % 512u) == 0u);
    constexpr uint32_t kExpertCacheBaseBytes =
        (7u * kNumExpertsPerRank + 19u) * static_cast<uint32_t>(sizeof(uint32_t));
    constexpr uint32_t kNumExpertWaves =
        math::constexpr_ceil_div(kNumExpertsPerRank, kNumExpertsPerWave);
    // Verified ring-reuse knob: 0 keeps the pool-derived ring, N must match it.
    constexpr uint32_t kNumRingBlocks = kNumMaxPoolTokens / BLOCK_M;
    DG_STATIC_ASSERT(WEAVE_RING_BLOCKS == 0 or WEAVE_RING_BLOCKS == kNumRingBlocks,
                     "WEAVE_RING_BLOCKS must match the allocated pool ring");
    constexpr bool kEarlyStreamReduceActive = WEAVE_EARLY_STREAM_REDUCE != 0;

    constexpr uint32_t kInterleaveDoneCapWords =
        (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K)))
            ? (kNumMaxPoolTokens / BLOCK_M)
            : (kWeaveSm90KbDepInterleave ? 0u : (kNumExpertsPerRank + kNumExpertWaves));
    DG_STATIC_ASSERT((not kWeaveSm90InterleaveActive) or
                     ((kWeaveSm90DedupDisp ? (kNumRanks * kNumMaxTokensPerRank) : 0u) +
                      kInterleaveDoneCapWords + (kNumMaxPoolTokens / BLOCK_M) <=
                      3u * (kNumMaxPoolTokens / 8u)),
                     "Interleave L1/L2 counters + ready queue must fit inside Workspace ring count buffers");
    constexpr uint32_t kExpertCacheRankBytes = kWeaveSm90CacheRankCountsSmem
        ? (kNumExpertsPerRank * kNumRanks * static_cast<uint32_t>(sizeof(uint16_t)))
        : 0u;
    constexpr uint32_t SMEM_EXPERT_CACHE_SIZE = kWeaveSm90UseExpertCache
        ? math::constexpr_align<uint32_t>(kExpertCacheBaseBytes + kExpertCacheRankBytes, 128u)
        : 0u;
    constexpr uint32_t kDedupFifoCap = 16u;
    constexpr uint32_t SMEM_DEDUP_FIFO_SIZE = (kWeaveSm90DedupDispReq and MegaMoEPhase::runs_linear1)
        ? kNumDispatchWarps * kDedupFifoCap * static_cast<uint32_t>(sizeof(WeaveSm90DedupDeferredEntry))
        : 0u;

    DG_STATIC_ASSERT(!kScatDispActive or (SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE >= kScatL2RawBytes),
                     "Dispatch scatter staging region must fit within pre-A shared memory");
    constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
        SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);

    constexpr uint32_t kCombineInputHiddenBytes = kHidden * kCombineElementBytes;
    constexpr uint32_t kCombineOutputHiddenBytes = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t kCombineNumChunks = layout::get_sm90_moe_combine_num_chunks(
        kHidden, kNumEpilogueWarps, SMEM_BEFORE_BARRIER_SIZE,
        kCombineElementBytes, sizeof(nv_bfloat16));
    constexpr uint32_t kCombineChunkElems = kHidden / kCombineNumChunks;
    constexpr uint32_t kCombineInputChunkBytes =
        kCombineInputHiddenBytes / kCombineNumChunks;
    constexpr uint32_t kCombineOutputChunkBytes =
        kCombineOutputHiddenBytes / kCombineNumChunks;
    constexpr uint32_t SMEM_COMBINE_ALIAS_SIZE = MegaMoEPhase::runs_linear2
        ? kNumEpilogueWarps *
            (2 * kCombineInputChunkBytes + kCombineOutputChunkBytes) : 0u;
    DG_STATIC_ASSERT(kHidden % kCombineNumChunks == 0, "Hidden must be divisible by number of combine chunks");
    DG_STATIC_ASSERT(layout::is_sm90_moe_combine_vectorization_legal(
                         kHidden, kNumEpilogueWarps, SMEM_BEFORE_BARRIER_SIZE,
                         kCombineElementBytes, sizeof(nv_bfloat16)),
                     "Hidden is incompatible with the combine vectorization");
    DG_STATIC_ASSERT(SMEM_COMBINE_ALIAS_SIZE <= SMEM_BEFORE_BARRIER_SIZE,
                     "Combine SMEM alias exceeds the pre-barrier scratch region");

    // SMEM pointers
    auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
#if (defined(SM90_MOE_ALIAS_DISPATCH_SMEM) && SM90_MOE_ALIAS_DISPATCH_SMEM) || (defined(SM90_MOE_L2_OMIT_DISPATCH_SMEM) && SM90_MOE_L2_OMIT_DISPATCH_SMEM)
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1, smem_buffer);
#else
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1,
        math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));
#endif

    auto smem_gemm_base = math::advance_ptr(
        smem_buffer, SMEM_DISPATCH_TOTAL_SIZE);

    auto smem_cd_base = smem_gemm_base;
    // CD output is shared by L1 and L2; reinterpret-cast as needed.
    auto smem_cd_l1 = reinterpret_cast<cutlass::float_e4m3_t*>(smem_cd_base);
    auto smem_cd_l2 = reinterpret_cast<nv_bfloat16*>(smem_cd_base);
    auto smem_cd_swap_l1_fp32 = reinterpret_cast<float*>(smem_cd_base);
    auto smem_cd_swap_l1_fp8 = reinterpret_cast<cutlass::float_e4m3_t*>(
        math::advance_ptr(smem_cd_base, SMEM_CD_SWAP_L1_FP32_SIZE));

    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<b_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    auto smem_a_tail = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base,
            SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) +
            i * SMEM_A_SIZE_PER_STAGE);
    });
    auto sf_start_ptr = math::advance_ptr<uint8_t>(smem_gemm_base,
        SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE) + SMEM_TAIL_A_SIZE);
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfa_tail = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE +
            i * kNumL2SFAKGroups * kTailSFAHalfStride * sizeof(float));
    });
    using ExpertCacheT = WeaveSm90ExpertCache<kNumExpertsPerRank, kNumRanks, kWeaveSm90CacheRankCountsSmem>;
    DG_STATIC_ASSERT((not kWeaveSm90UseExpertCache) or (sizeof(ExpertCacheT) <= SMEM_EXPERT_CACHE_SIZE),
                     "SMEM_EXPERT_CACHE_SIZE must cover WeaveSm90ExpertCache");
    auto smem_expert_cache = reinterpret_cast<ExpertCacheT*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE);
    auto smem_dedup_fifo_base = reinterpret_cast<WeaveSm90DedupDeferredEntry*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE + SMEM_EXPERT_CACHE_SIZE);
    // Barriers live after the activation-SF stages (+ optional expert cache & dedup FIFO).
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE + SMEM_TAIL_SFA_SIZE +
        SMEM_EXPERT_CACHE_SIZE + SMEM_DEDUP_FIFO_SIZE);
    auto dispatch_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });
    auto full_barriers     = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + i; });
    auto empty_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages + i; });
    auto combine_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages * 2 + i; });
    constexpr uint32_t kDynBarrierOffset = kNumDispatchWarps + kNumStages * 2 + kNumEpilogueWarps * 2;
    auto dyn_ready_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kDynBarrierOffset + i; });
    auto dyn_free_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kDynBarrierOffset + 8 + i; });
    constexpr uint32_t kTailBarrierOffset = kDynBarrierOffset + (kWeaveSm90DynSched ? 16u : 0u);
    auto tail_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kTailBarrierOffset + i; });
    constexpr uint32_t kScatBarrierOffset = kTailBarrierOffset + (kTailFuseMax > 0u ? 2u : 0u);
    DG_STATIC_ASSERT(!kScatDispActive or ((kScatBarrierOffset + 2u) % 2u == 0u),
                     "scat_meta_ptr must be 16-byte aligned");
    Barrier* scat_ready_bar = barrier_start_ptr + kScatBarrierOffset;
    Barrier* scat_free_bar  = barrier_start_ptr + kScatBarrierOffset + 1;
    auto* scat_meta_ptr     = reinterpret_cast<uint4*>(barrier_start_ptr + kScatBarrierOffset + 2);
    // Launchability ceiling: the host picks num_stages against the same budget,
    // but the dispatch scratch grows with the dispatch warp count (the streaming
    // Reduce warps are carved out of it), so pin the total here as well.
    constexpr uint32_t kNumSmemBarriers =
        kScatBarrierOffset + (kScatDispActive ? 2u : 0u);
    constexpr uint32_t SMEM_TOTAL_SIZE =
        SMEM_DISPATCH_TOTAL_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE) +
        SMEM_TAIL_A_SIZE + SMEM_TAIL_SFA_SIZE +
        SMEM_EXPERT_CACHE_SIZE + SMEM_DEDUP_FIFO_SIZE +
        kNumSmemBarriers * static_cast<uint32_t>(sizeof(Barrier)) +
        (kScatDispActive ? static_cast<uint32_t>(sizeof(uint4)) : 0u);
    DG_STATIC_ASSERT(SMEM_TOTAL_SIZE <= 232448u,
                     "SM90 fused MegaMoE shared memory exceeds the 227 KB per-CTA launch cap");
    // Comm-owned L2 scatter staging: always the CTA-private dispatch scratch at
    // smem_buffer[0] (disjoint from smem_cd_base on the fused engine).
    auto* smem_scat_l2      = reinterpret_cast<nv_bfloat16*>(smem_buffer);

    // Initialization
    if constexpr (kRoleMode <= 1) {
    if (warp_idx == 0) {
        if constexpr (MegaMoEPhase::runs_linear1) {
            // Clean expert-count shared memory
            #pragma unroll
            for (uint32_t i = lane_idx; i < kNumExperts; i += 32)
                ptx::st_shared(smem_expert_count + i, 0u);
        }
    } else if (warp_idx == 1) {
        // Init dispatch m-barriers
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM full/empty barriers and combine barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Producer arrivals: A(+SFA) + B.
                full_barriers[i]->init(2);
                empty_barriers[i]->init(kWeaveSm90Mcast * kNumEpilogueWarps);
            }
            if constexpr (MegaMoEPhase::runs_linear2) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                    combine_barriers[i]->init(1);
            }
            if constexpr (kWeaveSm90DynSched) {
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++ i) {
                    dyn_ready_barriers[i]->init(1);
                    dyn_free_barriers[i]->init(
                        kWeaveSm90Mcast == 2u ? (3u + 2u * kNumEpilogueWarps) : (1u + kNumEpilogueWarps));
                }
            }
            if constexpr (kTailFuseMax > 0u) {
                tail_empty_barriers[0]->init(kNumEpilogueWarps);
                tail_empty_barriers[1]->init(kNumEpilogueWarps);
            }
            if constexpr (kScatDispActive) {
                scat_ready_bar->init(kNumEpilogueWarps);
                scat_free_bar->init(kNumScatWarps);
                // The streaming Reduce warps read the terminate flag without
                // joining the scatter barrier, so it must start defined.
                if constexpr (kSmemStreamCombineActive) {
                    ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 0u);
                }
            }
        }
        cutlass::arch::fence_barrier_init();
    }
    if constexpr (kWeaveSm90Mcast == 2u) {
        comm::cluster_sync_with_relaxed_arrive();
    } else {
        __syncthreads();
    }
    SM90_MOE_PROF_AFTER_CTA_INIT(MegaMoEPhase, sm_idx, thread_idx);
    if constexpr (kNeedCta0Policy and kGridFreeNotify) {
        // Policy-epoch entry handshake (replaces the ordering the removed Notify
        // grid_sync used to give): every thread of this CTA has read
        // weave_epoch_base before the CTA barrier above, so one release
        // increment per CTA tells CTA 0 that this SM can no longer observe this
        // launch's publish as its base.  CTA 0 waits for kNumSMs increments
        // before publishing (sole consumer, single counter, no grid barrier).
        if (threadIdx.x == 0u)
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                         :: "l"(workspace.get_weave_entry_count_ptr()) : "memory");
    }
    }

    // Scheduler (cluster=1)
    auto scheduler = sched::SM90MegaMoESchedulerAdapter<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank, kNumExpertsPerWave, kNumSMs, kNumRanks,
        MegaMoEPhase::l2_nmajor_schedule,
        MegaMoEPhase::l1_nmajor_schedule>(workspace);

    // Pipeline state shared by TMA loaders and math warpgroups
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM barrier indices (mirroring SM100)
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;
    // All-warp tail Combine rendezvous (indices 3..6 are the per-WG epilogue
    // barriers, 7 is unused). CTA-local only: on the SMEM streaming engine every
    // warp meets here at the tail entry and exit (no grid / NVLink barrier
    // precedes it), so the ready-gated Combine runs on Dispatch + TMA-A/B + idle
    // frontend + all WGs.
    constexpr uint32_t kAllWarpCombineBarrierIdx        = 8;

    // Cross-rank NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag    = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag   = 2;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag   = 3;

    // Register allocations keep each launch within Hopper's quantized CTA launch grant.
    constexpr uint32_t kNumCTAThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    // Every CTA warp joins the all-idle tail Combine: Dispatch warps first,
    // then the GEMM TMA / idle frontend warps, then all Math/Epilogue warps.
    constexpr uint32_t kAllCombWarpsPerSM = kNumCTAThreads / 32u;
    // Streaming-Combine item space on the SMEM engine: one item = one BLOCK_N
    // hidden-column block of one token, i.e. exactly the unit the comm warps
    // scatter.  Readiness is therefore per (token, column block) -- a top-k row
    // unlocks its slice of y as soon as that slice lands, without waiting for the
    // row's other column blocks -- and a claimer keeps kStreamVecsPerLane uint4
    // loads plus 4*kStreamVecsPerLane FP32x2 accumulators live.  Items are claimed
    // through a per-token bitmask, so the mid-kernel Reduce warps, the epilogue
    // warps and the whole-CTA tail pass share one partition without ever writing
    // the same y element twice.
    // v12: an item is kStreamItemCols = max(BLOCK_N, 256) hidden columns.  With the
    // non-swap BLOCK_N = 128 tile (BLOCK_M = 128) one item spans two scatter column
    // blocks, so a top-k row lands an item in kStreamTilesPerItem = 2 arrivals and
    // the Reduce keeps whole-warp 256-column uint4 vectors (one per lane).
    constexpr uint32_t kStreamItemCols = BLOCK_N >= 256u ? BLOCK_N : 256u;
    constexpr uint32_t kStreamTilesPerItem = kStreamItemCols / BLOCK_N;
    constexpr uint32_t kStreamRowBlocks = kHidden / kStreamItemCols;
    constexpr uint32_t kStreamSubChunks = kStreamRowBlocks;
    constexpr uint32_t kStreamVecsPerLane = kStreamItemCols / 256u;
    constexpr uint32_t kStreamParticipants = kNumSMs * kAllCombWarpsPerSM;
    constexpr uint32_t kSmemCombChunk = static_cast<uint32_t>(WEAVE_SMEM_COMB_CHUNK);
    // COMBINE_SYNC_CHUNK=0: the documented "global barrier" form -- no middle
    // streaming Reduce; the ready-gated tail reduces every item.
    constexpr bool kStreamMidOff = kSmemCombChunk == 0u;
    constexpr bool kStreamColMajor = (kSmemCombChunk != 0u) and (kSmemCombChunk != 0xFFFFFFFFu);
    DG_STATIC_ASSERT((not kStreamColMajor) or kSmemCombChunk <= 128u,
                     "WEAVE_COMBINE_SYNC_CHUNK on the SMEM engine must be <= 128 tokens");
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kHidden % kStreamItemCols == 0u and (BLOCK_N % 256u == 0u or BLOCK_N == 128u) and
                      kStreamRowBlocks > 0u and kStreamRowBlocks <= 32u),
                     "Streaming Combine needs BLOCK_N of 128 or a 256-multiple and <= 32 items per token");
    constexpr uint32_t kLaunchRegisterGrantUpperBound =
        (65536u / kNumCTAThreads / 8u) * 8u * kNumCTAThreads;
    constexpr bool kCompactFrontendWarpgroup = (kNumMMANonEpilogueWarps == 2);
    constexpr bool kSingleFrontendWarpgroup =
        (kNumDispatchThreads == 64 and kNumNonEpilogueThreads == 64);
    constexpr bool kWeaveSm90BoostFrontendRegs =
        kWeaveSm90UseExpertCache or kWeaveSm90FastPull or kWeaveSm90DedupDisp or
        kWeaveSm90FastSwapEpi or kWeaveSm90FastSwapL2 or kWeaveSm90FastClean or kWeaveSm90RegComb;
    constexpr bool kWeaveSm90Boost2Wg4W =
        (kNumEpilogueThreads == 256u) and (kNumDispatchWarps == 4u) and
        (kNumNonEpilogueThreads == 128u) and kWeaveSm90BoostFrontendRegs;
    constexpr bool kWeaveSm90TailFuse24Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 0u) and (kTailFuseMax <= 24u);
    constexpr bool kWeaveSm90TailFuse32Regs = kWeaveSm90Boost2Wg4W and (kTailFuseMax > 24u);
    constexpr uint32_t kDefaultDispatchRegisters =
        kNumEpilogueThreads == 512
            ? (kNumCTAThreads > 640u ? 24u : 32u)
            : ((kNumDispatchThreads == 192)
                   ? 56u
                   : ((kNumDispatchWarps >= 8u)
                          ? (kWeaveSm90DedupDispReq ? 56u : 48u)
                          : ((kWeaveSm90BoostFrontendRegs and kSingleFrontendWarpgroup) ? 72u :
                             (kWeaveSm90TailFuse32Regs ? 40u :
                              (kWeaveSm90TailFuse24Regs ? 56u :
                               (kWeaveSm90Boost2Wg4W ? 64u :
                                (kWeaveSm90BoostFrontendRegs ? 56u : 48u)))))));
#if defined(SM90_MOE_FRONT_REGS) && (SM90_MOE_FRONT_REGS > 0)
    constexpr uint32_t kNumDispatchRegisters = static_cast<uint32_t>(SM90_MOE_FRONT_REGS);
#else
    constexpr uint32_t kNumDispatchRegisters = kDefaultDispatchRegisters;
#endif
    constexpr uint32_t kDefaultNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : (kNumEpilogueThreads == 512 ? 24u :
           ((kNumDispatchWarps >= 8u) ? 32u :
            ((kWeaveSm90TailFuse24Regs or kWeaveSm90TailFuse32Regs) ? 40u :
             (kWeaveSm90BoostFrontendRegs ? 32u : 40u))));
#if defined(SM90_MOE_NON_EPI_REGS) && (SM90_MOE_NON_EPI_REGS > 0)
    constexpr uint32_t kNumNonEpilogueRegisters = kCompactFrontendWarpgroup
        ? kNumDispatchRegisters
        : static_cast<uint32_t>(SM90_MOE_NON_EPI_REGS);
#else
    constexpr uint32_t kNumNonEpilogueRegisters = kDefaultNonEpilogueRegisters;
#endif
    // v10: WEAVE_REG_BALANCE=1 raises the front-end warps to 40 registers; on the
    // 4-WG (512 math threads) layout 112 math registers would then overflow the
    // launch grant (512*112 + 128*40 > 640*96), so the math WGs step down to the
    // already-supported 104.  Configurations that fit at 112 are unchanged.
    constexpr bool kMath112Overflows =
        kNumDispatchRegisters * kNumDispatchThreads + kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
        112u * kNumEpilogueThreads > kLaunchRegisterGrantUpperBound;
    constexpr uint32_t kDefaultEpilogueRegisters =
        kNumEpilogueThreads == 512
            ? ((kNumCTAThreads > 640u or kMath112Overflows) ? 104u : 112u)
            : ((kNumDispatchThreads == 192) ? 192u :
               ((kNumDispatchWarps >= 8u) ? (kWeaveSm90DedupDispReq ? 168u : 176u) :
                (kWeaveSm90TailFuse32Regs ? 216u : 208u)));
#if defined(SM90_MOE_MATH_REGS) && (SM90_MOE_MATH_REGS > 0)
    constexpr uint32_t kNumEpilogueRegisters = static_cast<uint32_t>(SM90_MOE_MATH_REGS);
#else
    constexpr uint32_t kNumEpilogueRegisters = kDefaultEpilogueRegisters;
#endif
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= kLaunchRegisterGrantUpperBound,
                     "Too many registers");

    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;
    constexpr uint32_t kPreGemmSyncThreads    = kWeaveSm90UseExpertCache
        ? (kNumDispatchThreads + 64u + kNumEpilogueThreads)
        : (kNumDispatchThreads + kNumEpilogueThreads);

    uint32_t dyn_slot = 0, dyn_phase = 0;
    const auto advance_dyn_ring = [&]() {
        dyn_slot = (dyn_slot + 1u) & 7u;
        dyn_phase ^= (dyn_slot == 0u);
    };
    const auto dsmem_publish_peer_ring = [&](const uint32_t& slot, const uint32_t& peer_val) {
        const uint32_t local_smem_u32 = static_cast<uint32_t>(
            __cvta_generic_to_shared(smem_expert_cache->dyn_tile_ring + slot));
        uint32_t peer_dsmem_u32;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;\n"
            "st.shared::cluster.u32 [%0], %3;\n"
            "fence.acq_rel.cluster;\n"
            : "=r"(peer_dsmem_u32)
            : "r"(local_smem_u32), "r"(1u), "r"(peer_val)
            : "memory"
        );
        dyn_ready_barriers[slot]->arrive(1u);
    };

    const auto load_scheduler_from_expert_cache = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumExpertsPerRank, 32u); ++ i) {
            const uint32_t e = i * 32u + lane_idx;
            scheduler.stored_num_tokens_per_expert[i] =
                (e < kNumExpertsPerRank) ? smem_expert_cache->recv_tokens[e] : 0u;
        }
        __syncwarp();
    };

    const auto populate_smem_expert_cache = [&]() {
        if (warp_idx == 0) {
            uint32_t run_pool = 0u, run_l1 = 0u, run_l2 = 0u;
            if (lane_idx == 0) {
                smem_expert_cache->pool_block_offset[0] = 0u;
                smem_expert_cache->l1_tile_prefix[0] = 0u;
                smem_expert_cache->l2_tile_prefix[0] = 0u;
            }
            for (uint32_t base_e = 0; base_e < kNumExpertsPerRank; base_e += 32u) {
                const uint32_t e = base_e + lane_idx;
                uint32_t cnt = 0u;
                if (e < kNumExpertsPerRank) {
                    uint64_t v = 0;
                    if constexpr (kGridFreeNotify) {
                        // Per-expert cross-rank readiness: every source rank's
                        // last local SM published (1 << 32) | count with a sys
                        // release after its packed_send / weight / recv-count
                        // stores, so this acquire also covers those.
                        const auto t_wait = clock64();
                        do {
                            v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                            if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                asm volatile("trap;");
                        } while (static_cast<uint32_t>(v >> 32) != kNumRanks);
                    } else if constexpr (MegaMoEPhase::runs_linear1) {
                        v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                    } else {
                        const auto t_wait = clock64();
                        do {
                            v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                            if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                asm volatile("trap;");
                        } while (static_cast<uint32_t>(v >> 32) != kNumSMs * kNumRanks);
                    }
                    cnt = static_cast<uint32_t>(v);
                }
                const uint32_t raw_mb = math::ceil_div(cnt, BLOCK_M);
                const uint32_t rem_m = cnt & (BLOCK_M - 1u);
                const uint32_t mb = (kTailFuseMax > 0u and cnt > BLOCK_M and
                                     rem_m > 0u and rem_m <= kTailFuseMax)
                    ? (raw_mb - 1u) : raw_mb;
                const uint32_t ebm = (kWeaveSm90AdaptBm and cnt > 0u) ? (((math::ceil_div(cnt, mb) + 15u) >> 4) << 4) : BLOCK_M;
                const uint32_t l1_t = mb * (L1_SHAPE_N / BLOCK_N);
                const uint32_t l2_t = mb * (L2_SHAPE_N / BLOCK_N);
                // Pool blocks (BLOCK_M units) reserved for this expert: padded to kPoolBlockM.
                const uint32_t pool_mb = (kPoolBlockM == BLOCK_M) ? raw_mb
                    : math::ceil_div(cnt, kPoolBlockM) * (kPoolBlockM / BLOCK_M);
                uint32_t scan_mb = pool_mb, scan_l1 = l1_t, scan_l2 = l2_t;
                #pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const uint32_t n_mb = __shfl_up_sync(0xffffffff, scan_mb, offset);
                    const uint32_t n_l1 = __shfl_up_sync(0xffffffff, scan_l1, offset);
                    const uint32_t n_l2 = __shfl_up_sync(0xffffffff, scan_l2, offset);
                    if (static_cast<int>(lane_idx) >= offset) {
                        scan_mb += n_mb;
                        scan_l1 += n_l1;
                        scan_l2 += n_l2;
                    }
                }
                if (e < kNumExpertsPerRank) {
                    smem_expert_cache->recv_tokens[e] = cnt;
                    smem_expert_cache->m_blocks[e] = mb;
                    smem_expert_cache->expert_bm[e] = ebm;
                    smem_expert_cache->pool_block_offset[e + 1] = run_pool + scan_mb;
                    if constexpr (not kWeaveSm90HotColdActive) {
                        smem_expert_cache->exec_expert[e] = e;
                        smem_expert_cache->l1_tile_prefix[e + 1] = run_l1 + scan_l1;
                        smem_expert_cache->l2_tile_prefix[e + 1] = run_l2 + scan_l2;
                    }
                }
                run_pool += __shfl_sync(0xffffffff, scan_mb, 31);
                run_l1   += __shfl_sync(0xffffffff, scan_l1, 31);
                run_l2   += __shfl_sync(0xffffffff, scan_l2, 31);
            }
            __syncwarp();
            if constexpr (kWeaveSm90HotColdActive) {
                // In-register bitonic sort of all kNumExpertsPerRank experts by M-block
                // count (LPT), then optional hot+cold pairing.  64 experts fit 2 keys per
                // lane, 128 experts fit 4; both stay inside one warp with no SMEM scratch.
                constexpr uint32_t kKeys = kWeaveSm90HotColdKeys;
                constexpr uint32_t kIdMask = kNumExpertsPerRank - 1u;
                uint32_t kv[kKeys];
                #pragma unroll
                for (uint32_t t = 0; t < kKeys; ++t) {
                    const uint32_t i = lane_idx * kKeys + t;
                    kv[t] = (i < kNumExpertsPerRank)
                        ? ((smem_expert_cache->m_blocks[i] << 16) | (kIdMask - i))
                        : 0u;
                }
                for (uint32_t k = 2u; k <= kNumExpertsPerRank; k <<= 1) {
                    for (uint32_t j = (k >> 1); j > 0u; j >>= 1) {
                        if (j < kKeys) {
                            #pragma unroll
                            for (uint32_t t = 0; t < kKeys; ++t) {
                                const uint32_t u = t ^ j;
                                if (u > t) {
                                    const uint32_t i = lane_idx * kKeys + t;
                                    const bool desc = ((i & k) == 0u);
                                    if ((kv[t] < kv[u]) == desc) {
                                        const uint32_t tmp = kv[t]; kv[t] = kv[u]; kv[u] = tmp;
                                    }
                                }
                            }
                        } else {
                            const uint32_t lane_xor = j / kKeys;
                            const bool low_lane = ((lane_idx & lane_xor) == 0u);
                            #pragma unroll
                            for (uint32_t t = 0; t < kKeys; ++t) {
                                const uint32_t i = lane_idx * kKeys + t;
                                const uint32_t peer = __shfl_xor_sync(0xffffffff, kv[t], lane_xor);
                                const bool desc = ((i & k) == 0u);
                                if ((kv[t] < peer) == (desc == low_lane)) kv[t] = peer;
                            }
                        }
                    }
                }
                // Descending LPT order into exec_expert (execution slot -> raw expert id).
                #pragma unroll
                for (uint32_t t = 0; t < kKeys; ++t) {
                    const uint32_t i = lane_idx * kKeys + t;
                    if (i < kNumExpertsPerRank)
                        smem_expert_cache->exec_expert[i] = kIdMask - (kv[t] & kIdMask);
                }
                __syncwarp();
                if constexpr (kWeaveSm90HotColdMode == 2) {
                    // Pair the hottest with the coldest inside every wave so no wave is
                    // all-cold: slot 2i <- LPT[i], slot 2i+1 <- LPT[E-1-i].
                    uint32_t tmp[kKeys];
                    #pragma unroll
                    for (uint32_t t = 0; t < kKeys; ++t) {
                        const uint32_t i = lane_idx * kKeys + t;
                        tmp[t] = (i < kNumExpertsPerRank)
                            ? smem_expert_cache->exec_expert[
                                  (i & 1u) == 0u ? (i >> 1) : (kNumExpertsPerRank - 1u - (i >> 1))]
                            : 0u;
                    }
                    __syncwarp();
                    #pragma unroll
                    for (uint32_t t = 0; t < kKeys; ++t) {
                        const uint32_t i = lane_idx * kKeys + t;
                        if (i < kNumExpertsPerRank) smem_expert_cache->exec_expert[i] = tmp[t];
                    }
                    __syncwarp();
                }
                uint32_t ord_l1 = 0u, ord_l2 = 0u;
                for (uint32_t base_o = 0u; base_o < kNumExpertsPerRank; base_o += 32u) {
                    const uint32_t o = base_o + lane_idx;
                    const uint32_t mb_o = (o < kNumExpertsPerRank)
                        ? smem_expert_cache->m_blocks[smem_expert_cache->exec_expert[o]]
                        : 0u;
                    uint32_t s_l1 = mb_o * (L1_SHAPE_N / BLOCK_N);
                    uint32_t s_l2 = mb_o * (L2_SHAPE_N / BLOCK_N);
                    #pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const uint32_t n_l1 = __shfl_up_sync(0xffffffff, s_l1, offset);
                        const uint32_t n_l2 = __shfl_up_sync(0xffffffff, s_l2, offset);
                        if (static_cast<int>(lane_idx) >= offset) { s_l1 += n_l1; s_l2 += n_l2; }
                    }
                    if (o < kNumExpertsPerRank) {
                        smem_expert_cache->l1_tile_prefix[o + 1] = ord_l1 + s_l1;
                        smem_expert_cache->l2_tile_prefix[o + 1] = ord_l2 + s_l2;
                    }
                    ord_l1 += __shfl_sync(0xffffffff, s_l1, 31);
                    ord_l2 += __shfl_sync(0xffffffff, s_l2, 31);
                }
                __syncwarp();
            }
        } else if constexpr (kWeaveSm90CacheRankCounts) {
            DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Rank count cache expects >= 2 dispatch warps");
            constexpr uint32_t kRankCacheLoadThreads = (kNumDispatchWarps - 1u) * 32u;
            constexpr uint32_t kTotalRankExpertEntries = kNumRanks * kNumExpertsPerRank;
            const uint32_t rc_tid = (warp_idx - 1u) * 32u + lane_idx;
            #pragma unroll 4
            for (uint32_t idx = rc_tid; idx < kTotalRankExpertEntries; idx += kRankCacheLoadThreads) {
                const uint32_t r = idx / kNumExpertsPerRank;
                const uint32_t e = idx - r * kNumExpertsPerRank;
                if constexpr (kGridFreeNotify) {
                    // No Notify grid_sync / NVLink barrier orders this load after
                    // the source ranks' count stores: acquire expert e's per-rank
                    // readiness word first (high 32 bits == kNumRanks means every
                    // source rank's red.release.sys -- issued after its plain store
                    // of recv_count(src, e) -- is visible).  Without it this load
                    // races warp 0's wait and reads 0 (fresh buffer) or the
                    // previous launch's count.
                    const auto t_wait = clock64();
                    while (static_cast<uint32_t>(
                               ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e)) >> 32) != kNumRanks) {
                        if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                            asm volatile("trap;");
                    }
                }
                const uint32_t cnt = static_cast<uint32_t>(
                    ptx::ld_volatile(workspace.get_expert_recv_count_ptr(r, e)));
                smem_expert_cache->set_rank_count(e, r, static_cast<uint16_t>(cnt));
            }
            __syncwarp();
        }
    };

    // =========================================================================
    // v10 all-warp Head Dispatch (WEAVE_V_HEAD) role-interleaved slot mapping.
    // =========================================================================

    // Role-interleaved head slot order.  The CTA warps are [Dispatch x kHD][TMA-A,
    // TMA-B][WG0 x4][WG1 x4]...; rank r enumerates them round-robin over the role
    // groups (D0, TMA-A, WG0.w0, WG1.w0, WG2.w0, WG3.w0, D1, TMA-B, WG0.w1, ...), and
    // L = r * kNumSMs + sm_idx.  With a quota below the slot count (auto = N/2) every
    // role -- both Dispatch warps, both TMA warps and all four Math WGs -- still owns
    // head tokens on every SM, instead of only the lowest-numbered CTA warps.
    const auto head_warp_rank = [&](const uint32_t w) -> uint32_t {
        constexpr uint32_t kHD = kNumDispatchThreads / 32u;
        constexpr uint32_t kHN = kNumNonEpilogueThreads / 32u;
        constexpr uint32_t kHG = kNumEpilogueThreads / 128u;      // Math WGs, 4 warps each
        uint32_t g, j;
        if (w < kHD) { g = 0u; j = w; }
        else if (w < kHD + kHN) { g = 1u; j = w - kHD; }
        else { g = 2u + (w - kHD - kHN) / 4u; j = (w - kHD - kHN) % 4u; }
        const auto gsize = [&](const uint32_t gg) -> uint32_t {
            return gg == 0u ? kHD : (gg == 1u ? kHN : 4u);
        };
        uint32_t r = 0u;
        #pragma unroll
        for (uint32_t gg = 0u; gg < 2u + kHG; ++ gg) {
            r += cute::min(gsize(gg), j);                  // all ranks of rounds < j
            r += (gg < g and gsize(gg) > j) ? 1u : 0u;     // earlier groups of round j
        }
        return r;
    };

    // Per-warp inclusive token prefix of the local experts (kHeadEPL experts per
    // lane, contiguous), from the SMEM expert cache.  Returns the received total.
    const auto head_token_prefix = [&](uint32_t (&pfx)[kHeadEPL]) -> uint32_t {
        uint32_t run = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) {
            const uint32_t e = lane_idx * kHeadEPL + j;
            run += (e < kNumExpertsPerRank)
                ? smem_expert_cache->recv_tokens[kPullExecOrder ? smem_expert_cache->exec_expert[e] : e] : 0u;
            pfx[j] = run;
        }
        uint32_t incl = run;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane_idx >= off) incl += n;
        }
        const uint32_t excl = incl - run;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) pfx[j] += excl;
        return __shfl_sync(0xffffffffu, incl, 31);
    };

    // One head token, register-direct (kVecs uint4 per lane in flight per round).
    // Identical pool slot, SF layout, metadata and dedup leader protocol as the
    // dispatch-warp fast pull; a dedup follower whose leader is still in flight
    // re-pulls the (bit-identical) row instead of waiting, so no helper ever
    // blocks on another warp.
    constexpr uint32_t kVecs = 4u;   // uint4 loads in flight per lane per round (register-direct, 16 regs)
    const auto head_pull_one = [&](const uint32_t token_idx, const uint32_t (&pfx)[kHeadEPL]) {
        uint32_t cnt_le = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) cnt_le += (pfx[j] <= token_idx) ? 1u : 0u;
        const uint32_t e_slot = __reduce_add_sync(0xffffffffu, cnt_le);
        const uint32_t e = kPullExecOrder ? smem_expert_cache->exec_expert[e_slot] : e_slot;
        uint32_t expert_start = 0u;
        if (e_slot > 0u) {
            const uint32_t owner = (e_slot - 1u) / kHeadEPL, sel = (e_slot - 1u) % kHeadEPL;
            uint32_t mine = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < kHeadEPL; ++ j) mine = (j == sel) ? pfx[j] : mine;
            expert_start = __shfl_sync(0xffffffffu, mine, owner);
        }
        // Round-robin rank selection (identical to the dispatch warps, R <= 32).
        const uint32_t phys_r =
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
            (lane_idx < kNumRanks) ? ((sym_buffer.rank_idx + lane_idx) % kNumRanks) : lane_idx;
#else
            lane_idx;
#endif
        uint32_t remaining = lane_idx < kNumRanks
            ? static_cast<uint32_t>(smem_expert_cache->get_rank_count(e, phys_r)) : 0u;
        uint32_t offset = 0u, slot_idx = token_idx - expert_start;
        uint32_t rank_sel = 0u, token_idx_in_rank = 0u;
        while (true) {
            const uint32_t active = __ballot_sync(0xffffffffu, remaining > 0u);
            const uint32_t num_active = __popc(active);
            const uint32_t length = __reduce_min_sync(0xffffffffu, remaining > 0u ? remaining : 0xffffffffu);
            const uint32_t num_round = length * num_active;
            if (slot_idx < num_round) {
                rank_sel = __fns(active, 0, slot_idx % num_active + 1u);
                token_idx_in_rank = offset + slot_idx / num_active;
                break;
            }
            slot_idx -= num_round;
            offset += length;
            remaining -= cute::min(remaining, length);
        }
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
        rank_sel = (sym_buffer.rank_idx + rank_sel) % kNumRanks;
#endif
        const auto* slot_meta_ptr = workspace.get_src_token_topk_idx_ptr(e, rank_sel, token_idx_in_rank);
        const uint32_t raw_token_topk_idx = *slot_meta_ptr;
        const uint32_t src_token_topk_idx = kWeaveSm90DedupScatReq ? (raw_token_topk_idx & 0x1fffffu) : raw_token_topk_idx;
        const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
        const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;
        const uint32_t packed_topk_meta = kWeaveSm90DedupScatReq
            ? (((raw_token_topk_idx >> 26) << 16) | (((raw_token_topk_idx >> 21) & 0x1fu) << 8) | src_topk_idx)
            : src_topk_idx;
        const uint32_t token_idx_in_expert = token_idx - expert_start;
        const uint32_t pool_base = smem_expert_cache->pool_block_offset[e];
        uint32_t pool_token_idx, m_block_pool_idx;
        if constexpr (kWeaveSm90AdaptBm) {
            const uint32_t cur_ebm = smem_expert_cache->expert_bm[e];
            const uint32_t mb_in_exp = token_idx_in_expert / cur_ebm;
            m_block_pool_idx = pool_base + mb_in_exp;
            pool_token_idx = m_block_pool_idx * BLOCK_M + (token_idx_in_expert - mb_in_exp * cur_ebm);
        } else {
            pool_token_idx = pool_base * BLOCK_M + token_idx_in_expert;
            m_block_pool_idx = pool_base + token_idx_in_expert / BLOCK_M;
        }
        const uint32_t pushed_weight_bits = *(slot_meta_ptr + kNumMaxTokensPerRank);
        constexpr uint32_t kNumSFFloatsH = kHidden / 128u;
        constexpr uint32_t kTokVecs = kHidden / 16u;
        auto* local_sf_ptr = l1_sf_buffer.get_base_ptr<float>();
        auto* dst_vec = reinterpret_cast<uint4*>(l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
        const auto copy_row = [&](const uint4* src_vec, const float* src_sf, const uint32_t sf_stride) {
            #pragma unroll
            for (uint32_t base_v = 0u; base_v < kTokVecs; base_v += 32u * kVecs) {
                uint4 regs[kVecs];
                #pragma unroll
                for (uint32_t r = 0u; r < kVecs; ++ r) {
                    const uint32_t v = base_v + r * 32u + lane_idx;
                    if (v < kTokVecs) regs[r] = __ldcg(src_vec + v);
                }
                #pragma unroll
                for (uint32_t r = 0u; r < kVecs; ++ r) {
                    const uint32_t v = base_v + r * 32u + lane_idx;
                    if (v < kTokVecs) dst_vec[v] = regs[r];
                }
            }
            if (sf_stride == 0u) {
                if (lane_idx < kNumSFFloatsH / 4u) {
                    const float4 sf4 = ptx::ld_global(reinterpret_cast<const float4*>(src_sf) + lane_idx);
                    const uint32_t base_s = lane_idx * 4u;
                    local_sf_ptr[(base_s + 0u) * kSFPoolStrideTokens + pool_token_idx] = sf4.x;
                    local_sf_ptr[(base_s + 1u) * kSFPoolStrideTokens + pool_token_idx] = sf4.y;
                    local_sf_ptr[(base_s + 2u) * kSFPoolStrideTokens + pool_token_idx] = sf4.z;
                    local_sf_ptr[(base_s + 3u) * kSFPoolStrideTokens + pool_token_idx] = sf4.w;
                }
            } else {
                #pragma unroll
                for (uint32_t s = lane_idx; s < kNumSFFloatsH; s += 32u)
                    local_sf_ptr[s * kSFPoolStrideTokens + pool_token_idx] = src_sf[s * sf_stride];
            }
            if (lane_idx == 0u) {
                *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() =
                    __uint_as_float(pushed_weight_bits);
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {rank_sel, src_token_idx, packed_topk_meta};
            }
            __syncwarp();
        };
        uint32_t* dedup_ptr = nullptr;
        bool publish_leader = false;
        if (rank_sel == static_cast<uint32_t>(sym_buffer.rank_idx)) {
            copy_row(reinterpret_cast<const uint4*>(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr()),
                     input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(), 0u);
        } else {
            uint32_t dedup_prev = 0u;
            if constexpr (kWeaveSm90DedupDisp) {
                dedup_ptr = workspace.get_l1_empty_count_ptr(0) + rank_sel * kNumMaxTokensPerRank + src_token_idx;
                if (lane_idx == 0u)
                    dedup_prev = atomicCAS(dedup_ptr, 0u, 0x40000000u | pool_token_idx);
                dedup_prev = __shfl_sync(0xffffffffu, dedup_prev, 0);
            }
            if (kWeaveSm90DedupDisp and (dedup_prev & 0x80000000u) != 0u) {
                // Leader already published the row into the local pool.
                if (lane_idx == 0u) (void)ptx::ld_acq(dedup_ptr);
                __syncwarp();
                const uint32_t src_pool = dedup_prev & 0x3fffffffu;
                copy_row(reinterpret_cast<const uint4*>(l1_token_buffer.get_data_buffer(src_pool).get_base_ptr()),
                         local_sf_ptr + src_pool, kSFPoolStrideTokens);
            } else {
                // Unique pull, dedup leader, or follower of an in-flight leader.
                publish_leader = kWeaveSm90DedupDisp and dedup_prev == 0u;
                copy_row(reinterpret_cast<const uint4*>(sym_buffer.map(
                             input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), rank_sel)),
                         sym_buffer.map(input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(), rank_sel),
                         0u);
            }
        }
        if (lane_idx == 0u) {
            if (publish_leader) {
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(dedup_ptr), "r"(0x80000000u | pool_token_idx) : "memory");
            }
            ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
        }
        __syncwarp();
    };

    // Head loop of one NON-dispatch warp (TMA-A/B, Math+Epi).  prof_track is the
    // WeaveProfiler role track this warp reports on (emitted only when prof_emit).
    const auto run_all_warp_head = [&](const uint32_t prof_track, const bool prof_emit) {
        if constexpr (kAllWarpHead) {
            // v13: a non-dispatch SM (WEAVE_DISPATCH_ACTIVE_SMS < kNumSMs) owns no
            // head slot; its TMA / Math+Epi warps go straight to their GEMM role.
            // No barrier sits inside this loop, so skipping it cannot hang.
            if (not DispatchSmPol::is_active(sm_idx))
                return;
            const uint32_t lin = head_warp_rank(warp_idx) * kDispatchActiveSms +
                                 DispatchSmPol::active_rank(sm_idx);
            uint32_t pfx[kHeadEPL];
            const uint32_t total = head_token_prefix(pfx);
            const uint32_t head_end = cute::min(kHeadQuota, total);
            if (lin == 0u or lin - 1u >= head_end)
                return;
            SM90_MOE_PROF_HEAD_PULL_BEGIN(MegaMoEPhase, sm_idx, prof_track, prof_emit);
            for (uint32_t t = lin - 1u; t < head_end; t += kHeadSlots)
                head_pull_one(t, pfx);
            SM90_MOE_PROF_HEAD_PULL_END(MegaMoEPhase, sm_idx, prof_track, prof_emit);
        }
    };

    const auto run_single_phase_blocks = [&](const bool is_l1, const int role_id, auto&& func) {
        const uint32_t phase_block_ks = is_l1 ? (L1_SHAPE_K / BLOCK_K) : (L2_SHAPE_K / BLOCK_K);
        const uint32_t phase_block_ns = is_l1 ? (L1_SHAPE_N / BLOCK_N) : (L2_SHAPE_N / BLOCK_N);
        const bool phase_nmajor = is_l1 ? MegaMoEPhase::l1_nmajor_schedule : MegaMoEPhase::l2_nmajor_schedule;

        if constexpr (kWeaveSm90DynSched) {
            const uint32_t* tile_prefix = is_l1 ? smem_expert_cache->l1_tile_prefix
                                                : smem_expert_cache->l2_tile_prefix;
            const uint32_t total_tiles = tile_prefix[kNumExpertsPerRank];
            if (sm_idx >= total_tiles)
                return;
            uint32_t* task_ptr = is_l1 ? workspace.get_l1_task_count_ptr()
                                       : workspace.get_l2_task_count_ptr();

            auto dispatch_tile_id = [&](const uint32_t& tile_id) {
                uint32_t lo = 0u, hi = kNumExpertsPerRank;
                while (hi - lo > 1u) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (tile_prefix[mid] <= tile_id) lo = mid;
                    else hi = mid;
                }
                const uint32_t local_tile = tile_id - tile_prefix[lo];
                const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
                const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
                const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
                const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
                uint32_t m_block_idx, n_block_idx;
                if constexpr (kWeaveSm90Mcast == 2u) {
                    const uint32_t pair_m = num_m_blocks & ~1u;
                    const uint32_t pair_tiles = pair_m * phase_block_ns;
                    if (local_tile < pair_tiles) {
                        const uint32_t raw_gm = is_l1 ? (kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 2u)
                                                      : (kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 2u);
                        const uint32_t even_gm = (raw_gm >= 2u) ? (raw_gm & ~1u) : 2u;
                        const uint32_t tiles_per_group = even_gm * phase_block_ns;
                        const uint32_t group_id = local_tile / tiles_per_group;
                        const uint32_t in_group = local_tile - group_id * tiles_per_group;
                        const uint32_t group_base_m = group_id * even_gm;
                        const uint32_t rem_m = pair_m - group_base_m;
                        const uint32_t eff_gm = rem_m < even_gm ? rem_m : even_gm;
                        n_block_idx = in_group / eff_gm;
                        m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                    } else {
                        m_block_idx = pair_m;
                        n_block_idx = local_tile - pair_tiles;
                    }
                } else if constexpr (kWeaveSm90SwizzleTiles) {
                    const uint32_t phase_group_m = is_l1 ? kWeaveSm90L1GroupM : kWeaveSm90L2GroupM;
                    if (phase_group_m > 1u) {
                        if (is_l1) {
                            constexpr uint32_t kL1GroupM = kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 4u;
                            constexpr uint32_t kL1TilesPerGroup = kL1GroupM * (L1_SHAPE_N / BLOCK_N);
                            const uint32_t group_id = local_tile / kL1TilesPerGroup;
                            const uint32_t in_group = local_tile - group_id * kL1TilesPerGroup;
                            const uint32_t group_base_m = group_id * kL1GroupM;
                            const uint32_t rem_m = num_m_blocks - group_base_m;
                            if (rem_m >= kL1GroupM) {
                                n_block_idx = in_group / kL1GroupM;
                                m_block_idx = group_base_m + (in_group - n_block_idx * kL1GroupM);
                            } else {
                                n_block_idx = in_group / rem_m;
                                m_block_idx = group_base_m + (in_group - n_block_idx * rem_m);
                            }
                        } else {
                            constexpr uint32_t kL2GroupM = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 4u;
                            constexpr uint32_t kL2TilesPerGroup = kL2GroupM * (L2_SHAPE_N / BLOCK_N);
                            const uint32_t group_id = local_tile / kL2TilesPerGroup;
                            const uint32_t in_group = local_tile - group_id * kL2TilesPerGroup;
                            const uint32_t group_base_m = group_id * kL2GroupM;
                            const uint32_t rem_m = num_m_blocks - group_base_m;
                            if (rem_m >= kL2GroupM) {
                                n_block_idx = in_group / kL2GroupM;
                                m_block_idx = group_base_m + (in_group - n_block_idx * kL2GroupM);
                            } else {
                                n_block_idx = in_group / rem_m;
                                m_block_idx = group_base_m + (in_group - n_block_idx * rem_m);
                            }
                        }
                    } else if (phase_nmajor) {
                        n_block_idx = local_tile / num_m_blocks;
                        m_block_idx = local_tile - n_block_idx * num_m_blocks;
                    } else {
                        m_block_idx = local_tile / phase_block_ns;
                        n_block_idx = local_tile - m_block_idx * phase_block_ns;
                    }
                } else if (phase_nmajor) {
                    n_block_idx = local_tile / num_m_blocks;
                    m_block_idx = local_tile - n_block_idx * num_m_blocks;
                } else {
                    m_block_idx = local_tile / phase_block_ns;
                    n_block_idx = local_tile - m_block_idx * phase_block_ns;
                }
                const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
                const uint32_t m_start = m_block_idx * ebm;
                const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                    ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                    : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
                func(is_l1, local_expert_idx, phase_block_ks, m_block_idx, n_block_idx,
                     pool_block_offset + m_block_idx, valid_m);
            };

            if constexpr (kWeaveSm90StaticStride) {
                for (uint32_t next_tile = sm_idx; next_tile < total_tiles; next_tile += kNumSMs) {
                    dispatch_tile_id(next_tile);
                }
            } else {
                // Wave 0 starts with deterministic sm_idx (zero atomics), then dynamic ring
                uint32_t next_tile = sm_idx;
                while (true) {
                    dispatch_tile_id(next_tile);
                    if (total_tiles <= kNumSMs)
                        break;
                    if constexpr (kWeaveSm90Mcast == 2u) {
                        const uint32_t cta_rank = cute::block_rank_in_cluster();
                        if (role_id == 1 and cta_rank == 0u) {
                            dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                            if (lane_idx == 0) {
                                next_tile = kNumSMs + ptx::atomic_add(task_ptr, 2u);
                                ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, next_tile);
                                dyn_ready_barriers[dyn_slot]->arrive();
                                dsmem_publish_peer_ring(dyn_slot, next_tile + 1u);
                            }
                            next_tile = __shfl_sync(0xffffffff, next_tile, 0);
                        } else {
                            dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                            next_tile = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                            if (lane_idx == 0)
                                dyn_free_barriers[dyn_slot]->arrive(0u);
                        }
                    } else {
                        if (role_id == 1) {
                            // TMA B producer fetches next global tile index
                            dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                            if (lane_idx == 0) {
                                next_tile = kNumSMs + ptx::atomic_add(task_ptr, 1u);
                                ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, next_tile);
                                dyn_ready_barriers[dyn_slot]->arrive();
                            }
                            next_tile = __shfl_sync(0xffffffff, next_tile, 0);
                        } else {
                            // TMA A (role_id == 0) and Role 3 warps (role_id == 2) consume next tile index
                            dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                            next_tile = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                            if (lane_idx == 0)
                                dyn_free_barriers[dyn_slot]->arrive();
                        }
                    }
                    advance_dyn_ring();
                    if (next_tile >= total_tiles)
                        break;
                }
            }
        } else {
            if constexpr (kWeaveSm90UseExpertCache) {
                load_scheduler_from_expert_cache();
            } else {
                scheduler.fetch_expert_recv_count();
            }
            scheduler.block_idx = sm_idx;
            scheduler.set_expert_idx(0);
            if (is_l1) {
                while (scheduler.current_local_expert_idx < kNumExpertsPerRank) {
                    if (scheduler.template fetch_next_phase_block<sched::SM90BlockPhase::Linear1>()) {
                        scheduler.block_idx += kNumSMs;
                        func(true, scheduler.current_local_expert_idx, L1_SHAPE_K / BLOCK_K,
                             scheduler.m_block_idx, scheduler.n_block_idx,
                             scheduler.get_current_pool_block_offset() + scheduler.m_block_idx,
                             scheduler.template get_valid_m<false>());
                    } else if (scheduler.current_local_expert_idx >= kNumExpertsPerRank) {
                        break;
                    }
                }
            } else {
                while (scheduler.current_local_expert_idx < kNumExpertsPerRank) {
                    if (scheduler.template fetch_next_phase_block<sched::SM90BlockPhase::Linear2>()) {
                        scheduler.block_idx += kNumSMs;
                        func(false, scheduler.current_local_expert_idx, L2_SHAPE_K / BLOCK_K,
                             scheduler.m_block_idx, scheduler.n_block_idx,
                             scheduler.get_current_pool_block_offset() + scheduler.m_block_idx,
                             scheduler.template get_valid_m<false>());
                    } else if (scheduler.current_local_expert_idx >= kNumExpertsPerRank) {
                        break;
                    }
                }
            }
        }
    };

    uint32_t* const interleave_l1_done_base =
        workspace.get_l1_empty_count_ptr(0) + (kWeaveSm90DedupDisp ? (kNumRanks * kNumMaxTokensPerRank) : 0u);
    uint32_t* const interleave_wave_cursor_base =
        interleave_l1_done_base + kNumExpertsPerRank;
    uint32_t* const interleave_ready_mb_queue =
        interleave_l1_done_base + kInterleaveDoneCapWords;

    const auto run_interleaved_l1_l2_blocks = [&](const int role_id, const uint32_t& fused_tid, auto&& func) {
        constexpr uint32_t kL1BlockKs = L1_SHAPE_K / BLOCK_K;
        constexpr uint32_t kL2BlockKs = L2_SHAPE_K / BLOCK_K;
        constexpr uint32_t kL1BlockNs = L1_SHAPE_N / BLOCK_N;
        constexpr uint32_t kL2BlockNs = L2_SHAPE_N / BLOCK_N;

        const uint32_t total_l1_tiles = smem_expert_cache->l1_tile_prefix[kNumExpertsPerRank];
        const uint32_t total_l2_tiles = smem_expert_cache->l2_tile_prefix[kNumExpertsPerRank];
        if (total_l1_tiles == 0u)
            return;

        uint32_t* const l1_cursor_ptr      = workspace.get_l1_task_count_ptr();
        uint32_t* const l2_cursor_ptr      = workspace.get_l2_task_count_ptr();
        uint32_t* const ready_l2_avail_ptr = workspace.get_shared_l2_task_count_ptr();

        auto dispatch_interleaved_l1 = [&](const uint32_t& tile_id) {
            uint32_t lo = 0u, hi = kNumExpertsPerRank;
            while (hi - lo > 1u) {
                const uint32_t mid = (lo + hi) >> 1;
                if (smem_expert_cache->l1_tile_prefix[mid] <= tile_id) lo = mid;
                else hi = mid;
            }
            const uint32_t local_tile = tile_id - smem_expert_cache->l1_tile_prefix[lo];
            const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
            const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
            const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
            const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
            uint32_t m_block_idx, n_block_idx;
            if constexpr (kWeaveSm90Mcast == 2u) {
                const uint32_t pair_m = num_m_blocks & ~1u;
                const uint32_t pair_tiles = pair_m * kL1BlockNs;
                if (local_tile < pair_tiles) {
                    constexpr uint32_t kRawGm = kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 2u;
                    constexpr uint32_t kEvenGm = (kRawGm >= 2u) ? (kRawGm & ~1u) : 2u;
                    const uint32_t tiles_per_group = kEvenGm * kL1BlockNs;
                    const uint32_t group_id = local_tile / tiles_per_group;
                    const uint32_t in_group = local_tile - group_id * tiles_per_group;
                    const uint32_t group_base_m = group_id * kEvenGm;
                    const uint32_t rem_m = pair_m - group_base_m;
                    const uint32_t eff_gm = rem_m < kEvenGm ? rem_m : kEvenGm;
                    n_block_idx = in_group / eff_gm;
                    m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                } else {
                    m_block_idx = pair_m;
                    n_block_idx = local_tile - pair_tiles;
                }
            } else if constexpr (kWeaveSm90SwizzleTiles and (kWeaveSm90L1GroupM > 1u)) {
                constexpr uint32_t kL1GroupM = kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 4u;
                constexpr uint32_t kL1TilesPerGroup = kL1GroupM * kL1BlockNs;
                const uint32_t group_id = local_tile / kL1TilesPerGroup;
                const uint32_t in_group = local_tile - group_id * kL1TilesPerGroup;
                const uint32_t group_base_m = group_id * kL1GroupM;
                const uint32_t rem_m = num_m_blocks - group_base_m;
                if (rem_m >= kL1GroupM) {
                    n_block_idx = in_group / kL1GroupM;
                    m_block_idx = group_base_m + (in_group - n_block_idx * kL1GroupM);
                } else {
                    n_block_idx = in_group / rem_m;
                    m_block_idx = group_base_m + (in_group - n_block_idx * rem_m);
                }
            } else if constexpr (MegaMoEPhase::l1_nmajor_schedule) {
                n_block_idx = local_tile / num_m_blocks;
                m_block_idx = local_tile - n_block_idx * num_m_blocks;
            } else {
                m_block_idx = local_tile / kL1BlockNs;
                n_block_idx = local_tile - m_block_idx * kL1BlockNs;
            }
            const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
            const uint32_t m_start = m_block_idx * ebm;
            const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
            SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
            func(true, local_expert_idx, kL1BlockKs, m_block_idx, n_block_idx,
                 pool_block_offset + m_block_idx, valid_m);
            SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
        };

        auto dispatch_interleaved_l2_direct_tile = [&](const uint32_t& l2_tile_id) {
            uint32_t lo = 0u, hi = kNumExpertsPerRank;
            while (hi - lo > 1u) {
                const uint32_t mid = (lo + hi) >> 1;
                if (smem_expert_cache->l2_tile_prefix[mid] <= l2_tile_id) lo = mid;
                else hi = mid;
            }
            const uint32_t local_tile = l2_tile_id - smem_expert_cache->l2_tile_prefix[lo];
            const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
            const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
            const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
            const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
            uint32_t m_block_idx, n_block_idx;
            if constexpr (kWeaveSm90Mcast == 2u) {
                const uint32_t pair_m = num_m_blocks & ~1u;
                const uint32_t pair_tiles = pair_m * kL2BlockNs;
                if (local_tile < pair_tiles) {
                    constexpr uint32_t kRawGm = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 2u;
                    constexpr uint32_t kEvenGm = (kRawGm >= 2u) ? (kRawGm & ~1u) : 2u;
                    const uint32_t tiles_per_group = kEvenGm * kL2BlockNs;
                    const uint32_t group_id = local_tile / tiles_per_group;
                    const uint32_t in_group = local_tile - group_id * tiles_per_group;
                    const uint32_t group_base_m = group_id * kEvenGm;
                    const uint32_t rem_m = pair_m - group_base_m;
                    const uint32_t eff_gm = rem_m < kEvenGm ? rem_m : kEvenGm;
                    n_block_idx = in_group / eff_gm;
                    m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                } else {
                    m_block_idx = pair_m;
                    n_block_idx = local_tile - pair_tiles;
                }
            } else if constexpr (kWeaveSm90SwizzleTiles and (kWeaveSm90L2GroupM > 1u)) {
                constexpr uint32_t kL2GroupM = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 4u;
                constexpr uint32_t kL2TilesPerGroup = kL2GroupM * kL2BlockNs;
                const uint32_t group_id = local_tile / kL2TilesPerGroup;
                const uint32_t in_group = local_tile - group_id * kL2TilesPerGroup;
                const uint32_t group_base_m = group_id * kL2GroupM;
                const uint32_t rem_m = num_m_blocks - group_base_m;
                if (rem_m >= kL2GroupM) {
                    n_block_idx = in_group / kL2GroupM;
                    m_block_idx = group_base_m + (in_group - n_block_idx * kL2GroupM);
                } else {
                    n_block_idx = in_group / rem_m;
                    m_block_idx = group_base_m + (in_group - n_block_idx * rem_m);
                }
            } else if constexpr (MegaMoEPhase::l2_nmajor_schedule) {
                n_block_idx = local_tile / num_m_blocks;
                m_block_idx = local_tile - n_block_idx * num_m_blocks;
            } else {
                m_block_idx = local_tile / kL2BlockNs;
                n_block_idx = local_tile - m_block_idx * kL2BlockNs;
            }
            const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
            const uint32_t m_start = m_block_idx * ebm;
            const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
            SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
            func(false, local_expert_idx, kL2BlockKs, m_block_idx, n_block_idx,
                 pool_block_offset + m_block_idx, valid_m);
            SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
        };

        auto dispatch_interleaved_l2 = [&](const uint32_t& l2_seq_tile, const uint32_t& packed_desc) {
            const uint32_t local_expert_idx = (packed_desc >> 20) - 1u;
            const uint32_t ord_idx = packed_desc & 0xfffffu;
            const uint32_t in_mb_n = l2_seq_tile % kL2BlockNs;
            const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
            const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
            const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
            uint32_t m_block_idx = ord_idx;
            uint32_t n_block_idx = in_mb_n;
            if constexpr (kWeaveSm90InterleaveMode != 3) {
                const uint32_t local_tile = ord_idx * kL2BlockNs + in_mb_n;
                if constexpr (kWeaveSm90SwizzleTiles and (kWeaveSm90L2GroupM > 1u)) {
                    constexpr uint32_t kL2GroupM = kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 4u;
                    constexpr uint32_t kL2TilesPerGroup = kL2GroupM * kL2BlockNs;
                    const uint32_t group_id = local_tile / kL2TilesPerGroup;
                    const uint32_t in_group = local_tile - group_id * kL2TilesPerGroup;
                    const uint32_t group_base_m = group_id * kL2GroupM;
                    const uint32_t rem_m = num_m_blocks - group_base_m;
                    if (rem_m >= kL2GroupM) {
                        n_block_idx = in_group / kL2GroupM;
                        m_block_idx = group_base_m + (in_group - n_block_idx * kL2GroupM);
                    } else {
                        n_block_idx = in_group / rem_m;
                        m_block_idx = group_base_m + (in_group - n_block_idx * rem_m);
                    }
                } else if constexpr (MegaMoEPhase::l2_nmajor_schedule) {
                    n_block_idx = local_tile / num_m_blocks;
                    m_block_idx = local_tile - n_block_idx * num_m_blocks;
                }
            }
            const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
            const uint32_t m_start = m_block_idx * ebm;
            const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
            SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
            func(false, local_expert_idx, kL2BlockKs, m_block_idx, n_block_idx,
                 pool_block_offset + m_block_idx, valid_m);
            SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
        };

        if constexpr (kWeaveSm90InterleaveMode == 7) {
            // =========================================================================
            // Mode 7 (v11): lag-W expert task queue, zero wave boundaries.
            //   Collapsed to ONE single `func(...)` call site so NVCC always inlines
            //   Role 3 math without duplicating SASS 3x or spilling capture frames.
            // =========================================================================
            constexpr uint32_t kLag = cute::max(1u, cute::min(static_cast<uint32_t>(WEAVE_TASKQ_LAG), kNumExpertsPerRank));
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t head_l1 = smem_expert_cache->l1_tile_prefix[kLag];
            const uint32_t direct_l1 = cute::min(kNumSMs, head_l1);
            uint32_t tag = (sm_idx < direct_l1) ? sm_idx : 0xfffffffeu;

            while (true) {
                if (tag == 0xfffffffeu) {
                    if (total_vtasks <= direct_l1)
                        break;
                    tag = 0xffffffffu;
                    if (role_id == 1) {
                        dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                        if (lane_idx == 0) {
                            const uint32_t vtask = direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                            if (vtask < total_vtasks) {
                                if (vtask < head_l1) {
                                    tag = vtask;
                                } else {
                                    uint32_t j_lo = 0u, j_hi = kNumExpertsPerRank;
                                    while (j_hi - j_lo > 1u) {
                                        const uint32_t j_mid = (j_lo + j_hi) >> 1;
                                        const uint32_t f_mid =
                                            smem_expert_cache->l1_tile_prefix[cute::min(kNumExpertsPerRank, j_mid + kLag)] +
                                            smem_expert_cache->l2_tile_prefix[j_mid];
                                        if (f_mid <= vtask) j_lo = j_mid;
                                        else j_hi = j_mid;
                                    }
                                    const uint32_t f_j =
                                        smem_expert_cache->l1_tile_prefix[cute::min(kNumExpertsPerRank, j_lo + kLag)] +
                                        smem_expert_cache->l2_tile_prefix[j_lo];
                                    const uint32_t off = vtask - f_j;
                                    const uint32_t l2_cnt =
                                        smem_expert_cache->l2_tile_prefix[j_lo + 1u] - smem_expert_cache->l2_tile_prefix[j_lo];
                                    if (off < l2_cnt) {
                                        tag = 0x80000000u | (smem_expert_cache->l2_tile_prefix[j_lo] + off);
                                    } else {
                                        tag = smem_expert_cache->l1_tile_prefix[j_lo + kLag] + (off - l2_cnt);
                                    }
                                }
                            } else {
                                tag = 0xffffffffu;
                            }
                            ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                            dyn_ready_barriers[dyn_slot]->arrive();
                        }
                        tag = __shfl_sync(0xffffffff, tag, 0);
                    } else {
                        dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                        tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                        if (lane_idx == 0)
                            dyn_free_barriers[dyn_slot]->arrive();
                    }
                    advance_dyn_ring();
                    if (tag == 0xffffffffu)
                        break;
                }

                const bool is_l1 = (tag & 0x80000000u) == 0u;
                const uint32_t tile_id = tag & 0x7fffffffu;
                const uint32_t* const tile_prefix =
                    is_l1 ? smem_expert_cache->l1_tile_prefix : smem_expert_cache->l2_tile_prefix;
                uint32_t lo = 0u, hi = kNumExpertsPerRank;
                while (hi - lo > 1u) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (tile_prefix[mid] <= tile_id) lo = mid;
                    else hi = mid;
                }
                const uint32_t local_tile = tile_id - tile_prefix[lo];
                const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
                const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
                const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
                const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
                const uint32_t phase_block_ns = is_l1 ? kL1BlockNs : kL2BlockNs;
                const uint32_t phase_block_ks = is_l1 ? kL1BlockKs : kL2BlockKs;
                uint32_t m_block_idx, n_block_idx;
                if constexpr (kWeaveSm90Mcast == 2u) {
                    const uint32_t pair_m = num_m_blocks & ~1u;
                    const uint32_t pair_tiles = pair_m * phase_block_ns;
                    if (local_tile < pair_tiles) {
                        const uint32_t raw_gm = is_l1
                            ? (kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 2u)
                            : (kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 2u);
                        const uint32_t even_gm = (raw_gm >= 2u) ? (raw_gm & ~1u) : 2u;
                        const uint32_t tiles_per_group = even_gm * phase_block_ns;
                        const uint32_t group_id = local_tile / tiles_per_group;
                        const uint32_t in_group = local_tile - group_id * tiles_per_group;
                        const uint32_t group_base_m = group_id * even_gm;
                        const uint32_t rem_m = pair_m - group_base_m;
                        const uint32_t eff_gm = rem_m < even_gm ? rem_m : even_gm;
                        n_block_idx = in_group / eff_gm;
                        m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                    } else {
                        m_block_idx = pair_m;
                        n_block_idx = local_tile - pair_tiles;
                    }
                } else {
                    const uint32_t grp_m = kWeaveSm90SwizzleTiles ? (is_l1 ? kWeaveSm90L1GroupM : kWeaveSm90L2GroupM) : 0u;
                    const bool phase_nmajor = is_l1 ? MegaMoEPhase::l1_nmajor_schedule : MegaMoEPhase::l2_nmajor_schedule;
                    if (grp_m > 1u) {
                        const uint32_t tiles_per_group = grp_m * phase_block_ns;
                        const uint32_t group_id = local_tile / tiles_per_group;
                        const uint32_t in_group = local_tile - group_id * tiles_per_group;
                        const uint32_t group_base_m = group_id * grp_m;
                        const uint32_t rem_m = num_m_blocks - group_base_m;
                        const uint32_t eff_gm = rem_m >= grp_m ? grp_m : rem_m;
                        n_block_idx = in_group / eff_gm;
                        m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                    } else if (phase_nmajor) {
                        n_block_idx = local_tile / num_m_blocks;
                        m_block_idx = local_tile - n_block_idx * num_m_blocks;
                    } else {
                        m_block_idx = local_tile / phase_block_ns;
                        n_block_idx = local_tile - m_block_idx * phase_block_ns;
                    }
                }
                const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
                const uint32_t m_start = m_block_idx * ebm;
                const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                    ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                    : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
                SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, is_l1);
                func(is_l1, local_expert_idx, phase_block_ks, m_block_idx, n_block_idx,
                     pool_block_offset + m_block_idx, valid_m);
                SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, is_l1);
                tag = 0xfffffffeu;
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 6) {
            // =========================================================================
            // Mode 6: Wave-Lagged EPW Pipelining (L1(w+1) before L2(w))!
            //   - W <= 1: exact Mode-5 [L1(0), L2(0)] virtual-task order.
            //   - W >= 2: 2*W sub-waves:
            //       s=0        -> L1(0)
            //       s=1        -> L1(1)
            //       even s>=2  -> L2((s-2)/2)   (except the final sub-wave)
            //       odd  s>=3  -> L1((s+1)/2)
            //       s=2W-1     -> L2(W-1)
            //     hence every L2(w) is lagged by at least one full sub-wave.
            //   - Same Mode-5 K-block bitmask release/wait and workspace cleanup.
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t w0_e_hi = cute::min(kNumExpertsPerRank, kNumExpertsPerWave);
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, smem_expert_cache->l1_tile_prefix[w0_e_hi]);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            while (true) {
                uint32_t tag = 0xffffffffu;
                const uint32_t cta_rank = (kWeaveSm90Mcast == 2u) ? cute::block_rank_in_cluster() : 0u;
                if (role_id == 1 and (kWeaveSm90Mcast != 2u or cta_rank == 0u)) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, kWeaveSm90Mcast);
                        if (vtask < total_vtasks) {
                            if constexpr (kNumExpertWaves <= 1u) {
                                // Exact Mode-5 single-wave order: all L1(0), then all L2(0).
                                if (vtask < total_l1_tiles) {
                                    tag = vtask;
                                } else {
                                    tag = 0x80000000u | (vtask - total_l1_tiles);
                                }
                            } else {
                                uint32_t cum = 0u;
                                #pragma unroll 1
                                for (uint32_t s = 0u; s < 2u * kNumExpertWaves; ++ s) {
                                    bool is_l2 = false;
                                    uint32_t w = 0u;
                                    if (s == 0u) {
                                        is_l2 = false; w = 0u;
                                    } else if (s == 1u) {
                                        is_l2 = false; w = 1u;
                                    } else if (s == 2u * kNumExpertWaves - 1u) {
                                        is_l2 = true; w = kNumExpertWaves - 1u;
                                    } else if ((s & 1u) == 0u) {
                                        is_l2 = true; w = (s - 2u) >> 1;
                                    } else {
                                        is_l2 = false; w = (s + 1u) >> 1;
                                    }
                                    const uint32_t e_lo = w * kNumExpertsPerWave;
                                    const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                                    const uint32_t cnt_s = is_l2
                                        ? (smem_expert_cache->l2_tile_prefix[e_hi] - smem_expert_cache->l2_tile_prefix[e_lo])
                                        : (smem_expert_cache->l1_tile_prefix[e_hi] - smem_expert_cache->l1_tile_prefix[e_lo]);
                                    if (vtask < cum + cnt_s) {
                                        const uint32_t in_sub = vtask - cum;
                                        tag = is_l2
                                            ? (0x80000000u | (smem_expert_cache->l2_tile_prefix[e_lo] + in_sub))
                                            : (smem_expert_cache->l1_tile_prefix[e_lo] + in_sub);
                                        break;
                                    }
                                    cum += cnt_s;
                                }
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        dyn_ready_barriers[dyn_slot]->arrive();
                        if constexpr (kWeaveSm90Mcast == 2u) {
                            const uint32_t peer_tag = (tag == 0xffffffffu) ? 0xffffffffu : (tag + 1u);
                            dsmem_publish_peer_ring(dyn_slot, peer_tag);
                        }
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    if (lane_idx == 0) {
                        if constexpr (kWeaveSm90Mcast == 2u)
                            dyn_free_barriers[dyn_slot]->arrive(0u);
                        else
                            dyn_free_barriers[dyn_slot]->arrive();
                    }
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2_direct_tile(tag & 0x7fffffffu);
                }
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 5) {
            // =========================================================================
            // Mode 5: Official B300-Style `epw` Wave Alternation + `L2KBlockDependency`!
            //   - Tasks alternate per `epw` wave: [Wave w: L1(epw)] -> [Wave w: L2(epw)].
            //   - TMA Warp B claims `vtask` via `atomicAdd` with ZERO global-memory spin,
            //     immediately prefetching L2 weights from HBM while L1 tiles finish!
            //   - TMA Warp A waits ONLY on `1u << k_block_idx` in `interleave_ready_mb_queue`
            //     inside the L2 K-loop, streaming hot L2-cached activations K-block by K-block!
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t w0_e_hi = cute::min(kNumExpertsPerRank, kNumExpertsPerWave);
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, smem_expert_cache->l1_tile_prefix[w0_e_hi]);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            while (true) {
                uint32_t tag = 0xffffffffu;
                if (role_id == 1) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (vtask < total_vtasks) {
                            uint32_t w_lo = 0u, w_hi = kNumExpertWaves;
                            while (w_hi - w_lo > 1u) {
                                const uint32_t w_mid = (w_lo + w_hi) >> 1;
                                const uint32_t e_mid = w_mid * kNumExpertsPerWave;
                                const uint32_t v_mid =
                                    smem_expert_cache->l1_tile_prefix[e_mid] +
                                    smem_expert_cache->l2_tile_prefix[e_mid];
                                if (v_mid <= vtask) w_lo = w_mid;
                                else w_hi = w_mid;
                            }
                            const uint32_t e_lo = w_lo * kNumExpertsPerWave;
                            const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                            const uint32_t v_base =
                                smem_expert_cache->l1_tile_prefix[e_lo] +
                                smem_expert_cache->l2_tile_prefix[e_lo];
                            const uint32_t in_wave = vtask - v_base;
                            const uint32_t w_l1 =
                                smem_expert_cache->l1_tile_prefix[e_hi] -
                                smem_expert_cache->l1_tile_prefix[e_lo];
                            if (in_wave < w_l1) {
                                tag = smem_expert_cache->l1_tile_prefix[e_lo] + in_wave;
                            } else {
                                tag = 0x80000000u | (smem_expert_cache->l2_tile_prefix[e_lo] + (in_wave - w_l1));
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        dyn_ready_barriers[dyn_slot]->arrive();
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    if (lane_idx == 0)
                        dyn_free_barriers[dyn_slot]->arrive();
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2_direct_tile(tag & 0x7fffffffu);
                }
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 4 and kWeaveSm90HotColdMode == 0) {
            // =========================================================================
            // Mode 4: Expert-Per-Wave (kNumExpertsPerWave = epw) Interleaved L1/L2 atomicAdd!
            // Virtual task stream:
            //   [Wave 0: L1(epw)] -> [Wave 0: Ready-L2(epw)] ->
            //   [Wave 1: L1(epw)] -> [Wave 1: Ready-L2(epw)] -> ...
            // Single lock-free atomicAdd cursor with ZERO grid_sync hard boundaries!
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            uint32_t first_wave_l1 = 0u;
            #pragma unroll 1
            for (uint32_t w = 0u; w < kNumExpertWaves; ++ w) {
                const uint32_t e_lo = w * kNumExpertsPerWave;
                const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                const uint32_t wl1 = smem_expert_cache->l1_tile_prefix[e_hi] - smem_expert_cache->l1_tile_prefix[e_lo];
                if (wl1 > 0u) {
                    first_wave_l1 = wl1;
                    break;
                }
            }
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, first_wave_l1);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            while (true) {
                uint32_t tag = 0xffffffffu;
                uint32_t packed_aux = 0u;
                if (role_id == 1) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (vtask < total_vtasks) {
                            uint32_t w_lo = 0u, w_hi = kNumExpertWaves;
                            while (w_hi - w_lo > 1u) {
                                const uint32_t w_mid = (w_lo + w_hi) >> 1;
                                const uint32_t e_mid = w_mid * kNumExpertsPerWave;
                                const uint32_t v_mid =
                                    smem_expert_cache->l1_tile_prefix[e_mid] +
                                    smem_expert_cache->l2_tile_prefix[e_mid];
                                if (v_mid <= vtask) w_lo = w_mid;
                                else w_hi = w_mid;
                            }
                            const uint32_t e_lo = w_lo * kNumExpertsPerWave;
                            const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                            const uint32_t v_base =
                                smem_expert_cache->l1_tile_prefix[e_lo] +
                                smem_expert_cache->l2_tile_prefix[e_lo];
                            const uint32_t in_wave = vtask - v_base;
                            const uint32_t w_l1 =
                                smem_expert_cache->l1_tile_prefix[e_hi] -
                                smem_expert_cache->l1_tile_prefix[e_lo];
                            if (in_wave < w_l1) {
                                tag = smem_expert_cache->l1_tile_prefix[e_lo] + in_wave;
                            } else {
                                const uint32_t in_wave_l2 = in_wave - w_l1;
                                const uint32_t wave_mb_base = smem_expert_cache->pool_block_offset[e_lo];
                                const uint32_t r_mb = wave_mb_base + (in_wave_l2 / kL2BlockNs);
                                do {
                                    packed_aux = ptx::ld_acq(interleave_ready_mb_queue + r_mb);
                                } while (packed_aux == 0u);
                                tag = 0x80000000u | in_wave_l2;
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        ptx::st_shared(smem_expert_cache->dyn_aux_ring + dyn_slot, packed_aux);
                        dyn_ready_barriers[dyn_slot]->arrive();
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                    packed_aux = __shfl_sync(0xffffffff, packed_aux, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    packed_aux = ptx::ld_shared(smem_expert_cache->dyn_aux_ring + dyn_slot);
                    if (lane_idx == 0)
                        dyn_free_barriers[dyn_slot]->arrive();
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2(tag & 0x7fffffffu, packed_aux);
                }
            }
            return;
        }

        // Modes 1..3: Global Ready-L2 / Balanced / M-Block Interleaved atomicAdd
        if (sm_idx < total_l1_tiles) {
            dispatch_interleaved_l1(sm_idx);
        }

        while (true) {
            uint32_t tag = 0xffffffffu;
            uint32_t packed_aux = 0u;
            if (role_id == 1) {
                dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                if (lane_idx == 0) {
                    auto try_claim_ready_l2 = [&]() -> bool {
                        uint32_t cur_l2 = ptx::ld_volatile(l2_cursor_ptr);
                        const uint32_t avail_l2 = ptx::ld_acq(ready_l2_avail_ptr);
                        while (cur_l2 < avail_l2) {
                            const uint32_t old = atomicCAS(l2_cursor_ptr, cur_l2, cur_l2 + 1u);
                            if (old == cur_l2) {
                                tag = 0x80000000u | cur_l2;
                                return true;
                            }
                            cur_l2 = old;
                        }
                        return false;
                    };
                    auto try_claim_l1 = [&]() -> bool {
                        if (total_l1_tiles <= kNumSMs)
                            return false;
                        if (kNumSMs + ptx::ld_volatile(l1_cursor_ptr) >= total_l1_tiles)
                            return false;
                        const uint32_t my_l1 = kNumSMs + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (my_l1 < total_l1_tiles) {
                            tag = my_l1;
                            return true;
                        }
                        return false;
                    };

                    constexpr bool kBalancedSplit = (kWeaveSm90InterleaveMode == 2 or kWeaveSm90InterleaveMode == 3);
                    const bool prefer_l2 = kBalancedSplit ? ((sm_idx & 1u) == 0u) : true;
                    bool claimed = false;
                    if (prefer_l2) {
                        claimed = try_claim_ready_l2();
                        if (not claimed) claimed = try_claim_l1();
                    } else {
                        claimed = try_claim_l1();
                        if (not claimed) claimed = try_claim_ready_l2();
                    }

                    if (not claimed) {
                        // All L1 tiles have now been claimed across the grid; claim remaining L2 tile via atomicAdd!
                        const uint32_t my_l2 = ptx::atomic_add(l2_cursor_ptr, 1u);
                        if (my_l2 < total_l2_tiles) {
                            tag = 0x80000000u | my_l2;
                        } else {
                            tag = 0xffffffffu;
                        }
                    }

                    if (tag != 0xffffffffu and (tag & 0x80000000u) != 0u) {
                        const uint32_t r_mb = (tag & 0x7fffffffu) / kL2BlockNs;
                        do {
                            packed_aux = ptx::ld_acq(interleave_ready_mb_queue + r_mb);
                        } while (packed_aux == 0u);
                    }
                    ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                    ptx::st_shared(smem_expert_cache->dyn_aux_ring + dyn_slot, packed_aux);
                    dyn_ready_barriers[dyn_slot]->arrive();
                }
                tag = __shfl_sync(0xffffffff, tag, 0);
                packed_aux = __shfl_sync(0xffffffff, packed_aux, 0);
            } else {
                dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                packed_aux = ptx::ld_shared(smem_expert_cache->dyn_aux_ring + dyn_slot);
                if (lane_idx == 0)
                    dyn_free_barriers[dyn_slot]->arrive();
            }
            advance_dyn_ring();
            if (tag == 0xffffffffu)
                break;
            if ((tag & 0x80000000u) == 0u) {
                dispatch_interleaved_l1(tag);
            } else {
                dispatch_interleaved_l2(tag & 0x7fffffffu, packed_aux);
            }
        }
    };

    const auto for_each_selected_block_role = [&](const int role_id, const uint32_t& fused_tid, auto&& func) {
        if constexpr (MegaMoEPhase::is_fused) {
            // The ONLY fused path: barrier-free L1<->L2 interleave.  Every L2 tile
            // waits only on the K-block readiness bits of the L1 tiles it consumes
            // (red.release.gpu.or by the L1 epilogue, ld.acquire by TMA-A).
            run_interleaved_l1_l2_blocks(role_id, fused_tid, func);
        } else if constexpr (MegaMoEPhase::runs_linear1) {
            SM90_MOE_PROF_ROLE_PHASE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
            run_single_phase_blocks(true, role_id, func);
            SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
        } else {
            SM90_MOE_PROF_ROLE_PHASE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
            run_single_phase_blocks(false, role_id, func);
            SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
        }
    };

    // Converts a cleanup range (pool block offset in this phase's BLOCK_M units and
    // #m-blocks) into l1_full_count units (WEAVE_BLOCK_M_L1) for the split L2 kernel
    // of a decoupled-BLOCK_M launch.  Identity when both phases share BLOCK_M.
    const auto to_l1_count_units = [&](uint32_t& pool_off, uint32_t& num_mb, const uint32_t num_tokens_e) {
        if constexpr (kL1CountBlockM != BLOCK_M) {
            pool_off = (pool_off * BLOCK_M) / kL1CountBlockM;
            num_mb = math::ceil_div(num_tokens_e, kL1CountBlockM);
        }
    };

    const auto cleanup_workspace = [&]() {
        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if constexpr (kWeaveSm90DedupDisp) {
            constexpr uint32_t kDedupWords = kNumRanks * kNumMaxTokensPerRank;
            auto* dedup_base = workspace.get_l1_empty_count_ptr(0);
            auto* dedup_vec = reinterpret_cast<uint4*>(dedup_base);
            const uint32_t gtid = sm_idx * kNumDispatchThreads + thread_idx;
            const uint32_t gstride = kNumSMs * kNumDispatchThreads;
            for (uint32_t q = gtid; q < kDedupWords / 4u; q += gstride) {
                uint4 cur;
                asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(cur.x), "=r"(cur.y), "=r"(cur.z), "=r"(cur.w)
                             : "l"(dedup_vec + q));
                if ((cur.x | cur.y | cur.z | cur.w) != 0u) {
                    dedup_vec[q] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr ((kDedupWords % 4u) != 0u) {
                for (uint32_t idx = (kDedupWords & ~3u) + gtid; idx < kDedupWords; idx += gstride) {
                    uint32_t w = 0u;
                    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w) : "l"(dedup_base + idx));
                    if (w != 0u) {
                        dedup_base[idx] = 0u;
                    }
                }
            }
        }
        if (sm_idx == 0) {
            if constexpr (kWeaveSm90DynSched) {
                if (thread_idx == 0) {
                    if constexpr (kWeaveSm90FastClean) {
                        uint32_t* l1_tc = workspace.get_l1_task_count_ptr();
                        uint32_t* l2_tc = workspace.get_l2_task_count_ptr();
                        if (*l1_tc != 0u) *l1_tc = 0u;
                        if (*l2_tc != 0u) *l2_tc = 0u;
                    } else {
                        *workspace.get_l1_task_count_ptr() = 0u;
                        *workspace.get_l2_task_count_ptr() = 0u;
                    }
                    if constexpr (kWeaveSm90InterleaveActive) {
                        *workspace.get_shared_l1_task_count_ptr() = 0u;
                        *workspace.get_shared_l2_task_count_ptr() = 0u;
                        *workspace.get_l1_tiles_done_count_ptr() = 0u;
                    }
                }
                if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode == 4) {
                    for (uint32_t w = thread_idx; w < kNumExpertWaves; w += kNumDispatchThreads) {
                        interleave_wave_cursor_base[w] = 0u;
                    }
                }
            }
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
        } else if constexpr (kWeaveSm90FastClean) {
            DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                uint32_t num_recv_tokens = 0u;
                if constexpr (kWeaveSm90UseExpertCache) {
                    num_recv_tokens = smem_expert_cache->recv_tokens[i];
                } else {
                    num_recv_tokens = scheduler.get_num_tokens(i);
                }

                // Always clear expert_recv_count_sum_ptr(i) because upper 32 bits hold (kNumSMs * kNumRanks).
                if (warp_idx == 0 and lane_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                }

                // Skip pool offset reduction, stats atomic, and l1_full_count loop when expert received 0 tokens.
                if (num_recv_tokens > 0u) {
                    if constexpr (MegaMoEPhase::one_warp_cleanup) {
                        if (warp_idx == 0) {
                            uint32_t num_recv_m_blocks = 0u;
                            uint32_t cleanup_pool_block_offset = 0u;
                            if constexpr (kWeaveSm90UseExpertCache) {
                                num_recv_m_blocks = (kTailFuseMax > 0u)
                                    ? math::ceil_div(num_recv_tokens, BLOCK_M)
                                    : smem_expert_cache->m_blocks[i];
                                cleanup_pool_block_offset = smem_expert_cache->pool_block_offset[i];
                            } else {
                                num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                                cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                            }
                            to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);
                            if (lane_idx == 0 and cumulative_local_expert_recv_stats != nullptr) {
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                            }
                            if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                                if (lane_idx == 0) interleave_l1_done_base[i] = 0u;
                            }
                            for (uint32_t j = lane_idx; j < num_recv_m_blocks; j += 32u) {
                                *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                                if constexpr (kWeaveSm90InterleaveActive) {
                                    interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                    if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                        interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                    }
                                }
                            }
                            __syncwarp();
                        }
                    } else {
                        uint32_t num_recv_m_blocks = 0u;
                        uint32_t cleanup_pool_block_offset = 0u;
                        if constexpr (kWeaveSm90UseExpertCache) {
                            num_recv_m_blocks = (kTailFuseMax > 0u)
                                ? math::ceil_div(num_recv_tokens, BLOCK_M)
                                : smem_expert_cache->m_blocks[i];
                            cleanup_pool_block_offset = smem_expert_cache->pool_block_offset[i];
                        } else {
                            num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                            cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                        }
                        to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);
                        if (warp_idx == 1) {
                            if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr) {
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                            }
                            __syncwarp();
                        }
                        if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                            if (thread_idx == 0) interleave_l1_done_base[i] = 0u;
                        }
                        for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                            *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                            if constexpr (kWeaveSm90InterleaveActive) {
                                interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                    interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        } else {
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const auto num_recv_tokens = static_cast<uint32_t>(
                    *workspace.get_expert_recv_count_sum_ptr(i));
                uint32_t num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                uint32_t cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);

                if constexpr (!MegaMoEPhase::one_warp_cleanup)
                    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if constexpr (MegaMoEPhase::one_warp_cleanup) {
                    if (warp_idx == 0) {
                        if (lane_idx == 0) {
                            *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                            if (cumulative_local_expert_recv_stats != nullptr)
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                        }
                    }
                } else {
                    if (warp_idx == 0) {
                        *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                    } else if (warp_idx == 1) {
                        if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                            ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                        __syncwarp();
                    }
                }

                if constexpr (MegaMoEPhase::one_warp_cleanup) {
                    if (warp_idx == 0) {
                        if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                            if (lane_idx == 0 and num_recv_tokens > 0u) interleave_l1_done_base[i] = 0u;
                        }
                        for (uint32_t j = lane_idx; j < num_recv_m_blocks; j += 32) {
                            *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                            if constexpr (kWeaveSm90InterleaveActive) {
                                interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                    interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                }
                            }
                        }
                        __syncwarp();
                    }
                } else {
                    if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                        if (thread_idx == 0 and num_recv_tokens > 0u) interleave_l1_done_base[i] = 0u;
                    }
                    for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                        *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                        if constexpr (kWeaveSm90InterleaveActive) {
                            interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                            if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
    };

    constexpr bool kSwizzleScatL2 = ((WG_BLOCK_N % 64u) == 0u);
    const auto get_scat_l2_elem_idx = [](const uint32_t& wg_idx,
                                         const uint32_t& row_in_wg,
                                         const uint32_t& col_in_wg) -> uint32_t {
        if constexpr (kSwizzleScatL2) {
            const uint32_t chunk = col_in_wg >> 3;
            const uint32_t rem   = col_in_wg & 7u;
            const uint32_t row_swz = kSwapABActive ? ((row_in_wg >> 1) & 7u) : (row_in_wg & 7u);
            return wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                   row_in_wg * WG_BLOCK_N +
                   ((chunk ^ row_swz) << 3) + rem;
        } else {
            return wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                   row_in_wg * WG_BLOCK_N + col_in_wg;
        }
    };

    // ---- Global HBM/L2 dedup scatter staging -------------------------------
    // Each logical (dst_rank, token) owns one full BF16 hidden vector in local
    // HBM.  FC2 epilogues merge duplicate local-expert hits per WG-sized column
    // chunk and the final chunk publishes one descriptor to a global FIFO.
    constexpr uint32_t kHbmScatterChunks = kHidden / WG_BLOCK_N;
    DG_STATIC_ASSERT(kHidden % WG_BLOCK_N == 0,
                     "Scatter staging expects whole WG column chunks");
    DG_STATIC_ASSERT((WG_BLOCK_N % 16u) == 0u,
                     "Scatter staging expects 16-lane row coverage");
    DG_STATIC_ASSERT(kHbmScatterChunks <= kHidden / 64u,
                     "Scatter chunk counter capacity must cover WG chunks");

    auto* const hbm_stage_base = reinterpret_cast<uint8_t*>(workspace.get_scatter_stage_ptr());
    auto* const hbm_queue_desc = workspace.get_scatter_queue_desc_ptr();
    auto* const hbm_queue_ready = workspace.get_scatter_queue_ready_ptr();
    auto* const hbm_chunk_count_base = workspace.get_scatter_chunk_count_ptr();
    auto* const hbm_chunks_done_base = workspace.get_scatter_chunks_done_ptr();
    auto* const hbm_queue_tail = workspace.get_scatter_queue_tail_ptr();
    auto* const hbm_queue_head = workspace.get_scatter_queue_head_ptr();
    auto* const hbm_queue_completed = workspace.get_scatter_queue_completed_ptr();
    auto* const hbm_epilogue_done = workspace.get_scatter_epilogue_done_ptr();
    const uint32_t hbm_max_chunks = workspace.get_max_scatter_chunks();

    // Per-token streaming-Combine counters for the comm_owned SMEM engine.  Both
    // arrays live in the HBM scatter-queue control region, which the workspace
    // allocates unconditionally and this path never otherwise touches:
    //   arrival[token * kStreamRowBlocks + col_block] -- on the DESTINATION rank,
    //       counts the top-k rows whose col_block slice has landed;
    //   claim[token] -- local bitmask of column blocks already reduced.
    // arrival needs num_tokens * kStreamRowBlocks words, so it must take the
    // per-slot x per-chunk counter array (num_scatter_slots * max_scatter_chunks);
    // the flat num_scatter_slots array is only wide enough for claim.
    auto* const stream_arrival = workspace.get_scatter_chunk_count_ptr();
    auto* const stream_claim = workspace.get_scatter_chunks_done_ptr();
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kNumMaxTokensPerRank * kStreamRowBlocks <=
                          kNumRanks * kNumMaxTokensPerRank * (kHidden / 64u) and
                      kNumMaxTokensPerRank <= kNumRanks * kNumMaxTokensPerRank),
                     "Streaming Combine arrival/claim words must fit the scatter control region");

    const auto hbm_scatter_slot_idx = [](const uint32_t& dst_rank,
                                         const uint32_t& dst_token) -> uint32_t {
        return dst_rank * kNumMaxTokensPerRank + dst_token;
    };

    const auto hbm_enqueue_descriptor = [&](const uint32_t& slot,
                                            const uint32_t& dst_rank,
                                            const uint32_t& dst_token,
                                            const uint32_t& dst_topk) {
        const uint32_t ticket = ptx::atomic_add(hbm_queue_tail, 1u);
        auto* desc = hbm_queue_desc + ticket;
        desc->dst_rank = dst_rank;
        desc->token = dst_token;
        desc->topk = dst_topk;
        desc->reserved = slot;
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(hbm_queue_ready + ticket), "r"(1u) : "memory");
    };

    // Non-blocking probe of a scatter-handoff mbarrier phase (7.2a gap Reduce):
    // try_wait with a short suspend hint returns true once the phase completed,
    // false after <= ~128 ns, so the caller can interleave Reduce work.  The
    // result is per lane; the caller makes it warp-uniform and flips the parity.
    const auto scat_bar_try_wait = [](cutlass::arch::ClusterTransactionBarrier* bar,
                                      const uint32_t parity) -> bool {
        uint32_t done;
        asm volatile(
            "{\n\t"
            ".reg .pred P1;\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, 128;\n\t"
            "selp.u32 %0, 1, 0, P1;\n\t"
            "}\n\t"
            : "=r"(done)
            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(parity)
            : "memory");
        return done != 0u;
    };

    const auto run_dispatch_l2_scatter_loop = [&](auto&& gap_step) {
        if constexpr (kScatDispActive) {
            constexpr uint32_t kRowBytesPerLane = (BLOCK_N * kCombineElementBytes) / 32u;
            constexpr uint32_t kRowElemsPerLane = BLOCK_N / 32u;
            DG_STATIC_ASSERT(kRowBytesPerLane == 4u or kRowBytesPerLane == 8u or
                             kRowBytesPerLane == 16u or kRowBytesPerLane == 32u,
                             "Unexpected BLOCK_N scatter width per lane");
            constexpr uint32_t kRegBatch =
                (kRowBytesPerLane == 32u) ? (kNumDispatchRegisters <= 32u ? 1u : 2u) :
                ((kRowBytesPerLane == 16u) ? (kNumDispatchRegisters <= 32u ? 2u : 4u) : 4u);
            DG_STATIC_ASSERT(kRegBatch <= 32u, "kRegBatch must fit in warp lanes");

            if (warp_idx >= kNumScatWarps)
                return;
            uint32_t disp_scat_phase = 0u;
            if (lane_idx == 0) {
                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
            }
            __syncwarp();

            // 7.2a: the gap-Reduce warps poll the ready barrier without blocking
            // and spend every miss on one streaming Reduce item.
            const bool gap_reduce_warp =
                kStreamGapReduce and warp_idx >= kNumDispatchWarps - kNumReduceWarps;
            while (true) {
                if (gap_reduce_warp) {
                    // Each lane observes the phase itself (acquire on its own
                    // try_wait); the warp leaves only when all lanes have, so
                    // the full-mask collectives inside gap_step never diverge.
                    // v11: WEAVE_GAP_REDUCE_BUDGET caps the items reduced per gap
                    // (0 = unlimited).  The scatter barrier is re-polled after every
                    // item, so a pending L2 tile always preempts the Reduce; once the
                    // budget is spent the warp blocks on the barrier (no more HBM
                    // reads in this gap).  gap_step() is warp-uniform.
                    constexpr uint32_t kGapBudget = static_cast<uint32_t>(WEAVE_GAP_REDUCE_BUDGET);
                    uint32_t gap_reduced = 0u;
                    bool lane_done = false;
                    while (true) {
                        if (not lane_done)
                            lane_done = scat_bar_try_wait(scat_ready_bar, disp_scat_phase);
                        if (__all_sync(0xffffffffu, lane_done))
                            break;
                        if (kGapBudget != 0u and gap_reduced >= kGapBudget) {
                            sm90_fp8_mega_moe_scat_bar_wait(scat_ready_bar, disp_scat_phase);
                            break;
                        }
                        if (gap_step()) {
                            if (gap_reduced == 0u) {
                                SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                            }
                            ++ gap_reduced;
                        }
                    }
                    if (gap_reduced != 0u) {
                        SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                    disp_scat_phase ^= 1u;
                } else {
                    sm90_fp8_mega_moe_scat_bar_wait(scat_ready_bar, disp_scat_phase);
                }
                const uint4 meta = ptx::ld_shared(scat_meta_ptr);
                if (meta.w != 0u) {
                    break;
                }
                const uint32_t tile_m_idx     = meta.x;
                const uint32_t tile_n_blk_idx = meta.y;
                const uint32_t tile_valid_m   = meta.z;
                const uint32_t base_col_bytes = tile_n_blk_idx * BLOCK_N * kCombineElementBytes;
                SM90_MOE_PROF_DISP_SCAT_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps,
                                         tile_m_idx / BLOCK_M, tile_n_blk_idx);

                bool arrived_free = false;
                for (uint32_t r_base = warp_idx;
                     r_base < tile_valid_m;
                     r_base += kRegBatch * kNumScatWarps) {
                    const bool is_last_batch =
                        (r_base + kRegBatch * kNumScatWarps) >= tile_valid_m;

                    uint64_t my_row_dst_addr = 0ull;
                    if (lane_idx < kRegBatch) {
                        const uint32_t r_meta = r_base + lane_idx * kNumScatWarps;
                        if (r_meta < tile_valid_m) {
                            const auto src_meta = *workspace.get_token_src_metadata_ptr(tile_m_idx + r_meta);
                            const uint32_t dst_topk = kWeaveSm90DedupScatReq ? (src_meta.topk_idx & 0xffu) : src_meta.topk_idx;
                            const auto dst_tok_buf = combine_token_buffer.get_rank_buffer(dst_topk)
                                                                         .get_data_buffer(src_meta.token_idx);
                            auto* dst_ptr = math::advance_ptr<uint8_t>(dst_tok_buf.get_base_ptr(), base_col_bytes);
                            my_row_dst_addr = reinterpret_cast<uint64_t>(sym_buffer.map(dst_ptr, src_meta.rank_idx));
                        }
                    }

                    if constexpr (kRowBytesPerLane == 16u) {
                        uint4 reg_vec[kRegBatch];
                        const uint32_t col = lane_idx * kRowElemsPerLane;
                        const uint32_t wg_n = col / WG_BLOCK_N;
                        const uint32_t col_in_wg = col % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t wg = wg_m * kWarpgroupSplitN + wg_n;
                                const uint32_t idx = get_scat_l2_elem_idx(wg, row_in_wg, col_in_wg);
                                reg_vec[b] = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_scat_l2 + idx));
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 16u) = reg_vec[b];
                        }
                    } else if constexpr (kRowBytesPerLane == 8u) {
                        uint2 reg_vec[kRegBatch];
                        const uint32_t col = lane_idx * kRowElemsPerLane;
                        const uint32_t wg_n = col / WG_BLOCK_N;
                        const uint32_t col_in_wg = col % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t wg = wg_m * kWarpgroupSplitN + wg_n;
                                const uint32_t idx = get_scat_l2_elem_idx(wg, row_in_wg, col_in_wg);
                                uint2 v;
                                asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                                             : "=r"(v.x), "=r"(v.y)
                                             : "l"(__cvta_generic_to_shared(smem_scat_l2 + idx)));
                                reg_vec[b] = v;
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 8u) = reg_vec[b];
                        }
                    } else if constexpr (kRowBytesPerLane == 32u) {
                        uint4 reg_vec0[kRegBatch];
                        uint4 reg_vec1[kRegBatch];
                        const uint32_t col0 = lane_idx * 8u;
                        const uint32_t col1 = 256u + lane_idx * 8u;
                        const uint32_t wg_n0 = col0 / WG_BLOCK_N, col_in_wg0 = col0 % WG_BLOCK_N;
                        const uint32_t wg_n1 = col1 / WG_BLOCK_N, col_in_wg1 = col1 % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t idx0 = get_scat_l2_elem_idx(wg_m * kWarpgroupSplitN + wg_n0, row_in_wg, col_in_wg0);
                                const uint32_t idx1 = get_scat_l2_elem_idx(wg_m * kWarpgroupSplitN + wg_n1, row_in_wg, col_in_wg1);
                                reg_vec0[b] = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_scat_l2 + idx0));
                                reg_vec1[b] = ptx::ld_shared(reinterpret_cast<const uint4*>(smem_scat_l2 + idx1));
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            auto* mapped = reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 16u;
                            *reinterpret_cast<uint4*>(mapped) = reg_vec0[b];
                            *reinterpret_cast<uint4*>(mapped + 512u) = reg_vec1[b];
                        }
                    } else {
                        uint32_t reg_vec[kRegBatch];
                        const uint32_t col = lane_idx * 2u;
                        const uint32_t wg_n = col / WG_BLOCK_N;
                        const uint32_t col_in_wg = col % WG_BLOCK_N;
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r < tile_valid_m) {
                                const uint32_t wg_m = r / WG_BLOCK_M;
                                const uint32_t row_in_wg = r % WG_BLOCK_M;
                                const uint32_t wg = wg_m * kWarpgroupSplitN + wg_n;
                                const uint32_t idx = get_scat_l2_elem_idx(wg, row_in_wg, col_in_wg);
                                reg_vec[b] = ptx::ld_shared(reinterpret_cast<const uint32_t*>(smem_scat_l2 + idx));
                            }
                        }
                        if (is_last_batch) {
                            __syncwarp();
                            if (lane_idx == 0) {
                                sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                            }
                            arrived_free = true;
                        }
                        #pragma unroll
                        for (uint32_t b = 0; b < kRegBatch; ++ b) {
                            const uint32_t r = r_base + b * kNumScatWarps;
                            if (r >= tile_valid_m) break;
                            const uint64_t row_addr = __shfl_sync(0xffffffff, my_row_dst_addr, b);
                            *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(row_addr) + lane_idx * 4u) = reg_vec[b];
                        }
                    }
                }
                if (not arrived_free) {
                    if (lane_idx == 0) {
                        sm90_fp8_mega_moe_scat_bar_arrive(scat_free_bar);
                    }
                }
                if constexpr (kSmemStreamCombineActive) {
                    // Per-tile arrival publish.  Every row this warp scattered in
                    // this tile is r = warp_idx + k * kNumScatWarps.  One warp-wide
                    // __syncwarp + fence.acq_rel.sys orders all 32 lanes' NVLink
                    // row stores (the same ordering argument as the per-batch
                    // form: the warp sync makes every lane's stores observed by
                    // the fencing lane, the sys fence is cumulative), and the
                    // relaxed sys reds after it form the release pattern the
                    // peer's ld.acquire.sys pairs with.  Compared with the
                    // per-batch form this issues 1 MEMBAR.SYS per (warp, tile)
                    // instead of 2 per kRegBatch rows, and it runs after the
                    // scat_free_bar arrive, i.e. off the epilogue's critical path.
                    __syncwarp();
                    ptx::fence_acq_rel_sys();
                    for (uint32_t r = warp_idx + lane_idx * kNumScatWarps;
                         r < tile_valid_m; r += 32u * kNumScatWarps) {
                        const auto src_meta = *workspace.get_token_src_metadata_ptr(tile_m_idx + r);
                        auto* remote_arrival = sym_buffer.map(
                            stream_arrival + src_meta.token_idx * kStreamRowBlocks + tile_n_blk_idx / kStreamTilesPerItem,
                            src_meta.rank_idx);
                        asm volatile("red.relaxed.sys.global.add.u32 [%0], 1;"
                                     :: "l"(remote_arrival) : "memory");
                    }
                }
                SM90_MOE_PROF_DISP_SCAT_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps,
                                       tile_m_idx / BLOCK_M, tile_n_blk_idx);
            }
        }
    };

    // One HBM scatter-queue row: stage -> remote combine buffer, then chunk accounting.
    const auto hbm_queue_process_entry = [&](const uint32_t queue_idx) {
        if constexpr (kHbmScatQueueActive) {
            constexpr uint32_t kHiddenVecs = (kHidden * sizeof(nv_bfloat16)) / sizeof(uint4);
            const auto* const stage_bytes = hbm_stage_base;
            const layout::nv_moe::ScatterQueueDesc desc = hbm_queue_desc[queue_idx];
            SM90_MOE_PROF_DISP_SCAT_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx,
                                     kNumDispatchWarps, desc.token / BLOCK_M,
                                     desc.topk);
            const uint64_t stage_off =
                static_cast<uint64_t>(desc.reserved) * kHidden * sizeof(nv_bfloat16);
            const auto* src_vec = reinterpret_cast<const uint4*>(stage_bytes + stage_off);
            const auto dst_token =
                combine_token_buffer.get_rank_buffer(desc.topk)
                    .get_data_buffer(desc.token);
            auto* dst_vec = reinterpret_cast<uint4*>(
                sym_buffer.map(dst_token.get_base_ptr(), desc.dst_rank));
            #pragma unroll 4
            for (uint32_t v = lane_idx; v < kHiddenVecs; v += 32u) {
                dst_vec[v] = src_vec[v];
            }
            __syncwarp();
            if (lane_idx == 0u) {
                hbm_queue_ready[queue_idx] = 0u;
                if constexpr (kCombineSyncChunkActive) {
                    const uint32_t chunk_id = desc.token / kCombineSyncChunk;
                    // Flush this warp's NVLink stores to system visibility before
                    // incrementing the cheap local L2 chunk counter.
                    ptx::fence_acq_rel_sys();
                    auto* sent_ptr = workspace.get_combine_chunk_sent_ptr(desc.dst_rank, chunk_id);
                    const uint32_t prev_sent = ptx::atomic_add_acq_rel_gpu(sent_ptr, 1u);
                    auto* exp_ptr = workspace.get_combine_chunk_expected_ptr(desc.dst_rank, chunk_id);
                    const uint32_t expected = *exp_ptr;
                    if (prev_sent + 1u == expected) {
                        *sent_ptr = 0u;
                        *exp_ptr = 0u;
                        auto* remote_ready = sym_buffer.map(
                            workspace.get_combine_chunk_ready_ptr(chunk_id), desc.dst_rank);
                        asm volatile("red.release.sys.global.add.u32 [%0], 1;"
                                     :: "l"(remote_ready) : "memory");
                    }
                }
                ptx::red_add_rel(hbm_queue_completed, 1u);
            }
            SM90_MOE_PROF_DISP_SCAT_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx,
                                   kNumDispatchWarps, desc.token / BLOCK_M,
                                   desc.topk);
        }
    };

    // Non-blocking HBM queue claim (warp-uniform result): a queue index, kQueueNone
    // when nothing is claimable right now, or kQueueDrained once every epilogue has
    // published and the queue is empty.
    constexpr uint32_t kQueueNone = 0xffffffffu, kQueueDrained = 0xfffffffeu;
    const auto hbm_queue_try_claim = [&]() -> uint32_t {
        uint32_t result = kQueueNone;
        if constexpr (kHbmScatQueueActive) {
            if (lane_idx == 0u) {
                const uint32_t head = ptx::ld_acq(hbm_queue_head);
                uint32_t tail = ptx::ld_acq(hbm_queue_tail);
                if (head < tail) {
                    if (atomicCAS(hbm_queue_head, head, head + 1u) == head) {
                        while (ptx::ld_acq(hbm_queue_ready + head) == 0u) {
                            __nanosleep(50);
                        }
                        result = head;
                    }
                } else if (ptx::ld_acq(hbm_epilogue_done) >= kNumSMs) {
                    tail = ptx::ld_acq(hbm_queue_tail);
                    if (head >= tail)
                        result = kQueueDrained;
                }
            }
            result = __shfl_sync(0xffffffffu, result, 0);
        }
        return result;
    };

    // ---- Chunked stream Combine Reduce, shared by the epilogue warps and the ----
    // ---- WEAVE_REDUCE_WARPS dedicated streaming Reduce warps                  ----
    // Global participant ids: epilogue warps [0, kNumSMs * kNumEpilogueWarps), reduce
    // warps after them.  Every (token, sub-chunk) item of a ready chunk is reduced by
    // exactly one participant (static stride kTotalStreamWarps), zero SMEM.
    const auto stream_combine_mask = [&](const uint32_t& token_idx) -> uint32_t {
        const int stored_topk_slot_idx = lane_idx < kNumTopk ?
            static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
        uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);
        if constexpr (kDedupScatActive) {
            bool keep_slot = false;
            if (stored_topk_slot_idx >= 0) {
                const uint32_t slot_dst_rank = static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank;
                const uint32_t peer_mask = __match_any_sync(total_mask, slot_dst_rank);
                const uint32_t leader_lane = static_cast<uint32_t>(__ffs(peer_mask) - 1);
                keep_slot = kHbmScatQueueActive
                    ? (lane_idx == leader_lane)
                    : ((slot_dst_rank == sym_buffer.rank_idx) or (lane_idx == leader_lane));
            }
            total_mask = __ballot_sync(0xffffffff, keep_slot);
        }
        return total_mask;
    };
    // stream_stride is the live participant count: kTotalStreamWarps when the
    // Tier-3 gate keeps the dedicated Reduce lanes, kNumSMs*kNumEpilogueWarps
    // when it gates them off (the epilogue warps then cover every item).  The
    // chunk granularity kStreamChunks stays compile-time so all participants
    // agree on the item space regardless of the runtime stride.
    const auto stream_reduce_token_range = [&](const uint32_t my_warp_gid,
                                               const uint32_t tok_lo, const uint32_t tok_hi,
                                               const uint32_t stream_stride) {
        if constexpr (kCombineSyncChunkActive) {
            constexpr uint32_t kElemsPerVector = 8u;
            constexpr uint32_t kNumBF16PairsPerVector = kElemsPerVector / 2u;
            constexpr uint32_t kFineChunks = kHidden / 256u;
            constexpr uint32_t kDualChunks = ((kHidden % 512u) == 0u) ? (kHidden / 512u) : kFineChunks;
            constexpr uint32_t kStreamChunks =
                ((kCombineSyncChunk * kFineChunks) <= kTotalStreamWarps) ? kFineChunks : kDualChunks;
            constexpr uint32_t kStreamInputBytes = kCombineInputHiddenBytes / kStreamChunks;
            constexpr uint32_t kStreamOutputBytes = kCombineOutputHiddenBytes / kStreamChunks;
            constexpr uint32_t kStreamVecsPerLane = (kHidden / kStreamChunks) / (32u * kElemsPerVector);
            static_assert(kStreamVecsPerLane <= 2u, "Chunked stream combine expects <= 2 uint4 per lane");
            const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
                const uint32_t range_tokens = tok_hi - tok_lo;
                const uint32_t total_items = range_tokens * kStreamChunks;
                uint32_t cached_token = 0xffffffffu;
                uint32_t cached_mask = 0u;
                for (uint32_t work_id = my_warp_gid; work_id < total_items; work_id += stream_stride) {
                    const uint32_t token_idx = tok_lo + (work_id / kStreamChunks);
                    const uint32_t chunk = work_id % kStreamChunks;
                    if (token_idx != cached_token) {
                        cached_token = token_idx;
                        cached_mask = stream_combine_mask(token_idx);
                    }
                    const uint32_t input_off = chunk * kStreamInputBytes;
                    const uint32_t output_off = chunk * kStreamOutputBytes;
                    uint32_t mask = cached_mask;
                    float2 reduced[kStreamVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t slot1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot1).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        uint4 v0[kStreamVecsPerLane], v1[kStreamVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l) {
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf1[l]);
                            }
                        }
                    }
                    if (mask) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const uint4 v0 = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l)
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                        }
                    }
                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l)
                                casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                }
        }
    };

    // ---- Mid-kernel streaming Combine on the comm_owned SMEM engine ---------
    // One item = (token, BLOCK_N hidden-column block) -- exactly the slice the
    // comm warps scatter.  An item is ready once every valid top-k row has landed
    // that column block (arrival >= popc(mask)); the per-token claim bitmask then
    // hands it to exactly one participant, so the mid-kernel Reduce warps, the
    // epilogue warps and the whole-CTA tail pass all walk the same static
    // partition without double-writing y.
    // Ownership: every participant (epilogue warp, Reduce warp, tail warp) uses
    // gid = sm_idx * kAllCombWarpsPerSM + warp_in_cta with the same stride
    // kStreamParticipants, in the middle and in the tail.  Each item therefore
    // has exactly ONE visitor warp for the whole launch; the claim bit only
    // stops that warp from redoing its own item, so it is set with a no-return
    // red.or (the word's other bits belong to other warps) and read back in
    // program order -- no contended atomic, no claim race.
    constexpr uint32_t kStreamPairsPerVec = 4u;   // 8 bf16 lanes per uint4
    const auto stream_smem_reduce_rows = [&](const uint32_t token_idx, const uint32_t chunk,
                                             const uint32_t mask) {
        if constexpr (kSmemStreamCombineActive) {
            constexpr uint32_t kPairsPerVec = kStreamPairsPerVec;
            // Rows in flight per round: the same 4 x uint4 per lane of memory
            // parallelism as the R=0 all-idle register Combine (2 rows x 2 vecs).
#ifdef WEAVE_STREAM_ROWS_IN_FLIGHT
            // Internal A/B hook: rows of loads in flight per round (register
            // pressure of the whole-CTA tail on the 32-register frontend warps).
            constexpr uint32_t kRowsInFlight = static_cast<uint32_t>(WEAVE_STREAM_ROWS_IN_FLIGHT);
            DG_STATIC_ASSERT(kRowsInFlight >= 1u and kRowsInFlight <= 8u, "WEAVE_STREAM_ROWS_IN_FLIGHT must be 1..8");
#else
            constexpr uint32_t kRowsInFlight = kStreamVecsPerLane == 1u ? 4u : 2u;
#endif
            constexpr uint32_t kSubChunkInputBytes = kStreamItemCols * kCombineElementBytes;
            constexpr uint32_t kSubChunkOutputBytes = kStreamItemCols * sizeof(nv_bfloat16);
            const uint32_t input_off = chunk * kSubChunkInputBytes;
            const uint32_t output_off = chunk * kSubChunkOutputBytes;
            float2 reduced[kStreamVecsPerLane * kPairsPerVec] = {};
            uint32_t m = mask;
            #pragma unroll 1
            while (m) {
                uint4 v[kRowsInFlight][kStreamVecsPerLane];
                bool valid[kRowsInFlight];
                #pragma unroll
                for (uint32_t i = 0; i < kRowsInFlight; ++i) {
                    valid[i] = m != 0u;
                    if (valid[i]) {
                        const uint32_t slot = static_cast<uint32_t>(__ffs(m) - 1);
                        m &= (m - 1u);
                        const auto* src = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v[i][j] = ptx::ld_evict_first(src + j * 32u + lane_idx);
                    }
                }
                // Ascending slot order, one row at a time per element: the same
                // FP32 summation order as the single-row form.
                #pragma unroll
                for (uint32_t i = 0; i < kRowsInFlight; ++i) {
                    if (valid[i]) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const auto* bf = reinterpret_cast<const nv_bfloat162*>(&v[i][j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kPairsPerVec; ++l)
                                ptx::accumulate(reduced[j * kPairsPerVec + l], bf[l]);
                        }
                    }
                }
            }
            auto* dst_y = math::advance_ptr<uint8_t>(
                y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
            if ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
                #pragma unroll
                for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                    uint4 casted;
                    auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kPairsPerVec; ++l)
                        casted_bf16[l] = __float22bfloat162_rn(reduced[j * kPairsPerVec + l]);
                    *reinterpret_cast<uint4*>(dst_y + (j * 32u + lane_idx) * 16u) = casted;
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                    auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y + (j * 32u + lane_idx) * 16u);
                    #pragma unroll
                    for (uint32_t l = 0; l < kPairsPerVec; ++l) {
                        const float2 r_pair = reduced[j * kPairsPerVec + l];
                        dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                        dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                    }
                }
            }
        }
    };

    // Work item -> (token, column block).  Default: token-major (v9).  With
    // COMBINE_SYNC_CHUNK = C > 0, tokens are grouped in C-token chunks and the
    // items of one chunk are column-major (all C tokens of column block 0, then
    // block 1, ...), so consecutive visitors poll the same L2 column block of a
    // token run, i.e. the order in which the scatter warps land them.  It is a
    // bijection on [0, num_tokens * kStreamSubChunks) (the last chunk may hold
    // fewer than C tokens), and the middle and the tail use the same map, so the
    // sole-visitor rule of the claim bits is unchanged.
    const auto stream_item_coords = [&](const uint32_t work_id, uint32_t& token_idx, uint32_t& chunk) {
        if constexpr (kStreamColMajor) {
            constexpr uint32_t kPer = kSmemCombChunk * kStreamSubChunks;
            const uint32_t c = work_id / kPer;
            const uint32_t r = work_id - c * kPer;
            const uint32_t tok_lo = c * kSmemCombChunk;
            const uint32_t ct = cute::min(kSmemCombChunk, num_tokens - tok_lo);
            chunk = r / ct;
            token_idx = tok_lo + (r - chunk * ct);
        } else {
            token_idx = work_id / kStreamSubChunks;
            chunk = work_id % kStreamSubChunks;
        }
    };

    // Middle-of-kernel step on one item: reduce it iff every valid top-k row
    // has landed its column block (arrival >= popc(mask)) and this visitor has
    // not reduced it yet.  Returns true iff it reduced the item.
    const auto stream_smem_try_item = [&](const uint32_t work_id) -> bool {
        if constexpr (kSmemStreamCombineActive and not kStreamMidOff) {
            uint32_t token_idx, chunk;
            stream_item_coords(work_id, token_idx, chunk);
            const uint32_t bit = 1u << chunk;
            // Repeated middle sweeps revisit the same items; an already
            // claimed one needs neither the top-k load nor the arrival poll.
            // Lane 0 issues the claim red.or below, so lane 0 reads it back
            // (program order) and broadcasts: the skip is warp-uniform.
            uint32_t claim_word = 0u;
            if (lane_idx == 0u)
                claim_word = ptx::ld_acq(stream_claim + token_idx);
            if (__shfl_sync(0xffffffffu, claim_word, 0) & bit)
                return false;
            const uint32_t mask = stream_combine_mask(token_idx);
            const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
            auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
            uint32_t ready = 0u;
            if (lane_idx == 0u)
                ready = (ptx::ld_acq_sys(arrival_ptr) >= expected) ? 1u : 0u;
            ready = __shfl_sync(0xffffffffu, ready, 0);
            if (not ready)
                return false;
            if (lane_idx == 0u)
                atomicOr(stream_claim + token_idx, bit);   // sole visitor: no-return red.or
            stream_smem_reduce_rows(token_idx, chunk, mask);
            return true;
        }
        return false;
    };

    // v11 gap-Reduce form of the step above: the comm warps (W0/W1) are not tied
    // to their own 2-of-20 sole-visitor share of the item space.  They walk the
    // global gap partition (all kNumSMs * kNumReduceWarps gap warps, any owner's
    // items) and claim with a returning atom.or, so two gap warps never reduce the
    // same item.  The item's static owner (epilogue mid sweep / whole-CTA tail)
    // skips it once the claim bit is visible; if the owner raced past the claim
    // word before the bit landed, both visitors write bit-identical BF16 (all
    // top-k rows had landed and the FP32 summation order is fixed), so a race
    // only costs a redundant reduce, never a wrong value.
    const auto stream_smem_try_item_any = [&](const uint32_t work_id) -> bool {
        if constexpr (kSmemStreamCombineActive and not kStreamMidOff) {
            uint32_t token_idx, chunk;
            stream_item_coords(work_id, token_idx, chunk);
            const uint32_t bit = 1u << chunk;
            uint32_t claim_word = 0u;
            if (lane_idx == 0u)
                claim_word = ptx::ld_acq(stream_claim + token_idx);
            if (__shfl_sync(0xffffffffu, claim_word, 0) & bit)
                return false;
            const uint32_t mask = stream_combine_mask(token_idx);
            const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
            auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
            uint32_t won = 0u;
            if (lane_idx == 0u and ptx::ld_acq_sys(arrival_ptr) >= expected)
                won = ((atomicOr(stream_claim + token_idx, bit) & bit) == 0u) ? 1u : 0u;
            if (__shfl_sync(0xffffffffu, won, 0) == 0u)
                return false;
            stream_smem_reduce_rows(token_idx, chunk, mask);
            return true;
        }
        return false;
    };
    constexpr uint32_t kGapReduceParticipants = kNumSMs * (kNumReduceWarps > 0u ? kNumReduceWarps : 1u);
    const uint32_t gap_reduce_gid = sm_idx * kNumReduceWarps +
        ((warp_idx >= kNumDispatchWarps - kNumReduceWarps) ? (warp_idx - (kNumDispatchWarps - kNumReduceWarps)) : 0u);

    // One full middle sweep over this visitor's items (epilogue warps, and the
    // Reduce warps' rank-skew loop).
    const auto stream_smem_reduce_items = [&](const uint32_t my_gid, const uint32_t stride) {
        if constexpr (kSmemStreamCombineActive) {
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            for (uint32_t work_id = my_gid; work_id < total_items; work_id += stride)
                stream_smem_try_item(work_id);
        }
    };

    // Ready-gated whole-CTA tail Combine (zero grid_sync, zero before-combine
    // NVLink barrier).  Every CTA warp (Dispatch, TMA-A/B, idle frontend, all
    // Math WGs) owns the static partition work_id = gid + k * kStreamParticipants
    // of the (token, item) space and reduces an item as soon as ALL of its
    // top-k rows have landed: the peers' scatter warps publish, per (warp, tile),
    // fence.acq_rel.sys + red.relaxed.sys.add on arrival[token, item] of the
    // token's home rank, and this warp acquires it with ld.acquire.sys
    // (arrival >= popc(topk mask) * kStreamTilesPerItem).  An SM that finishes
    // its last GEMM2 + Scatter tile early starts reducing ready items while the
    // straggler SMs / ranks are still scattering.
    //   Pass 1 visits the warp's items in order without blocking and records the
    //   not-yet-ready ones in a per-lane pending bitmask (item k -> lane k % 32,
    //   bit k / 32; items k >= 1024 are waited for in place); later passes
    //   revisit only pending items, sleeping briefly when a pass made no progress.
    //   Sole consumer (WEAVE_REDUCE_WARPS == 0): this warp is the only reader of
    //   arrival[item], and all `expected` red.adds of this launch have been
    //   acquired when it sees arrival >= expected, so it resets the word to 0
    //   right there: no end-of-kernel arrival clean (and no grid sync for it).
    //   The next launch's red.adds are ordered after this store by the
    //   end-of-kernel after-workspace-clean NVLink barrier (release on every rank).
    //   With WEAVE_REDUCE_WARPS > 0 the mid-kernel streaming Reduce may already
    //   have claimed an item (claim bit) and the end-of-kernel clean resets the
    //   arrival/claim words, so the tail only skips claimed items.
    const auto run_stream_smem_tail_combine = [&](const uint32_t warp_in_cta) {
        if constexpr (kSmemStreamCombineActive) {
            constexpr bool kSoleConsumer = (kNumReduceWarps == 0u);
            constexpr uint32_t kMaxPendingItems = 32u * 32u;
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            const uint32_t gid = sm_idx * kAllCombWarpsPerSM + warp_in_cta;
            const auto t_start = clock64();
            // Returns true (warp-uniform) iff the item is done (reduced or claimed).
            const auto ready_item = [&](const uint32_t work_id, const bool blocking) -> bool {
                uint32_t token_idx, chunk;
                stream_item_coords(work_id, token_idx, chunk);
                if constexpr (not kSoleConsumer) {
                    // Lane 0 issued this visitor's red.or claims, so its own load
                    // sees them in program order; the shfl makes the skip uniform.
                    uint32_t claim_word = 0u;
                    if (lane_idx == 0u)
                        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                     : "=r"(claim_word) : "l"(stream_claim + token_idx) : "memory");
                    claim_word = __shfl_sync(0xffffffffu, claim_word, 0);
                    if (claim_word & (1u << chunk))
                        return true;
                }
                const uint32_t mask = stream_combine_mask(token_idx);
                const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
                auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
                uint32_t ready = 1u;
                if (lane_idx == 0u and expected > 0u) {
                    uint32_t seen = ptx::ld_acq_sys(arrival_ptr);
                    while (blocking and seen < expected) {
                        __nanosleep(40);
                        if (clock64() - t_start >= comm::kNumTimeoutCycles)
                            asm volatile("trap;");
                        seen = ptx::ld_acq_sys(arrival_ptr);
                    }
                    ready = seen >= expected ? 1u : 0u;
                    if constexpr (kSoleConsumer) {
                        if (ready)
                            *arrival_ptr = 0u;
                    }
                }
                if (__shfl_sync(0xffffffffu, ready, 0) == 0u)
                    return false;
                stream_smem_reduce_rows(token_idx, chunk, mask);
                return true;
            };
            uint32_t pending = 0u;   // per lane: bit b <-> item k = 32 * b + lane
            uint32_t k = 0u;
            for (uint32_t work_id = gid; work_id < total_items; work_id += kStreamParticipants, ++ k) {
                const bool done = ready_item(work_id, k >= kMaxPendingItems);
                if (not done and lane_idx == (k & 31u))
                    pending |= 1u << (k >> 5);
            }
            while (__any_sync(0xffffffffu, pending != 0u)) {
                bool progress = false;
                #pragma unroll 1
                for (uint32_t b = 0u; b < 32u; ++ b) {
                    uint32_t lanes = __ballot_sync(0xffffffffu, (pending >> b) & 1u);
                    while (lanes != 0u) {
                        const uint32_t l = static_cast<uint32_t>(__ffs(lanes) - 1);
                        lanes &= lanes - 1u;
                        if (ready_item(gid + (32u * b + l) * kStreamParticipants, false)) {
                            progress = true;
                            if (lane_idx == l)
                                pending &= ~(1u << b);
                        }
                    }
                }
                if (not progress) {
                    __nanosleep(64);
                    if (lane_idx == 0u and clock64() - t_start >= comm::kNumTimeoutCycles)
                        asm volatile("trap;");
                }
            }
        }
    };

    // WEAVE_REDUCE_WARPS: the last kNumReduceWarps dispatch warps leave Pull and
    // stream-reduce ready combine chunks during Middle, cooperatively draining the
    // HBM scatter queue (scatter SMs only) so no chunk can starve its senders.
    const auto run_stream_reduce_warp = [&](const uint32_t disp_warp_idx) {
        if constexpr (kSmemStreamCombineActive) {
            // Middle pass on the SMEM engine: claim whatever is already ready and
            // skip the rest (the tail owns the leftovers).  The sweep keeps running
            // through the rank-skew window -- after this CTA's own scatter has
            // terminated (scat_meta.w == 1) while the peers are still landing
            // their top-k rows -- and only stops once the epilogue has entered the
            // tail (scat_meta.w == 2); the whole-CTA ready-gated tail then finishes
            // the rest, waiting per item on its arrival counter.
            // Stopping at the local terminate (the previous rule) left exactly the
            // skew window, where the data keeps arriving, without any Reduce
            // progress.  Dedicated Reduce warps are not part of the post-terminate
            // Dispatch<->Epilogue rendezvous (kScatHandoffSyncThreads); gap-Reduce
            // warps (kStreamGapReduce) enter this loop only AFTER it.  Either way,
            // waiting on the epilogue here cannot wedge it.  w is re-checked after
            // every item so the tail rendezvous is not held by a whole sweep.
            // The exit decision is warp-uniform: a 128-bit ld.shared.v4 has no
            // single-copy-atomicity guarantee against the epilogue's st.shared.v4,
            // so lanes could otherwise split on w and the full-mask ballot /
            // match / shfl inside the sweep would run with a partial warp.  The
            // loop must also only exit at w >= 2: these warps next arrive at the
            // post-tail Dispatch<->Epilogue rendezvous (barrier 1), which must not
            // overlap the still-pending post-terminate instance.
            // v11: gap-Reduce warps keep walking the global gap partition (any
            // owner, contended claim); dedicated Reduce warps their own share.
            const uint32_t my_gid = kStreamGapReduce ? gap_reduce_gid
                                                     : (sm_idx * kAllCombWarpsPerSM + disp_warp_idx);
            constexpr uint32_t kMyStride = kStreamGapReduce ? kGapReduceParticipants : kStreamParticipants;
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            uint32_t work_id = my_gid;
            while (true) {
                const uint32_t meta_w = __shfl_sync(0xffffffffu, ptx::ld_shared(scat_meta_ptr).w, 0);
                if (meta_w >= 2u)
                    break;
                if (work_id >= total_items) {
                    work_id = my_gid;
                    __nanosleep(200);
                    continue;
                }
                if constexpr (kStreamGapReduce)
                    stream_smem_try_item_any(work_id);
                else
                    stream_smem_try_item(work_id);
                work_id += kMyStride;
            }
        } else if constexpr (kNumReduceWarps > 0u) {
            const uint32_t reduce_gid = kNumSMs * kNumEpilogueWarps + sm_idx * kNumReduceWarps +
                (disp_warp_idx - (kNumDispatchWarps - kNumReduceWarps));
            bool drain_done = not ScatterSmPol::is_active(sm_idx);
            const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
            const auto drain_step = [&]() -> bool {
                if (drain_done) return false;
                const uint32_t q = hbm_queue_try_claim();
                if (q == kQueueDrained) { drain_done = true; return false; }
                if (q == kQueueNone) return false;
                hbm_queue_process_entry(q);
                return true;
            };
            for (uint32_t c_base = 0u; c_base < num_chunks; c_base += 64u) {
                const uint32_t n_batch = cute::min(64u, num_chunks - c_base);
                uint64_t pending = (n_batch == 64u) ? ~0ull : ((1ull << n_batch) - 1ull);
                while (pending != 0ull) {
                    bool progressed = drain_step();
                    uint64_t scan = pending;
                    while (scan != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan)) - 1);
                        scan &= (scan - 1ull);
                        const uint32_t c = c_base + bit;
                        uint32_t is_ready = 0u;
                        if (lane_idx == 0u) {
                            uint32_t cur = 0u;
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                         : "=r"(cur)
                                         : "l"(workspace.get_combine_chunk_ready_ptr(c))
                                         : "memory");
                            const uint32_t tgt = *workspace.get_combine_chunk_target_ptr(c);
                            is_ready = (cur >= tgt) ? 1u : 0u;
                        }
                        is_ready = __shfl_sync(0xffffffffu, is_ready, 0);
                        if (is_ready) {
                            pending &= ~(1ull << bit);
                            progressed = true;
                            const uint32_t tok_lo = c * kCombineSyncChunk;
                            const uint32_t tok_hi = cute::min(tok_lo + kCombineSyncChunk, num_tokens);
                            stream_reduce_token_range(reduce_gid, tok_lo, tok_hi, kTotalStreamWarps);
                        }
                    }
                    if (not progressed) {
                        __nanosleep(200);
                    }
                }
            }
            while (not drain_done) {
                if (not drain_step())
                    __nanosleep(200);
            }
        }
    };

    const auto run_hbm_scatter_queue_drain = [&]() {
        if constexpr (kHbmScatQueueActive) {
            const bool is_scatter_sm = ScatterSmPol::is_active(sm_idx);
            if (not is_scatter_sm or warp_idx >= kNumScatWarps) {
                // Quiet dispatch warps: Pull is complete; do not touch L2/NVLink.
                if constexpr (not kCombineSyncChunkActive) {
                    while (ptx::ld_acq(hbm_epilogue_done) < kNumSMs) {
                        __nanosleep(2000);
                    }
                }
                return;
            }

            while (true) {
                uint32_t queue_idx = 0xffffffffu;
                if (lane_idx == 0u) {
                    while (true) {
                        const uint32_t head = ptx::ld_acq(hbm_queue_head);
                        uint32_t tail = ptx::ld_acq(hbm_queue_tail);
                        if (head >= tail) {
                            if (ptx::ld_acq(hbm_epilogue_done) >= kNumSMs) {
                                // Acquire the producer epoch before re-reading the
                                // tail; otherwise a stale tail read could make the
                                // drainer exit with rows still queued.
                                tail = ptx::ld_acq(hbm_queue_tail);
                                if (head >= tail) {
                                    break;
                                }
                            } else {
                                __nanosleep(200);
                                continue;
                            }
                        }
                        if (atomicCAS(hbm_queue_head, head, head + 1u) == head) {
                            queue_idx = head;
                            break;
                        }
                    }
                    if (queue_idx != 0xffffffffu) {
                        while (ptx::ld_acq(hbm_queue_ready + queue_idx) == 0u) {
                            __nanosleep(50);
                        }
                    }
                }
                queue_idx = __shfl_sync(0xffffffffu, queue_idx, 0);
                if (queue_idx == 0xffffffffu) {
                    break;
                }

                hbm_queue_process_entry(queue_idx);
            }
            // Order every peer-memory store before CTA/NVLink barriers that release combine.
            if constexpr (not kCombineSyncChunkActive) {
                ptx::fence_acq_rel_sys();
            }
        }
    };

    const auto run_all_idle_reg_combine = [&](const uint32_t& comb_warp_global_id,
                                              const uint32_t& comb_warp_global_stride) {
        if constexpr (kWeaveSm90AllIdleCombActive) {
            auto run_chunked = [&]<uint32_t kRunChunks>() {
                constexpr uint32_t kElemsPerVector = 8u;
                constexpr uint32_t kNumBF16PairsPerVector = 4u;
                constexpr uint32_t kRunChunkElems = kHidden / kRunChunks;
                constexpr uint32_t kRunInputBytes = kCombineInputHiddenBytes / kRunChunks;
                constexpr uint32_t kRunOutputBytes = kCombineOutputHiddenBytes / kRunChunks;
                constexpr uint32_t kRunVecsPerLane = kRunChunkElems / (32u * kElemsPerVector);
                static_assert(kRunVecsPerLane <= 2u, "All-idle register combine expects <= 2 uint4 per lane");
                const uint32_t total_items = num_tokens * kRunChunks;
                const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
                uint32_t cached_token = 0xffffffffu;
                uint32_t cached_mask = 0u;
                for (uint32_t work_id = comb_warp_global_id;
                     work_id < total_items;
                     work_id += comb_warp_global_stride) {
                    const uint32_t token_idx = work_id / kRunChunks;
                    const uint32_t chunk = work_id - token_idx * kRunChunks;
                    if (token_idx != cached_token) {
                        cached_token = token_idx;
                        const int stored_slot = lane_idx < kNumTopk
                            ? static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() +
                                                     token_idx * kNumTopk + lane_idx))
                            : -1;
                        cached_mask = __ballot_sync(0xffffffff, stored_slot >= 0);
                    }
                    const uint32_t input_off = chunk * kRunInputBytes;
                    const uint32_t output_off = chunk * kRunOutputBytes;
                    uint32_t mask = cached_mask;
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t s0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t s1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(s0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(s1).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        uint4 v0[kRunVecsPerLane], v1[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l) {
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf1[l]);
                            }
                        }
                    }
                    if (mask) {
                        const uint32_t s0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(s0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const uint4 v0 = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                        }
                    }
                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                }
            };
            constexpr uint32_t kFineChunks = kHidden / 256u;
            constexpr uint32_t kDualChunks = kHidden / 512u;
            if (num_tokens * kFineChunks <= comb_warp_global_stride) {
                run_chunked.template operator()<kFineChunks>();
            } else {
                run_chunked.template operator()<kDualChunks>();
            }
        }
    };

    // ROLE 1: DISPATCH WARPS
    if constexpr (kRoleMode <= 1) {
    if (warp_idx < kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        SM90_MOE_PROF_DISP_OPEN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);

        if constexpr (MegaMoEPhase::runs_linear2 and not MegaMoEPhase::runs_linear1) {
            SM90_MOE_PROF_SPLIT_L2_PROLOGUE_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            if constexpr (kScatDispActive) {
                if constexpr (kWeaveSm90UseExpertCache) {
                    populate_smem_expert_cache();
                    ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
                } else {
                    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                }
                SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
                run_dispatch_l2_scatter_loop([]() { return false; });
                if constexpr (kWeaveSm90UseExpertCache) {
                    load_scheduler_from_expert_cache();
                } else {
                    scheduler.fetch_expert_recv_count();
                }
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            } else {
                if constexpr (kWeaveSm90UseExpertCache) {
                    populate_smem_expert_cache();
                    ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
                    if constexpr (not kWeaveSm90FastClean) {
                        load_scheduler_from_expert_cache();
                    }
                } else {
                    scheduler.fetch_expert_recv_count();
                    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                }
                SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            }
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            SM90_MOE_PROF_DISP_CLEANUP_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, true);
            cleanup_workspace();
            SM90_MOE_PROF_DISP_CLEANUP_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumDispatchThreads,
                kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                true, false);
            SM90_MOE_PROF_DISP_BAR3_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
            return;
        }
        SM90_MOE_PROF_NOTIFY_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx);

        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const uint32_t active_disp_sms = kWeaveSm90CompactNotify
            ? cute::min(kNumSMs, cute::max(1u, math::ceil_div(num_tokens, kNumDispatchWarps * kNumTokensPerWarp)))
            : kNumSMs;

        if (not kWeaveSm90CompactNotify or sm_idx < active_disp_sms) {
            // Count tokens per expert
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    const int expert_idx = static_cast<int>(
                        __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
                    if (expert_idx >= 0)
                        atomicAdd_block(smem_expert_count + expert_idx, 1);
                }
                __syncwarp();
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Stake out per-expert SM offsets via global atomic
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                if constexpr (kGridFreeNotify) {
                    // Low 32 bits: slot cursor.  The high 32 bits count the SMs
                    // that have FINISHED their remote sends (bumped below).
                    smem_expert_count[i] = atomicAdd(
                        reinterpret_cast<uint32_t*>(workspace.get_expert_send_count_ptr(i)),
                        smem_expert_count[i]);
                } else {
                    const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
                    smem_expert_count[i] = static_cast<uint32_t>(
                        ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
                }
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Write source token-topk indices (and optional pushed weights / dedup_scat metadata) to remote ranks
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                const bool in_range = (i + (lane_idx / kNumTopk) < num_tokens) and (lane_idx < kNumActivateLanes);
                const int expert_idx = in_range ? static_cast<int>(
                    __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx)) : -1;
                const bool valid_route = expert_idx >= 0;
                uint32_t active_mask = 0u;
                if constexpr (kWeaveSm90DedupScatReq) {
                    active_mask = __ballot_sync(0xffffffff, valid_route);
                }
                if (valid_route) {
                    const uint32_t token_topk_idx = i * kNumTopk + lane_idx;
                    const uint32_t dst_rank_idx = static_cast<uint32_t>(expert_idx) / kNumExpertsPerRank;
                    const auto dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
                    const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                        static_cast<uint32_t>(expert_idx) % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                    uint32_t packed_send = token_topk_idx;
                    if constexpr (kWeaveSm90DedupScatReq) {
                        const uint32_t group_id = lane_idx / kNumTopk;
                        const uint32_t peer_mask = __match_any_sync(active_mask, (group_id << 8) | dst_rank_idx);
                        const uint32_t dup_count = static_cast<uint32_t>(__popc(peer_mask));
                        const uint32_t leader_topk = static_cast<uint32_t>(__ffs(peer_mask) - 1) - group_id * kNumTopk;
                        packed_send = (dup_count << 26) | (leader_topk << 21) | token_topk_idx;
                        if constexpr (kCombineSyncChunkActive) {
                            const uint32_t my_topk_in_group = lane_idx - group_id * kNumTopk;
                            if (my_topk_in_group == leader_topk) {
                                const uint32_t chunk_id = (i + group_id) / kCombineSyncChunk;
                                ptx::atomic_add(
                                    workspace.get_combine_chunk_send_cnt_ptr(dst_rank_idx, chunk_id), 1u);
                            }
                        }
                    }
                    *sym_buffer.map(dst_ptr, dst_rank_idx) = packed_send;
                    if constexpr (kWeaveSm90FastPull) {
                        const uint32_t weight_bits = __float_as_uint(
                            __ldg(input_topk_weights_buffer.get_base_ptr<float>() + token_topk_idx));
                        *sym_buffer.map(dst_ptr + kNumMaxTokensPerRank, dst_rank_idx) = weight_bits;
                    }
                }
                __syncwarp();
            }

            if constexpr (kGridFreeNotify) {
                // Per-expert local SM completion counter (replaces the Notify
                // grid_sync + the before-dispatch-pull NVLink barrier).  After the
                // CTA bar.sync every dispatch thread fences its CTA's remote
                // packed_send / weight stores at sys scope (cumulative over the
                // bar.sync) and bumps the HIGH 32 bits of expert i's send word
                // with a gpu-scope release.  The SM that completes the count
                // (active_disp_sms) is the last local contributor of expert i: it
                // acquires, reads the final slot cursor (low 32 bits), writes the
                // per-(src rank, expert) count to the destination rank and
                // publishes (1 << 32) | count to the destination's per-expert sum
                // with red.release.sys.  The receiver waits until the high word
                // of its sum reaches kNumRanks (populate_smem_expert_cache).
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                ptx::fence_acq_rel_sys();
                #pragma unroll 1
                for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                    auto* const send_word = reinterpret_cast<uint32_t*>(workspace.get_expert_send_count_ptr(i));
                    const uint32_t prev_sms = ptx::atomic_add_rel(send_word + 1, 1u);
                    if (prev_sms + 1u == active_disp_sms) {
                        ptx::fence_acq_rel_sys();
                        const uint64_t local_cnt = ptx::ld_volatile(send_word);
                        const auto dst_rank_idx = i / kNumExpertsPerRank;
                        const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                        *sym_buffer.map(
                            workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                            dst_rank_idx) = local_cnt;
                        const uint64_t send_packet = (1ull << 32) | local_cnt;
                        auto* dst_sum_ptr = sym_buffer.map(
                            workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx);
                        asm volatile("red.release.sys.global.add.u64 [%0], %1;"
                                     :: "l"(dst_sum_ptr), "l"(send_packet) : "memory");
                    }
                }
            }
        }

        uint32_t active_d_warps = kNumDispatchWarps;
        uint32_t hetero_pull_start = sm_idx * kNumDispatchWarps + warp_idx;
        uint32_t hetero_pull_stride = kNumSMs * kNumDispatchWarps;
        uint32_t* hetero_cnt_ptr = nullptr;
        if constexpr (kWeaveSm90HeteroD8D4) {
            uint32_t hw_smid = sm_idx;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(hw_smid));
            const uint32_t norm_smid = (hw_smid < kNumSMs) ? hw_smid : (hw_smid % kNumSMs);
            if constexpr (kNumDispatchWarps == 6u) {
                if constexpr (kWeaveSm90DMaskMode == 1) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 6u : 2u;
                } else if constexpr (kWeaveSm90DMaskMode == 2) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 6u : 2u;
                } else if constexpr (kWeaveSm90DMaskMode == 3) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 6u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 4) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 6u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 5) {
                    active_d_warps = ((hw_smid & 3u) != 3u) ? 6u : 2u;
                }
            } else if constexpr (kNumDispatchWarps == 2u) {
                if constexpr (kWeaveSm90DMaskMode == 1) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 2) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 3) {
                    active_d_warps = ((hw_smid & 3u) == 0u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 4) {
                    active_d_warps = ((hw_smid & 3u) != 3u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 5) {
                    active_d_warps = (norm_smid >= (kNumSMs / 2u)) ? 2u : 0u;
                }
            } else {
                const bool is_d8_sm = (kWeaveSm90DMaskMode == 1) ? ((hw_smid & 1u) == 0u) : (norm_smid < (kNumSMs / 2u));
                active_d_warps = is_d8_sm ? 8u : 4u;
            }
            // Isolated slot in Workspace 128B header padding [48..51] --zero overlap with ring buffers!
            hetero_cnt_ptr = math::advance_ptr<uint32_t>(workspace.base, 48u);
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            if (warp_idx == 0 and lane_idx == 0) {
                const uint32_t w_base = (active_d_warps > 0u)
                    ? ptx::atomic_add_rel(hetero_cnt_ptr, active_d_warps)
                    : 0u;
                ptx::st_shared(smem_expert_count + 0, w_base);
            }
        }

        if constexpr (not kGridFreeNotify) {
        comm::grid_sync<
            kNumSMs, kDispatchGridSyncIndex,
            comm::BarrierTimeoutPolicy::TrapOnly>(
            workspace, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
        );

        if constexpr (kWeaveSm90HeteroD8D4) {
            if (warp_idx == 0 and lane_idx == 0) {
                ptx::st_shared(smem_expert_count + 1, ptx::ld_acq(hetero_cnt_ptr));
            }
        }

        if (sm_idx == 0) {
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const auto expert_status = *workspace.get_expert_send_count_ptr(i);
                const uint64_t local_cnt = expert_status & 0xffffffffull;
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = local_cnt;
                if constexpr (kWeaveSm90CompactNotify) {
                    const uint64_t send_packet = (static_cast<uint64_t>(kNumSMs) << 32) | local_cnt;
                    auto* dst_sum_ptr = sym_buffer.map(
                        workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx);
                    asm volatile("red.release.sys.global.add.u64 [%0], %1;" :: "l"(dst_sum_ptr), "l"(send_packet) : "memory");
                } else {
                    ptx::atomic_add_sys(
                        sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                        expert_status);
                }
            }
            if constexpr (kCombineSyncChunkActive) {
                const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
                for (uint32_t c = thread_idx; c < num_chunks; c += kNumDispatchThreads) {
                    uint32_t target_ranks = 0u;
                    for (uint32_t sr = 0u; sr < kNumRanks; ++sr) {
                        auto* send_ptr = workspace.get_combine_chunk_send_cnt_ptr(sr, c);
                        const uint32_t cnt = *send_ptr;
                        *send_ptr = 0u;
                        if (cnt > 0u) {
                            *sym_buffer.map(
                                workspace.get_combine_chunk_expected_ptr(sym_buffer.rank_idx, c),
                                sr) = cnt;
                            ++target_ranks;
                        }
                    }
                    *workspace.get_combine_chunk_target_ptr(c) = target_ranks;
                }
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        if constexpr (kWeaveSm90HeteroD8D4) {
            hetero_pull_start = ptx::ld_shared(smem_expert_count + 0) + warp_idx;
            hetero_pull_stride = ptx::ld_shared(smem_expert_count + 1);
        }

        SM90_MOE_PROF_BEFORE_BAR1(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
        comm::nvlink_barrier<
            kNumRanks, kNumSMs, kNumDispatchThreads,
            kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag,
            comm::BarrierTimeoutPolicy::TrapOnly>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            false, true);
        SM90_MOE_PROF_AFTER_BAR1(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
        } // not kGridFreeNotify

        // CTA 0 evaluates Eq.(1)-(3) on the live post-dispatch histogram and
        // publishes one decision.  Populate SMEM expert cache first so all 78 SMs
        // overlap their cache loads, compute m_out in parallel across warp 0, and
        // avoid single-thread serial scans over 512 global counters.
        if constexpr (kWeaveSm90UseExpertCache) {
            populate_smem_expert_cache();
        }
        if constexpr (kAllWarpHead) {
            // v10 asynchronous policy: publish the SMEM expert cache to the other
            // dispatch warps, then release TMA + Math+Epi at once.  Only SM 0 /
            // warp 0 evaluates the CTA-0 policy below; nobody waits for it here.
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        if constexpr (kNeedCta0Policy) {
            if (warp_idx == 0u and (not kAllWarpHead or sm_idx == 0u)) {
                const uint32_t weave_epoch = weave_epoch_base + 1u;
                if (sm_idx == 0u) {
                    uint32_t recv_total = 0u;
                    if constexpr (kWeaveSm90UseExpertCache) {
                        uint32_t recv_lane = 0u;
                        for (uint32_t e = lane_idx; e < kNumExpertsPerRank; e += 32u)
                            recv_lane += smem_expert_cache->recv_tokens[e];
                        recv_total = __reduce_add_sync(0xffffffffu, recv_lane);
                    }
                    if (lane_idx == 0u) {
                        if constexpr (kGridFreeNotify) {
                            auto* const entry_cnt = workspace.get_weave_entry_count_ptr();
                            const auto t_wait = clock64();
                            while (ptx::ld_acq(entry_cnt) < kNumSMs) {
                                if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                    asm volatile("trap;");
                            }
                            *entry_cnt = 0u;
                        }
                        const weave::WorkloadSpec wl{
                            kNumExpertsPerRank,
                            static_cast<uint32_t>(kHidden),
                            static_cast<uint32_t>(kIntermediateHidden)};
                        const weave::WeaveKnobs knobs = weave::default_weave_knobs(
                            weave::HardwareArch::H20_SM90, weave::PrecisionMode::FP8xFP8);
                        const weave::MeasuredProfile prof = weave::get_measured_profile(
                            kNumSMs, BLOCK_M, kNumDispatchWarps);
                        if constexpr (kWeaveSm90UseExpertCache) {
                            (void)weave::cta0_select_and_publish(
                                weave_control, weave::HardwareArch::H20_SM90, prof, wl, knobs,
                                smem_expert_cache->recv_tokens, recv_total, weave_epoch);
                        } else {
                            (void)weave::cta0_select_from_packed_hist(
                                weave_control, weave::HardwareArch::H20_SM90, prof, wl, knobs,
                                workspace.get_expert_recv_count_sum_ptr(), 0u, weave_epoch);
                        }
                    }
                } else if (lane_idx == 0u) {
                    (void)weave::wait_policy_epoch(weave_control, weave_epoch);
                }
            }
            if constexpr (not kAllWarpHead) {
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            }
        }

        if constexpr (kWeaveSm90HeteroD8D4) {
            if (sm_idx == 0 and warp_idx == 0 and lane_idx == 0) {
                *hetero_cnt_ptr = 0u;
            }
        }

        // Sync with TMA & epilogue warps before pulling tokens (the v10
        // all-warp head already released them right after the expert cache).
        if constexpr (not kAllWarpHead) {
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }

        if constexpr (kWeaveSm90HeteroD8D4 and not MegaMoEPhase::is_fused) {
            if (warp_idx >= active_d_warps) {
                SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                return;
            }
        }

        // Token / SF pull loop
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = dispatch_barriers[warp_idx];

        if constexpr (kWeaveSm90UseExpertCache) {
            load_scheduler_from_expert_cache();
        } else {
            scheduler.fetch_expert_recv_count();
        }

        WeaveSm90DedupDeferredEntry* my_dedup_fifo = smem_dedup_fifo_base + warp_idx * kDedupFifoCap;
        uint32_t fifo_head = 0u, fifo_tail = 0u, fifo_count = 0u;
        const auto copy_local_pool_token = [&](
            const uint32_t& dst_pool_idx, const uint32_t& src_pool_idx,
            const uint32_t& src_rank, const uint32_t& src_tok,
            const uint32_t& topk_meta, const uint32_t& w_bits,
            const uint32_t& m_blk_pool_idx) {
            const auto* src_vec = reinterpret_cast<const uint4*>(
                l1_token_buffer.get_data_buffer(src_pool_idx).get_base_ptr());
            auto* dst_vec = reinterpret_cast<uint4*>(
                l1_token_buffer.get_data_buffer(dst_pool_idx).get_base_ptr());
            #pragma unroll
            for (uint32_t v = lane_idx; v < kHidden / 16u; v += 32u) {
                dst_vec[v] = src_vec[v];
            }
            constexpr uint32_t kNumSFFloatsLocal = kHidden / 128u;
            auto* local_sf_ptr = l1_sf_buffer.get_base_ptr<float>();
            #pragma unroll
            for (uint32_t s = lane_idx; s < kNumSFFloatsLocal; s += 32u) {
                local_sf_ptr[s * kSFPoolStrideTokens + dst_pool_idx] =
                    local_sf_ptr[s * kSFPoolStrideTokens + src_pool_idx];
            }
            if (lane_idx == 0) {
                *l1_topk_weights_buffer.get_data_buffer(dst_pool_idx).get_base_ptr<float>() =
                    __uint_as_float(w_bits);
                *workspace.get_token_src_metadata_ptr(dst_pool_idx) =
                    {src_rank, src_tok, topk_meta};
            }
            __syncwarp();
            if (lane_idx == 0) {
                ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_blk_pool_idx), 1u);
            }
            __syncwarp();
        };
        const auto drain_one_dedup_fifo = [&](const bool& block_until_ready) -> bool {
            if (fifo_count == 0u) return false;
            const WeaveSm90DedupDeferredEntry ent = my_dedup_fifo[fifo_head];
            uint32_t* dptr = workspace.get_l1_empty_count_ptr(0) +
                             ent.src_rank_idx * kNumMaxTokensPerRank + ent.src_token_idx;
            uint32_t ready = 0u;
            if (lane_idx == 0) {
                if (block_until_ready) {
                    while ((ptx::ld_acq(dptr) & 0x80000000u) == 0u) {}
                    ready = 1u;
                } else {
                    ready = (ptx::ld_acq(dptr) & 0x80000000u) ? 1u : 0u;
                }
            }
            ready = __shfl_sync(0xffffffff, ready, 0);
            if (not ready) return false;
            copy_local_pool_token(
                ent.pool_token_idx, ent.leader_pool_idx,
                ent.src_rank_idx, ent.src_token_idx,
                ent.packed_topk_meta, ent.weight_bits, ent.m_block_pool_idx);
            fifo_head = (fifo_head + 1u) & (kDedupFifoCap - 1u);
            -- fifo_count;
            return true;
        };

        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int      current_expert_idx = -1;
        int      pull_exec_slot = -1;   // v10 kPullExecOrder: position in exec_expert[]
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // Consume the CTA-0 decision: all warps pull the first V_head tasks,
        // then only the selected N_c communication warps per SM remain active.
        // v10: under the all-warp head the decision is NOT read here (CTA 0 may
        // still be evaluating it); the pull keeps its compiled defaults and the
        // later consumers wait for the published epoch themselves.
        weave::PolicyDecision weave_policy{};
        if constexpr (not kAllWarpHead)
            weave_policy = weave::load_published_policy(weave_control);
        const bool weave_policy_ok = weave::policy_is_valid(weave_policy);
        uint32_t total_recv_tokens = 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < kNumExpertsPerRank; ++e) {
            total_recv_tokens += scheduler.get_num_tokens(e);
        }
        const uint32_t policy_comm_warps = weave_policy_ok
            ? weave::r_comm_units(weave_policy.selected_r_mask)
            : kNumDispatchWarps;
        const uint32_t active_pull_warps = policy_comm_warps == 0u ? 1u :
            (policy_comm_warps < active_d_warps ? policy_comm_warps : active_d_warps);
        const uint32_t selected_v_head = weave_policy_ok
            ? weave_policy.selected_v_head : 0u;
        const uint32_t head_pull_end = selected_v_head == 0u
            ? total_recv_tokens
            : (selected_v_head < total_recv_tokens ? selected_v_head : total_recv_tokens);

        constexpr bool kSm0StreamSchedActive = WEAVE_SM0_STREAM_SCHED != 0;
        const bool is_dispatch_pull_sm =
            kSm0StreamSchedActive ? (sm_idx != 0u) : DispatchSmPol::is_active(sm_idx);
        const uint32_t pull_sm_idx = kSm0StreamSchedActive
            ? (sm_idx == 0u ? kNumSMs : sm_idx - 1u)
            : DispatchSmPol::active_rank(sm_idx);
        const uint32_t pull_num_sms = kSm0StreamSchedActive
            ? (kNumSMs - 1u) : kDispatchActiveSms;
        uint32_t pull_token_start = kWeaveSm90HeteroD8D4
            ? hetero_pull_start
            : (pull_sm_idx * kNumDispatchWarps + warp_idx);
        if (not kWeaveSm90HeteroD8D4 and not is_dispatch_pull_sm) {
            pull_token_start = 0xffffffffu;
        }
        const uint32_t pull_token_stride = kWeaveSm90HeteroD8D4
            ? hetero_pull_stride
            : (pull_num_sms * kNumDispatchWarps);
        // v10 all-warp head: this dispatch warp first owns head slot L - 1 of the
        // global (warp, SM) slot space shared with the TMA / Math+Epi warps, then
        // the tail [head_end, total) on the ordinary dispatch-warp stride.
        // v13: compact (dispatch-active) slot space; non-dispatch SMs never pull
        // (warp_runs_pull below requires is_dispatch_pull_sm).
        const uint32_t awh_lin = head_warp_rank(warp_idx) * kDispatchActiveSms + pull_sm_idx;
        const uint32_t awh_head_end = cute::min(kHeadQuota, total_recv_tokens);
        const bool awh_in_head = kAllWarpHead and is_dispatch_pull_sm and
                                 awh_lin != 0u and (awh_lin - 1u) < awh_head_end;
        if constexpr (kAllWarpHead) {
            pull_token_start = awh_in_head
                ? (awh_lin - 1u)
                : (awh_head_end + pull_sm_idx * kNumDispatchWarps + warp_idx);
        }
        const bool warp_runs_pull =
            (not (kWeaveSm90HeteroD8D4 and MegaMoEPhase::is_fused) or warp_idx < active_d_warps) and
            (kWeaveSm90HeteroD8D4 or is_dispatch_pull_sm) and
            (pull_token_stride > 0u);
        if (warp_idx == 0u or warp_runs_pull) {
            SM90_MOE_PROF_BEFORE_PULL(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
        }
        if (warp_runs_pull) {
        constexpr uint32_t kHeadPullChunk = WEAVE_HEAD_PULL_CHUNK;
        const uint32_t effective_head_pull_end = kAllWarpHead ? awh_head_end : (kHeadPullChunk == 0u
            ? head_pull_end : cute::min(head_pull_end, kHeadPullChunk));
        // Two-phase V_head partition.  Head: tokens [0, V_head) are strided over all
        // kNumDispatchWarps warps of the pull SMs.  Tail: tokens [V_head, total) are
        // re-strided over only the first active_pull_warps (N_c) warps, so the helper
        // warps can leave without dropping the tokens of their old stride.
        const bool pull_two_phase = kAllWarpHead ? awh_in_head : ((not kWeaveSm90HeteroD8D4) and
            (active_pull_warps < kNumDispatchWarps) and (effective_head_pull_end < total_recv_tokens));
        bool pull_in_head = pull_two_phase;
        uint32_t cur_pull_stride = (kAllWarpHead and awh_in_head) ? kHeadSlots : pull_token_stride;
        for (uint32_t token_idx = pull_token_start; ; token_idx += cur_pull_stride) {
            if (pull_in_head and token_idx >= effective_head_pull_end) {
                pull_in_head = false;
                if (warp_idx >= active_pull_warps) break;
                token_idx = effective_head_pull_end + pull_sm_idx * active_pull_warps + warp_idx;
                cur_pull_stride = pull_num_sms * active_pull_warps;
            }
            if (kWeaveSm90HeteroD8D4 and token_idx >= effective_head_pull_end and warp_idx >= active_pull_warps) break;
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if constexpr (kPullExecOrder) {
                    if (++ pull_exec_slot >= static_cast<int>(kNumExpertsPerRank)) {
                        current_expert_idx = static_cast<int>(kNumExpertsPerRank);
                        break;
                    }
                    current_expert_idx = static_cast<int>(smem_expert_cache->exec_expert[pull_exec_slot]);
                } else {
                    if (++ current_expert_idx >= kNumExpertsPerRank)
                        break;
                }
                expert_pool_block_offset += (kPoolBlockM == BLOCK_M)
                    ? math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M)
                    : math::ceil_div(expert_end_idx - expert_start_idx, kPoolBlockM) * (kPoolBlockM / BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }
            if (current_expert_idx >= kNumExpertsPerRank)
                break;

            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    const uint32_t phys_r =
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
                        (j < kNumRanks) ? ((sym_buffer.rank_idx + j) % kNumRanks) : j;
#else
                        j;
#endif
                    if constexpr (kWeaveSm90CacheRankCounts) {
                        stored_rank_count[i] = j < kNumRanks ?
                            static_cast<uint32_t>(smem_expert_cache->get_rank_count(
                                static_cast<uint32_t>(current_expert_idx), phys_r)) : 0u;
                    } else {
                        stored_rank_count[i] = j < kNumRanks ?
                            static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(phys_r, current_expert_idx)) : 0;
                    }
                }
            }

            // Round-robin rank selection (identical to SM100)
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
                    current_rank_in_expert_idx = (sym_buffer.rank_idx + current_rank_in_expert_idx) % kNumRanks;
#endif
                    break;
                }
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            const auto* slot_meta_ptr = workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t raw_token_topk_idx = *slot_meta_ptr;
            const uint32_t src_token_topk_idx = kWeaveSm90DedupScatReq ? (raw_token_topk_idx & 0x1fffffu) : raw_token_topk_idx;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;
            const uint32_t packed_topk_meta = kWeaveSm90DedupScatReq
                ? (((raw_token_topk_idx >> 26) << 16) | (((raw_token_topk_idx >> 21) & 0x1fu) << 8) | src_topk_idx)
                : src_topk_idx;
            uint32_t pool_token_idx, m_block_pool_idx;
            if constexpr (kWeaveSm90AdaptBm) {
                const uint32_t cur_ebm = smem_expert_cache->expert_bm[current_expert_idx];
                const uint32_t cur_pool_base = smem_expert_cache->pool_block_offset[current_expert_idx];
                const uint32_t mb_in_exp = token_idx_in_expert / cur_ebm;
                const uint32_t in_mb = token_idx_in_expert - mb_in_exp * cur_ebm;
                m_block_pool_idx = cur_pool_base + mb_in_exp;
                pool_token_idx = m_block_pool_idx * BLOCK_M + in_mb;
            } else {
                pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
                m_block_pool_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;
            }
            constexpr uint32_t kNumSFFloats = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFFloats > 0 and kHidden % 128 == 0, "Invalid SF");

            if constexpr (kWeaveSm90FastPull) {
                const uint32_t pushed_weight_bits = *(slot_meta_ptr + kNumMaxTokensPerRank);
                auto* local_sf_ptr = l1_sf_buffer.get_base_ptr<float>();

                if (current_rank_in_expert_idx == sym_buffer.rank_idx) {
                    // Direct local-rank HBM/L2 vectorized copy (bypasses SMEM + 2x TMA + mbarrier)
                    const auto* src_vec = reinterpret_cast<const uint4*>(
                        input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr());
                    auto* dst_vec = reinterpret_cast<uint4*>(
                        l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
                    #pragma unroll
                    for (uint32_t v = lane_idx; v < kHidden / 16u; v += 32u) {
                        dst_vec[v] = src_vec[v];
                    }
                    const auto* local_in_sf = input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>();
                    #pragma unroll
                    for (uint32_t s = lane_idx; s < kNumSFFloats; s += 32u) {
                        local_sf_ptr[s * kSFPoolStrideTokens + pool_token_idx] = local_in_sf[s];
                    }
                    if (lane_idx == 0) {
                        *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() =
                            __uint_as_float(pushed_weight_bits);
                        *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                            {current_rank_in_expert_idx, src_token_idx, packed_topk_meta};
                    }
                    __syncwarp();
                    if (lane_idx == 0) {
                        ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
                    }
                    __syncwarp();
                } else {
                    uint32_t dedup_prev = 0u;
                    uint32_t* dedup_ptr = nullptr;
                    if constexpr (kWeaveSm90DedupDisp) {
                        dedup_ptr = workspace.get_l1_empty_count_ptr(0) +
                                    current_rank_in_expert_idx * kNumMaxTokensPerRank + src_token_idx;
                        if (lane_idx == 0) {
                            dedup_prev = atomicCAS(dedup_ptr, 0u, 0x40000000u | pool_token_idx);
                        }
                        dedup_prev = __shfl_sync(0xffffffff, dedup_prev, 0);
                    }

                    if (not kWeaveSm90DedupDisp or dedup_prev == 0u) {
                        // Unique remote token (or dedup leader): overlapped NVLink TMA + vectorized float4 SF
                        if constexpr (kRegPullBytes == 0u) {
                            if (cute::elect_one_sync()) {
                                ptx::tma_load_1d(
                                    pull_buffer.get_base_ptr(),
                                    sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                                   current_rank_in_expert_idx),
                                    pull_mbarrier, kHidden);
                                ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden);
                            }
                        } else {
                            // Zero-SMEM register-direct pull: each warp moves the token in
                            // kRegPullBytes chunks; every lane issues all kRegPullVecsPerLane
                            // NVLink loads of a chunk before its local pool stores.
                            const auto* src_vec = reinterpret_cast<const uint4*>(
                                sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                               current_rank_in_expert_idx));
                            auto* dst_vec = reinterpret_cast<uint4*>(
                                l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
                            #pragma unroll
                            for (uint32_t base_v = 0u; base_v < kRegPullTokenVecs; base_v += kRegPullChunkVecs) {
                                uint4 pull_regs[kRegPullVecsPerLane];
                                #pragma unroll
                                for (uint32_t r = 0u; r < kRegPullVecsPerLane; ++ r) {
                                    const uint32_t v = base_v + r * 32u + lane_idx;
                                    if (v < kRegPullTokenVecs)
                                        pull_regs[r] = __ldcg(src_vec + v);
                                }
                                #pragma unroll
                                for (uint32_t r = 0u; r < kRegPullVecsPerLane; ++ r) {
                                    const uint32_t v = base_v + r * 32u + lane_idx;
                                    if (v < kRegPullTokenVecs)
                                        dst_vec[v] = pull_regs[r];
                                }
                            }
                        }
                        const auto* remote_sf_ptr = sym_buffer.map(
                            input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(),
                            current_rank_in_expert_idx);
                        if constexpr (kNumSFFloats % 4u == 0u and kNumSFFloats / 4u <= 32u) {
                            if (lane_idx < kNumSFFloats / 4u) {
                                const float4 sf4 = ptx::ld_global(reinterpret_cast<const float4*>(remote_sf_ptr) + lane_idx);
                                const uint32_t base_s = lane_idx * 4u;
                                local_sf_ptr[(base_s + 0u) * kSFPoolStrideTokens + pool_token_idx] = sf4.x;
                                local_sf_ptr[(base_s + 1u) * kSFPoolStrideTokens + pool_token_idx] = sf4.y;
                                local_sf_ptr[(base_s + 2u) * kSFPoolStrideTokens + pool_token_idx] = sf4.z;
                                local_sf_ptr[(base_s + 3u) * kSFPoolStrideTokens + pool_token_idx] = sf4.w;
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFFloats, 32u); ++ i) {
                                const uint32_t j = i * 32 + lane_idx;
                                if (j < kNumSFFloats)
                                    local_sf_ptr[j * kSFPoolStrideTokens + pool_token_idx] = remote_sf_ptr[j];
                            }
                        }
                        if (lane_idx == 0) {
                            *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() =
                                __uint_as_float(pushed_weight_bits);
                            *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                                {current_rank_in_expert_idx, src_token_idx, packed_topk_meta};
                        }
                        __syncwarp();
                        if constexpr (kRegPullBytes == 0u) {
                            if (cute::elect_one_sync()) {
                                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                                ptx::tma_store_1d(
                                    l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(),
                                    pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());
                                cute::tma_store_arrive();
                                ptx::tma_store_wait<0>();
                                if constexpr (kWeaveSm90DedupDisp) {
                                    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                                 :: "l"(dedup_ptr), "r"(0x80000000u | pool_token_idx) : "memory");
                                }
                                ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
                            }
                        } else {
                            // The warp-synchronous generic stores above are ordered before
                            // lane 0's GPU-scope release (same contract as the local-rank copy);
                            // the GEMM producer issues fence.proxy.async before its TMA reads.
                            if (lane_idx == 0) {
                                if constexpr (kWeaveSm90DedupDisp) {
                                    asm volatile("st.release.gpu.global.u32 [%0], %1;"
                                                 :: "l"(dedup_ptr), "r"(0x80000000u | pool_token_idx) : "memory");
                                }
                                ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
                            }
                        }
                        __syncwarp();
                    } else if ((dedup_prev & 0x80000000u) != 0u) {
                        // Leader already published token to local L1 pool -> copy from local L2!
                        if (lane_idx == 0) {
                            (void)ptx::ld_acq(dedup_ptr);
                        }
                        __syncwarp();
                        copy_local_pool_token(
                            pool_token_idx, dedup_prev & 0x3fffffffu,
                            current_rank_in_expert_idx, src_token_idx,
                            packed_topk_meta, pushed_weight_bits, m_block_pool_idx);
                    } else {
                        // Leader still in flight -> defer into circular SMEM FIFO so unique pulls continue!
                        if (fifo_count == kDedupFifoCap) {
                            drain_one_dedup_fifo(true);
                        }
                        if (lane_idx == 0) {
                            my_dedup_fifo[fifo_tail] = {
                                pool_token_idx,
                                dedup_prev & 0x3fffffffu,
                                current_rank_in_expert_idx,
                                src_token_idx,
                                packed_topk_meta,
                                pushed_weight_bits,
                                m_block_pool_idx,
                                0u
                            };
                        }
                        __syncwarp();
                        fifo_tail = (fifo_tail + 1u) & (kDedupFifoCap - 1u);
                        ++ fifo_count;
                    }
                    if constexpr (kWeaveSm90DedupDisp) {
                        drain_one_dedup_fifo(false);
                    }
                }
            } else {
                // TMA pull token data into SMEM (Official path)
                if (cute::elect_one_sync()) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(),
                        sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                       current_rank_in_expert_idx),
                        pull_mbarrier, kHidden);
                }
                __syncwarp();

                const auto remote_sf_ptr = sym_buffer.map(
                    input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(),
                    current_rank_in_expert_idx);
                const auto local_sf_ptr  = l1_sf_buffer.get_base_ptr<float>();
                #pragma unroll
                for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFFloats, 32u); ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    if (j < kNumSFFloats)
                        local_sf_ptr[j * kSFPoolStrideTokens + pool_token_idx] = remote_sf_ptr[j];
                }
                __syncwarp();

                if (cute::elect_one_sync()) {
                    const auto weight = *sym_buffer.map(
                        input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                        current_rank_in_expert_idx);
                    *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() = weight;

                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden);
                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

                    ptx::tma_store_1d(
                        l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(),
                        pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());

                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, packed_topk_meta};

                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                    ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1);
                }
                __syncwarp();
            }
        }

        if constexpr (kWeaveSm90DedupDisp) {
            while (fifo_count > 0u) {
                drain_one_dedup_fifo(true);
            }
        }
        SM90_MOE_PROF_AFTER_PULL(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps,
                            (MegaMoEPhase::is_fused and not kScatDispActive and not kWeaveSm90AllIdleCombActive));
        } else {
            if (warp_idx == 0u) {
                SM90_MOE_PROF_AFTER_PULL(MegaMoEPhase, sm_idx, 0u, lane_idx, 1u,
                                    (MegaMoEPhase::is_fused and not kScatDispActive and not kWeaveSm90AllIdleCombActive));
            }
        }

        if constexpr (MegaMoEPhase::is_fused) {
            if constexpr (kScatStagingInDispatch) {
                // The L2 scatter staging tile aliases THIS CTA's dispatch scratch
                // (expert-count words + every dispatch warp's pull send buffer).
                // The first scat_free_bar phase (the scatter warps' initial
                // arrive) is what lets this CTA's L2 epilogue write it, so every
                // dispatch warp of this CTA -- scatter or Reduce -- must have
                // drained its pull (each token ends with tma_store_wait<0>) first.
                // CTA-local named barrier over the dispatch warps only.
                DG_STATIC_ASSERT(not kWeaveSm90HeteroD8D4,
                                 "Hetero D8/D4 dispatch masks retire warps early; incompatible with the "
                                 "dispatch-scratch L2 staging");
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            }
            if constexpr (kNumReduceWarps > 0u) {
                // Tier-3 runtime gate: when CTA-0's live Eq.(1)-(3) verdict
                // disables the Reduce lanes, these warps skip the Middle
                // streaming reduce (and its HBM-queue drain help) and fall
                // through to the scatter barrier.  The scatter warps drain the
                // whole queue and the epilogue covers every reduce item with
                // the epi-only stride.  Invalid policy keeps the compiled pin.
                // The SMEM per-token protocol carries no HBM-queue assumption, so
                // it keeps the compiled warp pin instead of the Eq.(3) hbm gate.
                const bool weave_rw_policy_ok = kAllWarpHead
                    ? ((not kSmemStreamCombineActive) and await_policy_epoch()) : weave_policy_ok;
                const uint32_t weave_active_reduce_warps =
                    (kSmemStreamCombineActive or not weave_rw_policy_ok)
                        ? kNumReduceWarps
                        : weave::load_active_reduce_warps(weave_control);
                if (not kStreamGapReduce and warp_idx >= kNumDispatchWarps - kNumReduceWarps and
                    weave_active_reduce_warps > 0u) {
                    if constexpr (kSmemStreamCombineActive) {
                        SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                    run_stream_reduce_warp(warp_idx);
                    if constexpr (kSmemStreamCombineActive) {
                        SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                }
            }
            if constexpr (kScatDispActive) {
                if constexpr (kHbmScatQueueActive) {
                    // Throttled global HBM queue drainer.  Non-active SMs stay
                    // quiet and never issue NVLink stores.
                    run_hbm_scatter_queue_drain();
                } else {
                    // Strict comm_only SMEM handoff: Dispatch owns every remote store.
                    // Gap-Reduce warps walk their own item cursor (wrapping) one
                    // item per missed try_wait; nothing is reduced twice because
                    // every item keeps its single visitor (see stream_smem_try_item).
                    const uint32_t gap_gid = gap_reduce_gid;
                    uint32_t gap_cursor = gap_gid;
                    run_dispatch_l2_scatter_loop([&]() -> bool {
                        if constexpr (kStreamGapReduce) {
                            if (gap_cursor >= num_tokens * kStreamSubChunks) {
                                gap_cursor = gap_gid;
                                __nanosleep(128);
                                return false;
                            }
                            const bool reduced = stream_smem_try_item_any(gap_cursor);
                            gap_cursor += kGapReduceParticipants;
                            return reduced;
                        }
                        return false;
                    });
                }
                if constexpr (kWeaveSm90UseExpertCache) {
                    load_scheduler_from_expert_cache();
                } else {
                    scheduler.fetch_expert_recv_count();
                }
                if constexpr (not kCombineSyncChunkActive) {
                    if (kStreamGapReduce or not kSmemStreamCombineActive or
                        warp_idx < kNumDispatchWarps - kNumReduceWarps)
                        ptx::sync_unaligned(kScatHandoffSyncThreads, kDispatchWithEpilogueBarrierIdx);
                }
                if constexpr (kStreamGapReduce) {
                    // Rank-skew window: own scatter is done and ordered by the
                    // rendezvous above; keep reducing until the epilogue enters
                    // the tail (scat_meta.w == 2).
                    if (warp_idx >= kNumDispatchWarps - kNumReduceWarps) {
                        SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                        run_stream_reduce_warp(warp_idx);
                        SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                    }
                }
            }
            if constexpr (not kSmemStreamCombineActive) {
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            }
            if constexpr (kSmemStreamCombineActive) {
                // Whole-CTA tail rendezvous (CTA-local): the epilogue arrives here
                // after handing off its last GEMM2 tile, the TMA / idle frontend
                // warps after their load loops.  Every warp
                // then finishes only the items the middle did not claim.
                ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
                SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                run_stream_smem_tail_combine(warp_idx);
                SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                // End-of-kernel workspace-clean rendezvous (AFTER y is complete on
                // this SM; not an inter-operator barrier).  There is no
                // before-combine barrier any more, so this is the first point at
                // which every local SM is known to have left its GEMM task loop
                // (task cursors, K-block readiness bitmaps, l1_full counts are
                // dead) -- cleanup_workspace below resets exactly those words.
                comm::grid_sync<
                    kNumSMs, kDispatchGridSyncIndex,
                    comm::BarrierTimeoutPolicy::TrapOnly>(
                    workspace, sm_idx, thread_idx,
                    [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
                );
                if constexpr (kNumReduceWarps > 0u) {
                    // Mid-kernel Reduce on: items may have been claimed by a warp
                    // other than the tail owner, so the tail cannot reset the
                    // arrival words itself; the per-token arrival and claim words
                    // are dead until the next launch, so SM 0 clears them before
                    // the end-of-kernel workspace clean barrier releases the peers.
                    // (With WEAVE_REDUCE_WARPS == 0 the tail is the sole consumer
                    // and resets each arrival word itself.)
                    if (sm_idx == 0u) {
                        const uint32_t arrival_words = num_tokens * kStreamRowBlocks;
                        for (uint32_t i = thread_idx; i < arrival_words; i += kNumDispatchThreads)
                            stream_arrival[i] = 0u;
                        for (uint32_t t = thread_idx; t < num_tokens; t += kNumDispatchThreads)
                            stream_claim[t] = 0u;
                    }
                }
            }
            if constexpr (kCombineSyncChunkActive) {
                // Ensure every SM has finished both tail scatter drain and chunked
                // combine reduce before resetting chunk counters and workspace.
                comm::grid_sync<
                    kNumSMs, kDispatchGridSyncIndex,
                    comm::BarrierTimeoutPolicy::TrapOnly>(
                    workspace, sm_idx, thread_idx,
                    [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
                );
                if (sm_idx == 0u) {
                    const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
                    for (uint32_t c = thread_idx; c < num_chunks; c += kNumDispatchThreads) {
                        *workspace.get_combine_chunk_ready_ptr(c) = 0u;
                        *workspace.get_combine_chunk_target_ptr(c) = 0u;
                    }
                    if (thread_idx == 0u) {
                        *hbm_queue_tail = 0u;
                        *hbm_queue_head = 0u;
                        *hbm_queue_completed = 0u;
                        *hbm_epilogue_done = 0u;
                    }
                }
            }
        if constexpr (kWeaveSm90AllIdleCombActive) {
                // Rendezvous with TMA-A/B, idle frontend warps and all Math WGs
                // (they wait on the same barrier right after their load loops /
                // the epilogue's post-NVLink-barrier sync), then reduce together.
                ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
                SM90_MOE_PROF_DISP_COMB_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                         kNumSMs * kAllCombWarpsPerSM);
                SM90_MOE_PROF_DISP_COMB_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
            }
            SM90_MOE_PROF_DISP_CLEANUP_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx,
                                        (not kScatDispActive and not kWeaveSm90AllIdleCombActive));
            cleanup_workspace();
            if constexpr (kHbmScatQueueActive and not kCombineSyncChunkActive) {
                if (sm_idx == 0u and thread_idx == 0u) {
                    *hbm_queue_tail = 0u;
                    *hbm_queue_head = 0u;
                    *hbm_queue_completed = 0u;
                    *hbm_epilogue_done = 0u;
                }
            }
            SM90_MOE_PROF_DISP_CLEANUP_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumDispatchThreads,
                kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                true, false);
            SM90_MOE_PROF_DISP_BAR3_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
        }
        SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
        return;

    // ROLE 2: GEMM TMA load warps (A+SFA and B)
    // The first two non-epilogue warps issue the TMA loads. Four-warp
    // configurations keep the remaining two warps idle for register handoff.
    } else if (warp_idx == kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        SM90_MOE_PROF_TMA_OPEN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
        if constexpr (kWeaveSm90UseExpertCache) {
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        // v10 all-warp head: pull this warp's opening token(s), then load tiles.
        run_all_warp_head(kWeaveSm90ProfTrackTmaA, lane_idx == 0u);

        // L2 readiness fast path (elected lane only): once this producer has
        // acquired "every L1 tile of the launch has published its output"
        // (+ one proxy fence), every later L2 tile is known ready and skips the
        // per-tile K-block bitmap acquire + fence.proxy.async.
        bool l1_all_done = false;
        uint32_t tail_pipe_idx = 0u;
        for_each_selected_block_role(
            0, lane_idx,
            [&](const bool& is_linear1_phase,
                const uint32_t& local_expert_idx,
                const uint32_t& num_k_blocks,
                const uint32_t& m_block_idx, const uint32_t& n_block_idx,
                const uint32_t& pool_block_idx, const uint32_t& valid_m) {
            const auto tensor_map_a_ptr = !is_linear1_phase
                ? &tensor_map_l2_acts : &tensor_map_l1_acts;
            const auto tensor_map_sfa_ptr = !is_linear1_phase
                ? &tensor_map_l2_acts_sf : &tensor_map_l1_acts_sf;

            const bool has_valid_m = valid_m > 0;
            SM90_MOE_PROF_TMA_A_COUNT_TILE(MegaMoEPhase, sm_idx, lane_idx, is_linear1_phase);

            // Wait for the pool to be ready (L1) or establish TMA async proxy visibility (Interleaved L2).
            if (has_valid_m) {
                if (is_linear1_phase) {
#if defined(SM90_MOE_PROF) && (SM90_MOE_PROF > 0)
                    uint64_t _weave_tw0 = 0ull;
                    if (lane_idx == 0u && sm90_weave_prof_raw_ptr != nullptr && sm_idx < kWeaveSm90ProfMaxSMs) {
                        _weave_tw0 = sm90_weave_prof_globaltimer_ns();
#if SM90_MOE_PROF == 1
                        sm90_weave_prof_emit_rec(SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhase), sm_idx,
                                          kWeaveSm90ProfTrackTmaA, _weave_tw0, kWeaveSm90EvWait, pool_block_idx);
#endif
                    }
#endif
                    const auto ptr = workspace.get_l1_full_count_ptr(pool_block_idx);
                    const auto expected = (kTailFuseMax > 0u and valid_m > BLOCK_M) ? BLOCK_M : valid_m;
                    while (ptx::ld_acq(ptr) != expected);
                    if constexpr (kTailFuseMax > 0u) {
                        if (valid_m > BLOCK_M) {
                            const auto ptr1 = workspace.get_l1_full_count_ptr(pool_block_idx + 1u);
                            const auto expected1 = valid_m - BLOCK_M;
                            while (ptx::ld_acq(ptr1) != expected1);
                        }
                    }
                    if constexpr (kWeaveSm90FastPull) {
                        if (cute::elect_one_sync()) {
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                        }
                        __syncwarp();
                    }
#if defined(SM90_MOE_PROF) && (SM90_MOE_PROF > 0)
                    if (lane_idx == 0u && sm90_weave_prof_raw_ptr != nullptr && sm_idx < kWeaveSm90ProfMaxSMs) {
                        const uint64_t _weave_tw1 = sm90_weave_prof_globaltimer_ns();
                        auto* _sl = SM90_MOE_PROF_RESOLVE_SLOT_PTR(MegaMoEPhase);
                        _sl->sm[sm_idx].l1_pool_wait_ns += (_weave_tw1 - _weave_tw0);
#if SM90_MOE_PROF == 1
                        sm90_weave_prof_emit_rec(_sl, sm_idx, kWeaveSm90ProfTrackTmaA, _weave_tw1,
                                          kWeaveSm90EvWait | kWeaveSm90FiTagEnd, pool_block_idx);
#endif
                    }
#endif
                } else if constexpr (kWeaveSm90InterleaveActive and not kWeaveSm90KbDepInterleave) {
                    if (cute::elect_one_sync()) {
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                    __syncwarp();
                }
            }
            SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA,
                                         is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
            // v10 L1->L2 dataflow: the per-(pool block) K-block readiness mask only
            // ever gains bits inside one launch, so the producer keeps the last
            // acquired mask in a register and re-polls global memory (plus one
            // fence.proxy.async) ONLY when the next K-block is not yet covered.
            // The old producer paid one gpu-scope acquire round trip and one proxy
            // fence per K-block, serializing ~0.7 us of global latency in front of
            // every L2 TMA issue (measured: interleave=5 4-6% slower than grid sync).
            uint32_t l2_ready_cache = 0u;
            const bool has_tail_box = (kTailFuseMax > 0u) and (valid_m > BLOCK_M);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);
                const uint32_t tail_slot = tail_pipe_idx & 1u;
                const uint32_t tail_phase = (tail_pipe_idx >> 1) & 1u;
                if constexpr (kTailFuseMax > 0u) {
                    if (has_tail_box) {
                        tail_empty_barriers[tail_slot]->wait(tail_phase ^ 1u);
                    }
                }

                if (cute::elect_one_sync()) {
                    if (has_valid_m) {
                    if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90KbDepInterleave) {
                        if (not is_linear1_phase and not l1_all_done) {
                            const uint32_t req_bit = 1u << k_block_idx;
                            if ((l2_ready_cache & req_bit) == 0u and
                                ptx::ld_acq(workspace.get_l1_tiles_done_count_ptr()) ==
                                    smem_expert_cache->l1_tile_prefix[kNumExpertsPerRank]) {
                                // Every L1 tile of the launch has released its
                                // output: this acquire covers all K-blocks of all
                                // remaining L2 tiles (one proxy fence below).
                                l1_all_done = true;
                                l2_ready_cache = 0xffffffffu;
                                asm volatile("fence.proxy.async.global;" ::: "memory");
                            }
                            if ((l2_ready_cache & req_bit) == 0u) {
                                if constexpr (2u * L1_OUT_BLOCK_N == BLOCK_K) {
                                    do {
                                        l2_ready_cache = ptx::ld_acq(interleave_ready_mb_queue + pool_block_idx) &
                                                         ptx::ld_acq(interleave_l1_done_base + pool_block_idx);
                                    } while ((l2_ready_cache & req_bit) == 0u);
                                } else {
                                    do {
                                        l2_ready_cache = ptx::ld_acq(interleave_ready_mb_queue + pool_block_idx);
                                    } while ((l2_ready_cache & req_bit) == 0u);
                                }
                                asm volatile("fence.proxy.async.global;" ::: "memory");
                            }
                        }
                    }
                    const uint32_t m_idx = pool_block_idx * BLOCK_M;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    const uint32_t n_m_boxes = kWeaveSm90AdaptBm ? cute::max(1u, (valid_m + 15u) >> 4) : 1u;
                    const uint32_t act_tx_bytes = kWeaveSm90AdaptBm
                        ? kNumTMATilesPerStage * n_m_boxes * 16u * kTMATileK * sizeof(a_dtype_t)
                        : SMEM_A_SIZE_PER_STAGE;

                    // TMA load A. BK256 is two independently-swizzled BK128
                    // planes so each tensor-map box stays within one 128B atom.
                    // Adaptive BM_e loads only ceil(valid_m/16) 16-row boxes.
                    #pragma unroll
                    for (uint32_t k_tile = 0; k_tile < kNumTMATilesPerStage; ++ k_tile) {
                        if constexpr (kWeaveSm90AdaptBm) {
                            for (uint32_t mbx = 0; mbx < n_m_boxes; ++ mbx) {
                                tma::copy<kTMATileK, 16u, kSwizzleAMode, a_dtype_t>(
                                    tensor_map_a_ptr, full_barriers[stage_idx],
                                    smem_a[stage_idx] + k_tile * LOAD_BLOCK_M * kTMATileK + mbx * 16u * kTMATileK,
                                    k_idx + k_tile * kTMATileK, m_idx + mbx * 16u, 1);
                            }
                        } else {
                            tma::copy<kTMATileK, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                                tensor_map_a_ptr, full_barriers[stage_idx],
                                smem_a[stage_idx] + k_tile * LOAD_BLOCK_M * kTMATileK,
                                k_idx + k_tile * kTMATileK, m_idx, 1);
                        }
                    }
                    if constexpr (kTailFuseMax > 0u) {
                        if (has_tail_box) {
                            tma::copy<kTMATileK, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                                tensor_map_a_ptr, full_barriers[stage_idx],
                                smem_a_tail[tail_slot],
                                k_idx, m_idx + BLOCK_M, 1);
                        }
                    }

                    // TMA load SFA with A on the same producer warp.
                    const uint32_t st_mul = (kTailFuseMax > 0u and has_tail_box) ? 2u : 1u;
                    if (is_linear1_phase) {
                        // L1 SFA per-128: one vector per BK128 plane.
                        #pragma unroll
                        for (uint32_t sf_group = 0;
                             sf_group < BLOCK_K / kGranK; ++ sf_group) {
                            tma::copy<BLOCK_M, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx],
                                smem_sfa[stage_idx] +
                                    sf_group * kL2SFAHalfStride,
                                m_idx,
                                k_block_idx * (BLOCK_K / kGranK) + sf_group,
                                1);
                            if constexpr (kTailFuseMax > 0u) {
                                if (has_tail_box) {
                                    tma::copy<BLOCK_M, 1, 0, float>(
                                        tensor_map_sfa_ptr, full_barriers[stage_idx],
                                        smem_sfa_tail[tail_slot] +
                                            sf_group * kTailSFAHalfStride,
                                        m_idx + BLOCK_M,
                                        k_block_idx * (BLOCK_K / kGranK) + sf_group,
                                        1);
                                }
                            }
                        }
                        full_barriers[stage_idx]->arrive_and_expect_tx(
                            st_mul * (act_tx_bytes +
                                (BLOCK_K / kGranK) * BLOCK_M * sizeof(float)));
                    } else {
                        // L2 SFA per-64: one TMA per scale group.
                        #pragma unroll
                        for (uint32_t sf_group = 0;
                             sf_group < kNumL2SFAKGroups; ++ sf_group) {
                            tma::copy<BLOCK_M, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx],
                                smem_sfa[stage_idx] +
                                    sf_group * kL2SFAHalfStride,
                                m_idx,
                                k_block_idx * kNumL2SFAKGroups + sf_group,
                                1);
                            if constexpr (kTailFuseMax > 0u) {
                                if (has_tail_box) {
                                    tma::copy<BLOCK_M, 1, 0, float>(
                                        tensor_map_sfa_ptr, full_barriers[stage_idx],
                                        smem_sfa_tail[tail_slot] +
                                            sf_group * kTailSFAHalfStride,
                                        m_idx + BLOCK_M,
                                        k_block_idx * kNumL2SFAKGroups + sf_group,
                                        1);
                                }
                            }
                        }
                        full_barriers[stage_idx]->arrive_and_expect_tx(
                            st_mul * (act_tx_bytes +
                                kNumL2SFAKGroups * BLOCK_M * sizeof(float)));
                    }
                    } else {
                        full_barriers[stage_idx]->arrive();
                    }
                }
                __syncwarp();
                if constexpr (kTailFuseMax > 0u) {
                    if (has_tail_box) ++tail_pipe_idx;
                }
            }
            SM90_MOE_PROF_TMA_TILE_LOAD_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA,
                                       is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
        });
        if constexpr (kSmemStreamCombineActive) {
            // All loads are issued; join the whole-CTA leftover-Combine sweep so
            // the TMA-A track also closes in Reduce instead of idling.
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
            run_stream_smem_tail_combine(warp_idx);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            // All loads are issued; join the CTA-wide tail Combine rendezvous.
            // Dispatch/epilogue only arrive after the NVLink before-combine
            // barrier, so every peer's scatter is visible before we reduce.
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
            run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                     kNumSMs * kAllCombWarpsPerSM);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);
        }
        SM90_MOE_PROF_TMA_CLOSE(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaA);

    } else if (warp_idx == kNumDispatchWarps + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        SM90_MOE_PROF_TMA_OPEN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
        if constexpr (kWeaveSm90UseExpertCache) {
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        // v10 all-warp head: pull this warp's opening token(s), then load weights.
        run_all_warp_head(kWeaveSm90ProfTrackTmaB, lane_idx == 0u);

        for_each_selected_block_role(
            1, 32u + lane_idx,
            [&](const bool& is_linear1_phase,
                const uint32_t& local_expert_idx,
                const uint32_t& num_k_blocks,
                const uint32_t& m_block_idx, const uint32_t& n_block_idx,
                const uint32_t& pool_block_idx, const uint32_t& valid_m) {
            const auto tensor_map_b_ptr =
                !is_linear1_phase ? &tensor_map_l2_weights : &tensor_map_l1_weights;

            const uint32_t shape_n = !is_linear1_phase ? L2_SHAPE_N : L1_SHAPE_N;
            const uint32_t mcast_b =
                (kWeaveSm90Mcast == 2u and m_block_idx < (smem_expert_cache->m_blocks[local_expert_idx] & ~1u))
                    ? 2u : 1u;

            SM90_MOE_PROF_TMA_TILE_LOAD_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB,
                                         is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);

                if (cute::elect_one_sync()) {
                    const uint32_t n_idx = local_expert_idx * shape_n + n_block_idx * BLOCK_N;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    // TMA load B in independent BK128 x BN<=256 planes. The
                    // tensor-map box limit requires two N planes for BN512.
                    #pragma unroll
                    for (uint32_t k_tile = 0; k_tile < kNumTMATilesPerStage; ++ k_tile) {
                        #pragma unroll
                        for (uint32_t n_tile = 0;
                             n_tile < kNumTMANTilesPerStage; ++ n_tile) {
                            tma::copy<kTMATileK, kTMATileN, kSwizzleBMode, b_dtype_t>(
                                tensor_map_b_ptr, full_barriers[stage_idx],
                                smem_b[stage_idx] +
                                    k_tile * LOAD_BLOCK_N * kTMATileK +
                                    n_tile * kTMATileN * kTMATileK,
                                k_idx + k_tile * kTMATileK,
                                n_idx + n_tile * kTMATileN,
                                mcast_b);
                        }
                    }

                    full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_B_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
            SM90_MOE_PROF_TMA_TILE_LOAD_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB,
                                       is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
        });
        if constexpr (kWeaveSm90Mcast == 2u) {
            for (uint32_t i = 0; i < kNumStages; advance_pipeline(i))
                empty_barriers[stage_idx]->wait(phase ^ 1);
        }
        if constexpr (kSmemStreamCombineActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
            run_stream_smem_tail_combine(warp_idx);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            SM90_MOE_PROF_TMA_COMB_BEGIN(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
            run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                     kNumSMs * kAllCombWarpsPerSM);
            SM90_MOE_PROF_TMA_COMB_END(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);
        }
        SM90_MOE_PROF_TMA_CLOSE(MegaMoEPhase, sm_idx, lane_idx, kWeaveSm90ProfTrackTmaB);

    } else if (warp_idx < kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Idle non-epilogue warps (kNumDispatchWarps+2, +3). They must still
        // participate in the warpgroup-collective `setmaxnreg.dec.sync.aligned`
        // so that the math warpgroup's `warpgroup_reg_alloc` can succeed.
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        if constexpr (kSmemStreamCombineActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_stream_smem_tail_combine(warp_idx);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_all_idle_reg_combine(sm_idx * kAllCombWarpsPerSM + warp_idx,
                                     kNumSMs * kAllCombWarpsPerSM);
        }

    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        if constexpr (kRoleMode == 1) {
            role3_noinline<2>(DG_SM90_FP8_MOE_KERNEL_ARGS);
            if constexpr (MegaMoEPhase::runs_linear2) {
                role3_noinline<3>(DG_SM90_FP8_MOE_KERNEL_ARGS);
            }
            return;
        }
    }
    } // end kRoleMode <= 1
    if constexpr (kRoleMode == 0 or kRoleMode == 2 or kRoleMode == 3) {
    if (kRoleMode >= 2 or warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
    // ROLE 3: MATH WARPGROUPS (WGMMA + epilogue + combine)
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        const uint32_t epilogue_warp_idx  = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const uint32_t epilogue_wg_idx    = epilogue_warp_idx / 4;
        const uint32_t epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const uint32_t warp_idx_in_wg     = epilogue_warp_idx % 4;

        const auto arrive_empty_barrier = [&](const uint32_t& s) {
            if constexpr (kWeaveSm90Mcast == 2u) {
                if (lane_idx < 2u)
                    empty_barriers[s]->arrive(lane_idx);
            } else {
                if (lane_idx == 0)
                    empty_barriers[s]->arrive();
            }
        };

        // WGMMA-output register layout helpers
        const uint32_t row_idx = lane_idx / 4;
        const uint32_t col_idx = lane_idx % 4;
        const uint32_t r_0 = warp_idx_in_wg * 16 + row_idx;
        const uint32_t r_1 = r_0 + 8;
        constexpr uint32_t WG_SMEM_CD_L1_STRIDE_N = kSplitNWarpgroups ? L1_OUT_BLOCK_N : WG_L1_OUT_BLOCK_N;

        DG_STATIC_ASSERT(kWarpgroupSplitM * kWarpgroupSplitN == kNumEpilogueWarpgroups, "Invalid warpgroup split");
        if constexpr (kSplitNWarpgroups and not kSwapABActive) {
            DG_STATIC_ASSERT(WG_BLOCK_M == L1WGMMA::M and WG_BLOCK_N == L1WGMMA::N,
                             "Split WGs must each run one WGMMA tile per K-block");
        } else if constexpr (not kSwapABActive) {
            DG_STATIC_ASSERT(WG_BLOCK_M == L1WGMMA::M, "Each warpgroup must run exactly one WGMMA per K-block");
        }

        if constexpr (kRoleMode != 3) {
        SM90_MOE_PROF_MATH_OPEN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        // Sync with dispatch
        ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        // v10 all-warp head: every Math+Epi warp pulls its opening token(s)
        // register-direct (kVecs uint4 per lane in flight per round), then MMA.
        run_all_warp_head(
            kWeaveSm90ProfTrackMathWG0 + epilogue_wg_idx, warp_idx_in_wg == 0u and lane_idx == 0u);
        uint32_t math_scat_phase = 0u;
        bool scat_ever_used = false;
        bool scat_slot_free = false;
        uint32_t math_tail_pipe_idx = 0u;
        bool l1_tma_pending = false;
        const auto arrive_tail_empty_barrier = [&](const uint32_t& ts) {
            if (lane_idx == 0u)
                tail_empty_barriers[ts]->arrive();
        };

        for_each_selected_block_role(
            2, 64u + epilogue_thread_idx,
            [&](const bool& is_linear1_phase,
                const uint32_t& local_expert_idx,
                const uint32_t& num_k_blocks,
                const uint32_t& m_block_idx, const uint32_t& n_block_idx,
                const uint32_t& pool_block_idx, const uint32_t& valid_m) {
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            const uint32_t epilogue_wg_m_idx = epilogue_wg_idx / kWarpgroupSplitN;
            const uint32_t epilogue_wg_n_idx = epilogue_wg_idx - epilogue_wg_m_idx * kWarpgroupSplitN;
            const uint32_t wg_n_idx = epilogue_wg_n_idx * WG_BLOCK_N;
            const uint32_t wg_l1_out_n_idx = epilogue_wg_n_idx * WG_L1_OUT_BLOCK_N;
            const uint32_t n_idx = n_block_idx * BLOCK_N + wg_n_idx;
            const uint32_t row_block_offset = epilogue_wg_m_idx * WG_BLOCK_M;
            const uint32_t smem_cd_l1_wg_offset = kSplitNWarpgroups ? 0 :
                epilogue_wg_idx * WG_BLOCK_M * WG_L1_OUT_BLOCK_N;
            const uint32_t row_offset_r0 = row_block_offset + r_0;
            const uint32_t row_offset_r1 = row_block_offset + r_1;
            const bool valid_r0 = row_offset_r0 < valid_m;
            const bool valid_r1 = row_offset_r1 < valid_m;
            // GEMM
            using WGMMA = L1WGMMA;
            constexpr uint32_t kAccumPerThread =
                (kSwapABActive and BLOCK_M == 16) ? 8u :
                ((kSwapABActive and BLOCK_M == 32) ? 16u : WGMMA::kNumAccum);
            float final_accum[kAccumPerThread];
            if constexpr (not kBF16ScaledAccum) {
                #pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                    final_accum[i] = 0.0f;
            }
            float accum[kAccumPerThread];

            const auto run_default_gemm_loop = [&]() {
                constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFPerExpert =
                    (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                constexpr uint32_t kL2SFPerExpert =
                    (kHidden / 128) * kL2SFKBlocks;
                nv_bfloat162 swap_final_bf16[kAccumPerThread / 2];
                if constexpr (kBF16ScaledAccum and kSwapABActive) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                        swap_final_bf16[i] = __float2bfloat162_rn(0.0f);
                }

                if constexpr (kWeaveSm90SwapPipe and kSwapABActive and BLOCK_K == 128 and kNumStages >= 3) {
                    auto run_swap_piped = [&]<uint32_t N_SWAP>() {
                        using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                        constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                        float swap_acc_0[kSwapAccum];
                        float swap_acc_1[kSwapAccum];

                        auto issue_swap = [&]<uint32_t kOff, uint32_t kCnt>(
                                              const uint32_t& s_idx, float* acc) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < kCnt; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_b[s_idx] + wg_n_idx * BLOCK_K + kOff + k * SwapWGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_a[s_idx] + kOff + k * SwapWGMMA::K, 1);
                                SwapWGMMA::wgmma(desc_a, desc_b, acc, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                        };

                        if (is_linear1_phase) {
                            auto promote_swap_l1 = [&](const uint32_t& s_idx, const float& g_sf, const float& u_sf,
                                                       float* acc) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[s_idx] + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[s_idx] + token_1) : 0.0f;
                                    if constexpr (kBF16ScaledAccum) {
                                        swap_final_bf16[2 * i] = __hfma2(
                                            __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]),
                                            __floats2bfloat162_rn(scale_0 * g_sf, scale_1 * g_sf),
                                            swap_final_bf16[2 * i]);
                                        swap_final_bf16[2 * i + 1] = __hfma2(
                                            __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]),
                                            __floats2bfloat162_rn(scale_0 * u_sf, scale_1 * u_sf),
                                            swap_final_bf16[2 * i + 1]);
                                    } else {
                                        final_accum[i * 4 + 0] += scale_0 * g_sf * acc[i * 4 + 0];
                                        final_accum[i * 4 + 2] += scale_0 * u_sf * acc[i * 4 + 2];
                                        final_accum[i * 4 + 1] += scale_1 * g_sf * acc[i * 4 + 1];
                                        final_accum[i * 4 + 3] += scale_1 * u_sf * acc[i * 4 + 3];
                                    }
                                }
                            };

                            const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* wsf_base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t s0 = stage_idx;
                            float g0 = __ldg(wsf_base + gate_n * kL1SFKBlocks + 0);
                            float u0 = __ldg(wsf_base + up_n * kL1SFKBlocks + 0);
                            issue_swap.template operator()<0, BLOCK_K / SwapWGMMA::K>(s0, swap_acc_0);
                            advance_pipeline(k_block_idx);

                            const uint32_t num_pairs = num_k_blocks / 2u;
                            uint32_t s1 = 0;
                            float g1 = 0.0f, u1 = 0.0f;
                            for (uint32_t pair = 0; ; ++ pair) {
                                full_barriers[stage_idx]->wait(phase);
                                s1 = stage_idx;
                                g1 = __ldg(wsf_base + gate_n * kL1SFKBlocks + k_block_idx);
                                u1 = __ldg(wsf_base + up_n * kL1SFKBlocks + k_block_idx);
                                issue_swap.template operator()<0, BLOCK_K / SwapWGMMA::K>(s1, swap_acc_1);
                                advance_pipeline(k_block_idx);

                                ptx::warpgroup_wait<1>();
                                promote_swap_l1(s0, g0, u0, swap_acc_0);
                                arrive_empty_barrier(s0);

                                if (pair + 1u == num_pairs) break;

                                full_barriers[stage_idx]->wait(phase);
                                s0 = stage_idx;
                                g0 = __ldg(wsf_base + gate_n * kL1SFKBlocks + k_block_idx);
                                u0 = __ldg(wsf_base + up_n * kL1SFKBlocks + k_block_idx);
                                issue_swap.template operator()<0, BLOCK_K / SwapWGMMA::K>(s0, swap_acc_0);
                                advance_pipeline(k_block_idx);

                                ptx::warpgroup_wait<1>();
                                promote_swap_l1(s1, g1, u1, swap_acc_1);
                                arrive_empty_barrier(s1);
                            }
                            ptx::warpgroup_wait<0>();
                            promote_swap_l1(s1, g1, u1, swap_acc_1);
                            arrive_empty_barrier(s1);
                        } else {
                            auto promote_swap_l2 = [&](const uint32_t& s_idx, const uint32_t& sf_grp,
                                                       const float& w_sf, float* acc) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[s_idx] + sf_grp * kL2SFAHalfStride + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[s_idx] + sf_grp * kL2SFAHalfStride + token_1) : 0.0f;
                                    if constexpr (kBF16ScaledAccum) {
                                        swap_final_bf16[2 * i] = __hfma2(
                                            __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]),
                                            __floats2bfloat162_rn(scale_0 * w_sf, scale_1 * w_sf),
                                            swap_final_bf16[2 * i]);
                                        swap_final_bf16[2 * i + 1] = __hfma2(
                                            __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]),
                                            __floats2bfloat162_rn(scale_0 * w_sf, scale_1 * w_sf),
                                            swap_final_bf16[2 * i + 1]);
                                    } else {
                                        final_accum[i * 4 + 0] += scale_0 * w_sf * acc[i * 4 + 0];
                                        final_accum[i * 4 + 2] += scale_0 * w_sf * acc[i * 4 + 2];
                                        final_accum[i * 4 + 1] += scale_1 * w_sf * acc[i * 4 + 1];
                                        final_accum[i * 4 + 3] += scale_1 * w_sf * acc[i * 4 + 3];
                                    }
                                }
                            };

                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* wsf_base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t prev_s = stage_idx;
                            float prev_wsf = __ldg(wsf_base + 0);
                            issue_swap.template operator()<0, (BLOCK_K / 2) / SwapWGMMA::K>(prev_s, swap_acc_0);
                            issue_swap.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / SwapWGMMA::K>(prev_s, swap_acc_1);
                            ptx::warpgroup_wait<1>();
                            promote_swap_l2(prev_s, 0u, prev_wsf, swap_acc_0);
                            advance_pipeline(k_block_idx);

                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const float curr_wsf = __ldg(wsf_base + k_block_idx);
                                issue_swap.template operator()<0, (BLOCK_K / 2) / SwapWGMMA::K>(curr_s, swap_acc_0);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 1u, prev_wsf, swap_acc_1);
                                arrive_empty_barrier(prev_s);

                                issue_swap.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / SwapWGMMA::K>(curr_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(curr_s, 0u, curr_wsf, swap_acc_0);
                                prev_s = curr_s;
                                prev_wsf = curr_wsf;
                            }
                            ptx::warpgroup_wait<0>();
                            promote_swap_l2(prev_s, 1u, prev_wsf, swap_acc_1);
                            arrive_empty_barrier(prev_s);
                        }
                    };

                    const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                    if constexpr (BLOCK_M == 16) {
                        if (n_swap <= 8) run_swap_piped.template operator()<8>();
                        else             run_swap_piped.template operator()<16>();
                    } else if constexpr (BLOCK_M == 32) {
                        if (n_swap <= 8)       run_swap_piped.template operator()<8>();
                        else if (n_swap <= 16) run_swap_piped.template operator()<16>();
                        else if (n_swap <= 24) run_swap_piped.template operator()<24>();
                        else                   run_swap_piped.template operator()<32>();
                    } else {
                        if (n_swap <= 8)       run_swap_piped.template operator()<8>();
                        else if (n_swap <= 16) run_swap_piped.template operator()<16>();
                        else if (n_swap <= 32) run_swap_piped.template operator()<32>();
                        else                   run_swap_piped.template operator()<64>();
                    }
                } else {
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                     advance_pipeline(k_block_idx)) {
                float gate_sf = 0.0f, up_sf = 0.0f;
                float l2_sf_lo = 0.0f, l2_sf_hi = 0.0f;
                full_barriers[stage_idx]->wait(phase);

                // Read SF (must precede warpgroup_arrive; skipped under swapAB which loads per-token SF)
                float scale_a_0_lo = 0.0f, scale_a_1_lo = 0.0f;
                float scale_a_0_hi = 0.0f, scale_a_1_hi = 0.0f;  // Only used in L2 (per-64 K)
                if constexpr (not kSwapABActive) {
                    if (is_linear1_phase) {
                        scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                        scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                    } else {
                        // L2: SFA layout is (K=2, M=BLOCK_M) MN-major; first half SF at offset 0, second at BLOCK_M
                        scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                        scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                        scale_a_0_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r0);
                        scale_a_1_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r1);
                    }
                }

                // ----- Block (128, 128) weight SF (loaded directly from global) -----
                // L1 weight SF shape: (E, 2*IH/128, H/128) MN-major. The N axis is
                // [gate(IH/128), up(IH/128)]; with the gate/up gran-8 interleave on
                // the FP8 weight, each BLOCK_N=128 tile covers 64 rows of gate plus
                // 64 rows of up taken from the same original 128-row block, so:
                //     gate_sf_n = n_block_idx / 2
                //     up_sf_n   = (IH/128) + n_block_idx / 2
                //
                // L2 weight SF shape: (E, H/128, IH/128) MN-major. One scalar per
                // (BLOCK_N, BLOCK_K) tile, broadcast across all WGMMA accumulators.
                //
                if (is_linear1_phase) {
                    const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                    const uint32_t up_n   = kL1SFGateBlks + gate_n;
                    const float* base = l1_weights_sf +
                        local_expert_idx * kL1SFPerExpert + k_block_idx;
                    gate_sf = __ldg(base + gate_n * kL1SFKBlocks);
                    up_sf   = __ldg(base + up_n * kL1SFKBlocks);
                } else {
                    const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                    const float* base = l2_weights_sf +
                        local_expert_idx * kL2SFPerExpert + k_block_idx;
                    l2_sf_lo = __ldg(base + sf_n * kL2SFKBlocks);
                    if constexpr (WG_BLOCK_N > 128)
                        l2_sf_hi = __ldg(base + (sf_n + 1u) * kL2SFKBlocks);
                    else
                        l2_sf_hi = l2_sf_lo;
                }

                if (is_linear1_phase) {
                    if constexpr (kSwapABActive) {
                        auto run_swap_ab_l1 = [&]<uint32_t N_SWAP>() {
                            using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                            constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                            float swap_accum[kSwapAccum];

                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(swap_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + wg_n_idx * BLOCK_K + k * SwapWGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + k * SwapWGMMA::K, 1);
                                SwapWGMMA::wgmma(desc_a, desc_b, swap_accum, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(swap_accum[i]);
                            ptx::warpgroup_wait<0>();

                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                const uint32_t token_0 = i * 8 + col_idx * 2;
                                const uint32_t token_1 = token_0 + 1;
                                const float scale_0 = token_0 < valid_m ?
                                    ptx::ld_shared(smem_sfa[stage_idx] + token_0) : 0.0f;
                                const float scale_1 = token_1 < valid_m ?
                                    ptx::ld_shared(smem_sfa[stage_idx] + token_1) : 0.0f;
                                if constexpr (kBF16ScaledAccum) {
                                    swap_final_bf16[2 * i] = __hfma2(
                                        __floats2bfloat162_rn(
                                            swap_accum[4 * i], swap_accum[4 * i + 1]),
                                        __floats2bfloat162_rn(
                                            scale_0 * gate_sf, scale_1 * gate_sf),
                                        swap_final_bf16[2 * i]);
                                    swap_final_bf16[2 * i + 1] = __hfma2(
                                        __floats2bfloat162_rn(
                                            swap_accum[4 * i + 2], swap_accum[4 * i + 3]),
                                        __floats2bfloat162_rn(
                                            scale_0 * up_sf, scale_1 * up_sf),
                                        swap_final_bf16[2 * i + 1]);
                                } else {
                                    final_accum[i * 4 + 0] +=
                                        scale_0 * gate_sf * swap_accum[i * 4 + 0];
                                    final_accum[i * 4 + 2] +=
                                        scale_0 * up_sf * swap_accum[i * 4 + 2];
                                    final_accum[i * 4 + 1] +=
                                        scale_1 * gate_sf * swap_accum[i * 4 + 1];
                                    final_accum[i * 4 + 3] +=
                                        scale_1 * up_sf * swap_accum[i * 4 + 3];
                                }
                            }

                            arrive_empty_barrier(stage_idx);
                        };

                        const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                        if constexpr (BLOCK_M == 16) {
                            if (n_swap <= 8)       run_swap_ab_l1.template operator()<8>();
                            else                   run_swap_ab_l1.template operator()<16>();
                        } else if constexpr (BLOCK_M == 32) {
                            if (n_swap <= 8)       run_swap_ab_l1.template operator()<8>();
                            else if (n_swap <= 16) run_swap_ab_l1.template operator()<16>();
                            else if (n_swap <= 24) run_swap_ab_l1.template operator()<24>();
                            else                   run_swap_ab_l1.template operator()<32>();
#if !(defined(SM90_MOE_FULL_NSWAP) && SM90_MOE_FULL_NSWAP)
                        } else if constexpr (kIntermediateHidden <= 2048) {
                            // SWAPAB_FINE_LADDER: 8-token granularity, matching the
                            // large-IH path and eliminating the 0.366 -> 5.94e-04
                            // numerical drift source at BLOCK_N=256.
                            if (n_swap <= 8) {
                                run_swap_ab_l1.template operator()<8>();
                            } else if (n_swap <= 16) {
                                run_swap_ab_l1.template operator()<16>();
                            } else if (n_swap <= 24) {
                                run_swap_ab_l1.template operator()<24>();
                            } else if (n_swap <= 32) {
                                run_swap_ab_l1.template operator()<32>();
                            } else if (n_swap <= 40) {
                                run_swap_ab_l1.template operator()<40>();
                            } else if (n_swap <= 48) {
                                run_swap_ab_l1.template operator()<48>();
                            } else if (n_swap <= 56) {
                                run_swap_ab_l1.template operator()<56>();
                            } else {
                                run_swap_ab_l1.template operator()<64>();
                            }
#endif
                        } else {
                            switch (n_swap) {
                                case 8:  run_swap_ab_l1.template operator()<8>();  break;
                                case 16: run_swap_ab_l1.template operator()<16>(); break;
                                case 24: run_swap_ab_l1.template operator()<24>(); break;
                                case 32: run_swap_ab_l1.template operator()<32>(); break;
                                case 40: run_swap_ab_l1.template operator()<40>(); break;
                                case 48: run_swap_ab_l1.template operator()<48>(); break;
                                case 56: run_swap_ab_l1.template operator()<56>(); break;
                                default: run_swap_ab_l1.template operator()<64>(); break;
                            }
                        }
                    } else {
                        // Single per-128 K-block WGMMA group
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                            auto desc_a = mma::sm90::make_smem_desc(
                                smem_a[stage_idx] + row_block_offset * BLOCK_K + k * WGMMA::K, 1);
                            auto desc_b = mma::sm90::make_smem_desc(
                                smem_b[stage_idx] + wg_n_idx * BLOCK_K + k * WGMMA::K, 1);
                            WGMMA::wgmma(desc_a, desc_b, accum, k);
                        }
                        ptx::warpgroup_commit_batch();
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_wait<0>();

                        arrive_empty_barrier(stage_idx);

                        // L1: gate/up alternate at gran=8 along N; each `i` block of 8
                        // cols belongs entirely to one of {gate, up}, so .x and .y
                        // share the same scalar.
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            const float sb = (i & 1u) ? up_sf : gate_sf;
                            final_accum[i*4+0] += scale_a_0_lo * sb * accum[i*4+0];
                            final_accum[i*4+1] += scale_a_0_lo * sb * accum[i*4+1];
                            final_accum[i*4+2] += scale_a_1_lo * sb * accum[i*4+2];
                            final_accum[i*4+3] += scale_a_1_lo * sb * accum[i*4+3];
                        }
                    }
                } else {
                    if constexpr (kSwapABActive) {
                        auto run_swap_ab_l2 = [&]<uint32_t N_SWAP>() {
                            using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                            constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                            float swap_accum[kSwapAccum];

                            auto promote_swap_accum = [&](const uint32_t& sf_group) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + sf_group * kL2SFAHalfStride + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + sf_group * kL2SFAHalfStride + token_1) : 0.0f;
                                    if constexpr (kBF16ScaledAccum) {
                                        swap_final_bf16[2 * i] = __hfma2(
                                            __floats2bfloat162_rn(
                                                swap_accum[4 * i],
                                                swap_accum[4 * i + 1]),
                                            __floats2bfloat162_rn(
                                                scale_0 * l2_sf_lo,
                                                scale_1 * l2_sf_lo),
                                            swap_final_bf16[2 * i]);
                                        swap_final_bf16[2 * i + 1] = __hfma2(
                                            __floats2bfloat162_rn(
                                                swap_accum[4 * i + 2],
                                                swap_accum[4 * i + 3]),
                                            __floats2bfloat162_rn(
                                                scale_0 * l2_sf_lo,
                                                scale_1 * l2_sf_lo),
                                            swap_final_bf16[2 * i + 1]);
                                    } else {
                                        final_accum[i * 4 + 0] +=
                                            scale_0 * l2_sf_lo * swap_accum[i * 4 + 0];
                                        final_accum[i * 4 + 2] +=
                                            scale_0 * l2_sf_lo * swap_accum[i * 4 + 2];
                                        final_accum[i * 4 + 1] +=
                                            scale_1 * l2_sf_lo * swap_accum[i * 4 + 1];
                                        final_accum[i * 4 + 3] +=
                                            scale_1 * l2_sf_lo * swap_accum[i * 4 + 3];
                                    }
                                }
                            };

                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(swap_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < (BLOCK_K / 2) / SwapWGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + wg_n_idx * BLOCK_K + k * SwapWGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + k * SwapWGMMA::K, 1);
                                SwapWGMMA::wgmma(desc_a, desc_b, swap_accum, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(swap_accum[i]);
                            ptx::warpgroup_wait<0>();
                            promote_swap_accum(0);

                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(swap_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < (BLOCK_K / 2) / SwapWGMMA::K; ++ k) {
                                const uint32_t k_off = (BLOCK_K / 2) + k * SwapWGMMA::K;
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + wg_n_idx * BLOCK_K + k_off, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + k_off, 1);
                                SwapWGMMA::wgmma(desc_a, desc_b, swap_accum, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(swap_accum[i]);
                            ptx::warpgroup_wait<0>();
                            promote_swap_accum(1);

                            arrive_empty_barrier(stage_idx);
                        };

                        const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                        if constexpr (BLOCK_M == 16) {
                            if (n_swap <= 8)       run_swap_ab_l2.template operator()<8>();
                            else                   run_swap_ab_l2.template operator()<16>();
                        } else if constexpr (BLOCK_M == 32) {
                            if (n_swap <= 8)       run_swap_ab_l2.template operator()<8>();
                            else if (n_swap <= 16) run_swap_ab_l2.template operator()<16>();
                            else if (n_swap <= 24) run_swap_ab_l2.template operator()<24>();
                            else                   run_swap_ab_l2.template operator()<32>();
#if !(defined(SM90_MOE_FULL_NSWAP) && SM90_MOE_FULL_NSWAP)
                        } else if constexpr (kIntermediateHidden <= 2048) {
                            // SWAPAB_FINE_LADDER: 8-token granularity, matching the
                            // large-IH path and eliminating the 0.366 -> 5.94e-04
                            // numerical drift source at BLOCK_N=256.
                            if (n_swap <= 8) {
                                run_swap_ab_l2.template operator()<8>();
                            } else if (n_swap <= 16) {
                                run_swap_ab_l2.template operator()<16>();
                            } else if (n_swap <= 24) {
                                run_swap_ab_l2.template operator()<24>();
                            } else if (n_swap <= 32) {
                                run_swap_ab_l2.template operator()<32>();
                            } else if (n_swap <= 40) {
                                run_swap_ab_l2.template operator()<40>();
                            } else if (n_swap <= 48) {
                                run_swap_ab_l2.template operator()<48>();
                            } else if (n_swap <= 56) {
                                run_swap_ab_l2.template operator()<56>();
                            } else {
                                run_swap_ab_l2.template operator()<64>();
                            }
#endif
                        } else {
                            switch (n_swap) {
                                case 8:  run_swap_ab_l2.template operator()<8>();  break;
                                case 16: run_swap_ab_l2.template operator()<16>(); break;
                                case 24: run_swap_ab_l2.template operator()<24>(); break;
                                case 32: run_swap_ab_l2.template operator()<32>(); break;
                                case 40: run_swap_ab_l2.template operator()<40>(); break;
                                case 48: run_swap_ab_l2.template operator()<48>(); break;
                                case 56: run_swap_ab_l2.template operator()<56>(); break;
                                default: run_swap_ab_l2.template operator()<64>(); break;
                            }
                        }
                    } else {
                    // L2: split BLOCK_K=128 into two halves (per-64 SFA), each 2 WGMMAs.
                    // First half: K=0..63, SFA = scale_a_*_lo
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_arrive();
                    #pragma unroll
                    for (uint32_t k = 0; k < (BLOCK_K / 2) / WGMMA::K; ++ k) {
                        auto desc_a = mma::sm90::make_smem_desc(
                            smem_a[stage_idx] + row_block_offset * BLOCK_K + k * WGMMA::K, 1);
                        auto desc_b = mma::sm90::make_smem_desc(
                            smem_b[stage_idx] + wg_n_idx * BLOCK_K + k * WGMMA::K, 1);
                        WGMMA::wgmma(desc_a, desc_b, accum, k);
                    }
                    ptx::warpgroup_commit_batch();
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_wait<0>();

                    // L2 weight SF is per 128 output columns; M64N256 spans two SF groups.
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const float l2_sf = (i < 16u) ? l2_sf_lo : l2_sf_hi;
                        final_accum[i*4+0] += scale_a_0_lo * l2_sf * accum[i*4+0];
                        final_accum[i*4+1] += scale_a_0_lo * l2_sf * accum[i*4+1];
                        final_accum[i*4+2] += scale_a_1_lo * l2_sf * accum[i*4+2];
                        final_accum[i*4+3] += scale_a_1_lo * l2_sf * accum[i*4+3];
                    }

                    // Second half: K=64..127, SFA = scale_a_*_hi
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_arrive();
                    #pragma unroll
                    for (uint32_t k = 0; k < (BLOCK_K / 2) / WGMMA::K; ++ k) {
                        const uint32_t k_off = (BLOCK_K / 2) + k * WGMMA::K;
                        auto desc_a = mma::sm90::make_smem_desc(
                            smem_a[stage_idx] + row_block_offset * BLOCK_K + k_off, 1);
                        auto desc_b = mma::sm90::make_smem_desc(
                            smem_b[stage_idx] + wg_n_idx * BLOCK_K + k_off, 1);
                        WGMMA::wgmma(desc_a, desc_b, accum, k);
                    }
                    ptx::warpgroup_commit_batch();
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_wait<0>();

                    arrive_empty_barrier(stage_idx);

                    // L2 second half: same SFA half, still choose weight SF by N chunk.
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const float l2_sf = (i < 16u) ? l2_sf_lo : l2_sf_hi;
                        final_accum[i*4+0] += scale_a_0_hi * l2_sf * accum[i*4+0];
                        final_accum[i*4+1] += scale_a_0_hi * l2_sf * accum[i*4+1];
                        final_accum[i*4+2] += scale_a_1_hi * l2_sf * accum[i*4+2];
                        final_accum[i*4+3] += scale_a_1_hi * l2_sf * accum[i*4+3];
                    }
                    }
                }
                }
                }

                if constexpr (kBF16ScaledAccum and kSwapABActive) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                        const float2 pair =
                            __bfloat1622float2(swap_final_bf16[i]);
                        final_accum[2 * i] = pair.x;
                        final_accum[2 * i + 1] = pair.y;
                    }
                }
            };

            const auto run_bk256_gemm_loop = [&]() {
                if constexpr (BLOCK_K == 256 and kSwapABActive) {
                    constexpr uint32_t kL1SFKBlocks = kHidden / kGranK;
                    constexpr uint32_t kL2SFKBlocks = kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFGateBlks = kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFPerExpert =
                        (kIntermediateHidden * 2 / kGranK) * kL1SFKBlocks;
                    constexpr uint32_t kL2SFPerExpert =
                        (kHidden / kGranK) * kL2SFKBlocks;
                    nv_bfloat162 swap_final_bf16[kAccumPerThread / 2];
                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                            swap_final_bf16[i] = __float2bfloat162_rn(0.0f);
                    }

                    if constexpr (kWeaveSm90SwapPipe and kNumStages >= 2 and
                                  (kBF16ScaledAccum or kNumEpilogueRegisters >= 208 or BLOCK_M <= 32)) {
                        auto run_swap_bk256_piped = [&]<uint32_t N_SWAP>() {
                            using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                            constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                            float swap_acc_0[kSwapAccum];
                            float swap_acc_1[kSwapAccum];

                            auto issue_swap_bk256 = [&]<uint32_t kPlane, uint32_t kOff, uint32_t kCnt>(
                                                        const uint32_t& s_idx, float* acc) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kCnt; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_b[s_idx] + kPlane * LOAD_BLOCK_N * kTMATileK +
                                        wg_n_idx * kTMATileK + kOff + k * SwapWGMMA::K, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_a[s_idx] + kPlane * LOAD_BLOCK_M * kTMATileK +
                                        kOff + k * SwapWGMMA::K, 1);
                                    SwapWGMMA::wgmma(desc_a, desc_b, acc, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                            };

                            if (is_linear1_phase) {
                                auto promote_swap_l1 = [&](const uint32_t& s_idx, const uint32_t& k_plane,
                                                           const float& g_sf, const float& u_sf,
                                                           float* acc) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                        ptx::warpgroup_fence_operand(acc[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t token_0 = i * 8 + col_idx * 2;
                                        const uint32_t token_1 = token_0 + 1;
                                        const float scale_0 = token_0 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + k_plane * kL2SFAHalfStride + token_0) : 0.0f;
                                        const float scale_1 = token_1 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + k_plane * kL2SFAHalfStride + token_1) : 0.0f;
                                        if constexpr (kBF16ScaledAccum) {
                                            swap_final_bf16[2 * i] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]),
                                                __floats2bfloat162_rn(scale_0 * g_sf, scale_1 * g_sf),
                                                swap_final_bf16[2 * i]);
                                            swap_final_bf16[2 * i + 1] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]),
                                                __floats2bfloat162_rn(scale_0 * u_sf, scale_1 * u_sf),
                                                swap_final_bf16[2 * i + 1]);
                                        } else {
                                            final_accum[i * 4 + 0] += scale_0 * g_sf * acc[i * 4 + 0];
                                            final_accum[i * 4 + 2] += scale_0 * u_sf * acc[i * 4 + 2];
                                            final_accum[i * 4 + 1] += scale_1 * g_sf * acc[i * 4 + 1];
                                            final_accum[i * 4 + 3] += scale_1 * u_sf * acc[i * 4 + 3];
                                        }
                                    }
                                };

                                const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                                const uint32_t up_n   = kL1SFGateBlks + gate_n;
                                const float* wsf_base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;
                                const float* wsf_gate = wsf_base + gate_n * kL1SFKBlocks;
                                const float* wsf_up   = wsf_base + up_n * kL1SFKBlocks;

                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t prev_s = stage_idx;
                                const float g_p0 = __ldg(wsf_gate + 0u);
                                const float u_p0 = __ldg(wsf_up + 0u);
                                float prev_g_p1 = __ldg(wsf_gate + 1u);
                                float prev_u_p1 = __ldg(wsf_up + 1u);

                                issue_swap_bk256.template operator()<0u, 0u, kTMATileK / SwapWGMMA::K>(prev_s, swap_acc_0);
                                issue_swap_bk256.template operator()<1u, 0u, kTMATileK / SwapWGMMA::K>(prev_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l1(prev_s, 0u, g_p0, u_p0, swap_acc_0);
                                advance_pipeline(k_block_idx);

                                for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t curr_s = stage_idx;
                                    const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                    const float curr_g_p0 = __ldg(wsf_gate + sf_k + 0u);
                                    const float curr_u_p0 = __ldg(wsf_up + sf_k + 0u);
                                    const float curr_g_p1 = __ldg(wsf_gate + sf_k + 1u);
                                    const float curr_u_p1 = __ldg(wsf_up + sf_k + 1u);

                                    issue_swap_bk256.template operator()<0u, 0u, kTMATileK / SwapWGMMA::K>(curr_s, swap_acc_0);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l1(prev_s, 1u, prev_g_p1, prev_u_p1, swap_acc_1);
                                    arrive_empty_barrier(prev_s);

                                    issue_swap_bk256.template operator()<1u, 0u, kTMATileK / SwapWGMMA::K>(curr_s, swap_acc_1);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l1(curr_s, 0u, curr_g_p0, curr_u_p0, swap_acc_0);

                                    prev_s = curr_s;
                                    prev_g_p1 = curr_g_p1;
                                    prev_u_p1 = curr_u_p1;
                                }
                                ptx::warpgroup_wait<0>();
                                promote_swap_l1(prev_s, 1u, prev_g_p1, prev_u_p1, swap_acc_1);
                                arrive_empty_barrier(prev_s);
                            } else {
                                auto promote_swap_l2 = [&](const uint32_t& s_idx, const uint32_t& sf_grp,
                                                           const float& w_sf, float* acc) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                        ptx::warpgroup_fence_operand(acc[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t token_0 = i * 8 + col_idx * 2;
                                        const uint32_t token_1 = token_0 + 1;
                                        const float scale_0 = token_0 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + sf_grp * kL2SFAHalfStride + token_0) : 0.0f;
                                        const float scale_1 = token_1 < valid_m ?
                                            ptx::ld_shared(smem_sfa[s_idx] + sf_grp * kL2SFAHalfStride + token_1) : 0.0f;
                                        if constexpr (kBF16ScaledAccum) {
                                            swap_final_bf16[2 * i] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]),
                                                __floats2bfloat162_rn(scale_0 * w_sf, scale_1 * w_sf),
                                                swap_final_bf16[2 * i]);
                                            swap_final_bf16[2 * i + 1] = __hfma2(
                                                __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]),
                                                __floats2bfloat162_rn(scale_0 * w_sf, scale_1 * w_sf),
                                                swap_final_bf16[2 * i + 1]);
                                        } else {
                                            final_accum[i * 4 + 0] += scale_0 * w_sf * acc[i * 4 + 0];
                                            final_accum[i * 4 + 2] += scale_0 * w_sf * acc[i * 4 + 2];
                                            final_accum[i * 4 + 1] += scale_1 * w_sf * acc[i * 4 + 1];
                                            final_accum[i * 4 + 3] += scale_1 * w_sf * acc[i * 4 + 3];
                                        }
                                    }
                                };

                                const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                                const float* wsf_base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t prev_s = stage_idx;
                                const float wsf_p0 = __ldg(wsf_base + 0u);
                                float prev_wsf_p1 = __ldg(wsf_base + 1u);

                                issue_swap_bk256.template operator()<0u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_0);
                                issue_swap_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 0u, wsf_p0, swap_acc_0);

                                issue_swap_bk256.template operator()<1u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_0);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 1u, wsf_p0, swap_acc_1);

                                issue_swap_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(prev_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 2u, prev_wsf_p1, swap_acc_0);
                                advance_pipeline(k_block_idx);

                                for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t curr_s = stage_idx;
                                    const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                    const float curr_wsf_p0 = __ldg(wsf_base + sf_k + 0u);
                                    const float curr_wsf_p1 = __ldg(wsf_base + sf_k + 1u);

                                    issue_swap_bk256.template operator()<0u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_0);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(prev_s, 3u, prev_wsf_p1, swap_acc_1);
                                    arrive_empty_barrier(prev_s);

                                    issue_swap_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_1);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(curr_s, 0u, curr_wsf_p0, swap_acc_0);

                                    issue_swap_bk256.template operator()<1u, 0u, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_0);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(curr_s, 1u, curr_wsf_p0, swap_acc_1);

                                    issue_swap_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / SwapWGMMA::K>(curr_s, swap_acc_1);
                                    ptx::warpgroup_wait<1>();
                                    promote_swap_l2(curr_s, 2u, curr_wsf_p1, swap_acc_0);

                                    prev_s = curr_s;
                                    prev_wsf_p1 = curr_wsf_p1;
                                }
                                ptx::warpgroup_wait<0>();
                                promote_swap_l2(prev_s, 3u, prev_wsf_p1, swap_acc_1);
                                arrive_empty_barrier(prev_s);
                            }
                        };

                        const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                        if constexpr (BLOCK_M == 16) {
                            if (n_swap <= 8) run_swap_bk256_piped.template operator()<8>();
                            else             run_swap_bk256_piped.template operator()<16>();
                        } else if constexpr (BLOCK_M == 32) {
                            if (n_swap <= 8)       run_swap_bk256_piped.template operator()<8>();
                            else if (n_swap <= 16) run_swap_bk256_piped.template operator()<16>();
                            else if (n_swap <= 24) run_swap_bk256_piped.template operator()<24>();
                            else                   run_swap_bk256_piped.template operator()<32>();
                        } else {
#if !(defined(SM90_MOE_FULL_NSWAP) && SM90_MOE_FULL_NSWAP)
                            if (n_swap <= 8)       run_swap_bk256_piped.template operator()<8>();
                            else if (n_swap <= 16) run_swap_bk256_piped.template operator()<16>();
                            else if (n_swap <= 32) run_swap_bk256_piped.template operator()<32>();
                            else                   run_swap_bk256_piped.template operator()<64>();
#else
                            switch (n_swap) {
                                case 0:
                                case 8:  run_swap_bk256_piped.template operator()<8>();  break;
                                case 16: run_swap_bk256_piped.template operator()<16>(); break;
                                case 24: run_swap_bk256_piped.template operator()<24>(); break;
                                case 32: run_swap_bk256_piped.template operator()<32>(); break;
                                case 40: run_swap_bk256_piped.template operator()<40>(); break;
                                case 48: run_swap_bk256_piped.template operator()<48>(); break;
                                case 56: run_swap_bk256_piped.template operator()<56>(); break;
                                default: run_swap_bk256_piped.template operator()<64>(); break;
                            }
#endif
                        }
                    } else {
                    auto run_swap_ab_bk256_step = [&]<uint32_t N_SWAP>(const uint32_t& k_block_idx) {
                        using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                        constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                        float swap_accum[kSwapAccum];

                        if (is_linear1_phase) {
                            const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                            #pragma unroll
                            for (uint32_t k_plane = 0; k_plane < kNumTMATilesPerStage; ++ k_plane) {
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float gate_sf = __ldg(base + gate_n * kL1SFKBlocks + sf_k);
                                const float up_sf   = __ldg(base + up_n * kL1SFKBlocks + sf_k);

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kTMATileK / SwapWGMMA::K; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_b[stage_idx] + k_plane * LOAD_BLOCK_N * kTMATileK +
                                        wg_n_idx * kTMATileK + k * SwapWGMMA::K, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_a[stage_idx] + k_plane * LOAD_BLOCK_M * kTMATileK +
                                        k * SwapWGMMA::K, 1);
                                    SwapWGMMA::wgmma(desc_a, desc_b, swap_accum, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_wait<0>();

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + k_plane * kL2SFAHalfStride + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + k_plane * kL2SFAHalfStride + token_1) : 0.0f;
                                    if constexpr (kBF16ScaledAccum) {
                                        swap_final_bf16[2 * i] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i], swap_accum[4 * i + 1]),
                                            __floats2bfloat162_rn(scale_0 * gate_sf, scale_1 * gate_sf),
                                            swap_final_bf16[2 * i]);
                                        swap_final_bf16[2 * i + 1] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i + 2], swap_accum[4 * i + 3]),
                                            __floats2bfloat162_rn(scale_0 * up_sf, scale_1 * up_sf),
                                            swap_final_bf16[2 * i + 1]);
                                    } else {
                                        final_accum[i * 4 + 0] += scale_0 * gate_sf * swap_accum[i * 4 + 0];
                                        final_accum[i * 4 + 2] += scale_0 * up_sf * swap_accum[i * 4 + 2];
                                        final_accum[i * 4 + 1] += scale_1 * gate_sf * swap_accum[i * 4 + 1];
                                        final_accum[i * 4 + 3] += scale_1 * up_sf * swap_accum[i * 4 + 3];
                                    }
                                }
                            }
                            arrive_empty_barrier(stage_idx);
                        } else {
                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert;

                            #pragma unroll
                            for (uint32_t sf_group = 0; sf_group < kNumL2SFAKGroups; ++ sf_group) {
                                const uint32_t k_plane = sf_group / 2u;
                                const uint32_t k_offset = (sf_group & 1u) * kL2ActsSFGranK;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float l2_sf = __ldg(base + sf_n * kL2SFKBlocks + sf_k);

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kL2ActsSFGranK / SwapWGMMA::K; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_b[stage_idx] + k_plane * LOAD_BLOCK_N * kTMATileK +
                                        wg_n_idx * kTMATileK + k_offset + k * SwapWGMMA::K, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_a[stage_idx] + k_plane * LOAD_BLOCK_M * kTMATileK +
                                        k_offset + k * SwapWGMMA::K, 1);
                                    SwapWGMMA::wgmma(desc_a, desc_b, swap_accum, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(swap_accum[i]);
                                ptx::warpgroup_wait<0>();

                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + sf_group * kL2SFAHalfStride + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + sf_group * kL2SFAHalfStride + token_1) : 0.0f;
                                    if constexpr (kBF16ScaledAccum) {
                                        swap_final_bf16[2 * i] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i], swap_accum[4 * i + 1]),
                                            __floats2bfloat162_rn(scale_0 * l2_sf, scale_1 * l2_sf),
                                            swap_final_bf16[2 * i]);
                                        swap_final_bf16[2 * i + 1] = __hfma2(
                                            __floats2bfloat162_rn(swap_accum[4 * i + 2], swap_accum[4 * i + 3]),
                                            __floats2bfloat162_rn(scale_0 * l2_sf, scale_1 * l2_sf),
                                            swap_final_bf16[2 * i + 1]);
                                    } else {
                                        final_accum[i * 4 + 0] += scale_0 * l2_sf * swap_accum[i * 4 + 0];
                                        final_accum[i * 4 + 2] += scale_0 * l2_sf * swap_accum[i * 4 + 2];
                                        final_accum[i * 4 + 1] += scale_1 * l2_sf * swap_accum[i * 4 + 1];
                                        final_accum[i * 4 + 3] += scale_1 * l2_sf * swap_accum[i * 4 + 3];
                                    }
                                }
                            }
                            arrive_empty_barrier(stage_idx);
                        }
                    };

                    const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                         advance_pipeline(k_block_idx)) {
                        full_barriers[stage_idx]->wait(phase);
                        if constexpr (BLOCK_M == 16) {
                            if (n_swap <= 8) run_swap_ab_bk256_step.template operator()<8>(k_block_idx);
                            else             run_swap_ab_bk256_step.template operator()<16>(k_block_idx);
                        } else if constexpr (BLOCK_M == 32) {
                            if (n_swap <= 8)       run_swap_ab_bk256_step.template operator()<8>(k_block_idx);
                            else if (n_swap <= 16) run_swap_ab_bk256_step.template operator()<16>(k_block_idx);
                            else if (n_swap <= 24) run_swap_ab_bk256_step.template operator()<24>(k_block_idx);
                            else                   run_swap_ab_bk256_step.template operator()<32>(k_block_idx);
                        } else {
                            switch (n_swap) {
                                case 8:  run_swap_ab_bk256_step.template operator()<8>(k_block_idx);  break;
                                case 16: run_swap_ab_bk256_step.template operator()<16>(k_block_idx); break;
                                case 24: run_swap_ab_bk256_step.template operator()<24>(k_block_idx); break;
                                case 32: run_swap_ab_bk256_step.template operator()<32>(k_block_idx); break;
                                case 40: run_swap_ab_bk256_step.template operator()<40>(k_block_idx); break;
                                case 48: run_swap_ab_bk256_step.template operator()<48>(k_block_idx); break;
                                case 56: run_swap_ab_bk256_step.template operator()<56>(k_block_idx); break;
                                default: run_swap_ab_bk256_step.template operator()<64>(k_block_idx); break;
                            }
                        }
                    }
                    }

                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                            const float2 pair = __bfloat1622float2(swap_final_bf16[i]);
                            final_accum[2 * i] = pair.x;
                            final_accum[2 * i + 1] = pair.y;
                        }
                    }
                } else if constexpr (BLOCK_K == 256) {
                    constexpr uint32_t kL1SFKBlocks = kHidden / kGranK;
                    constexpr uint32_t kL2SFKBlocks =
                        kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFGateBlks =
                        kIntermediateHidden / kGranK;
                    constexpr uint32_t kL1SFPerExpert =
                        (kIntermediateHidden * 2 / kGranK) * kL1SFKBlocks;
                    constexpr uint32_t kL2SFPerExpert =
                        (kHidden / kGranK) * kL2SFKBlocks;
                    nv_bfloat162 final_bf16[kAccumPerThread / 2];
                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                            final_bf16[i] = __float2bfloat162_rn(0.0f);
                    }

                    const auto issue_wgmma = [&]<uint32_t kNumWGMMAs>(
                                                     const uint32_t& k_plane,
                                                     const uint32_t& k_offset) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumWGMMAs; ++ k) {
                            auto desc_a = mma::sm90::make_smem_desc(
                                smem_a[stage_idx] +
                                    k_plane * LOAD_BLOCK_M * kTMATileK +
                                    row_block_offset * kTMATileK + k_offset +
                                    k * WGMMA::K,
                                1);
                            auto desc_b = mma::sm90::make_smem_desc(
                                smem_b[stage_idx] +
                                    k_plane * LOAD_BLOCK_N * kTMATileK +
                                    wg_n_idx * kTMATileK + k_offset +
                                    k * WGMMA::K,
                                1);
                            WGMMA::wgmma(desc_a, desc_b, accum, k != 0);
                        }
                        ptx::warpgroup_commit_batch();
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_wait<0>();
                    };

                    const auto promote_l1 = [&](const float& scale_a_0,
                                                 const float& scale_a_1,
                                                 const float& gate_sf,
                                                 const float& up_sf) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            const float weight_sf = (i & 1u) ? up_sf : gate_sf;
                            if constexpr (kBF16ScaledAccum) {
                                const nv_bfloat162 scale0 =
                                    __float2bfloat162_rn(scale_a_0 * weight_sf);
                                const nv_bfloat162 scale1 =
                                    __float2bfloat162_rn(scale_a_1 * weight_sf);
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i], accum[4 * i + 1]),
                                    scale0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i + 2], accum[4 * i + 3]),
                                    scale1, final_bf16[2 * i + 1]);
                            } else {
                                final_accum[i*4+0] +=
                                    scale_a_0 * weight_sf * accum[i*4+0];
                                final_accum[i*4+1] +=
                                    scale_a_0 * weight_sf * accum[i*4+1];
                                final_accum[i*4+2] +=
                                    scale_a_1 * weight_sf * accum[i*4+2];
                                final_accum[i*4+3] +=
                                    scale_a_1 * weight_sf * accum[i*4+3];
                            }
                        }
                    };
                    const auto promote_l2 = [&](const float& scale_a_0,
                                                 const float& scale_a_1,
                                                 const float& l2_sf_lo,
                                                 const float& l2_sf_hi) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            const float weight_sf =
                                (WG_BLOCK_N > 128 and i >= 16u) ?
                                    l2_sf_hi : l2_sf_lo;
                            if constexpr (kBF16ScaledAccum) {
                                const nv_bfloat162 scale0 =
                                    __float2bfloat162_rn(scale_a_0 * weight_sf);
                                const nv_bfloat162 scale1 =
                                    __float2bfloat162_rn(scale_a_1 * weight_sf);
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i], accum[4 * i + 1]),
                                    scale0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(
                                        accum[4 * i + 2], accum[4 * i + 3]),
                                    scale1, final_bf16[2 * i + 1]);
                            } else {
                                final_accum[i*4+0] +=
                                    scale_a_0 * weight_sf * accum[i*4+0];
                                final_accum[i*4+1] +=
                                    scale_a_0 * weight_sf * accum[i*4+1];
                                final_accum[i*4+2] +=
                                    scale_a_1 * weight_sf * accum[i*4+2];
                                final_accum[i*4+3] +=
                                    scale_a_1 * weight_sf * accum[i*4+3];
                            }
                        }
                    };

                    if constexpr (kWeaveSm90PipeWgmma and not MegaMoEPhase::is_fused and
                                  kBF16ScaledAccum and WG_BLOCK_N == 128 and
                                  kNumStages >= 2 and kNumEpilogueRegisters >= 208) {
                        float accum_1[kAccumPerThread];
                        const auto issue_async_bk256 =
                            [&]<uint32_t kPlane, uint32_t kOffset, uint32_t kNumWGMMAs>(
                                const uint32_t& s_idx, float* acc) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < kNumWGMMAs; ++ k) {
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_a[s_idx] +
                                            kPlane * LOAD_BLOCK_M * kTMATileK +
                                            row_block_offset * kTMATileK + kOffset +
                                            k * WGMMA::K,
                                        1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_b[s_idx] +
                                            kPlane * LOAD_BLOCK_N * kTMATileK +
                                            wg_n_idx * kTMATileK + kOffset +
                                            k * WGMMA::K,
                                        1);
                                    WGMMA::wgmma(desc_a, desc_b, acc, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                            };

                        const auto promote_l1_buf = [&](float* acc,
                                                        const float& sa0, const float& sa1,
                                                        const float& g_sf, const float& u_sf) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                const float w_sf = (i & 1u) ? u_sf : g_sf;
                                const nv_bfloat162 s0 = __float2bfloat162_rn(sa0 * w_sf);
                                const nv_bfloat162 s1 = __float2bfloat162_rn(sa1 * w_sf);
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]), s0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]), s1, final_bf16[2 * i + 1]);
                            }
                        };

                        const auto promote_l2_buf = [&](float* acc,
                                                        const float& sa0, const float& sa1,
                                                        const float& w_sf) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            const nv_bfloat162 s0 = __float2bfloat162_rn(sa0 * w_sf);
                            const nv_bfloat162 s1 = __float2bfloat162_rn(sa1 * w_sf);
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                final_bf16[2 * i] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]), s0, final_bf16[2 * i]);
                                final_bf16[2 * i + 1] = __hfma2(
                                    __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]), s1, final_bf16[2 * i + 1]);
                            }
                        };

                        if (is_linear1_phase) {
                            const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base     = l1_weights_sf + local_expert_idx * kL1SFPerExpert;
                            const float* wsf_gate = base + gate_n * kL1SFKBlocks;
                            const float* wsf_up   = base + up_n * kL1SFKBlocks;

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t prev_s = stage_idx;
                            const float sa0_p0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r0);
                            const float sa1_p0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r1);
                            float prev_sa0_p1  = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r0);
                            float prev_sa1_p1  = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r1);
                            const float g_p0   = __ldg(wsf_gate + 0u);
                            const float u_p0   = __ldg(wsf_up + 0u);
                            float prev_g_p1    = __ldg(wsf_gate + 1u);
                            float prev_u_p1    = __ldg(wsf_up + 1u);

                            issue_async_bk256.template operator()<0u, 0u, kTMATileK / WGMMA::K>(prev_s, accum);
                            issue_async_bk256.template operator()<1u, 0u, kTMATileK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l1_buf(accum, sa0_p0, sa1_p0, g_p0, u_p0);
                            advance_pipeline(k_block_idx);

                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                const float curr_sa0_p0 = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r0);
                                const float curr_sa1_p0 = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r1);
                                const float curr_sa0_p1 = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_p1 = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r1);
                                const float curr_g_p0   = __ldg(wsf_gate + sf_k + 0u);
                                const float curr_u_p0   = __ldg(wsf_up + sf_k + 0u);
                                const float curr_g_p1   = __ldg(wsf_gate + sf_k + 1u);
                                const float curr_u_p1   = __ldg(wsf_up + sf_k + 1u);

                                issue_async_bk256.template operator()<0u, 0u, kTMATileK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                arrive_empty_barrier(prev_s);
                                promote_l1_buf(accum_1, prev_sa0_p1, prev_sa1_p1, prev_g_p1, prev_u_p1);

                                issue_async_bk256.template operator()<1u, 0u, kTMATileK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l1_buf(accum, curr_sa0_p0, curr_sa1_p0, curr_g_p0, curr_u_p0);

                                prev_s      = curr_s;
                                prev_sa0_p1 = curr_sa0_p1;
                                prev_sa1_p1 = curr_sa1_p1;
                                prev_g_p1   = curr_g_p1;
                                prev_u_p1   = curr_u_p1;
                            }
                            ptx::warpgroup_wait<0>();
                            arrive_empty_barrier(prev_s);
                            promote_l1_buf(accum_1, prev_sa0_p1, prev_sa1_p1, prev_g_p1, prev_u_p1);
                        } else {
                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* wsf_col = l2_weights_sf +
                                local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t prev_s = stage_idx;
                            const float sa0_0 = ptx::ld_shared(smem_sfa[prev_s] + 0u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_0 = ptx::ld_shared(smem_sfa[prev_s] + 0u * kL2SFAHalfStride + row_offset_r1);
                            const float sa0_1 = ptx::ld_shared(smem_sfa[prev_s] + 1u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_1 = ptx::ld_shared(smem_sfa[prev_s] + 1u * kL2SFAHalfStride + row_offset_r1);
                            const float sa0_2 = ptx::ld_shared(smem_sfa[prev_s] + 2u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_2 = ptx::ld_shared(smem_sfa[prev_s] + 2u * kL2SFAHalfStride + row_offset_r1);
                            float prev_sa0_3  = ptx::ld_shared(smem_sfa[prev_s] + 3u * kL2SFAHalfStride + row_offset_r0);
                            float prev_sa1_3  = ptx::ld_shared(smem_sfa[prev_s] + 3u * kL2SFAHalfStride + row_offset_r1);
                            const float wsf_p0 = __ldg(wsf_col + 0u);
                            float prev_wsf_p1  = __ldg(wsf_col + 1u);

                            issue_async_bk256.template operator()<0u, 0u, kL2ActsSFGranK / WGMMA::K>(prev_s, accum);
                            issue_async_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, sa0_0, sa1_0, wsf_p0);

                            issue_async_bk256.template operator()<1u, 0u, kL2ActsSFGranK / WGMMA::K>(prev_s, accum);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum_1, sa0_1, sa1_1, wsf_p0);

                            issue_async_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, sa0_2, sa1_2, prev_wsf_p1);
                            advance_pipeline(k_block_idx);

                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                const float curr_sa0_0  = ptx::ld_shared(smem_sfa[curr_s] + 0u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_0  = ptx::ld_shared(smem_sfa[curr_s] + 0u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_1  = ptx::ld_shared(smem_sfa[curr_s] + 1u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_1  = ptx::ld_shared(smem_sfa[curr_s] + 1u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_2  = ptx::ld_shared(smem_sfa[curr_s] + 2u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_2  = ptx::ld_shared(smem_sfa[curr_s] + 2u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_3  = ptx::ld_shared(smem_sfa[curr_s] + 3u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_3  = ptx::ld_shared(smem_sfa[curr_s] + 3u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_wsf_p0 = __ldg(wsf_col + sf_k + 0u);
                                const float curr_wsf_p1 = __ldg(wsf_col + sf_k + 1u);

                                issue_async_bk256.template operator()<0u, 0u, kL2ActsSFGranK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                arrive_empty_barrier(prev_s);
                                promote_l2_buf(accum_1, prev_sa0_3, prev_sa1_3, prev_wsf_p1);

                                issue_async_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum, curr_sa0_0, curr_sa1_0, curr_wsf_p0);

                                issue_async_bk256.template operator()<1u, 0u, kL2ActsSFGranK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum_1, curr_sa0_1, curr_sa1_1, curr_wsf_p0);

                                issue_async_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum, curr_sa0_2, curr_sa1_2, curr_wsf_p1);

                                prev_s      = curr_s;
                                prev_sa0_3  = curr_sa0_3;
                                prev_sa1_3  = curr_sa1_3;
                                prev_wsf_p1 = curr_wsf_p1;
                            }
                            ptx::warpgroup_wait<0>();
                            arrive_empty_barrier(prev_s);
                            promote_l2_buf(accum_1, prev_sa0_3, prev_sa1_3, prev_wsf_p1);
                        }
                    } else {
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                         advance_pipeline(k_block_idx)) {
                        full_barriers[stage_idx]->wait(phase);

                        if (is_linear1_phase) {
                            const uint32_t gate_n =
                                (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf +
                                local_expert_idx * kL1SFPerExpert;
                            #pragma unroll
                            for (uint32_t k_plane = 0;
                                 k_plane < kNumTMATilesPerStage; ++ k_plane) {
                                const float scale_a_0 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        k_plane * kL2SFAHalfStride + row_offset_r0);
                                const float scale_a_1 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        k_plane * kL2SFAHalfStride + row_offset_r1);
                                const uint32_t sf_k =
                                    k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float gate_sf =
                                    __ldg(base + gate_n * kL1SFKBlocks + sf_k);
                                const float up_sf =
                                    __ldg(base + up_n * kL1SFKBlocks + sf_k);
                                issue_wgmma.template operator()<
                                    kTMATileK / WGMMA::K>(k_plane, 0);
                                promote_l1(
                                    scale_a_0, scale_a_1, gate_sf, up_sf);
                            }
                        } else {
                            const uint32_t sf_n =
                                (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* base = l2_weights_sf +
                                local_expert_idx * kL2SFPerExpert;
                            #pragma unroll
                            for (uint32_t sf_group = 0;
                                 sf_group < kNumL2SFAKGroups; ++ sf_group) {
                                const uint32_t k_plane = sf_group / 2u;
                                const uint32_t k_offset =
                                    (sf_group & 1u) * kL2ActsSFGranK;
                                const uint32_t sf_k =
                                    k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float scale_a_0 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        sf_group * kL2SFAHalfStride + row_offset_r0);
                                const float scale_a_1 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        sf_group * kL2SFAHalfStride + row_offset_r1);
                                const float l2_sf_lo =
                                    __ldg(base + sf_n * kL2SFKBlocks + sf_k);
                                const float l2_sf_hi = WG_BLOCK_N > 128 ?
                                    __ldg(base +
                                          (sf_n + 1u) * kL2SFKBlocks + sf_k) :
                                    l2_sf_lo;
                                issue_wgmma.template operator()<
                                    kL2ActsSFGranK / WGMMA::K>(
                                        k_plane, k_offset);
                                promote_l2(scale_a_0, scale_a_1,
                                           l2_sf_lo, l2_sf_hi);
                            }
                        }
                        arrive_empty_barrier(stage_idx);
                    }
                    }

                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                            const float2 pair = __bfloat1622float2(final_bf16[i]);
                            final_accum[2 * i] = pair.x;
                            final_accum[2 * i + 1] = pair.y;
                        }
                    }
                }
            };

            const auto run_bf16_scaled_accum_gemm_loop = [&]() {
                DG_STATIC_ASSERT(not kBF16ScaledAccum or
                                 kSwapABActive or
                                 (WG_BLOCK_M == 64 and
                                  (WG_BLOCK_N == 128 or WG_BLOCK_N == 256) and
                                  not kSwapABActive),
                                 "BF16 scaled accumulation expects swap-AB or non-swap M64N128/N256");
                nv_bfloat162 final_bf16[kAccumPerThread / 2];
                #pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                    final_bf16[i] = __float2bfloat162_rn(0.0f);

                constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFPerExpert =
                    (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                constexpr uint32_t kL2SFPerExpert =
                    (kHidden / 128) * kL2SFKBlocks;

                const auto issue_wgmma = [&]<uint32_t kOffset,
                                              uint32_t kNumWGMMAs>() {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                        ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_arrive();
                    #pragma unroll
                    for (uint32_t k = 0; k < kNumWGMMAs; ++ k) {
                        auto desc_a = mma::sm90::make_smem_desc(
                            smem_a[stage_idx] + row_block_offset * BLOCK_K +
                                kOffset + k * WGMMA::K, 1);
                        auto desc_b = mma::sm90::make_smem_desc(
                            smem_b[stage_idx] + wg_n_idx * BLOCK_K +
                                kOffset + k * WGMMA::K, 1);
                        WGMMA::wgmma(desc_a, desc_b, accum, k);
                    }
                    ptx::warpgroup_commit_batch();
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                        ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_wait<0>();
                };

                const auto promote_l1 = [&](const float& scale_a_0,
                                             const float& scale_a_1,
                                             const float& gate_sf,
                                             const float& up_sf) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const float weight_sf = (i & 1u) ? up_sf : gate_sf;
                        const nv_bfloat162 scale0 =
                            __float2bfloat162_rn(scale_a_0 * weight_sf);
                        const nv_bfloat162 scale1 =
                            __float2bfloat162_rn(scale_a_1 * weight_sf);
                        final_bf16[2 * i] = __hfma2(
                            __floats2bfloat162_rn(
                                accum[4 * i], accum[4 * i + 1]),
                            scale0, final_bf16[2 * i]);
                        final_bf16[2 * i + 1] = __hfma2(
                            __floats2bfloat162_rn(
                                accum[4 * i + 2], accum[4 * i + 3]),
                            scale1, final_bf16[2 * i + 1]);
                    }
                };
                const auto promote_l2 = [&](const float& scale_a_0,
                                             const float& scale_a_1,
                                             const float& weight_sf_lo,
                                             const float& weight_sf_hi) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const bool high_n = WG_BLOCK_N > 128 and i >= 16u;
                        const float weight_sf = high_n ? weight_sf_hi : weight_sf_lo;
                        const nv_bfloat162 scale0 =
                            __float2bfloat162_rn(scale_a_0 * weight_sf);
                        const nv_bfloat162 scale1 =
                            __float2bfloat162_rn(scale_a_1 * weight_sf);
                        final_bf16[2 * i] = __hfma2(
                            __floats2bfloat162_rn(
                                accum[4 * i], accum[4 * i + 1]),
                            scale0, final_bf16[2 * i]);
                        final_bf16[2 * i + 1] = __hfma2(
                            __floats2bfloat162_rn(
                                accum[4 * i + 2], accum[4 * i + 3]),
                            scale1, final_bf16[2 * i + 1]);
                    }
                };

                if constexpr (kWeaveSm90PipeWgmma and WG_BLOCK_N == 128 and BLOCK_K == 128 and kNumStages >= 3) {
                    float accum_1[kAccumPerThread];
                    const auto issue_async = [&]<uint32_t kOff, uint32_t kCnt>(
                                                 const uint32_t& s_idx, float* acc) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < kCnt; ++ k) {
                            auto desc_a = mma::sm90::make_smem_desc(
                                smem_a[s_idx] + row_block_offset * BLOCK_K + kOff + k * WGMMA::K, 1);
                            auto desc_b = mma::sm90::make_smem_desc(
                                smem_b[s_idx] + wg_n_idx * BLOCK_K + kOff + k * WGMMA::K, 1);
                            WGMMA::wgmma(desc_a, desc_b, acc, k);
                        }
                        ptx::warpgroup_commit_batch();
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);
                    };
                    const auto promote_l1_buf = [&](float* acc,
                                                    const float& sa0, const float& sa1,
                                                    const float& g_sf, const float& u_sf) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            const float w_sf = (i & 1u) ? u_sf : g_sf;
                            const nv_bfloat162 s0 = __float2bfloat162_rn(sa0 * w_sf);
                            const nv_bfloat162 s1 = __float2bfloat162_rn(sa1 * w_sf);
                            final_bf16[2 * i] = __hfma2(
                                __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]), s0, final_bf16[2 * i]);
                            final_bf16[2 * i + 1] = __hfma2(
                                __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]), s1, final_bf16[2 * i + 1]);
                        }
                    };
                    const auto promote_l2_buf = [&](float* acc,
                                                    const float& sa0, const float& sa1,
                                                    const float& w_sf) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);
                        const nv_bfloat162 s0 = __float2bfloat162_rn(sa0 * w_sf);
                        const nv_bfloat162 s1 = __float2bfloat162_rn(sa1 * w_sf);
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            final_bf16[2 * i] = __hfma2(
                                __floats2bfloat162_rn(acc[4 * i], acc[4 * i + 1]), s0, final_bf16[2 * i]);
                            final_bf16[2 * i + 1] = __hfma2(
                                __floats2bfloat162_rn(acc[4 * i + 2], acc[4 * i + 3]), s1, final_bf16[2 * i + 1]);
                        }
                    };

                    if (is_linear1_phase) {
                        const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                        const uint32_t up_n = kL1SFGateBlks + gate_n;
                        const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                        uint32_t k_block_idx = 0;
                        full_barriers[stage_idx]->wait(phase);
                        uint32_t s0 = stage_idx;
                        float sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                        float sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                        float g0 = __ldg(base + gate_n * kL1SFKBlocks + 0);
                        float u0 = __ldg(base + up_n * kL1SFKBlocks + 0);
                        issue_async.template operator()<0, BLOCK_K / WGMMA::K>(s0, accum);
                        advance_pipeline(k_block_idx);

                        const uint32_t num_pairs = num_k_blocks / 2u;
                        uint32_t s1 = 0;
                        float sa0_1 = 0.0f, sa1_1 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                        for (uint32_t pair = 0; ; ++ pair) {
                            full_barriers[stage_idx]->wait(phase);
                            s1 = stage_idx;
                            sa0_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r0);
                            sa1_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r1);
                            g1 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                            u1 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                            issue_async.template operator()<0, BLOCK_K / WGMMA::K>(s1, accum_1);
                            advance_pipeline(k_block_idx);

                            ptx::warpgroup_wait<1>();
                            arrive_empty_barrier(s0);
                            promote_l1_buf(accum, sa0_0, sa1_0, g0, u0);

                            if (pair + 1u == num_pairs) break;

                            full_barriers[stage_idx]->wait(phase);
                            s0 = stage_idx;
                            sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                            sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                            g0 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                            u0 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                            issue_async.template operator()<0, BLOCK_K / WGMMA::K>(s0, accum);
                            advance_pipeline(k_block_idx);

                            ptx::warpgroup_wait<1>();
                            arrive_empty_barrier(s1);
                            promote_l1_buf(accum_1, sa0_1, sa1_1, g1, u1);
                        }
                        ptx::warpgroup_wait<0>();
                        arrive_empty_barrier(s1);
                        promote_l1_buf(accum_1, sa0_1, sa1_1, g1, u1);
                    } else {
                        const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                        const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                        uint32_t k_block_idx = 0;
                        full_barriers[stage_idx]->wait(phase);
                        uint32_t prev_s = stage_idx;
                        const float sa0_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r0);
                        const float sa1_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r1);
                        float prev_sa0_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r0);
                        float prev_sa1_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r1);
                        float prev_wsf = __ldg(base + 0);

                        issue_async.template operator()<0, (BLOCK_K / 2) / WGMMA::K>(prev_s, accum);
                        issue_async.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / WGMMA::K>(prev_s, accum_1);
                        ptx::warpgroup_wait<1>();
                        promote_l2_buf(accum, sa0_lo_0, sa1_lo_0, prev_wsf);
                        advance_pipeline(k_block_idx);

                        for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                            full_barriers[stage_idx]->wait(phase);
                            const uint32_t curr_s = stage_idx;
                            const float curr_sa0_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r0);
                            const float curr_sa1_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r1);
                            const float curr_sa0_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r0);
                            const float curr_sa1_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r1);
                            const float curr_wsf = __ldg(base + k_block_idx);

                            issue_async.template operator()<0, (BLOCK_K / 2) / WGMMA::K>(curr_s, accum);
                            ptx::warpgroup_wait<1>();
                            arrive_empty_barrier(prev_s);
                            promote_l2_buf(accum_1, prev_sa0_hi, prev_sa1_hi, prev_wsf);

                            issue_async.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / WGMMA::K>(curr_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, curr_sa0_lo, curr_sa1_lo, curr_wsf);

                            prev_s = curr_s;
                            prev_sa0_hi = curr_sa0_hi;
                            prev_sa1_hi = curr_sa1_hi;
                            prev_wsf = curr_wsf;
                        }
                        ptx::warpgroup_wait<0>();
                        arrive_empty_barrier(prev_s);
                        promote_l2_buf(accum_1, prev_sa0_hi, prev_sa1_hi, prev_wsf);
                    }
                } else {
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                     advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    const float scale_a_0_lo =
                        ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                    const float scale_a_1_lo =
                        ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);

                    if (is_linear1_phase) {
                        const uint32_t gate_n =
                            (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                        const uint32_t up_n = kL1SFGateBlks + gate_n;
                        const float* base = l1_weights_sf +
                            local_expert_idx * kL1SFPerExpert + k_block_idx;
                        const float gate_sf =
                            __ldg(base + gate_n * kL1SFKBlocks);
                        const float up_sf =
                            __ldg(base + up_n * kL1SFKBlocks);
                        issue_wgmma.template operator()<
                            0, BLOCK_K / WGMMA::K>();
                        arrive_empty_barrier(stage_idx);
                        promote_l1(
                            scale_a_0_lo, scale_a_1_lo, gate_sf, up_sf);
                    } else {
                        const float scale_a_0_hi = ptx::ld_shared(
                            smem_sfa[stage_idx] + kL2SFAHalfStride +
                                row_offset_r0);
                        const float scale_a_1_hi = ptx::ld_shared(
                            smem_sfa[stage_idx] + kL2SFAHalfStride +
                                row_offset_r1);
                        const uint32_t sf_n =
                            (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                        const float* base = l2_weights_sf +
                            local_expert_idx * kL2SFPerExpert + k_block_idx;
                        const float l2_sf_lo =
                            __ldg(base + sf_n * kL2SFKBlocks);
                        const float l2_sf_hi = WG_BLOCK_N > 128 ?
                            __ldg(base + (sf_n + 1u) * kL2SFKBlocks) :
                            l2_sf_lo;
                        issue_wgmma.template operator()<
                            0, (BLOCK_K / 2) / WGMMA::K>();
                        promote_l2(
                            scale_a_0_lo, scale_a_1_lo, l2_sf_lo, l2_sf_hi);
                        issue_wgmma.template operator()<
                            BLOCK_K / 2, (BLOCK_K / 2) / WGMMA::K>();
                        arrive_empty_barrier(stage_idx);
                        promote_l2(
                            scale_a_0_hi, scale_a_1_hi, l2_sf_lo, l2_sf_hi);
                    }
                }
                }

                #pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                    const float2 pair = __bfloat1622float2(final_bf16[i]);
                    final_accum[2 * i] = pair.x;
                    final_accum[2 * i + 1] = pair.y;
                }
            };

            // =========================================================================
            // C.3a: Pipelined FP32 Non-Swap 2-WG GEMM loop (BM=64, BN=256, WG_BN=128)
            //   Zero float* escapes; phase dead-eliminated via MegaMoEPhase::runs_*.
            //   kWeaveSm90Fp32Pipe == 1: L1 m64n128 single-buf + L2 m64n128 double-buf
            //   kWeaveSm90Fp32Pipe == 2: L1+L2 m64n128 double-buf (accum + accum_1)
            //   kWeaveSm90Fp32Pipe == 3: L1+L2 m64n128 single-buf + uniform descs + pre-wait scales
            // =========================================================================
            const auto run_fp32_piped_gemm_loop = [&]() {
                if constexpr (kWeaveSm90Fp32Pipe > 0) {
                    constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                    constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                    constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                    constexpr uint32_t kL1SFPerExpert =
                        (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                    constexpr uint32_t kL2SFPerExpert =
                        (kHidden / 128) * kL2SFKBlocks;

                    auto a_desc = mma::sm90::make_smem_desc(
                        smem_a[0] + row_block_offset * BLOCK_K, 1);
                    auto b_desc = mma::sm90::make_smem_desc(
                        smem_b[0] + wg_n_idx * BLOCK_K, 1);
                    const uint32_t a_desc_lo = __shfl_sync(0xffffffffu, a_desc.reg32_[0], 0);
                    const uint32_t b_desc_lo = __shfl_sync(0xffffffffu, b_desc.reg32_[0], 0);

#define DG_FP32_ISSUE_FULL(S_IDX, K_OFF, K_CNT, ACC_ARR) \
                    do { \
                        const uint32_t _ab = a_desc_lo + (S_IDX) * (SMEM_A_SIZE_PER_STAGE / 16u); \
                        const uint32_t _bb = b_desc_lo + (S_IDX) * (SMEM_B_SIZE_PER_STAGE / 16u); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                        ptx::warpgroup_arrive(); \
                        _Pragma("unroll") \
                        for (uint32_t _k = 0; _k < (K_CNT); ++ _k) { \
                            a_desc.reg32_[0] = _ab + ((K_OFF) + _k * WGMMA::K) / 16u; \
                            b_desc.reg32_[0] = _bb + ((K_OFF) + _k * WGMMA::K) / 16u; \
                            WGMMA::wgmma(a_desc, b_desc, (ACC_ARR), _k); \
                        } \
                        ptx::warpgroup_commit_batch(); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                    } while (0)

#define DG_FP32_PROM_L1(ACC_ARR, SG0, SU0, SG1, SU1) \
                    do { \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread / 4; ++ _i) { \
                            const float _s0 = (_i & 1u) ? (SU0) : (SG0); \
                            const float _s1 = (_i & 1u) ? (SU1) : (SG1); \
                            final_accum[_i * 4 + 0] += _s0 * (ACC_ARR)[_i * 4 + 0]; \
                            final_accum[_i * 4 + 1] += _s0 * (ACC_ARR)[_i * 4 + 1]; \
                            final_accum[_i * 4 + 2] += _s1 * (ACC_ARR)[_i * 4 + 2]; \
                            final_accum[_i * 4 + 3] += _s1 * (ACC_ARR)[_i * 4 + 3]; \
                        } \
                    } while (0)

#define DG_FP32_PROM_L2(ACC_ARR, S0, S1) \
                    do { \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread / 4; ++ _i) { \
                            final_accum[_i * 4 + 0] += (S0) * (ACC_ARR)[_i * 4 + 0]; \
                            final_accum[_i * 4 + 1] += (S0) * (ACC_ARR)[_i * 4 + 1]; \
                            final_accum[_i * 4 + 2] += (S1) * (ACC_ARR)[_i * 4 + 2]; \
                            final_accum[_i * 4 + 3] += (S1) * (ACC_ARR)[_i * 4 + 3]; \
                        } \
                    } while (0)

                    if (is_linear1_phase) {
                        if constexpr (MegaMoEPhase::runs_linear1) {
                            const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                            if constexpr (kWeaveSm90Fp32Pipe == 2) {
                                float accum_1[kAccumPerThread];
                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t s0 = stage_idx;
                                float sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                                float sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                                float g0 = __ldg(base + gate_n * kL1SFKBlocks + 0);
                                float u0 = __ldg(base + up_n * kL1SFKBlocks + 0);
                                DG_FP32_ISSUE_FULL(s0, 0u, BLOCK_K / WGMMA::K, accum);
                                float sg0_0 = sa0_0 * g0, su0_0 = sa0_0 * u0;
                                float sg1_0 = sa1_0 * g0, su1_0 = sa1_0 * u0;
                                advance_pipeline(k_block_idx);

                                bool last_is_1 = false;
                                uint32_t s1 = 0;
                                float sg0_1 = 0.0f, su0_1 = 0.0f, sg1_1 = 0.0f, su1_1 = 0.0f;
                                while (k_block_idx < num_k_blocks) {
                                    full_barriers[stage_idx]->wait(phase);
                                    s1 = stage_idx;
                                    const float sa0_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r0);
                                    const float sa1_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r1);
                                    const float g1 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u1 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    DG_FP32_ISSUE_FULL(s1, 0u, BLOCK_K / WGMMA::K, accum_1);
                                    sg0_1 = sa0_1 * g1; su0_1 = sa0_1 * u1;
                                    sg1_1 = sa1_1 * g1; su1_1 = sa1_1 * u1;
                                    advance_pipeline(k_block_idx);

                                    ptx::warpgroup_wait<1>();
                                    arrive_empty_barrier(s0);
                                    DG_FP32_PROM_L1(accum, sg0_0, su0_0, sg1_0, su1_0);
                                    last_is_1 = true;

                                    if (k_block_idx >= num_k_blocks) break;

                                    full_barriers[stage_idx]->wait(phase);
                                    s0 = stage_idx;
                                    sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                                    sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                                    g0 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    u0 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    DG_FP32_ISSUE_FULL(s0, 0u, BLOCK_K / WGMMA::K, accum);
                                    sg0_0 = sa0_0 * g0; su0_0 = sa0_0 * u0;
                                    sg1_0 = sa1_0 * g0; su1_0 = sa1_0 * u0;
                                    advance_pipeline(k_block_idx);

                                    ptx::warpgroup_wait<1>();
                                    arrive_empty_barrier(s1);
                                    DG_FP32_PROM_L1(accum_1, sg0_1, su0_1, sg1_1, su1_1);
                                    last_is_1 = false;
                                }
                                ptx::warpgroup_wait<0>();
                                if (last_is_1) {
                                    arrive_empty_barrier(s1);
                                    DG_FP32_PROM_L1(accum_1, sg0_1, su0_1, sg1_1, su1_1);
                                } else {
                                    arrive_empty_barrier(s0);
                                    DG_FP32_PROM_L1(accum, sg0_0, su0_0, sg1_0, su1_0);
                                }
                            } else {
                                // kWeaveSm90Fp32Pipe == 1 or 3: single-buf m64n128 + uniform descs + pre-wait scales
                                #pragma unroll 4
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float sa0 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                                    const float sa1 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                                    const float g_sf = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u_sf = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    DG_FP32_ISSUE_FULL(stage_idx, 0u, BLOCK_K / WGMMA::K, accum);
                                    const float sg0 = sa0 * g_sf, su0 = sa0 * u_sf;
                                    const float sg1 = sa1 * g_sf, su1 = sa1 * u_sf;
                                    ptx::warpgroup_wait<0>();
                                    arrive_empty_barrier(stage_idx);
                                    DG_FP32_PROM_L1(accum, sg0, su0, sg1, su1);
                                }
                            }
                        }
                    } else {
                        if constexpr (MegaMoEPhase::runs_linear2) {
                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                            if constexpr (kWeaveSm90Fp32Pipe == 1 or kWeaveSm90Fp32Pipe == 2) {
                                // Double-buffered L2 m64n128: hides ALL 64-K promotions behind WGMMA!
                                float accum_1[kAccumPerThread];
                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t prev_s = stage_idx;
                                const float wsf_0 = __ldg(base + 0);
                                const float s0_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r0) * wsf_0;
                                const float s1_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r1) * wsf_0;
                                float prev_s0_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r0) * wsf_0;
                                float prev_s1_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r1) * wsf_0;

                                DG_FP32_ISSUE_FULL(prev_s, 0u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                DG_FP32_ISSUE_FULL(prev_s, BLOCK_K / 2u, (BLOCK_K / 2u) / WGMMA::K, accum_1);
                                ptx::warpgroup_wait<1>();
                                DG_FP32_PROM_L2(accum, s0_lo_0, s1_lo_0);
                                advance_pipeline(k_block_idx);

                                for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t curr_s = stage_idx;
                                    const float c_wsf = __ldg(base + k_block_idx);
                                    const float c_s0_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r0) * c_wsf;
                                    const float c_s1_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r1) * c_wsf;
                                    const float c_s0_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r0) * c_wsf;
                                    const float c_s1_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r1) * c_wsf;

                                    DG_FP32_ISSUE_FULL(curr_s, 0u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                    ptx::warpgroup_wait<1>();
                                    arrive_empty_barrier(prev_s);
                                    DG_FP32_PROM_L2(accum_1, prev_s0_hi, prev_s1_hi);

                                    DG_FP32_ISSUE_FULL(curr_s, BLOCK_K / 2u, (BLOCK_K / 2u) / WGMMA::K, accum_1);
                                    ptx::warpgroup_wait<1>();
                                    DG_FP32_PROM_L2(accum, c_s0_lo, c_s1_lo);

                                    prev_s = curr_s;
                                    prev_s0_hi = c_s0_hi;
                                    prev_s1_hi = c_s1_hi;
                                }
                                ptx::warpgroup_wait<0>();
                                arrive_empty_barrier(prev_s);
                                DG_FP32_PROM_L2(accum_1, prev_s0_hi, prev_s1_hi);
                            } else {
                                // kWeaveSm90Fp32Pipe == 3: single-buf L2 m64n128 + uniform descs + pre-wait scales
                                #pragma unroll 4
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float sa0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                                    const float sa1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                                    const float sa0_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r0);
                                    const float sa1_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r1);
                                    const float w_sf = __ldg(base + k_block_idx);

                                    DG_FP32_ISSUE_FULL(stage_idx, 0u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                    const float s0_lo = sa0_lo * w_sf, s1_lo = sa1_lo * w_sf;
                                    ptx::warpgroup_wait<0>();
                                    DG_FP32_PROM_L2(accum, s0_lo, s1_lo);

                                    DG_FP32_ISSUE_FULL(stage_idx, BLOCK_K / 2u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                    const float s0_hi = sa0_hi * w_sf, s1_hi = sa1_hi * w_sf;
                                    ptx::warpgroup_wait<0>();
                                    arrive_empty_barrier(stage_idx);
                                    DG_FP32_PROM_L2(accum, s0_hi, s1_hi);
                                }
                            }
                        }
                    }

#undef DG_FP32_ISSUE_FULL
#undef DG_FP32_PROM_L1
#undef DG_FP32_PROM_L2
                }
            };

            // =========================================================================
            // C.2 Hybrid Tail L1 & L2 Epilogues (array-ref, zero float* escape,
            // zero sw0/sw1 local arrays — reuses buf in-place to save 24 regs!).
            // =========================================================================
            const auto run_hybrid_tail_l1_epilogue = [&]<uint32_t kMaxChunks, uint32_t kH1Off, size_t kBufSize>(
                                                         float (&buf)[kBufSize],
                                                         const uint32_t& out_m_idx, const uint32_t& eff_m,
                                                         const bool& allow_defer) {
                if constexpr ((kHybridTailMax > 0u or kTailFuseMax > 0u) and MegaMoEPhase::runs_linear1) {
                    if constexpr (kWeaveSm90DeferL1Tma) {
                        if (l1_tma_pending) {
                            if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                                ptx::tma_store_wait<0>();
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                            l1_tma_pending = false;
                        }
                    }
                    auto silu = [](float x) -> float {
                        const float e = kFastMath ? __expf(-x) : expf(-x);
                        const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
                        return x * sig;
                    };
                    auto clamp_gate = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(x, kActivationClamp);
                    };
                    auto clamp_up = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
                    };

                    const uint32_t num_chunks = (eff_m + 7u) / 8u;
                    const uint32_t out_col_0 = warp_idx_in_wg * 8u + row_idx;
                    const uint32_t out_col_1 = 32u + out_col_0;
                    // Rows 48..63 of smem_cd_l1 = 2048 B >= 2 WGs x 4 warps x 48 tokens x 4 B (1536 B).
                    float* const wg_amax_smem =
                        reinterpret_cast<float*>(smem_cd_l1 + 48u * L1_OUT_BLOCK_N) +
                        epilogue_wg_idx * 192u;

                    #pragma unroll
                    for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                        if (i < num_chunks) {
                            #pragma unroll
                            for (uint32_t s = 0u; s < 2u; ++ s) {
                                const uint32_t t = i * 8u + col_idx * 2u + s;
                                float v0 = 0.0f, v1 = 0.0f;
                                if (t < eff_m) {
                                    float g0 = buf[i * 4u + s];
                                    float u0 = buf[i * 4u + 2u + s];
                                    float g1 = buf[kH1Off + i * 4u + s];
                                    float u1 = buf[kH1Off + i * 4u + 2u + s];
                                    clamp_gate(g0); clamp_up(u0);
                                    clamp_gate(g1); clamp_up(u1);
                                    const float tw = __ldg(l1_topk_weights_buffer
                                        .get_data_buffer(out_m_idx + t)
                                        .template get_base_ptr<float>());
                                    v0 = silu(g0) * u0 * tw;
                                    v1 = silu(g1) * u1 * tw;
                                }
                                buf[i * 4u + s] = v0;
                                buf[kH1Off + i * 4u + s] = v1;
                                float wa = cute::max(cute::abs(v0), cute::abs(v1));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 4));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 8));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 16));
                                if (row_idx == 0u and t < eff_m) {
                                    wg_amax_smem[t * 4u + warp_idx_in_wg] = wa;
                                }
                            }
                        }
                    }

                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    auto* const sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                    const uint32_t sf_group_idx = n_block_idx * 2u + epilogue_wg_idx;
                    #pragma unroll
                    for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                        if (i < num_chunks) {
                            #pragma unroll
                            for (uint32_t s = 0u; s < 2u; ++ s) {
                                const uint32_t t = i * 8u + col_idx * 2u + s;
                                float amax = 0.0f;
                                if (t < eff_m) {
                                    const float a0 = wg_amax_smem[t * 4u + 0u];
                                    const float a1 = wg_amax_smem[t * 4u + 1u];
                                    const float a2 = wg_amax_smem[t * 4u + 2u];
                                    const float a3 = wg_amax_smem[t * 4u + 3u];
                                    amax = cute::max(cute::max(a0, a1), cute::max(a2, a3));
                                }
                                float2 ap = {amax, amax}, sfp, sfinvp;
                                sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(ap, sfp, sfinvp);
                                if (t < eff_m and warp_idx_in_wg == 0u and row_idx == 0u) {
                                    sf_base_ptr[sf_group_idx * kSFPoolStrideTokens + out_m_idx + t] = sfp.x;
                                }
                                const uint32_t q0 = (t < eff_m)
                                    ? static_cast<uint32_t>(__nv_fp8_e4m3(buf[i * 4u + s] * sfinvp.x).__x) : 0u;
                                const uint32_t q1 = (t < eff_m)
                                    ? static_cast<uint32_t>(__nv_fp8_e4m3(buf[kH1Off + i * 4u + s] * sfinvp.x).__x) : 0u;
                                const uint32_t q0_p = __shfl_xor_sync(0xffffffffu, q0, 4);
                                const uint32_t q1_p = __shfl_xor_sync(0xffffffffu, q1, 4);
                                if (t < eff_m and (row_idx & 1u) == 0u) {
                                    const uint16_t p0 = static_cast<uint16_t>(q0 | (q0_p << 8));
                                    const uint16_t p1 = static_cast<uint16_t>(q1 | (q1_p << 8));
                                    *reinterpret_cast<uint16_t*>(
                                        smem_cd_l1 + t * L1_OUT_BLOCK_N + wg_l1_out_n_idx + out_col_0) = p0;
                                    *reinterpret_cast<uint16_t*>(
                                        smem_cd_l1 + t * L1_OUT_BLOCK_N + wg_l1_out_n_idx + out_col_1) = p1;
                                }
                            }
                        }
                    }

                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                        const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output, smem_cd_l1, out_n_idx, out_m_idx);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                    if constexpr (kWeaveSm90DeferL1Tma) {
                        if (allow_defer) {
                            l1_tma_pending = true;
                        } else {
                            ptx::tma_store_wait<0>();
                        }
                    } else {
                        ptx::tma_store_wait<0>();
                    }
                }
            };

            const auto run_hybrid_tail_l2_epilogue = [&]<uint32_t kMaxChunks, uint32_t kH1Off, size_t kBufSize>(
                                                         const float (&buf)[kBufSize],
                                                         const uint32_t& out_m_idx, const uint32_t& eff_m) {
                if constexpr ((kHybridTailMax > 0u or kTailFuseMax > 0u) and MegaMoEPhase::runs_linear2) {
                    const uint32_t num_chunks = (eff_m + 7u) / 8u;
                    auto f2bf16_u32 = [](float v) -> uint32_t {
                        const nv_bfloat16 bf = __float2bfloat16_rn(v);
                        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&bf));
                    };

                    if constexpr (kScatDispActive and not kHbmScatQueueActive) {
                        if (not scat_slot_free) {
                            sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                            scat_slot_free = true;
                        }
                        if (epilogue_warp_idx == 0 and lane_idx == 0) {
                            ptx::st_shared(scat_meta_ptr, out_m_idx, n_block_idx, eff_m, 0u);
                        }
                        #pragma unroll
                        for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                            if (i < num_chunks) {
                                #pragma unroll
                                for (uint32_t s = 0u; s < 2u; ++ s) {
                                    const uint32_t t = i * 8u + col_idx * 2u + s;
                                    const uint32_t b00 = f2bf16_u32(buf[i * 4u + s]);
                                    const uint32_t b01 = f2bf16_u32(buf[i * 4u + 2u + s]);
                                    const uint32_t b10 = f2bf16_u32(buf[kH1Off + i * 4u + s]);
                                    const uint32_t b11 = f2bf16_u32(buf[kH1Off + i * 4u + 2u + s]);
                                    const uint32_t p00 = b00 | (__shfl_xor_sync(0xffffffffu, b00, 4) << 16);
                                    const uint32_t p01 = b01 | (__shfl_xor_sync(0xffffffffu, b01, 4) << 16);
                                    const uint32_t p10 = b10 | (__shfl_xor_sync(0xffffffffu, b10, 4) << 16);
                                    const uint32_t p11 = b11 | (__shfl_xor_sync(0xffffffffu, b11, 4) << 16);
                                    if (t < eff_m and (row_idx & 1u) == 0u) {
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, r_0)), p00);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, r_1)), p01);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, 64u + r_0)), p10);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(
                                            smem_scat_l2 + get_scat_l2_elem_idx(epilogue_wg_idx, t, 64u + r_1)), p11);
                                    }
                                }
                            }
                        }
                        __syncwarp();
                        if (lane_idx == 0) {
                            sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
                        }
                        scat_ever_used = true;
                        scat_slot_free = false;
                    } else if constexpr (kDirectL2Scatter) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                            if (i < num_chunks) {
                                #pragma unroll
                                for (uint32_t s = 0u; s < 2u; ++ s) {
                                    const uint32_t t = i * 8u + col_idx * 2u + s;
                                    uint32_t dst_rank_idx = 0u, dst_token_idx = 0u, dst_topk_idx = 0u;
                                    if (row_idx == 0u and t < eff_m) {
                                        const auto src_metadata = *workspace.get_token_src_metadata_ptr(out_m_idx + t);
                                        dst_rank_idx = src_metadata.rank_idx;
                                        dst_token_idx = src_metadata.token_idx;
                                        dst_topk_idx = kWeaveSm90DedupScatReq ? (src_metadata.topk_idx & 0xffu) : src_metadata.topk_idx;
                                    }
                                    dst_rank_idx  = __shfl_sync(0xffffffffu, dst_rank_idx,  static_cast<int>(col_idx));
                                    dst_token_idx = __shfl_sync(0xffffffffu, dst_token_idx, static_cast<int>(col_idx));
                                    dst_topk_idx  = __shfl_sync(0xffffffffu, dst_topk_idx,  static_cast<int>(col_idx));

                                    const uint32_t b00 = f2bf16_u32(buf[i * 4u + s]);
                                    const uint32_t b01 = f2bf16_u32(buf[i * 4u + 2u + s]);
                                    const uint32_t b10 = f2bf16_u32(buf[kH1Off + i * 4u + s]);
                                    const uint32_t b11 = f2bf16_u32(buf[kH1Off + i * 4u + 2u + s]);
                                    const uint32_t p00 = b00 | (__shfl_xor_sync(0xffffffffu, b00, 4) << 16);
                                    const uint32_t p01 = b01 | (__shfl_xor_sync(0xffffffffu, b01, 4) << 16);
                                    const uint32_t p10 = b10 | (__shfl_xor_sync(0xffffffffu, b10, 4) << 16);
                                    const uint32_t p11 = b11 | (__shfl_xor_sync(0xffffffffu, b11, 4) << 16);
                                    const uint2 q00 = make_uint2(p00, __shfl_xor_sync(0xffffffffu, p00, 8));
                                    const uint2 q01 = make_uint2(p01, __shfl_xor_sync(0xffffffffu, p01, 8));
                                    const uint2 q10 = make_uint2(p10, __shfl_xor_sync(0xffffffffu, p10, 8));
                                    const uint2 q11 = make_uint2(p11, __shfl_xor_sync(0xffffffffu, p11, 8));

                                    if (t < eff_m and (row_idx & 3u) == 0u) {
                                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                               .get_data_buffer(dst_token_idx);
                                        auto dst_base = math::advance_ptr<uint8_t>(
                                            dst_token.get_base_ptr(), n_idx * kCombineElementBytes);
                                        auto mapped_dst_base = sym_buffer.map(dst_base, dst_rank_idx);
                                        *reinterpret_cast<uint2*>(mapped_dst_base + r_0 * sizeof(nv_bfloat16)) = q00;
                                        *reinterpret_cast<uint2*>(mapped_dst_base + r_1 * sizeof(nv_bfloat16)) = q01;
                                        *reinterpret_cast<uint2*>(mapped_dst_base + (64u + r_0) * sizeof(nv_bfloat16)) = q10;
                                        *reinterpret_cast<uint2*>(mapped_dst_base + (64u + r_1) * sizeof(nv_bfloat16)) = q11;
                                    }
                                }
                            }
                        }
                    }
                }
            };

            const bool use_hybrid_tail = (kHybridTailMax > 0u) and (valid_m > 0u) and (valid_m <= kHybridTailMax);
            const bool use_supertile = (kTailFuseMax > 0u) and (valid_m > BLOCK_M);
            constexpr uint32_t kTailBufSize =
                (kTailFuseMax > 0u) ? ((kTailFuseMax <= 24u) ? 24u : 32u) : 1u;
            constexpr uint32_t kTailH1OffConst = (kTailFuseMax <= 24u) ? 12u : 16u;
            constexpr uint32_t kTailChunksConst = (kTailFuseMax <= 24u) ? 3u : 4u;
            float supertile_tail_final[kTailBufSize];

            SM90_MOE_PROF_TILE_MMA_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                    is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);
            if constexpr (kHybridTailMax > 0u or kTailFuseMax > 0u) {
                if (use_hybrid_tail) {
                    if constexpr (kHybridTailMax > 0u) {
                        DG_STATIC_ASSERT(kHybridTailMax <= 48u, "Hybrid Tail Swap-AB supports valid_m <= 48");
                        constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                        constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFPerExpert = (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                        constexpr uint32_t kL2SFPerExpert = (kHidden / 128) * kL2SFKBlocks;
                        constexpr uint32_t kH1Off = (kHybridTailMax <= 24u) ? 12u : 24u;
                        const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;

                        auto b_desc = mma::sm90::make_smem_desc(smem_b[0] + wg_n_idx * BLOCK_K, 1);
                        auto a_desc = mma::sm90::make_smem_desc(smem_a[0], 1);
                        const uint32_t b_desc_lo = __shfl_sync(0xffffffffu, b_desc.reg32_[0], 0);
                        const uint32_t a_desc_lo = __shfl_sync(0xffffffffu, a_desc.reg32_[0], 0);

                        if (is_linear1_phase) {
                            if constexpr (MegaMoEPhase::runs_linear1) {
                                const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                                const uint32_t up_n   = kL1SFGateBlks + gate_n;
                                const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                                auto step_ht_l1 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx,
                                                                       const float& g_sf, const float& u_sf) {
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t a_base  = a_desc_lo + s_idx * (SMEM_A_SIZE_PER_STAGE / 16u);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0] = b_base0 + (k * SwapWGMMA::K) / 16u;
                                        a_desc.reg32_[0] = a_base  + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, a_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kH1Off + i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0] = b_base1 + (k * SwapWGMMA::K) / 16u;
                                        a_desc.reg32_[0] = a_base  + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, a_desc, &accum[kH1Off], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kH1Off + i]);

                                    ptx::warpgroup_wait<1>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t0) : 0.0f;
                                        const float sc1 = t1 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t1) : 0.0f;
                                        final_accum[i * 4 + 0] += (sc0 * g_sf) * accum[i * 4 + 0];
                                        final_accum[i * 4 + 2] += (sc0 * u_sf) * accum[i * 4 + 2];
                                        final_accum[i * 4 + 1] += (sc1 * g_sf) * accum[i * 4 + 1];
                                        final_accum[i * 4 + 3] += (sc1 * u_sf) * accum[i * 4 + 3];
                                    }
                                    ptx::warpgroup_wait<0>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kH1Off + i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t0) : 0.0f;
                                        const float sc1 = t1 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + t1) : 0.0f;
                                        final_accum[kH1Off + i * 4 + 0] += (sc0 * g_sf) * accum[kH1Off + i * 4 + 0];
                                        final_accum[kH1Off + i * 4 + 2] += (sc0 * u_sf) * accum[kH1Off + i * 4 + 2];
                                        final_accum[kH1Off + i * 4 + 1] += (sc1 * g_sf) * accum[kH1Off + i * 4 + 1];
                                        final_accum[kH1Off + i * 4 + 3] += (sc1 * u_sf) * accum[kH1Off + i * 4 + 3];
                                    }
                                    arrive_empty_barrier(s_idx);
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float g_sf = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u_sf = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    if (n_swap <= 8u) {
                                        step_ht_l1.template operator()<8u>(stage_idx, g_sf, u_sf);
                                    } else if constexpr (kHybridTailMax > 8u) {
                                        if (n_swap <= 16u) {
                                            step_ht_l1.template operator()<16u>(stage_idx, g_sf, u_sf);
                                        } else if constexpr (kHybridTailMax > 16u) {
                                            if (n_swap <= 24u) {
                                                step_ht_l1.template operator()<24u>(stage_idx, g_sf, u_sf);
                                            } else if constexpr (kHybridTailMax > 24u) {
                                                if (n_swap <= 32u) {
                                                    step_ht_l1.template operator()<32u>(stage_idx, g_sf, u_sf);
                                                } else if constexpr (kHybridTailMax > 32u) {
                                                    if (n_swap <= 40u) {
                                                        step_ht_l1.template operator()<40u>(stage_idx, g_sf, u_sf);
                                                    } else if constexpr (kHybridTailMax > 40u) {
                                                        step_ht_l1.template operator()<48u>(stage_idx, g_sf, u_sf);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            if constexpr (MegaMoEPhase::runs_linear2) {
                                const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                                const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                                auto step_ht_l2 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx, const float& w_sf) {
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t a_base  = a_desc_lo + s_idx * (SMEM_A_SIZE_PER_STAGE / 16u);

#define DG_HT_L2_ISSUE(K_OFF, B_BASE, ACC_OFF) \
                                    do { \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum; ++ _i) \
                                            ptx::warpgroup_fence_operand(accum[(ACC_OFF) + _i]); \
                                        ptx::warpgroup_arrive(); \
                                        _Pragma("unroll") \
                                        for (uint32_t _k = 0; _k < (BLOCK_K / 2u) / SwapWGMMA::K; ++ _k) { \
                                            b_desc.reg32_[0] = (B_BASE) + ((K_OFF) + _k * SwapWGMMA::K) / 16u; \
                                            a_desc.reg32_[0] = a_base   + ((K_OFF) + _k * SwapWGMMA::K) / 16u; \
                                            SwapWGMMA::wgmma(b_desc, a_desc, &accum[(ACC_OFF)], _k); \
                                        } \
                                        ptx::warpgroup_commit_batch(); \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum; ++ _i) \
                                            ptx::warpgroup_fence_operand(accum[(ACC_OFF) + _i]); \
                                    } while (0)

#define DG_HT_L2_PROM(SF_GRP, ACC_OFF) \
                                    do { \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum; ++ _i) \
                                            ptx::warpgroup_fence_operand(accum[(ACC_OFF) + _i]); \
                                        _Pragma("unroll") \
                                        for (uint32_t _i = 0; _i < kSwapAccum / 4; ++ _i) { \
                                            const uint32_t _t0 = _i * 8u + col_idx * 2u; \
                                            const uint32_t _t1 = _t0 + 1u; \
                                            const float _sc0 = (_t0 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + (SF_GRP) * kL2SFAHalfStride + _t0) : 0.0f) * w_sf; \
                                            const float _sc1 = (_t1 < valid_m ? ptx::ld_shared(smem_sfa[s_idx] + (SF_GRP) * kL2SFAHalfStride + _t1) : 0.0f) * w_sf; \
                                            final_accum[(ACC_OFF) + _i * 4 + 0] += _sc0 * accum[(ACC_OFF) + _i * 4 + 0]; \
                                            final_accum[(ACC_OFF) + _i * 4 + 2] += _sc0 * accum[(ACC_OFF) + _i * 4 + 2]; \
                                            final_accum[(ACC_OFF) + _i * 4 + 1] += _sc1 * accum[(ACC_OFF) + _i * 4 + 1]; \
                                            final_accum[(ACC_OFF) + _i * 4 + 3] += _sc1 * accum[(ACC_OFF) + _i * 4 + 3]; \
                                        } \
                                    } while (0)

                                    DG_HT_L2_ISSUE(0u, b_base0, 0u);
                                    DG_HT_L2_ISSUE(0u, b_base1, kH1Off);
                                    ptx::warpgroup_wait<1>();
                                    DG_HT_L2_PROM(0u, 0u);

                                    DG_HT_L2_ISSUE(BLOCK_K / 2u, b_base0, 0u);
                                    ptx::warpgroup_wait<1>();
                                    DG_HT_L2_PROM(0u, kH1Off);

                                    DG_HT_L2_ISSUE(BLOCK_K / 2u, b_base1, kH1Off);
                                    ptx::warpgroup_wait<1>();
                                    DG_HT_L2_PROM(1u, 0u);

                                    ptx::warpgroup_wait<0>();
                                    DG_HT_L2_PROM(1u, kH1Off);
                                    arrive_empty_barrier(s_idx);

#undef DG_HT_L2_ISSUE
#undef DG_HT_L2_PROM
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float w_sf = __ldg(base + k_block_idx);
                                    if (n_swap <= 8u) {
                                        step_ht_l2.template operator()<8u>(stage_idx, w_sf);
                                    } else if constexpr (kHybridTailMax > 8u) {
                                        if (n_swap <= 16u) {
                                            step_ht_l2.template operator()<16u>(stage_idx, w_sf);
                                        } else if constexpr (kHybridTailMax > 16u) {
                                            if (n_swap <= 24u) {
                                                step_ht_l2.template operator()<24u>(stage_idx, w_sf);
                                            } else if constexpr (kHybridTailMax > 24u) {
                                                if (n_swap <= 32u) {
                                                    step_ht_l2.template operator()<32u>(stage_idx, w_sf);
                                                } else if constexpr (kHybridTailMax > 32u) {
                                                    if (n_swap <= 40u) {
                                                        step_ht_l2.template operator()<40u>(stage_idx, w_sf);
                                                    } else if constexpr (kHybridTailMax > 40u) {
                                                        step_ht_l2.template operator()<48u>(stage_idx, w_sf);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (use_supertile) {
                    // C.2b: Weight-Reusing Super-Tile (64 + tail_m, 1 <= tail_m <= 32)
                    //   Full-speed m64n128 for Main 64 rows + pipelined 2x m64n{8..32}
                    //   for Tail rows reusing smem_b[stage] ALREADY in SMEM (0 extra weight traffic!).
                    if constexpr (kTailFuseMax > 0u) {
                        constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                        constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFPerExpert = (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                        constexpr uint32_t kL2SFPerExpert = (kHidden / 128) * kL2SFKBlocks;
                        constexpr uint32_t kTailH1Off = kTailH1OffConst;
                        const uint32_t tail_m = valid_m - BLOCK_M;
                        const uint32_t n_swap = ((tail_m + 7u) / 8u) * 8u;

                        #pragma unroll
                        for (uint32_t i = 0; i < kTailBufSize; ++ i)
                            supertile_tail_final[i] = 0.0f;

                        auto a_desc  = mma::sm90::make_smem_desc(smem_a[0] + row_block_offset * BLOCK_K, 1);
                        auto b_desc  = mma::sm90::make_smem_desc(smem_b[0] + wg_n_idx * BLOCK_K, 1);
                        auto at_desc = mma::sm90::make_smem_desc(smem_a_tail[0], 1);
                        const uint32_t a_desc_lo  = __shfl_sync(0xffffffffu, a_desc.reg32_[0], 0);
                        const uint32_t b_desc_lo  = __shfl_sync(0xffffffffu, b_desc.reg32_[0], 0);
                        const uint32_t at_desc_lo = __shfl_sync(0xffffffffu, at_desc.reg32_[0], 0);

                        if (is_linear1_phase) {
                            if constexpr (MegaMoEPhase::runs_linear1) {
                                const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                                const uint32_t up_n   = kL1SFGateBlks + gate_n;
                                const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                                auto step_st_tail_l1 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx, const uint32_t& ts,
                                                                            const float& g_sf, const float& u_sf) {
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t at_base = at_desc_lo + ts * (SMEM_A_SIZE_PER_STAGE / 16u);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base0 + (k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base1 + (k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[kTailH1Off], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);

                                    ptx::warpgroup_wait<1>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t0) : 0.0f;
                                        const float sc1 = t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t1) : 0.0f;
                                        supertile_tail_final[i * 4 + 0] += (sc0 * g_sf) * accum[i * 4 + 0];
                                        supertile_tail_final[i * 4 + 2] += (sc0 * u_sf) * accum[i * 4 + 2];
                                        supertile_tail_final[i * 4 + 1] += (sc1 * g_sf) * accum[i * 4 + 1];
                                        supertile_tail_final[i * 4 + 3] += (sc1 * u_sf) * accum[i * 4 + 3];
                                    }
                                    ptx::warpgroup_wait<0>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t0) : 0.0f;
                                        const float sc1 = t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + t1) : 0.0f;
                                        supertile_tail_final[kTailH1Off + i * 4 + 0] += (sc0 * g_sf) * accum[kTailH1Off + i * 4 + 0];
                                        supertile_tail_final[kTailH1Off + i * 4 + 2] += (sc0 * u_sf) * accum[kTailH1Off + i * 4 + 2];
                                        supertile_tail_final[kTailH1Off + i * 4 + 1] += (sc1 * g_sf) * accum[kTailH1Off + i * 4 + 1];
                                        supertile_tail_final[kTailH1Off + i * 4 + 3] += (sc1 * u_sf) * accum[kTailH1Off + i * 4 + 3];
                                    }
                                    arrive_tail_empty_barrier(ts);
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t ts = math_tail_pipe_idx & 1u;
                                    ++math_tail_pipe_idx;
                                    const float sa0 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                                    const float sa1 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                                    const float g_sf = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u_sf = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);

                                    if (n_swap <= 8u) {
                                        step_st_tail_l1.template operator()<8u>(stage_idx, ts, g_sf, u_sf);
                                    } else if constexpr (kTailFuseMax > 8u) {
                                        if (n_swap <= 16u) {
                                            step_st_tail_l1.template operator()<16u>(stage_idx, ts, g_sf, u_sf);
                                        } else if constexpr (kTailFuseMax > 16u) {
                                            if (n_swap <= 24u) {
                                                step_st_tail_l1.template operator()<24u>(stage_idx, ts, g_sf, u_sf);
                                            } else if constexpr (kTailFuseMax > 24u) {
                                                step_st_tail_l1.template operator()<32u>(stage_idx, ts, g_sf, u_sf);
                                            }
                                        }
                                    }

                                    // Main 64-row full-speed m64n128 WGMMA reusing smem_b[stage_idx]
                                    const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                                        a_desc.reg32_[0] = a_base + (k * WGMMA::K) / 16u;
                                        b_desc.reg32_[0] = b_base + (k * WGMMA::K) / 16u;
                                        WGMMA::wgmma(a_desc, b_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    const float sg0 = sa0 * g_sf, su0 = sa0 * u_sf;
                                    const float sg1 = sa1 * g_sf, su1 = sa1 * u_sf;
                                    ptx::warpgroup_wait<0>();
                                    arrive_empty_barrier(stage_idx);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                        const float s0 = (i & 1u) ? su0 : sg0;
                                        const float s1 = (i & 1u) ? su1 : sg1;
                                        final_accum[i * 4 + 0] += s0 * accum[i * 4 + 0];
                                        final_accum[i * 4 + 1] += s0 * accum[i * 4 + 1];
                                        final_accum[i * 4 + 2] += s1 * accum[i * 4 + 2];
                                        final_accum[i * 4 + 3] += s1 * accum[i * 4 + 3];
                                    }
                                }
                            }
                        } else {
                            if constexpr (MegaMoEPhase::runs_linear2) {
                                const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                                const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                                auto step_st_tail_l2 = [&]<uint32_t N_SWAP>(const uint32_t& s_idx, const uint32_t& ts,
                                                                            const uint32_t& k_off, const uint32_t& sf_grp,
                                                                            const float& w_sf) {
                                    using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                                    constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                                    const uint32_t b_base0 = b_desc_lo + s_idx * (SMEM_B_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base1 = b_base0 + (64u * BLOCK_K) / 16u;
                                    const uint32_t at_base = at_desc_lo + ts * (SMEM_A_SIZE_PER_STAGE / 16u);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < (BLOCK_K / 2u) / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base0 + (k_off + k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k_off + k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[0], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);

                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < (BLOCK_K / 2u) / SwapWGMMA::K; ++ k) {
                                        b_desc.reg32_[0]  = b_base1 + (k_off + k * SwapWGMMA::K) / 16u;
                                        at_desc.reg32_[0] = at_base + (k_off + k * SwapWGMMA::K) / 16u;
                                        SwapWGMMA::wgmma(b_desc, at_desc, &accum[kTailH1Off], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);

                                    ptx::warpgroup_wait<1>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = (t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t0) : 0.0f) * w_sf;
                                        const float sc1 = (t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t1) : 0.0f) * w_sf;
                                        supertile_tail_final[i * 4 + 0] += sc0 * accum[i * 4 + 0];
                                        supertile_tail_final[i * 4 + 2] += sc0 * accum[i * 4 + 2];
                                        supertile_tail_final[i * 4 + 1] += sc1 * accum[i * 4 + 1];
                                        supertile_tail_final[i * 4 + 3] += sc1 * accum[i * 4 + 3];
                                    }
                                    ptx::warpgroup_wait<0>();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum; ++ i) ptx::warpgroup_fence_operand(accum[kTailH1Off + i]);
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                        const uint32_t t0 = i * 8u + col_idx * 2u;
                                        const uint32_t t1 = t0 + 1u;
                                        const float sc0 = (t0 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t0) : 0.0f) * w_sf;
                                        const float sc1 = (t1 < tail_m ? ptx::ld_shared(smem_sfa_tail[ts] + sf_grp * kTailSFAHalfStride + t1) : 0.0f) * w_sf;
                                        supertile_tail_final[kTailH1Off + i * 4 + 0] += sc0 * accum[kTailH1Off + i * 4 + 0];
                                        supertile_tail_final[kTailH1Off + i * 4 + 2] += sc0 * accum[kTailH1Off + i * 4 + 2];
                                        supertile_tail_final[kTailH1Off + i * 4 + 1] += sc1 * accum[kTailH1Off + i * 4 + 1];
                                        supertile_tail_final[kTailH1Off + i * 4 + 3] += sc1 * accum[kTailH1Off + i * 4 + 3];
                                    }
                                };

                                #pragma unroll 1
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t ts = math_tail_pipe_idx & 1u;
                                    ++math_tail_pipe_idx;
                                    const float w_sf = __ldg(base + k_block_idx);
                                    const uint32_t a_base = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16u);
                                    const uint32_t b_base = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16u);

                                    #pragma unroll 1
                                    for (uint32_t kh = 0u; kh < 2u; ++ kh) {
                                        const uint32_t k_off = kh * (BLOCK_K / 2u);
                                        if (n_swap <= 8u) {
                                            step_st_tail_l2.template operator()<8u>(stage_idx, ts, k_off, kh, w_sf);
                                        } else if constexpr (kTailFuseMax > 8u) {
                                            if (n_swap <= 16u) {
                                                step_st_tail_l2.template operator()<16u>(stage_idx, ts, k_off, kh, w_sf);
                                            } else if constexpr (kTailFuseMax > 16u) {
                                                if (n_swap <= 24u) {
                                                    step_st_tail_l2.template operator()<24u>(stage_idx, ts, k_off, kh, w_sf);
                                                } else if constexpr (kTailFuseMax > 24u) {
                                                    step_st_tail_l2.template operator()<32u>(stage_idx, ts, k_off, kh, w_sf);
                                                }
                                            }
                                        }
                                        if (kh == 1u) arrive_tail_empty_barrier(ts);

                                        const float sa0 = ptx::ld_shared(smem_sfa[stage_idx] + kh * kL2SFAHalfStride + row_offset_r0);
                                        const float sa1 = ptx::ld_shared(smem_sfa[stage_idx] + kh * kL2SFAHalfStride + row_offset_r1);
                                        #pragma unroll
                                        for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                        ptx::warpgroup_arrive();
                                        #pragma unroll
                                        for (uint32_t k = 0; k < (BLOCK_K / 2u) / WGMMA::K; ++ k) {
                                            a_desc.reg32_[0] = a_base + (k_off + k * WGMMA::K) / 16u;
                                            b_desc.reg32_[0] = b_base + (k_off + k * WGMMA::K) / 16u;
                                            WGMMA::wgmma(a_desc, b_desc, &accum[0], k);
                                        }
                                        ptx::warpgroup_commit_batch();
                                        #pragma unroll
                                        for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                        const float s0 = sa0 * w_sf, s1 = sa1 * w_sf;
                                        ptx::warpgroup_wait<0>();
                                        if (kh == 1u) arrive_empty_barrier(stage_idx);
                                        #pragma unroll
                                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                            final_accum[i * 4 + 0] += s0 * accum[i * 4 + 0];
                                            final_accum[i * 4 + 1] += s0 * accum[i * 4 + 1];
                                            final_accum[i * 4 + 2] += s1 * accum[i * 4 + 2];
                                            final_accum[i * 4 + 3] += s1 * accum[i * 4 + 3];
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if constexpr (kWeaveSm90Fp32Pipe > 0) {
                    run_fp32_piped_gemm_loop();
                } else if constexpr (kBF16ScaledAccum and not kSwapABActive) {
                    run_bf16_scaled_accum_gemm_loop();
                } else {
                    run_default_gemm_loop();
                }
            } else if constexpr (BLOCK_K == 256) {
                run_bk256_gemm_loop();
            } else if constexpr (kWeaveSm90Fp32Pipe > 0) {
                run_fp32_piped_gemm_loop();
            } else if constexpr (kBF16ScaledAccum and not kSwapABActive) {
                run_bf16_scaled_accum_gemm_loop();
            } else {
                run_default_gemm_loop();
            }
            SM90_MOE_PROF_TILE_MMA_END(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                  is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx);

            // Skip epilogue when block is past valid M (when kWeaveSm90InterleaveActive or kScatDispActive on L2, fall through cleanly!).
            if (row_block_offset >= valid_m and not kWeaveSm90InterleaveActive and not (not is_linear1_phase and kScatDispActive)) {
                if ((is_linear1_phase and kWarpgroupSplitM > 1 and not kSplitNWarpgroups) or
                    (not is_linear1_phase and (kDirectL2Scatter or kWeaveSm90FastSwapL2))) {
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                } else {
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }
                return;
            }

            SM90_MOE_PROF_TILE_STORE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                      is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx,
                                      kScatterOwnerComm);
            if (is_linear1_phase) {
                if constexpr (kScatDispActive and not kHbmScatQueueActive and
                              (kScatL2RawBytes > SMEM_DISPATCH_TOTAL_SIZE)) {
                    if (scat_ever_used and not scat_slot_free) {
                        sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                        scat_slot_free = true;
                    }
                }
                if (row_block_offset < valid_m) {
                if constexpr (kHybridTailMax > 0u) {
                    if (use_hybrid_tail) {
                        constexpr uint32_t kHtChunks = (kHybridTailMax <= 24u) ? 3u : 6u;
                        constexpr uint32_t kHtH1Off  = (kHybridTailMax <= 24u) ? 12u : 24u;
                        run_hybrid_tail_l1_epilogue.template operator()<kHtChunks, kHtH1Off>(final_accum, m_idx, valid_m, true);
                    }
                }
                if (not use_hybrid_tail) {
                if constexpr (kSwapABActive) {
                    auto silu = [](float x) -> float {
                        const float e = kFastMath ? __expf(-x) : expf(-x);
                        const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
                        return x * sig;
                    };
                    auto clamp_gate = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(x, kActivationClamp);
                    };
                    auto clamp_up = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
                    };

                    const uint32_t out_col_base = wg_l1_out_n_idx + warp_idx_in_wg * 8 + row_idx;
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
                    const uint32_t store_col_swz = out_col_base ^ (col_idx * 8u);
#else
                    const uint32_t store_col_swz = out_col_base;
#endif
                    auto store_l1_swap_chunk = [&](const uint32_t& i) {
                        const uint32_t token_0 = i * 8 + col_idx * 2;
                        const uint32_t token_1 = token_0 + 1;
                        if (token_0 < valid_m) {
                            float g0 = final_accum[i * 4 + 0];
                            float u0 = final_accum[i * 4 + 2];
                            clamp_gate(g0);
                            clamp_up(u0);
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
                            const float weight_0 = __ldg(l1_topk_weights_buffer
                                .get_data_buffer(m_idx + token_0)
                                .template get_base_ptr<float>());
#else
                            const float weight_0 = *l1_topk_weights_buffer
                                .get_data_buffer(m_idx + token_0)
                                .template get_base_ptr<float>();
#endif
                            smem_cd_swap_l1_fp32[token_0 * L1_OUT_BLOCK_N + store_col_swz] =
                                silu(g0) * u0 * weight_0;
                        }
                        if (token_1 < valid_m) {
                            float g1 = final_accum[i * 4 + 1];
                            float u1 = final_accum[i * 4 + 3];
                            clamp_gate(g1);
                            clamp_up(u1);
#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
                            const float weight_1 = __ldg(l1_topk_weights_buffer
                                .get_data_buffer(m_idx + token_1)
                                .template get_base_ptr<float>());
#else
                            const float weight_1 = *l1_topk_weights_buffer
                                .get_data_buffer(m_idx + token_1)
                                .template get_base_ptr<float>();
#endif
                            smem_cd_swap_l1_fp32[token_1 * L1_OUT_BLOCK_N + store_col_swz] =
                                silu(g1) * u1 * weight_1;
                        }
                    };

                    const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                    store_l1_swap_chunk(0);
                    if (valid_m > 8) {
                        #pragma unroll
                        for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                            if (i < num_swap_token_chunks)
                                store_l1_swap_chunk(i);
                        }
                    }

                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
                    {
                        // kSwapSFSubBlocks: one activation scale per 64 output columns,
                        // matching kL2ActsSFGranK. BLOCK_N=128 -> 1, BLOCK_N=256 -> 2.
                        constexpr uint32_t kSwapSFSubBlocks = L1_OUT_BLOCK_N / kL2ActsSFGranK;
                        constexpr uint32_t kNumSubwarps = kNumEpilogueThreads / 16u;
                        DG_STATIC_ASSERT(L1_OUT_BLOCK_N % 64u == 0u,
                                         "swapAB L1_OUT_BLOCK_N must be a multiple of 64");
                        DG_STATIC_ASSERT(kNumEpilogueThreads % 16u == 0u,
                                         "Epilogue threads must form whole 16-lane subwarps");
                        DG_STATIC_ASSERT(SMEM_CD_SWAP_L1_FP32_SIZE % 16u == 0u,
                                         "smem_cd_swap_l1_fp8 base must be 16-byte aligned");

                        const uint32_t subwarp_id = epilogue_thread_idx / 16u;
                        const uint32_t lane16 = lane_idx & 15u;
                        const uint32_t half_mask = 0xffffu << (lane_idx & 16u);
                        const uint32_t total_groups = valid_m * kSwapSFSubBlocks;
                        auto* sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();

                        for (uint32_t work_idx = subwarp_id; work_idx < total_groups; work_idx += kNumSubwarps) {
                            const uint32_t token = (kSwapSFSubBlocks == 1u) ? work_idx : (work_idx / kSwapSFSubBlocks);
                            const uint32_t group = (kSwapSFSubBlocks == 1u) ? 0u : (work_idx % kSwapSFSubBlocks);
                            const uint32_t col_base = group * 64u + lane16 * 4u;
                            const uint32_t swz_col = col_base ^ (((token >> 1) & 3u) << 3);
                            const float4 vals = *reinterpret_cast<const float4*>(
                                smem_cd_swap_l1_fp32 + token * L1_OUT_BLOCK_N + swz_col);

                            float amax = cute::max(
                                cute::max(cute::abs(vals.x), cute::abs(vals.y)),
                                cute::max(cute::abs(vals.z), cute::abs(vals.w)));
                            #pragma unroll
                            for (int offset = 8; offset >= 1; offset >>= 1) {
                                amax = cute::max(amax, __shfl_xor_sync(half_mask, amax, offset));
                            }

                            float2 amax_pair = {amax, amax};
                            float2 sf_pair, sf_inv_pair;
                            sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
                                amax_pair, sf_pair, sf_inv_pair);
                            const float sf = sf_pair.x;
                            const float sf_inv = sf_inv_pair.x;

                            if (lane16 == 0u) {
                                const uint32_t token_idx = pool_block_idx * BLOCK_M + token;
                                const uint32_t sf_group = n_block_idx * kSwapSFSubBlocks + group;
                                sf_base_ptr[sf_group * kSFPoolStrideTokens + token_idx] = sf;
                            }

                            const __nv_fp8x2_e4m3 pair_lo(make_float2(vals.x * sf_inv, vals.y * sf_inv));
                            const __nv_fp8x2_e4m3 pair_hi(make_float2(vals.z * sf_inv, vals.w * sf_inv));
                            const uint32_t packed_fp8 =
                                static_cast<uint32_t>(pair_lo.__x) |
                                (static_cast<uint32_t>(pair_hi.__x) << 16);
                            *reinterpret_cast<uint32_t*>(
                                smem_cd_swap_l1_fp8 + token * L1_OUT_BLOCK_N + col_base) = packed_fp8;
                        }
                        cute::tma_store_fence();
                    }
#else
                    for (uint32_t token = epilogue_thread_idx; token < valid_m; token += kNumEpilogueThreads) {
                        #pragma unroll
                        for (uint32_t group = 0; group < L1_OUT_BLOCK_N / 64u; ++ group) {
                            float amax = 0.0f;
                            #pragma unroll
                            for (uint32_t c = 0; c < 64u; ++ c) {
                                const float v = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + group * 64u + c];
                                amax = cute::max(amax, cute::abs(v));
                            }
                            float2 amax_pair = {amax, amax};
                            float2 sf_pair, sf_inv_pair;
                            sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
                                amax_pair, sf_pair, sf_inv_pair);
                            const float sf = sf_pair.x;
                            const float sf_inv = sf_inv_pair.x;

                            auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                            const uint32_t token_idx = pool_block_idx * BLOCK_M + token;
                            const uint32_t sf_group = n_block_idx * (L1_OUT_BLOCK_N / 64u) + group;
                            sf_base_ptr[sf_group * kSFPoolStrideTokens + token_idx] = sf;

                            #pragma unroll
                            for (uint32_t c = 0; c < 64u; c += 2u) {
                                const uint32_t col = group * 64u + c;
                                const float v0 = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + col + 0] * sf_inv;
                                const float v1 = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + col + 1] * sf_inv;
                                const __nv_fp8x2_e4m3 pair(make_float2(v0, v1));
                                auto* ptr = reinterpret_cast<uint16_t*>(
                                    smem_cd_swap_l1_fp8 + token * L1_OUT_BLOCK_N + col);
                                *ptr = pair.__x;
                            }
                        }
                    }
                    // v10: every writing thread orders its generic-proxy SMEM FP8
                    // stores before the async-proxy TMA store (the fse path above
                    // already does this; previously only the issuing thread fenced).
                    cute::tma_store_fence();
#endif

                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

                    if (epilogue_wg_idx == 0 and warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_idx;
                        cute::tma_store_fence();
                        if constexpr (kWeaveSm90AdaptBm) {
                            const uint32_t n_m_boxes = cute::max(1u, (valid_m + 15u) >> 4);
                            for (uint32_t mbx = 0; mbx < n_m_boxes; ++ mbx) {
                                cute::SM90_TMA_STORE_2D::copy(
                                    &tensor_map_l1_output,
                                    smem_cd_swap_l1_fp8 + mbx * 16u * L1_OUT_BLOCK_N,
                                    out_n_idx,
                                    m_idx + mbx * 16u);
                            }
                        } else {
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_l1_output,
                                smem_cd_swap_l1_fp8,
                                out_n_idx,
                                m_idx);
                        }
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                    ptx::tma_store_wait<0>();

                } else {
                    // L1 epilogue: SwiGLU, FP8 quantization, and TMA store
                    // Layout in `final_accum`:
                    //   16 chunks of 8 N-cols, each chunk = 4 floats per thread = (r0c0, r0c1, r1c0, r1c1).
                    //   Gate chunks: even (0, 2, ..., 14). Up chunks: odd (1, 3, ..., 15).
                    //   Pair `p` 鈭?[0, 8): gate chunk = 2p, up chunk = 2p+1.
                    //
                    // For each pair we produce 4 post-SwiGLU floats per thread, mapped to
                    // output cols (p*8 + col_idx*2 + {0,1}) for both r0 and r1.

                    constexpr uint32_t kNumPairs = kAccumPerThread / 8;
                    DG_STATIC_ASSERT(WG_L1_OUT_BLOCK_N % 64 == 0,
                                     "Each L1 consumer must cover complete 64-column SF groups");
                    constexpr uint32_t kNumSFGroups = WG_L1_OUT_BLOCK_N / 64;
                    float swiglu_r0[kNumPairs][2];
                    float swiglu_r1[kNumPairs][2];

                    // Per-row amax, one scale for each 64-col L1 output group.
                    float amax_r0[kNumSFGroups] = {};
                    float amax_r1[kNumSFGroups] = {};

                    // Compute SwiGLU + per-group amax.
                    #pragma unroll
                    for (uint32_t p = 0; p < kNumPairs; ++ p) {
                        const uint32_t gate = 2 * p, up = 2 * p + 1;
                        const uint32_t sf_group = p / 8;

                        auto clamp_gate = [](float& x) {
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                                x = cute::min(x, kActivationClamp);
                        };
                        auto clamp_up = [](float& x) {
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                                x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
                        };
                        float g_r0_c0 = final_accum[gate*4 + 0]; clamp_gate(g_r0_c0);
                        float g_r0_c1 = final_accum[gate*4 + 1]; clamp_gate(g_r0_c1);
                        float g_r1_c0 = final_accum[gate*4 + 2]; clamp_gate(g_r1_c0);
                        float g_r1_c1 = final_accum[gate*4 + 3]; clamp_gate(g_r1_c1);
                        float u_r0_c0 = final_accum[up*4   + 0]; clamp_up(u_r0_c0);
                        float u_r0_c1 = final_accum[up*4   + 1]; clamp_up(u_r0_c1);
                        float u_r1_c0 = final_accum[up*4   + 2]; clamp_up(u_r1_c0);
                        float u_r1_c1 = final_accum[up*4   + 3]; clamp_up(u_r1_c1);

                        auto silu = [](float x) {
                            const float e = kFastMath ? __expf(-x) : expf(-x);
                            const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
                            return x * sig;
                        };

                        if (valid_r0) {
                            swiglu_r0[p][0] = silu(g_r0_c0) * u_r0_c0;
                            swiglu_r0[p][1] = silu(g_r0_c1) * u_r0_c1;
                            amax_r0[sf_group] = cute::max(
                                amax_r0[sf_group],
                                cute::max(cute::abs(swiglu_r0[p][0]), cute::abs(swiglu_r0[p][1])));
                        } else {
                            swiglu_r0[p][0] = 0.0f;
                            swiglu_r0[p][1] = 0.0f;
                        }
                        if (valid_r1) {
                            swiglu_r1[p][0] = silu(g_r1_c0) * u_r1_c0;
                            swiglu_r1[p][1] = silu(g_r1_c1) * u_r1_c1;
                            amax_r1[sf_group] = cute::max(
                                amax_r1[sf_group],
                                cute::max(cute::abs(swiglu_r1[p][0]), cute::abs(swiglu_r1[p][1])));
                        } else {
                            swiglu_r1[p][0] = 0.0f;
                            swiglu_r1[p][1] = 0.0f;
                        }
                    }

                    float weight_r0 = 0.0f, weight_r1 = 0.0f;
                    // For large-capacity specializations, cached same-address
                    // loads avoid a shuffle dependency in this register-heavy path.
                    if constexpr (kNumMaxTokensPerRank <= 1024) {
                        const int topk_weight_src_lane = static_cast<int>(lane_idx - col_idx);
                        if (col_idx == 0) {
                            weight_r0 = valid_r0 ? *l1_topk_weights_buffer
                                .get_data_buffer(m_idx + row_offset_r0)
                                .template get_base_ptr<float>() : 0.0f;
                            weight_r1 = valid_r1 ? *l1_topk_weights_buffer
                                .get_data_buffer(m_idx + row_offset_r1)
                                .template get_base_ptr<float>() : 0.0f;
                        }
                        weight_r0 = __shfl_sync(0xffffffff, weight_r0, topk_weight_src_lane);
                        weight_r1 = __shfl_sync(0xffffffff, weight_r1, topk_weight_src_lane);
                    } else {
                        weight_r0 = valid_r0 ? *l1_topk_weights_buffer
                            .get_data_buffer(m_idx + row_offset_r0)
                            .template get_base_ptr<float>() : 0.0f;
                        weight_r1 = valid_r1 ? *l1_topk_weights_buffer
                            .get_data_buffer(m_idx + row_offset_r1)
                            .template get_base_ptr<float>() : 0.0f;
                    }
                    #pragma unroll
                    for (uint32_t p = 0; p < kNumPairs; ++ p) {
                        swiglu_r0[p][0] *= weight_r0;
                        swiglu_r0[p][1] *= weight_r0;
                        swiglu_r1[p][0] *= weight_r1;
                        swiglu_r1[p][1] *= weight_r1;
                    }
                    #pragma unroll
                    for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                        amax_r0[g] *= cute::abs(weight_r0);
                        amax_r1[g] *= cute::abs(weight_r1);
                    }
                    #pragma unroll
                    for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                        amax_r0[g] = math::warp_reduce<4, false>(amax_r0[g], sm90_moe_math::ReduceMax<float>());
                        amax_r1[g] = math::warp_reduce<4, false>(amax_r1[g], sm90_moe_math::ReduceMax<float>());
                    }

                    float sf_r0[kNumSFGroups], sf_inv_r0[kNumSFGroups];
                    float sf_r1[kNumSFGroups], sf_inv_r1[kNumSFGroups];
                    #pragma unroll
                    for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                        float2 amax_pair = {amax_r0[g], amax_r1[g]};
                        float2 sf_pair, sf_inv_pair;
                        sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
                            amax_pair, sf_pair, sf_inv_pair);
                        sf_r0[g] = sf_pair.x; sf_inv_r0[g] = sf_inv_pair.x;
                        sf_r1[g] = sf_pair.y; sf_inv_r1[g] = sf_inv_pair.y;
                    }

                    // Quantize and write to smem_cd_l1 (row-major, no swizzle).
                    if constexpr (kWeaveSm90DeferL1Tma) {
                        if (l1_tma_pending) {
                            if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                                ptx::tma_store_wait<0>();
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                            l1_tma_pending = false;
                        }
                    }
                    auto* smem_cd_l1_wg = smem_cd_l1
                        + smem_cd_l1_wg_offset;
                    #pragma unroll
                    for (uint32_t p = 0; p < kNumPairs; ++ p) {
                        const uint32_t sf_group = p / 8;
                        const float v00 = swiglu_r0[p][0] * sf_inv_r0[sf_group];
                        const float v01 = swiglu_r0[p][1] * sf_inv_r0[sf_group];
                        const float v10 = swiglu_r1[p][0] * sf_inv_r1[sf_group];
                        const float v11 = swiglu_r1[p][1] * sf_inv_r1[sf_group];

                        const __nv_fp8x2_e4m3 r0_pair(make_float2(v00, v01));
                        const __nv_fp8x2_e4m3 r1_pair(make_float2(v10, v11));

                        const uint32_t col = p * 8 + col_idx * 2;
                        auto* p0 = reinterpret_cast<uint16_t*>(
                            smem_cd_l1_wg + r_0 * WG_SMEM_CD_L1_STRIDE_N +
                            (kSplitNWarpgroups ? wg_l1_out_n_idx : 0) + col);
                        auto* p1 = reinterpret_cast<uint16_t*>(
                            smem_cd_l1_wg + r_1 * WG_SMEM_CD_L1_STRIDE_N +
                            (kSplitNWarpgroups ? wg_l1_out_n_idx : 0) + col);
                        if (valid_r0)
                            *p0 = r0_pair.__x;
                        if (valid_r1)
                            *p1 = r1_pair.__x;
                    }

                    // Write L2-activation SF as float, one value per 64 output columns.
                    if (col_idx == 0) {
                        auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                        const uint32_t token_r0 = pool_block_idx * BLOCK_M + row_offset_r0;
                        const uint32_t token_r1 = pool_block_idx * BLOCK_M + row_offset_r1;
                        const uint32_t base_k_sf_idx = (n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_idx) / 64u;
                        #pragma unroll
                        for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                            if (valid_r0)
                                sf_base_ptr[(base_k_sf_idx + g) * kSFPoolStrideTokens + token_r0] = sf_r0[g];
                            if (valid_r1)
                                sf_base_ptr[(base_k_sf_idx + g) * kSFPoolStrideTokens + token_r1] = sf_r1[g];
                        }
                    }

                    // Issue TMA store of the entire tile. Padding rows beyond
                    // `valid_m` are written with stale/garbage FP8 to the L1-output
                    // pool buffer, but they are never consumed downstream: the L2
                    // GEMM tile loads them, but its NVLink-scatter epilogue is
                    // gated by `m_idx_in_block >= valid_m`, and stale SF in the
                    // padding rows can produce NaN accumulators that simply stay
                    // in registers (only valid rows are converted to BF16 and
                    // STSM'd into smem). Using TMA for partial tiles is a large
                    // win for low-batch / decode where every tile is partial.
                    if constexpr (kSplitNWarpgroups) {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                            const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_l1_output,
                                smem_cd_l1,
                                out_n_idx,
                                m_idx);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                        if constexpr (kWeaveSm90DeferL1Tma) {
                            if (use_supertile) {
                                ptx::tma_store_wait<0>();
                            } else {
                                l1_tma_pending = true;
                            }
                        } else {
                            ptx::tma_store_wait<0>();
                        }
                    } else {
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                            const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_idx;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_l1_output,
                                smem_cd_l1_wg,
                                out_n_idx,
                                m_idx + row_block_offset);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                        ptx::tma_store_wait<0>();
                    }
                }
                } // end if (not use_hybrid_tail)
                if constexpr (kTailFuseMax > 0u) {
                    if (use_supertile) {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        const uint32_t tail_m = valid_m - BLOCK_M;
                        run_hybrid_tail_l1_epilogue.template operator()<kTailChunksConst, kTailH1OffConst>(
                            supertile_tail_final, m_idx + BLOCK_M, tail_m, true);
                    }
                }
                } // end if (row_block_offset < valid_m) on L1

                if constexpr (kWeaveSm90InterleaveActive) {
                    // v10 zero-stall L1 -> L2 readiness signal (modes 5/6, split-N WGs).
                    // Under kSplitNWarpgroups the whole tile is ONE TMA store issued by
                    // epilogue thread 0 after a 512-thread barrier that already ordered
                    // every warp's SMEM tile + generic SF writes; thread 0's own
                    // tma_store_wait<0> then proves the store is complete.  So the second
                    // 512-thread barrier is redundant and is skipped, and the K-block bit
                    // is published with a fire-and-forget red.release (no returned old
                    // value: the old atom made warp 0 -- hence WG0's next WGMMA -- wait one
                    // full gpu-scope round trip per L1 tile).
                    constexpr bool kFastL1Signal =
                        kWeaveSm90KbDepInterleave and kSplitNWarpgroups;
                    if constexpr (not kFastL1Signal)
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (epilogue_thread_idx == 0u) {
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        constexpr uint32_t kL1BlockNs = L1_SHAPE_N / BLOCK_N;
                        constexpr uint32_t kL2BlockNs = L2_SHAPE_N / BLOCK_N;
                        if constexpr (kWeaveSm90KbDepInterleave) {
                            if constexpr (L1_OUT_BLOCK_N == BLOCK_K) {
                                const uint32_t bit = 1u << n_block_idx;
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(interleave_ready_mb_queue + pool_block_idx), "r"(bit)
                                             : "memory");
                            } else if constexpr (L1_OUT_BLOCK_N == 2u * BLOCK_K) {
                                const uint32_t bits = 3u << (2u * n_block_idx);
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(interleave_ready_mb_queue + pool_block_idx), "r"(bits)
                                             : "memory");
                            } else {
                                DG_STATIC_ASSERT(2u * L1_OUT_BLOCK_N == BLOCK_K, "Unsupported L1_OUT_BLOCK_N / BLOCK_K ratio");
                                uint32_t* mask_arr = ((n_block_idx & 1u) == 0u) ? interleave_ready_mb_queue : interleave_l1_done_base;
                                const uint32_t bit = 1u << (n_block_idx >> 1);
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(mask_arr + pool_block_idx), "r"(bit)
                                             : "memory");
                            }
                            // Launch-wide L1 completion count (TMA-A L2 fast path):
                            // one fire-and-forget release per L1 tile, after the
                            // fence that ordered this tile's completed TMA store.
                            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                                         :: "l"(workspace.get_l1_tiles_done_count_ptr()) : "memory");
                        } else {
                            uint32_t* const ready_mb_write_ptr = workspace.get_shared_l1_task_count_ptr();
                            uint32_t* const ready_l2_avail_ptr = workspace.get_shared_l2_task_count_ptr();
                            if constexpr (kWeaveSm90InterleaveMode == 3) {
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + pool_block_idx, 1u);
                                if (prev + 1u == kL1BlockNs) {
                                    const uint32_t q_slot = ptx::atomic_add(ready_mb_write_ptr, 1u);
                                    const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_block_idx & 0xfffffu);
                                    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                 :: "l"(interleave_ready_mb_queue + q_slot), "r"(packed)
                                                 : "memory");
                                    ptx::atomic_add_rel(ready_l2_avail_ptr, kL2BlockNs);
                                }
                            } else if constexpr (kWeaveSm90InterleaveMode == 4 and kWeaveSm90HotColdMode == 0) {
                                const uint32_t mb = smem_expert_cache->m_blocks[local_expert_idx];
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + local_expert_idx, 1u);
                                if (prev + 1u == mb * kL1BlockNs) {
                                    const uint32_t wave_idx = local_expert_idx / kNumExpertsPerWave;
                                    const uint32_t wave_e_lo = wave_idx * kNumExpertsPerWave;
                                    const uint32_t wave_mb_base = smem_expert_cache->pool_block_offset[wave_e_lo];
                                    const uint32_t q_off = ptx::atomic_add(interleave_wave_cursor_base + wave_idx, mb);
                                    for (uint32_t m_b = 0u; m_b < mb; ++ m_b) {
                                        const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_b & 0xfffffu);
                                        asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                     :: "l"(interleave_ready_mb_queue + wave_mb_base + q_off + m_b), "r"(packed)
                                                     : "memory");
                                    }
                                }
                            } else {
                                const uint32_t mb = smem_expert_cache->m_blocks[local_expert_idx];
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + local_expert_idx, 1u);
                                if (prev + 1u == mb * kL1BlockNs) {
                                    const uint32_t q_base = ptx::atomic_add(ready_mb_write_ptr, mb);
                                    for (uint32_t m_b = 0u; m_b < mb; ++ m_b) {
                                        const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_b & 0xfffffu);
                                        asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                     :: "l"(interleave_ready_mb_queue + q_base + m_b), "r"(packed)
                                                     : "memory");
                                    }
                                    ptx::atomic_add_rel(ready_l2_avail_ptr, mb * kL2BlockNs);
                                }
                            }
                        }
                    }
                }
            } else {
                // L2 epilogue: BF16 cast and NVLink scatter
                constexpr uint32_t kNumRowsPerWarp = WG_BLOCK_M / 8;

                if constexpr (kHybridTailMax > 0u) {
                    if (use_hybrid_tail) {
                        constexpr uint32_t kHtChunks = (kHybridTailMax <= 24u) ? 3u : 6u;
                        constexpr uint32_t kHtH1Off  = (kHybridTailMax <= 24u) ? 12u : 24u;
                        run_hybrid_tail_l2_epilogue.template operator()<kHtChunks, kHtH1Off>(final_accum, m_idx, valid_m);
                    }
                }
                if (not use_hybrid_tail) {
                if constexpr (kScatDispActive and not kHbmScatQueueActive) {
                    if (valid_m > 0u) {
                        if (not scat_slot_free) {
                            sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                            scat_slot_free = true;
                        }
                        if (epilogue_warp_idx == 0 and lane_idx == 0) {
                            const uint32_t main_m = (kTailFuseMax > 0u and valid_m > BLOCK_M) ? BLOCK_M : valid_m;
                            ptx::st_shared(scat_meta_ptr, m_idx, n_block_idx, main_m, 0u);
                        }
                        if (row_block_offset < valid_m) {
                            if constexpr (kSwapABActive) {
                                auto store_scat_u16 = [&](const uint32_t& token,
                                                          const uint32_t& col,
                                                          const float& value) {
                                    const nv_bfloat16 bf = __float2bfloat16_rn(value);
                                    const uint16_t raw = *reinterpret_cast<const uint16_t*>(&bf);
                                    const uint32_t idx = get_scat_l2_elem_idx(epilogue_wg_idx, token, col);
                                    asm volatile("st.shared.u16 [%0], %1;"
                                                 :: "l"(__cvta_generic_to_shared(smem_scat_l2 + idx)),
                                                    "h"(raw));
                                };
                                auto store_l2_swap_chunk = [&](const uint32_t& i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    if (token_0 < valid_m) {
                                        store_scat_u16(token_0, r_0, final_accum[i * 4 + 0]);
                                        store_scat_u16(token_0, r_1, final_accum[i * 4 + 2]);
                                    }
                                    if (token_1 < valid_m) {
                                        store_scat_u16(token_1, r_0, final_accum[i * 4 + 1]);
                                        store_scat_u16(token_1, r_1, final_accum[i * 4 + 3]);
                                    }
                                };
                                const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                                store_l2_swap_chunk(0);
                                if (valid_m > 8) {
                                    #pragma unroll
                                    for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                        if (i < num_swap_token_chunks)
                                            store_l2_swap_chunk(i);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                                    const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                                    auto write_scat_pair = [&](const uint32_t& row,
                                                               const uint32_t& col,
                                                               float value0,
                                                               float value1) {
                                        const uint32_t packed = math::cast_into_bf16_and_pack(value0, value1);
                                        const uint32_t idx = get_scat_l2_elem_idx(epilogue_wg_idx, row, col);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(smem_scat_l2 + idx), packed);
                                    };
                                    if (valid_r0) {
                                        write_scat_pair(r_0, chunk_lo * 8 + col_idx * 2,
                                            final_accum[chunk_lo * 4 + 0],
                                            final_accum[chunk_lo * 4 + 1]);
                                        write_scat_pair(r_0, chunk_hi * 8 + col_idx * 2,
                                            final_accum[chunk_hi * 4 + 0],
                                            final_accum[chunk_hi * 4 + 1]);
                                    }
                                    if (valid_r1) {
                                        write_scat_pair(r_1, chunk_lo * 8 + col_idx * 2,
                                            final_accum[chunk_lo * 4 + 2],
                                            final_accum[chunk_lo * 4 + 3]);
                                        write_scat_pair(r_1, chunk_hi * 8 + col_idx * 2,
                                            final_accum[chunk_hi * 4 + 2],
                                            final_accum[chunk_hi * 4 + 3]);
                                    }
                                }
                            }
                        }
                        __syncwarp();
                        if (lane_idx == 0) {
                            sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
                        }
                        scat_ever_used = true;
                        scat_slot_free = false;
                    }
                } else if (row_block_offset < valid_m) {
                if constexpr (kDirectL2Scatter) {
                    DG_STATIC_ASSERT(WG_BLOCK_N == 128, "Direct L2 scatter only supports N128");

                    auto scatter_direct_row = [&](const uint32_t& row_offset, const bool& valid_row,
                                                  const uint32_t& row_accum_offset) {
                        if (valid_row) {
                            uint32_t dst_rank_idx = 0, dst_token_idx = 0, dst_topk_idx = 0;
                            const uint32_t row_group_base = lane_idx - col_idx;
                            if (col_idx == 0) {
                                const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + row_offset);
                                dst_rank_idx = src_metadata.rank_idx;
                                dst_token_idx = src_metadata.token_idx;
                                dst_topk_idx = kWeaveSm90DedupScatReq ? (src_metadata.topk_idx & 0xffu) : src_metadata.topk_idx;
                            }
                            const uint32_t row_group_mask = 0xfu << row_group_base;
                            const int src_lane = static_cast<int>(row_group_base);
                            dst_rank_idx = __shfl_sync(row_group_mask, dst_rank_idx, src_lane);
                            dst_token_idx = __shfl_sync(row_group_mask, dst_token_idx, src_lane);
                            dst_topk_idx = __shfl_sync(row_group_mask, dst_topk_idx, src_lane);
                            const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                            auto dst_base = math::advance_ptr<uint8_t>(
                                dst_token.get_base_ptr(), n_idx * kCombineElementBytes);
                            auto mapped_dst_base = sym_buffer.map(dst_base, dst_rank_idx);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                                const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                                const uint32_t col_lo = chunk_lo * 8 + col_idx * 2;
                                const uint32_t col_hi = chunk_hi * 8 + col_idx * 2;
                                const uint32_t packed_lo = math::cast_into_bf16_and_pack(
                                    final_accum[chunk_lo * 4 + row_accum_offset + 0],
                                    final_accum[chunk_lo * 4 + row_accum_offset + 1]);
                                const uint32_t packed_hi = math::cast_into_bf16_and_pack(
                                    final_accum[chunk_hi * 4 + row_accum_offset + 0],
                                    final_accum[chunk_hi * 4 + row_accum_offset + 1]);
                                *reinterpret_cast<uint32_t*>(
                                    mapped_dst_base + col_lo * sizeof(nv_bfloat16)) = packed_lo;
                                *reinterpret_cast<uint32_t*>(
                                    mapped_dst_base + col_hi * sizeof(nv_bfloat16)) = packed_hi;
                            }
                        }
                    };

                    scatter_direct_row(row_offset_r0, valid_r0, 0);
                    scatter_direct_row(row_offset_r1, valid_r1, 2);
                } else {
                    auto store_l2_scalar = [&](const uint32_t& elem_idx, const float& value) {
                        smem_cd_l2[elem_idx] = __float2bfloat16_rn(value);
                    };
                    auto store_l2_pair = [&](const uint32_t& elem_idx,
                                             float value0, float value1) {
                        *reinterpret_cast<uint32_t*>(smem_cd_l2 + elem_idx) =
                            math::cast_into_bf16_and_pack(value0, value1);
                    };
                    if constexpr (kSwapABActive) {
                        constexpr bool kSwapL2XorSwz = kWeaveSm90FastSwapEpi and not kWeaveSm90FastSwapL2;
                        const uint32_t wg_smem_base =
                            epilogue_wg_idx * WG_BLOCK_M * kL2SmemStrideN;
                        const uint32_t r0_col = kSwapL2XorSwz ? (r_0 ^ (col_idx * 16u)) : r_0;
                        const uint32_t r1_col = kSwapL2XorSwz ? (r_1 ^ (col_idx * 16u)) : r_1;
                        auto store_value = [&](const uint32_t& token,
                                               const uint32_t& col,
                                               const float value) {
                            store_l2_scalar(
                                wg_smem_base + token * kL2SmemStrideN + col,
                                value);
                        };

                        auto store_l2_swap_chunk = [&](const uint32_t& i) {
                            const uint32_t token_0 = i * 8 + col_idx * 2;
                            const uint32_t token_1 = token_0 + 1;
                            if (token_0 < valid_m) {
                                store_value(token_0, r0_col, final_accum[i * 4 + 0]);
                                store_value(token_0, r1_col, final_accum[i * 4 + 2]);
                            }
                            if (token_1 < valid_m) {
                                store_value(token_1, r0_col, final_accum[i * 4 + 1]);
                                store_value(token_1, r1_col, final_accum[i * 4 + 3]);
                            }
                        };

                        const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                        store_l2_swap_chunk(0);
                        if (valid_m > 8) {
                            #pragma unroll
                            for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                if (i < num_swap_token_chunks)
                                    store_l2_swap_chunk(i);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                            const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                            auto write_pair = [&](const uint32_t row,
                                                  const uint32_t col,
                                                  const float value0,
                                                  const float value1) {
                                const uint32_t elem_idx =
                                    epilogue_wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                                    row * WG_BLOCK_N + col;
                                store_l2_pair(elem_idx, value0, value1);
                            };
                            if (valid_r0) {
                                write_pair(r_0, chunk_lo * 8 + col_idx * 2,
                                    final_accum[chunk_lo * 4 + 0],
                                    final_accum[chunk_lo * 4 + 1]);
                                write_pair(r_0, chunk_hi * 8 + col_idx * 2,
                                    final_accum[chunk_hi * 4 + 0],
                                    final_accum[chunk_hi * 4 + 1]);
                            }
                            if (valid_r1) {
                                write_pair(r_1, chunk_lo * 8 + col_idx * 2,
                                    final_accum[chunk_lo * 4 + 2],
                                    final_accum[chunk_lo * 4 + 3]);
                                write_pair(r_1, chunk_hi * 8 + col_idx * 2,
                                    final_accum[chunk_hi * 4 + 2],
                                    final_accum[chunk_hi * 4 + 3]);
                            }
                        }
                    }

                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Scatter to remote ranks via NVLink (one row per warp-pair)
                    // Each warpgroup-warp covers 8 unique rows x 2 (r_0 + r_1 doubled by warps)
                    // Lane group of 16 within a warp ->1 row.
                    const uint32_t row_in_warp_block = lane_idx / 16;  // 0 or 1
                    const uint32_t lane_in_row = lane_idx % 16;
                    const uint32_t cols_per_lane = WG_BLOCK_N / 16;
                    static_assert(WG_BLOCK_N == 64 or WG_BLOCK_N == 128 or WG_BLOCK_N == 256,
                                  "L2 scatter supports per-WG N64/N128/N256");

                    const uint32_t half_mask = 0xffffu << (row_in_warp_block * 16u);
                    const uint32_t half_base_lane = row_in_warp_block * 16u;
                    const uint32_t l2_wg_tile_idx = n_idx / WG_BLOCK_N;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_wg = (kWeaveSm90FastSwapEpi or kWeaveSm90FastSwapL2)
                            ? (j * 8u + warp_idx_in_wg * 2u + row_in_warp_block)
                            : (warp_idx_in_wg * (kNumRowsPerWarp * 2) + j * 2 + row_in_warp_block);
                        const uint32_t m_idx_in_block = row_block_offset + row_in_wg;
                        if (m_idx_in_block >= valid_m) break;

                        const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + m_idx_in_block);
                        const uint32_t dst_rank_idx = src_metadata.rank_idx;
                        const uint32_t dst_token_idx = src_metadata.token_idx;
                        const uint32_t raw_topk_meta = src_metadata.topk_idx;
                        const uint32_t dst_topk_idx = kWeaveSm90DedupScatReq ? (raw_topk_meta & 0xffu) : raw_topk_meta;

                        constexpr bool kSwapL2XorSwz = kSwapABActive and kWeaveSm90FastSwapEpi and not kWeaveSm90FastSwapL2;
                        const uint32_t l2_smem_col = kSwapL2XorSwz
                            ? ((lane_in_row * cols_per_lane) ^ (((row_in_wg >> 1) & 3u) << 4))
                            : (lane_in_row * cols_per_lane);
                        const uint32_t smem_elem_idx =
                            epilogue_wg_idx * WG_BLOCK_M * kL2SmemStrideN +
                            row_in_wg * kL2SmemStrideN + l2_smem_col;
                        auto smem_ptr = static_cast<uint8_t*>(smem_cd_base) + smem_elem_idx * kCombineElementBytes;
                        constexpr uint32_t kScatterBytesPerLane =
                            (WG_BLOCK_N / 16) * kCombineElementBytes;

                        if constexpr (kHbmScatQueueActive) {
                            const uint32_t dup_count_raw = (raw_topk_meta >> 16) & 0xffu;
                            const uint32_t dup_count = dup_count_raw == 0u ? 1u : dup_count_raw;
                            const uint32_t leader_topk_idx = (raw_topk_meta >> 8) & 0xffu;
                            const uint32_t slot = hbm_scatter_slot_idx(dst_rank_idx, dst_token_idx);
                            auto* const stage_ptr =
                                hbm_stage_base +
                                static_cast<uint64_t>(slot) * kHidden * sizeof(nv_bfloat16) +
                                n_idx * sizeof(nv_bfloat16) +
                                lane_in_row * kScatterBytesPerLane;

                            auto write_stage_vec = [&]() {
                                if constexpr (kScatterBytesPerLane == 32u) {
                                    reinterpret_cast<uint4*>(stage_ptr)[0] =
                                        reinterpret_cast<const uint4*>(smem_ptr)[0];
                                    reinterpret_cast<uint4*>(stage_ptr)[1] =
                                        reinterpret_cast<const uint4*>(smem_ptr)[1];
                                } else if constexpr (kScatterBytesPerLane == 16u) {
                                    *reinterpret_cast<uint4*>(stage_ptr) =
                                        *reinterpret_cast<const uint4*>(smem_ptr);
                                } else {
                                    DG_STATIC_ASSERT(kScatterBytesPerLane == 8u,
                                                     "Unexpected HBM scatter width");
                                    *reinterpret_cast<uint2*>(stage_ptr) =
                                        *reinterpret_cast<const uint2*>(smem_ptr);
                                }
                            };

                            if (dup_count == 1u) {
                                // Fast path: unique (dst_rank, dst_token) on this rank ->
                                // zero cnt_ptr atomics, zero spin-waits, single GPU release.
                                write_stage_vec();
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    const uint32_t prev_done = ptx::atomic_add_acq_rel_gpu(
                                        hbm_chunks_done_base + slot, 1u);
                                    if (prev_done + 1u == kHbmScatterChunks) {
                                        hbm_chunks_done_base[slot] = 0u;
                                        hbm_enqueue_descriptor(slot, dst_rank_idx,
                                                               dst_token_idx, leader_topk_idx);
                                    }
                                }
                                __syncwarp(half_mask);
                                continue;
                            }

                            const uint32_t chunk_idx = n_idx / WG_BLOCK_N;
                            uint32_t* const cnt_ptr =
                                hbm_chunk_count_base + slot * hbm_max_chunks + chunk_idx;
                            uint32_t ticket = 0u;
                            if (lane_in_row == 0u) {
                                ticket = ptx::atomic_add(cnt_ptr, 1u) & 0xffffu;
                            }
                            ticket = __shfl_sync(half_mask, ticket, half_base_lane);

                            uint32_t is_chunk_last = 0u;
                            if (ticket == 0u) {
                                write_stage_vec();
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    // Merge init-done (0x40000000) and contributor-done (0x00010000)
                                    // into ONE release atomic instead of two separate fence+atomic pairs!
                                    const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x40010000u);
                                    is_chunk_last =
                                        ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                }
                            } else {
                                if (lane_in_row == 0u) {
                                    while ((ptx::ld_acq(cnt_ptr) & 0x40000000u) == 0u) {
                                        __nanosleep(50);
                                    }
                                }
                                __syncwarp(half_mask);
                                auto* stage_bf162 = reinterpret_cast<__nv_bfloat162*>(stage_ptr);
                                const auto* smem_bf162 =
                                    reinterpret_cast<const __nv_bfloat162*>(smem_ptr);
                                #pragma unroll
                                for (uint32_t p = 0; p < kScatterBytesPerLane / 4u; ++p) {
                                    atomicAdd(stage_bf162 + p, smem_bf162[p]);
                                }
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x00010000u);
                                    is_chunk_last =
                                        ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                }
                            }
                            is_chunk_last = __shfl_sync(half_mask, is_chunk_last, half_base_lane);
                            if (is_chunk_last) {
                                if (lane_in_row == 0u) {
                                    // Lock-free local-dedup memory-order hardening (merged
                                    // from 7e33e16): every duplicate hit publishes its bf16x2
                                    // merge with fence.release.gpu + atom.release on cnt_ptr,
                                    // so the last contributor must ACQUIRE cnt_ptr before
                                    // releasing hbm_chunks_done.  Without this acquire the comm
                                    // warp that later drains the queue could read the staging
                                    // slot before a peer epilogue warpgroup's merge is visible.
                                    (void)ptx::ld_acq(cnt_ptr);
                                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                    const uint32_t prev_done = ptx::atomic_add_acq_rel_gpu(
                                        hbm_chunks_done_base + slot, 1u);
                                    if (prev_done + 1u == kHbmScatterChunks) {
                                        hbm_chunks_done_base[slot] = 0u;
                                        hbm_enqueue_descriptor(slot, dst_rank_idx,
                                                               dst_token_idx, leader_topk_idx);
                                    }
                                    *cnt_ptr = 0u;
                                }
                            }
                            __syncwarp(half_mask);
                            continue;
                        }
                        if constexpr (not kScatterOwnerComm) {
                        if constexpr (kDedupScatActive) {
                            const uint32_t dup_count = (raw_topk_meta >> 16) & 0xffu;
                            const uint32_t leader_topk_idx = (raw_topk_meta >> 8) & 0xffu;
                            if (dst_rank_idx != sym_buffer.rank_idx and dup_count >= 2u) {
                                uint32_t* cnt_ptr = workspace.get_src_token_topk_idx_ptr(
                                    l2_wg_tile_idx / 6u,
                                    dst_rank_idx,
                                    (2u + (l2_wg_tile_idx % 6u)) * kNumMaxTokensPerRank + dst_token_idx);
                                uint32_t ticket = 0u;
                                if (lane_in_row == 0u) {
                                    ticket = ptx::atomic_add(cnt_ptr, 1u) & 0xffu;
                                }
                                ticket = __shfl_sync(half_mask, ticket, half_base_lane);

                                auto* stage_base = reinterpret_cast<uint8_t*>(l1_token_buffer.get_base_ptr()) +
                                    (static_cast<uint64_t>(dst_rank_idx * kNumMaxTokensPerRank + dst_token_idx) *
                                     kHidden * kCombineElementBytes) +
                                    n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane;

                                if (ticket == 0u) {
                                    if constexpr (kScatterBytesPerLane == 32) {
                                        reinterpret_cast<uint4*>(stage_base)[0] = reinterpret_cast<const uint4*>(smem_ptr)[0];
                                        reinterpret_cast<uint4*>(stage_base)[1] = reinterpret_cast<const uint4*>(smem_ptr)[1];
                                    } else if constexpr (kScatterBytesPerLane == 16) {
                                        *reinterpret_cast<uint4*>(stage_base) = *reinterpret_cast<const uint4*>(smem_ptr);
                                    } else {
                                        *reinterpret_cast<uint2*>(stage_base) = *reinterpret_cast<const uint2*>(smem_ptr);
                                    }
                                    __syncwarp(half_mask);
                                    if (lane_in_row == 0u) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        ptx::atomic_add_rel(cnt_ptr, 0x40010000u);
                                    }
                                    __syncwarp(half_mask);
                                } else {
                                    if (lane_in_row == 0u) {
                                        while ((ptx::ld_acq(cnt_ptr) & 0x40000000u) == 0u) {}
                                    }
                                    __syncwarp(half_mask);
                                    auto* stage_bf162 = reinterpret_cast<__nv_bfloat162*>(stage_base);
                                    const auto* smem_bf162 = reinterpret_cast<const __nv_bfloat162*>(smem_ptr);
                                    #pragma unroll
                                    for (uint32_t p = 0; p < kScatterBytesPerLane / 4u; ++ p) {
                                        atomicAdd(stage_bf162 + p, smem_bf162[p]);
                                    }
                                    __syncwarp(half_mask);
                                    uint32_t is_last = 0u;
                                    if (lane_in_row == 0u) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x00010000u);
                                        is_last = ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                        if (is_last) {
                                            (void)ptx::ld_acq(cnt_ptr);
                                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        }
                                    }
                                    is_last = __shfl_sync(half_mask, is_last, half_base_lane);
                                    if (is_last) {
                                        const auto dst_token = combine_token_buffer.get_rank_buffer(leader_topk_idx)
                                                               .get_data_buffer(dst_token_idx);
                                        auto dst_ptr = math::advance_ptr<uint8_t>(
                                            dst_token.get_base_ptr(),
                                            n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane);
                                        auto mapped_dst_ptr = sym_buffer.map(dst_ptr, dst_rank_idx);
                                        if constexpr (kScatterBytesPerLane == 32) {
                                            const auto p0 = reinterpret_cast<const uint4*>(stage_base)[0];
                                            const auto p1 = reinterpret_cast<const uint4*>(stage_base)[1];
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            reinterpret_cast<uint4*>(mapped_dst_ptr)[0] = p0;
                                            reinterpret_cast<uint4*>(mapped_dst_ptr)[1] = p1;
                                        } else if constexpr (kScatterBytesPerLane == 16) {
                                            const auto p0 = *reinterpret_cast<const uint4*>(stage_base);
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            *reinterpret_cast<uint4*>(mapped_dst_ptr) = p0;
                                        } else {
                                            const auto p0 = *reinterpret_cast<const uint2*>(stage_base);
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            *reinterpret_cast<uint2*>(mapped_dst_ptr) = p0;
                                        }
                                    }
                                }
                                continue;
                            }
                        }

                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        auto dst_ptr = math::advance_ptr<uint8_t>(
                            dst_token.get_base_ptr(),
                            n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane);
                        auto mapped_dst_ptr = sym_buffer.map(dst_ptr, dst_rank_idx);

                        if constexpr (kScatterBytesPerLane == 32) {
                            const auto packed0 = *reinterpret_cast<uint4*>(smem_ptr);
                            const auto packed1 = *(reinterpret_cast<uint4*>(smem_ptr) + 1);
                            reinterpret_cast<uint4*>(mapped_dst_ptr)[0] = packed0;
                            reinterpret_cast<uint4*>(mapped_dst_ptr)[1] = packed1;
                        } else if constexpr (kScatterBytesPerLane == 16) {
                            const auto packed = *reinterpret_cast<uint4*>(smem_ptr);
                            *reinterpret_cast<uint4*>(mapped_dst_ptr) = packed;
                        } else if constexpr (kScatterBytesPerLane == 8) {
                            const auto packed = *reinterpret_cast<uint2*>(smem_ptr);
                            *reinterpret_cast<uint2*>(mapped_dst_ptr) = packed;
                        } else {
                            DG_STATIC_ASSERT(kScatterBytesPerLane == 4,
                                             "Unexpected L2 scatter width");
                            *reinterpret_cast<uint32_t*>(mapped_dst_ptr) =
                                *reinterpret_cast<uint32_t*>(smem_ptr);
                        }
                        } // end if constexpr (not kScatterOwnerComm)
                    }

                    if constexpr (kWeaveSm90FastSwapL2 and not kWeaveSm90InterleaveActive) {
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                    } else if constexpr (not kWeaveSm90InterleaveActive) {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    }
                }
                } // end if (row_block_offset < valid_m) on L2
                } // end if (not use_hybrid_tail) on L2
                if constexpr (kTailFuseMax > 0u) {
                    if (use_supertile) {
                        const uint32_t tail_m = valid_m - BLOCK_M;
                        run_hybrid_tail_l2_epilogue.template operator()<kTailChunksConst, kTailH1OffConst>(
                            supertile_tail_final, m_idx + BLOCK_M, tail_m);
                    }
                }
                if constexpr (kWeaveSm90InterleaveActive and
                              (not kScatDispActive or kHbmScatQueueActive) and
                              (not kDirectL2Scatter)) {
                    // CTA-wide barrier protects smem_cd_base across interleaved L2 -> L1
                    // transitions (only where the L2 tile is staged in smem_cd_base).
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }
            }
            SM90_MOE_PROF_TILE_STORE_END(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                    is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx,
                                    kScatterOwnerComm);
        });

        if constexpr (kWeaveSm90DeferL1Tma) {
            if (l1_tma_pending) {
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                l1_tma_pending = false;
            }
        }

        if constexpr (!MegaMoEPhase::runs_linear2) {
            SM90_MOE_PROF_MATH_CLOSE(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            return;
        }

        if constexpr (kHbmScatQueueActive) {
            // Every epilogue warpgroup has published its staging chunks. Signal
            // the throttled drainer; under chunked combine sync we skip the
            // rendezvous and stream Combine concurrently with tail Scatter.
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            if (epilogue_thread_idx == 0u) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                ptx::red_add_rel(hbm_epilogue_done, 1u);
            }
            if constexpr (not kCombineSyncChunkActive) {
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads,
                                    kDispatchWithEpilogueBarrierIdx);
            }
        } else if constexpr (kScatDispActive) {
            if (not scat_slot_free) {
                sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                scat_slot_free = true;
            }
            if (epilogue_warp_idx == 0 and lane_idx == 0) {
                ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 1u);
            }
            __syncwarp();
            if (lane_idx == 0) {
                sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
            }
            ptx::sync_unaligned(kScatHandoffSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        } // end kRoleMode != 3 (GEMM + Epilogue/Scatter)
        if constexpr (!MegaMoEPhase::runs_linear2 or kRoleMode == 2) {
            return;
        }

        // Combine
        if constexpr (kSmemStreamCombineActive) {
            // Zero-grid_sync Scatter -> Combine handoff.  This CTA's own last
            // GEMM2 tile has been handed to its scatter warps (scat_meta.w = 1
            // above, ordered by the post-terminate Dispatch<->Epilogue
            // rendezvous), so the whole CTA meets at the CTA-local all-warp
            // barrier and enters the ready-gated tail at once: NO all-SM grid
            // sync and NO cross-rank before-combine NVLink barrier.  Every item
            // is reduced only after its arrival counter (published by the
            // peers' scatter warps) shows all of its top-k rows.
            const uint32_t epi_warp_in_cta =
                kNumDispatchWarps + kNumMMANonEpilogueWarps + epilogue_warp_idx;
            SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            // Release the mid-kernel Reduce warps (WEAVE_REDUCE_WARPS > 0) from
            // their streaming sweep (they poll scat_meta.w >= 2); the scatter
            // warps read scat_meta for the last time before the post-terminate
            // rendezvous, so overwriting it here is race-free.
            if (epilogue_warp_idx == 0 and lane_idx == 0)
                ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 2u);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_stream_smem_tail_combine(epi_warp_in_cta);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            // Paired with dispatch's post-tail sync: it may now clean workspace.
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        } else if constexpr (not kCombineSyncChunkActive) {
            // NVLink barrier first: signals remote ranks that this rank's GEMM
            // outputs (NVLink scatter targets) are fully written.
            SM90_MOE_PROF_BEFORE_BAR2(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            comm::nvlink_barrier<
                kNumRanks, kNumSMs, kNumEpilogueThreads,
                kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );
            SM90_MOE_PROF_AFTER_BAR2(MegaMoEPhase, sm_idx, epilogue_thread_idx);
            // Sync with dispatch (paired with dispatch's pre-cleanup sync) so that
            // dispatch may now safely clean workspace state.
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            SM90_MOE_PROF_COMBINE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        }

        constexpr uint32_t kNumChunks = kCombineNumChunks;
        constexpr uint32_t kInputChunkBytes = kCombineInputChunkBytes;
        constexpr uint32_t kOutputChunkBytes = kCombineOutputChunkBytes;
        constexpr uint32_t kElemsPerVector = 8;
        constexpr uint32_t kInputVectorBytes = kElemsPerVector * kCombineElementBytes;
        constexpr uint32_t kNumVectorsPerLane =
            kCombineChunkElems / (32 * kElemsPerVector);
        constexpr uint32_t kNumBF16PairsPerVector = kElemsPerVector / 2;
        DG_STATIC_ASSERT(kInputChunkBytes % 16 == 0,
                         "Combine input chunk must be TMA-aligned");
        DG_STATIC_ASSERT(kOutputChunkBytes % 16 == 0,
                         "Combine output chunk must be TMA-aligned");
        DG_STATIC_ASSERT(kCombineChunkElems % (32 * kElemsPerVector) == 0,
                         "Combine chunk must distribute evenly across a warp");
        DG_STATIC_ASSERT(kNumTopk <= 32, "Top-k must fit in a single warp");

        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint8_t>(
                smem_buffer,
                (epilogue_warp_idx + i * kNumEpilogueWarps) * kInputChunkBytes);
        });
        const auto combine_store_buffer = math::advance_ptr<uint4>(smem_buffer,
            2 * kNumEpilogueWarps * kInputChunkBytes +
                epilogue_warp_idx * kOutputChunkBytes);

        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        const auto compute_token_combine_mask = [&](const uint32_t& token_idx) -> uint32_t {
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
            uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);
            if constexpr (kDedupScatActive) {
                bool keep_slot = false;
                if (stored_topk_slot_idx >= 0) {
                    const uint32_t slot_dst_rank = static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank;
                    const uint32_t peer_mask = __match_any_sync(total_mask, slot_dst_rank);
                    const uint32_t leader_lane = static_cast<uint32_t>(__ffs(peer_mask) - 1);
                    keep_slot = kHbmScatQueueActive
                        ? (lane_idx == leader_lane)
                        : ((slot_dst_rank == sym_buffer.rank_idx) or (lane_idx == leader_lane));
                }
                total_mask = __ballot_sync(0xffffffff, keep_slot);
            }
            return total_mask;
        };

        const auto run_flattened_combine = [&]<uint32_t kRunChunks>() {
            constexpr uint32_t kRunChunkElems = kHidden / kRunChunks;
            constexpr uint32_t kRunInputBytes = kCombineInputHiddenBytes / kRunChunks;
            constexpr uint32_t kRunOutputBytes = kCombineOutputHiddenBytes / kRunChunks;
            constexpr uint32_t kRunVecsPerLane = kRunChunkElems / (32u * kElemsPerVector);
            DG_STATIC_ASSERT(kRunInputBytes <= kInputChunkBytes and kRunOutputBytes <= kOutputChunkBytes,
                             "Flattened combine chunk exceeds warp SMEM staging buffer");

            const uint32_t total_items = num_tokens * kRunChunks;
            const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
            uint32_t cached_token = 0xffffffffu;
            uint32_t cached_mask = 0u;
            for (uint32_t work_id = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
                 work_id < total_items;
                 work_id += kNumSMs * kNumEpilogueWarps) {
                const uint32_t token_idx = work_id / kRunChunks;
                const uint32_t chunk = work_id - token_idx * kRunChunks;
                if (token_idx != cached_token) {
                    cached_token = token_idx;
                    cached_mask = compute_token_combine_mask(token_idx);
                }
                const uint32_t input_chunk_byte_offset = chunk * kRunInputBytes;
                const uint32_t output_chunk_byte_offset = chunk * kRunOutputBytes;

                if constexpr (kWeaveSm90RegComb and kRunVecsPerLane <= 2u) {
                    uint32_t mask = cached_mask;
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t slot1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);

                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot1)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));

                        uint4 v0[kRunVecsPerLane];
                        uint4 v1[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);

                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf0[l]);
                        }
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf1[l]);
                        }
                    }
                    if (mask) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));
                        uint4 v0[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf0[l]);
                        }
                    }

                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y,
                        static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                            output_chunk_byte_offset);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                casted_bf16[l] = __float22bfloat162_rn(
                                    reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(
                                dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                } else {
                    uint32_t mask = cached_mask;
                    const auto move_mask_and_load = [&](const uint32_t& i) {
                        if (mask) {
                            const uint32_t slot_idx = __ffs(mask) - 1;
                            mask ^= 1u << slot_idx;
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                const auto src_ptr = math::advance_ptr<uint8_t>(
                                    combine_token_buffer.get_rank_buffer(slot_idx)
                                                        .get_data_buffer(token_idx).get_base_ptr(),
                                    input_chunk_byte_offset);
                                ptx::tma_load_1d(
                                    combine_load_buffer[i], src_ptr,
                                    combine_load_barriers[i], kRunInputBytes);
                                ptx::mbarrier_arrive_and_set_tx(
                                    combine_load_barriers[i], kRunInputBytes);
                            }
                            __syncwarp();
                            return true;
                        }
                        return false;
                    };

                    bool do_reduce = move_mask_and_load(load_stage_idx);
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (do_reduce) {
                        do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const uint32_t vector_idx = j * 32 + lane_idx;
                            const auto packed = *reinterpret_cast<const uint4*>(
                                combine_load_buffer[load_stage_idx] +
                                vector_idx * kInputVectorBytes);
                            const auto bf16_values =
                                reinterpret_cast<const nv_bfloat162*>(&packed);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf16_values[l]);
                        }
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                    }

                    #pragma unroll
                    for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(
                                reduced[j * kNumBF16PairsPerVector + l]);

                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                       casted.x, casted.y, casted.z, casted.w);
                    }
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        ptx::tma_store_1d(
                            math::advance_ptr(
                                y,
                                static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                                    output_chunk_byte_offset),
                            combine_store_buffer, kRunOutputBytes);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
        };

        if constexpr (kSmemStreamCombineActive) {
            // Already reduced above: mid-kernel sweep + whole-CTA leftover pass.
        } else if constexpr (kCombineSyncChunkActive) {
            // Chunked Dedup Combine Sync: stream Combine Reduce per G-token chunk
            // as soon as all contributing ranks have sent their deduplicated rows,
            // overlapping directly with tail Scatter with zero global barrier!
            // The per-chunk (token, sub-chunk) work partition is shared with the
            // WEAVE_REDUCE_WARPS streaming Reduce warps (see stream_reduce_token_range).
            // Tier-3 gate: when CTA-0 disables the dedicated Reduce lanes, the
            // epilogue warps cover every item with the epi-only stride.
            const uint32_t my_warp_gid = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
            if constexpr (kAllWarpHead)
                (void)await_policy_epoch();
            const uint32_t stream_stride = weave::stream_reduce_stride(
                weave_control, kTotalStreamWarps, kNumSMs * kNumEpilogueWarps);
            const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
            bool prof_started = false;

            for (uint32_t c_base = 0u; c_base < num_chunks; c_base += 64u) {
                const uint32_t n_batch = cute::min(64u, num_chunks - c_base);
                uint64_t pending = (n_batch == 64u) ? ~0ull : ((1ull << n_batch) - 1ull);
                while (pending != 0ull) {
                    bool progressed = false;
                    uint64_t scan = pending;
                    while (scan != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan)) - 1);
                        scan &= (scan - 1ull);
                        const uint32_t c = c_base + bit;
                        uint32_t is_ready = 0u;
                        if (lane_idx == 0u) {
                            uint32_t cur = 0u;
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                         : "=r"(cur)
                                         : "l"(workspace.get_combine_chunk_ready_ptr(c))
                                         : "memory");
                            const uint32_t tgt = *workspace.get_combine_chunk_target_ptr(c);
                            is_ready = (cur >= tgt) ? 1u : 0u;
                        }
                        is_ready = __shfl_sync(0xffffffffu, is_ready, 0);
                        if (is_ready) {
                            if (not prof_started) {
                                prof_started = true;
                                SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(
                                    MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
                            }
                            pending &= ~(1ull << bit);
                            progressed = true;
                            const uint32_t tok_lo = c * kCombineSyncChunk;
                            const uint32_t tok_hi = cute::min(tok_lo + kCombineSyncChunk, num_tokens);
                            stream_reduce_token_range(my_warp_gid, tok_lo, tok_hi, stream_stride);
                        }
                    }
                    if (not progressed) {
                        __nanosleep(200);
                    }
                }
            }
            if (not prof_started) {
                SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(
                    MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            }
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            // The NVLink before-combine barrier + dispatch sync above already
            // ordered every peer scatter; rendezvous with the frontend warps
            // so the whole CTA reduces with one shared work partition.
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_all_idle_reg_combine(
                sm_idx * kAllCombWarpsPerSM + kNumDispatchWarps + kNumMMANonEpilogueWarps + epilogue_warp_idx,
                kNumSMs * kAllCombWarpsPerSM);
        } else if constexpr (kWeaveSm90FastComb or kEarlyStreamReduceActive) {
            constexpr uint32_t kTotalEpiWarps = kNumSMs * kNumEpilogueWarps;
            constexpr uint32_t kFineChunks = kHidden / 256u;
            if constexpr (kWeaveSm90RegComb) {
                constexpr uint32_t kHalfFineCand =
                    ((kHidden / 256u) % 2u == 0u) ? (kHidden / 512u) : kFineChunks;
                constexpr uint32_t kDualVecChunks =
                    (kHalfFineCand >= kNumChunks) ? kHalfFineCand : kFineChunks;
                if (num_tokens * kFineChunks <= kTotalEpiWarps) {
                    run_flattened_combine.template operator()<kFineChunks>();
                } else if (kWeaveSm90RegCombMode >= 2 or num_tokens * 2u <= kTotalEpiWarps) {
                    run_flattened_combine.template operator()<kDualVecChunks>();
                } else {
                    run_flattened_combine.template operator()<kNumChunks>();
                }
            } else {
                constexpr uint32_t kMedCandidate =
                    ((kHidden / 256u) % 4u == 0u) ? 4u : (((kHidden / 256u) % 2u == 0u) ? 2u : 1u);
                constexpr uint32_t kMedChunks = kMedCandidate > kNumChunks ? kMedCandidate : kNumChunks;

                if (num_tokens * kMedChunks <= kTotalEpiWarps / 2u) {
                    run_flattened_combine.template operator()<kFineChunks>();
                } else if (num_tokens * kNumChunks < kTotalEpiWarps) {
                    run_flattened_combine.template operator()<kMedChunks>();
                } else {
                    run_flattened_combine.template operator()<kNumChunks>();
                }
            }
        } else {
            for (uint32_t token_idx = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
                 token_idx < num_tokens;
                 token_idx += kNumSMs * kNumEpilogueWarps) {
                const uint32_t total_mask = compute_token_combine_mask(token_idx);

                for (uint32_t chunk = 0; chunk < kNumChunks; ++ chunk) {
                    const uint32_t input_chunk_byte_offset = chunk * kInputChunkBytes;
                    const uint32_t output_chunk_byte_offset = chunk * kOutputChunkBytes;

                    uint32_t mask = total_mask;
                    const auto move_mask_and_load = [&](const uint32_t& i) {
                        if (mask) {
                            const uint32_t slot_idx = __ffs(mask) - 1;
                            mask ^= 1 << slot_idx;
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                const auto src_ptr = math::advance_ptr<uint8_t>(
                                    combine_token_buffer.get_rank_buffer(slot_idx)
                                                        .get_data_buffer(token_idx).get_base_ptr(),
                                    input_chunk_byte_offset);
                                ptx::tma_load_1d(
                                    combine_load_buffer[i], src_ptr,
                                    combine_load_barriers[i], kInputChunkBytes);
                                ptx::mbarrier_arrive_and_set_tx(
                                    combine_load_barriers[i], kInputChunkBytes);
                            }
                            __syncwarp();
                            return true;
                        }
                        return false;
                    };

                    bool do_reduce = move_mask_and_load(load_stage_idx);

                    float2 reduced[kNumVectorsPerLane * kNumBF16PairsPerVector] = {};
                    while (do_reduce) {
                        do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumVectorsPerLane; ++ j) {
                            const uint32_t vector_idx = j * 32 + lane_idx;
                            const auto packed = *reinterpret_cast<const uint4*>(
                                combine_load_buffer[load_stage_idx] +
                                vector_idx * kInputVectorBytes);
                            const auto bf16_values =
                                reinterpret_cast<const nv_bfloat162*>(&packed);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                ptx::accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf16_values[l]);
                        }
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                    }

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumVectorsPerLane; ++ j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(
                                reduced[j * kNumBF16PairsPerVector + l]);

                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                       casted.x, casted.y, casted.z, casted.w);
                    }
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        ptx::tma_store_1d(
                            math::advance_ptr(
                                y,
                                static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                                    output_chunk_byte_offset),
                            combine_store_buffer, kOutputChunkBytes);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
        }
        SM90_MOE_PROF_COMBINE_END_AND_CLOSE(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        if constexpr (kCombineSyncChunkActive) {
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        }
    }
    } // end kRoleMode == 0/2/3
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only supports sm_90");
#endif
    }
};

template <typename MegaMoEPhase, DG_SM90_FP8_MOE_TEMPLATE_PARAMS>
CUTLASS_DEVICE void
sm90_fp8_mega_moe_core(DG_SM90_FP8_MOE_CORE_ARGS_DECL) {
    constexpr uint32_t kTotalThreads =
        kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads;
    constexpr int kDispatchMode =
        (WEAVE_INLINE_ROLES != 0) ? 0 : ((kTotalThreads >= 512u) ? 1 : 0);
    SM90MegaMoECoreRunner<MegaMoEPhase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>::template run<kDispatchMode>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
}

template <DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kNMajorScheduleRequested = false>
CUTLASS_GLOBAL __launch_bounds__(
    kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads, 1) void
sm90_fp8_mega_moe_l1_impl(DG_SM90_FP8_MOE_KERNEL_ARGS_DECL) {
    using Phase = MegaMoEPhasePolicy<
        MegaMoEPhaseKind::Linear1, kNMajorScheduleRequested>;
    sm90_fp8_mega_moe_core<Phase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) and defined(SM90_MOE_MCAST) and (SM90_MOE_MCAST == 2)
    if constexpr (Phase::is_fused and (kNumSMs % 2u == 0u)) {
        comm::cluster_sync_with_relaxed_arrive();
    }
#endif
}

template <DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kDirectL2ScatterRequested = false,
          bool kNMajorScheduleRequested = false,
          bool kOneWarpCleanupRequested = false>
CUTLASS_GLOBAL __launch_bounds__(
    kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads, 1) void
sm90_fp8_mega_moe_l2_impl(DG_SM90_FP8_MOE_KERNEL_ARGS_DECL) {
    using Phase = MegaMoEPhasePolicy<
        MegaMoEPhaseKind::Linear2, kNMajorScheduleRequested,
        kDirectL2ScatterRequested, kOneWarpCleanupRequested>;
    sm90_fp8_mega_moe_core<Phase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) and defined(SM90_MOE_MCAST) and (SM90_MOE_MCAST == 2)
    if constexpr (Phase::is_fused and (kNumSMs % 2u == 0u)) {
        comm::cluster_sync_with_relaxed_arrive();
    }
#endif
}

template <DG_SM90_FP8_MOE_TEMPLATE_PARAMS,
          bool kDirectL2ScatterRequested = false,
          bool kL2NMajorScheduleRequested = false,
          bool kOneWarpCleanupRequested = false,
          bool kL1NMajorScheduleRequested = false>
CUTLASS_GLOBAL __launch_bounds__(
    kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads, 1) void
sm90_fp8_mega_moe_fused_impl(DG_SM90_FP8_MOE_KERNEL_ARGS_DECL) {
    using Phase = MegaMoEPhasePolicy<
        MegaMoEPhaseKind::Fused, kL2NMajorScheduleRequested,
        kDirectL2ScatterRequested, kOneWarpCleanupRequested,
        kL1NMajorScheduleRequested>;
    sm90_fp8_mega_moe_core<Phase, DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS>(
        DG_SM90_FP8_MOE_KERNEL_ARGS);
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) and defined(SM90_MOE_MCAST) and (SM90_MOE_MCAST == 2)
    if constexpr (Phase::is_fused and (kNumSMs % 2u == 0u)) {
        comm::cluster_sync_with_relaxed_arrive();
    }
#endif
}

#undef DG_SM90_FP8_MOE_TEMPLATE_PARAMS
#undef DG_SM90_FP8_MOE_KERNEL_ARGS_DECL
#undef DG_SM90_FP8_MOE_CORE_ARGS_DECL
#undef DG_SM90_FP8_MOE_KERNEL_ARGS
#undef DG_SM90_FP8_MOE_CORE_TEMPLATE_ARGS

} // namespace deep_gemm

#pragma clang diagnostic pop



