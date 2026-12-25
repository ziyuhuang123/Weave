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
