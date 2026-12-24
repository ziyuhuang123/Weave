#pragma once

namespace deep_gemm::sched {

template <
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
    uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
    uint32_t kNumExpertsPerRank,
    uint32_t kNumSMs, uint32_t kNumRanks,
    uint32_t kNumRingBlocks,
    uint32_t kNumSharedExperts = 0,
    uint32_t kNumLocalityDomains = (WEAVE_LOCALITY_DOMAINS > 1u ? static_cast<uint32_t>(WEAVE_LOCALITY_DOMAINS) : 1u),
    uint32_t kL2KBlockDep = (WEAVE_L2_KBLOCK_DEP ? 1u : 0u),
    uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
    uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
    uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
    uint32_t kNumL1Clusters = kNumL1BlockNs / 2,
    uint32_t kNumL2Clusters = kNumL2BlockNs / 2
>
struct MegaMoEScheduler {
    static constexpr bool kHasShared = (kNumSharedExperts > 0);
    static constexpr uint32_t SHARED_L1_SHAPE_N = L1_SHAPE_N * kNumSharedExperts;
    static constexpr uint32_t SHARED_L1_SHAPE_K = L1_SHAPE_K;
    static constexpr uint32_t SHARED_L2_SHAPE_N = L2_SHAPE_N;
    static constexpr uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts;
    using task_info_t = TaskInfo<kHasShared>;
    static constexpr uint32_t kNumSchedL1WavesDone = 0xffffffffu;

    DG_STATIC_ASSERT(L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid L1 shape");
    DG_STATIC_ASSERT(L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid L2 shape");
    DG_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid L1 shape");
    DG_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid L2 shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumRingBlocks > 0, "Invalid ring buffer config");
    DG_STATIC_ASSERT(kNumLocalityDomains == 1 or kNumLocalityDomains == 2, "Invalid locality domain count");
    DG_STATIC_ASSERT(kNumL1Clusters % kNumLocalityDomains == 0 and
                     kNumL2Clusters % kNumLocalityDomains == 0,
                     "Each locality domain must take whole task clusters");

    const layout::Workspace& workspace;

    static constexpr uint32_t kNumScheduleStages = DG_D3_SCHED_STAGES;
    DG_STATIC_ASSERT(kNumScheduleStages == 2 or kNumScheduleStages == 3, "Invalid schedule stages");
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t sched_stage_idx = 0;
    uint32_t sched_phase = 0;
    Barrier* task_info_full_barriers = nullptr;
    Barrier* task_info_empty_barriers = nullptr;
    task_info_t* task_infos = nullptr;

    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};
    #if DG_ISOLATED_D5_DEDUP == 1
    uint32_t stored_lane_block_offset[kNumExpertsPerLane] = {};
    #endif
    uint32_t num_total_m_blocks = 0;

    // Per-phase / per-expert GEMM tile heights.  Pool blocks stay BLOCK_M rows;
    // a sub-tiled task covers [row_offset, row_offset + valid_m) of one pool block
    // (see TaskInfo::get_m_row_offset).  Each phase enumerates its own tile space:
    // tile t of expert e covers expert rows [t * bm_e, t * bm_e + bm_e).
    static constexpr bool kAdaptiveTileBM = (DG_D3_EXPERT_STEP_MODE > 0);
    static constexpr uint32_t kTileBML1 =
        (WEAVE_BLOCK_M_L1 > 0 and static_cast<uint32_t>(WEAVE_BLOCK_M_L1) < BLOCK_M) ? static_cast<uint32_t>(WEAVE_BLOCK_M_L1) : BLOCK_M;
    static constexpr uint32_t kTileBML2 =
        (WEAVE_BLOCK_M_L2 > 0 and static_cast<uint32_t>(WEAVE_BLOCK_M_L2) < BLOCK_M) ? static_cast<uint32_t>(WEAVE_BLOCK_M_L2) : BLOCK_M;
    static constexpr bool kSubTileL1 = kAdaptiveTileBM or (kTileBML1 != BLOCK_M);
    static constexpr bool kSubTileL2 = kAdaptiveTileBM or (kTileBML2 != BLOCK_M);
    static constexpr bool kSubTileActive = kSubTileL1 or kSubTileL2;
    // Every pool block credits exactly kCreditsPerPoolBlock units per N block to
    // its readiness counters, independent of how many tiles covered it.
    static constexpr uint32_t kCreditsPerPoolBlock = kSubTileActive ? (BLOCK_M / 32u) : 1u;
    DG_STATIC_ASSERT(not kSubTileActive or BLOCK_M % 32u == 0u,
                     "Sub-tiled BLOCK_M_L1/L2 or ADAPT_BM needs a 32-row aligned BLOCK_M envelope");
    DG_STATIC_ASSERT(kTileBML1 % 64u == 0u or kTileBML1 == BLOCK_M,
                     "WEAVE_BLOCK_M_L1 sub-tile must be a multiple of 64 (even SF TMEM column)");
    DG_STATIC_ASSERT(kTileBML2 % 64u == 0u or kTileBML2 == BLOCK_M,
                     "WEAVE_BLOCK_M_L2 sub-tile must be a multiple of 64 (even SF TMEM column)");
    DG_STATIC_ASSERT(BLOCK_M % kTileBML1 == 0u and BLOCK_M % kTileBML2 == 0u,
                     "Per-phase tile heights must divide the BLOCK_M envelope");
#if defined(__CUDACC__) or defined(__CLION_IDE__)
    DG_STATIC_ASSERT(not kSubTileActive or (DG_ISOLATED_D4_LUT_ACTIVE == 0 and DG_ISOLATED_D4_READYQ == 0 and
                                            DG_ISOLATED_D5_DEDUP == 0 and DG_ISOLATED_D1_G == 0),
                     "Sub-tiled BLOCK_M_L1/L2 or ADAPT_BM supports the default scheduler path only");
#endif
    uint32_t num_total_l1_tiles = 0;
    uint32_t num_total_l2_tiles = 0;
    // L1 tiles that must be claimed before the last created L2 tile may wait on
    // the readiness of its pool block (sub-tiled builds only).
    mutable uint32_t last_l2_required_l1_tiles = 0;

    template <bool kIsL1>
    static CUTLASS_DEVICE uint32_t get_tile_bm(const uint32_t& num_tokens) {
        constexpr uint32_t kPhaseBM = kIsL1 ? kTileBML1 : kTileBML2;
        if constexpr (kAdaptiveTileBM) {
            const uint32_t adaptive_bm = select_expert_tile_bm<BLOCK_M>(num_tokens);
            return adaptive_bm < kPhaseBM ? adaptive_bm : kPhaseBM;
        } else {
            (void)num_tokens;
            return kPhaseBM;
        }
    }

    static constexpr uint32_t kEffL2PerL1Ratio =
        (WEAVE_SCHED_L2_RATIO > 1 and kNumL2Clusters >= static_cast<uint32_t>(WEAVE_SCHED_L2_RATIO) * kNumL1Clusters)
            ? static_cast<uint32_t>(WEAVE_SCHED_L2_RATIO) : 1u;
    uint32_t num_sched_l1_waves = 0;
    uint32_t num_sched_l2_in_cycle = 0;

    // Locality-domain affinity. Each die owns a contiguous half of the N-cluster
    // range, so its L2 only sees half of the expert weight columns. When that half
    // is drained we steal from the peer domain, but only if at least
    // kNumMinStealWaves full CTA-pair waves of work exist (avoid cross-die latency
    // on small problems).
    static constexpr uint32_t kNumMinStealWaves = kL2KBlockDep ? 1u : 2u;
    uint32_t sm_locality_domain_idx = 0;

    CUTLASS_DEVICE
    MegaMoEScheduler(const layout::Workspace& workspace,
                     Barrier* task_info_full_barriers,
                     Barrier* task_info_empty_barriers,
                     task_info_t* task_infos):
        workspace(workspace),
        task_info_full_barriers(task_info_full_barriers),
        task_info_empty_barriers(task_info_empty_barriers),
        task_infos(task_infos) {}

    CUTLASS_DEVICE void advance_sched_pipeline() {
        if constexpr (kNumScheduleStages == 2) {
            sched_stage_idx ^= 1;
            sched_phase ^= sched_stage_idx == 0;
        } else {
            sched_stage_idx = (sched_stage_idx + 1 == kNumScheduleStages) ? 0u : (sched_stage_idx + 1u);
            sched_phase ^= (sched_stage_idx == 0);
        }
    }

    CUTLASS_DEVICE bool get_next_task(task_info_t& task_info) {
        task_info_full_barriers[sched_stage_idx].wait(sched_phase);
        task_info = task_infos[sched_stage_idx];
        advance_sched_pipeline();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        // Complete metadata reads before the scheduler can overwrite this slot.
        ptx::fence_acq_rel_cta();
        if constexpr (kNumScheduleStages == 2) {
            task_info_empty_barriers[sched_stage_idx ^ 1].arrive(0u);
        } else {
            const uint32_t prev_stage = (sched_stage_idx == 0u) ? (kNumScheduleStages - 1u) : (sched_stage_idx - 1u);
            task_info_empty_barriers[prev_stage].arrive(0u);
        }
    }

    CUTLASS_DEVICE void ack_task_info() const {
        __syncwarp();
        if (cute::elect_one_sync())
            release_task_info();
        __syncwarp();
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {
        // NOTES: compare against the lane-specific expert index (reference form).
        // The former `if (i == expert_idx / 32)` select is warp-uniform, so NVVM
        // folded it into a dynamic `stored_num_tokens_per_expert[expert_idx / 32]`
        // load.  That demoted the whole scheduler object (and, through its
        // `workspace` reference, the kernel's Workspace) to local memory:
        // 192 B STACK and 180 LDL re-reads of Workspace fields after every
        // `asm volatile(... "memory")`, including the epilogue/TMA hot paths.
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens_divergent(const uint32_t& expert_idx) const {
        const uint32_t src_lane = expert_idx & 31u;
        const uint32_t src_slice = expert_idx >> 5;
        uint32_t res = 0;
        #pragma unroll
        for (uint32_t j = 0; j < kNumExpertsPerLane; ++ j) {
            const uint32_t v = __shfl_sync(0xffffffffu, stored_num_tokens_per_expert[j], src_lane);
            if (j == src_slice)
                res = v;
        }
        return res;
    }

    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {
        #if DG_ISOLATED_D5_DEDUP == 1
        if (expert_idx >= kNumExpertsPerRank)
            return num_total_m_blocks;
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_lane_block_offset[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
        #else
        uint32_t num_blocks = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t expert_bm = select_expert_bm<BLOCK_M>(num_tokens);
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(num_tokens, expert_bm);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
        #endif
    }

    CUTLASS_DEVICE void fetch_expert_recv_count() {
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + ptx::get_lane_idx();
            uint64_t value = 0;
            uint32_t tok = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                } while (static_cast<uint32_t>(value >> 32) != kNumSMs * kNumRanks);
                tok = static_cast<uint32_t>(value);
#if DG_ISOLATED_D1_G > 0
                constexpr uint32_t kD1GroupToks = static_cast<uint32_t>(DG_ISOLATED_D1_G) * BLOCK_M;
                const uint32_t num_groups = math::ceil_div(tok, kD1GroupToks);
                const uint32_t num_bm_words = math::ceil_div(num_groups, 64u);
                uint32_t ready_groups = 0;
                for (uint32_t w = 0; w < num_bm_words; ++w) {
                    const uint64_t bmap = ptx::ld_acq_gpu(workspace.get_d1_ready_bitmap_word_ptr(expert_idx, w));
                    ready_groups += static_cast<uint32_t>(__popcll(bmap));
                }
                tok = cute::min(tok, ready_groups * kD1GroupToks);
#endif
            }
            stored_num_tokens_per_expert[i] = tok;
        }
        __syncwarp();

        #if DG_ISOLATED_D5_DEDUP == 1
        const uint32_t lane_idx = ptx::get_lane_idx();
        uint32_t block_offset = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t expert_bm = select_expert_bm<BLOCK_M>(num_tokens);
            const uint32_t num_m_blocks = (expert_idx < kNumExpertsPerRank) ?
                math::ceil_div(num_tokens, expert_bm) : 0u;
            const uint32_t inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            stored_lane_block_offset[i] = block_offset + inclusive_num_m_blocks - num_m_blocks;
            block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
        num_total_m_blocks = block_offset;
        #else
        num_total_m_blocks = get_pool_block_offset(kNumExpertsPerRank);
        #endif
        if constexpr (kSubTileActive) {
            uint32_t l1_tiles = 0, l2_tiles = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const uint32_t num_tokens = stored_num_tokens_per_expert[i];
                l1_tiles += math::ceil_div(num_tokens, get_tile_bm<true>(num_tokens));
                l2_tiles += math::ceil_div(num_tokens, get_tile_bm<false>(num_tokens));
            }
            num_total_l1_tiles = __reduce_add_sync(0xffffffff, l1_tiles);
            num_total_l2_tiles = __reduce_add_sync(0xffffffff, l2_tiles);
        } else {
            num_total_l1_tiles = num_total_m_blocks;
            num_total_l2_tiles = num_total_m_blocks;
        }
        const uint32_t num_clusters = kNumSMs / 2;
        const uint32_t min_l1_warmup_waves = get_min_l1_warmup_waves(
            num_total_l1_tiles, num_clusters, kNumL1Clusters, kNumL2Clusters);
        const uint32_t num_total_l1_waves = math::ceil_div(num_total_l1_tiles * kNumL1Clusters, num_clusters);
        num_sched_l1_waves = cute::min(min_l1_warmup_waves, num_total_l1_waves);
    }
