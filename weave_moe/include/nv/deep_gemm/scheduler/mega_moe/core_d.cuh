#pragma once
#if DG_ISOLATED_D5_DEDUP && DG_TUNE_D5_SCHED
    CUTLASS_DEVICE task_info_t get_next_task_d5(
            const uint32_t& d5_tier0_end,
            const uint32_t& d5_tier1_end
#if DG_ISOLATED_D4_LUT_ACTIVE
            , const uint32_t (&d4_slot_sched)[kNumExpertsPerLane]
            , const uint32_t (&d4_slot_phys)[kNumExpertsPerLane]
#endif
            ) {
        const bool use_three_tier_queue = (num_total_m_blocks <= kNumRingBlocks);
        BlockPhase sel_phase = BlockPhase::None;
        uint32_t sel_m_block = 0u;
        uint32_t sel_n_cluster = 0u;
        #pragma unroll 1
        while (true) {
            if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                -- num_sched_l1_waves;

                const uint32_t l1_task_idx = get_next_task_idx(workspace.get_l1_task_count_ptr());
                if (l1_task_idx >= num_total_m_blocks * kNumL1Clusters) {
                    num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }

                const uint32_t seq_idx = l1_task_idx / kNumL1Clusters;
                sel_n_cluster = l1_task_idx % kNumL1Clusters;
                sel_phase = BlockPhase::Linear1;
                if (not use_three_tier_queue) {
                    sel_m_block = seq_idx;
                    break;
                }

                if (sel_n_cluster == 0u) {
                    uint32_t picked = 0u;
                    if (cute::elect_one_sync()) {
                        const uint32_t tier = (seq_idx < d5_tier0_end) ? 0u : ((seq_idx < d5_tier1_end) ? 1u : 2u);
                        uint32_t* tier_bmap = d5::tier_bitmap_word_ptr(workspace, tier, 0u);
                        const uint32_t num_words = math::ceil_div(num_total_m_blocks, 32u);
                        uint32_t w_cur = seq_idx % num_words;
                        const uint32_t rot = (seq_idx * 13u) & 31u;
                        #pragma unroll 1
                        while (true) {
                            const uint32_t word = ptx::ld_acq(tier_bmap + w_cur);
                            if (word != 0u) {
                                const uint32_t rword = __funnelshift_r(word, word, rot);
                                const uint32_t rbit = static_cast<uint32_t>(__ffs(static_cast<int>(rword)) - 1);
                                const uint32_t bit = (rbit + rot) & 31u;
                                const uint32_t mask = 1u << bit;
                                const uint32_t prev = d5::atomic_and_acq_rel_gpu_u32(tier_bmap + w_cur, ~mask);
                                if ((prev & mask) != 0u) {
                                    picked = w_cur * 32u + bit;
                                    d5::st_release_gpu(d5::sched_m_block_ptr(workspace, seq_idx), picked + 1u);
                                    break;
                                }
                            }
                            w_cur = (w_cur + 1u == num_words) ? 0u : (w_cur + 1u);
                        }
                    }
                    sel_m_block = ptx::exchange(picked, 0);
                } else {
                    uint32_t b_plus_1 = 0u;
                    if (cute::elect_one_sync()) {
                        uint32_t* slot_ptr = d5::sched_m_block_ptr(workspace, seq_idx);
                        do {
                            b_plus_1 = ptx::ld_acq(slot_ptr);
                        } while (b_plus_1 == 0u);
                    }
                    sel_m_block = ptx::exchange(b_plus_1, 0) - 1u;
                }
                break;
            } else {
                const uint32_t l2_task_idx = get_next_task_idx(workspace.get_l2_task_count_ptr());
                if (l2_task_idx >= num_total_m_blocks * kNumL2Clusters)
                    return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);

                if (num_sched_l1_waves != kNumSchedL1WavesDone) {
                    if (++ num_sched_l2_in_cycle >= kEffL2PerL1Ratio) {
                        num_sched_l2_in_cycle = 0;
                        num_sched_l1_waves = 1;
                    }
                }

                const uint32_t seq_idx = l2_task_idx / kNumL2Clusters;
                sel_n_cluster = l2_task_idx % kNumL2Clusters;
                sel_phase = BlockPhase::Linear2;
                const uint32_t num_required_l1_tasks = (seq_idx + 1u) * kNumL1Clusters;
                if (not use_three_tier_queue) {
                    sel_m_block = seq_idx;
                    while (ptx::ld_volatile(workspace.get_l1_task_count_ptr()) < num_required_l1_tasks) {}
                    break;
                }

                uint32_t b_plus_1 = 0u;
                if (cute::elect_one_sync()) {
                    while (ptx::ld_volatile(workspace.get_l1_task_count_ptr()) < num_required_l1_tasks) {}
                    uint32_t* slot_ptr = d5::sched_m_block_ptr(workspace, seq_idx);
                    do {
                        b_plus_1 = ptx::ld_acq(slot_ptr);
                    } while (b_plus_1 == 0u);
                }
                sel_m_block = ptx::exchange(b_plus_1, 0) - 1u;
                break;
            }
        }
        const uint32_t shape_n = (sel_phase == BlockPhase::Linear1) ? L1_SHAPE_N : L2_SHAPE_N;
        const uint32_t shape_k = (sel_phase == BlockPhase::Linear1) ? L1_SHAPE_K : L2_SHAPE_K;
        return create_task_for_block(
            sel_phase, sel_m_block, sel_n_cluster, shape_n, shape_k
#if DG_ISOLATED_D4_LUT_ACTIVE
            , d4_slot_sched, d4_slot_phys
#endif
        );
    }
#else
    CUTLASS_DEVICE task_info_t get_next_task(
#if DG_ISOLATED_D4_LUT_ACTIVE
            const uint32_t (&d4_slot_sched)[kNumExpertsPerLane],
            const uint32_t (&d4_slot_phys)[kNumExpertsPerLane]
#endif
            ) {
        // Sub-tiled / decoupled L1/L2 BLOCK_M scheduler:
        // The two phases own different tile counts per pool block (and the local
        // L1:L2 tile ratio varies from expert to expert under routing skew), so
        // any fixed-ratio claim interleave can either lap the ring buffer (deadlock
        // in L1 epilogue `l2_empty_count`) or let L2 overtake L1 (deadlock in
        // `wait_l1_tasks`).  Instead, track the global minimum unclaimed pool block
        // of each phase across all domains and CAS-bound every claim strictly to:
        //   - L1 pool block < p_l2_min + kNumRingBlocks  (never laps L2 in ring),
        //   - L2 pool block < p_l1_min                   (all L1 of block claimed).
        // Every dependency edge (FIFO queue, L1->L2 data, L2->L1 ring reuse) then
        // strictly follows global CAS claim order, guaranteeing deadlock freedom for
        // any BM ratio, ring size >= 1, and routing distribution.
        if constexpr (kSubTileActive) {
            constexpr uint32_t kLocalL1 = kNumL1Clusters / kNumLocalityDomains;
            constexpr uint32_t kLocalL2 = kNumL2Clusters / kNumLocalityDomains;
            constexpr uint32_t kMaxClustersPerDomain = math::constexpr_ceil_div(kNumSMs / 2u, kNumLocalityDomains);
            constexpr uint32_t kTargetLead = cute::min(
                kNumRingBlocks,
                cute::max(2u, math::constexpr_ceil_div(kMaxClustersPerDomain, kLocalL1) + 1u));
            const uint32_t total_l1_tasks = num_total_l1_tiles * kLocalL1;
            const uint32_t total_l2_tasks = num_total_l2_tiles * kLocalL2;
            const uint32_t self_d = sm_locality_domain_idx;
            const uint32_t* l1_self_ptr = workspace.get_l1_task_count_ptr(self_d);
            const uint32_t* l2_self_ptr = workspace.get_l2_task_count_ptr(self_d);

            while (true) {
                uint32_t l1_cnt_self = 0u, l2_cnt_self = 0u;
                uint32_t l1_cnt_min = total_l1_tasks, l2_cnt_min = total_l2_tasks;
                if (cute::elect_one_sync()) {
                    l1_cnt_self = ptx::ld_volatile(l1_self_ptr);
                    l2_cnt_self = ptx::ld_volatile(l2_self_ptr);
                    l1_cnt_min = l1_cnt_self;
                    l2_cnt_min = l2_cnt_self;
                    #pragma unroll
                    for (uint32_t d = 0; d < kNumLocalityDomains; ++ d) {
                        if (d != self_d) {
                            const uint32_t c1 = ptx::ld_volatile(workspace.get_l1_task_count_ptr(d));
                            const uint32_t c2 = ptx::ld_volatile(workspace.get_l2_task_count_ptr(d));
                            if (c1 < l1_cnt_min) l1_cnt_min = c1;
                            if (c2 < l2_cnt_min) l2_cnt_min = c2;
                        }
                    }
                }
                l1_cnt_self = ptx::exchange(l1_cnt_self, 0);
                l2_cnt_self = ptx::exchange(l2_cnt_self, 0);
                l1_cnt_min = ptx::exchange(l1_cnt_min, 0);
                l2_cnt_min = ptx::exchange(l2_cnt_min, 0);

                const bool l1_rem_self = l1_cnt_self < total_l1_tasks;
                const bool l2_rem_self = l2_cnt_self < total_l2_tasks;
                if (not l1_rem_self and not l2_rem_self)
                    break;

                const uint32_t p_l1_self = tile_to_pool_block<true>(l1_cnt_self / kLocalL1);
                const uint32_t p_l2_self = tile_to_pool_block<false>(l2_cnt_self / kLocalL2);
                const uint32_t p_l1_min = (kNumLocalityDomains == 1u or l1_cnt_min == l1_cnt_self)
                    ? p_l1_self : tile_to_pool_block<true>(l1_cnt_min / kLocalL1);
                const uint32_t p_l2_min = (kNumLocalityDomains == 1u or l2_cnt_min == l2_cnt_self)
                    ? p_l2_self : tile_to_pool_block<false>(l2_cnt_min / kLocalL2);

                const uint32_t l1_pool_limit = p_l2_min + kNumRingBlocks;
                const bool l1_ring_safe = (p_l1_self < l1_pool_limit);
                const bool l1_wanted = l1_rem_self and l1_ring_safe and (
                    not l2_rem_self or p_l1_self < p_l2_self + kTargetLead or p_l2_self >= p_l1_min);

                if (l1_wanted) {
                    const uint32_t l1_limit_tasks = pool_block_to_tile_end<true>(l1_pool_limit) * kLocalL1;
                    const uint32_t task_idx = try_claim_task_lt(l1_self_ptr, l1_limit_tasks);
                    if (task_idx != 0xffffffffu) {
                        const uint32_t sel_m_block = task_idx / kLocalL1;
                        const uint32_t sel_n_cluster = self_d * kLocalL1 + task_idx % kLocalL1;
                        return create_task_for_block(BlockPhase::Linear1, sel_m_block, sel_n_cluster, L1_SHAPE_N, L1_SHAPE_K
#if DG_ISOLATED_D4_LUT_ACTIVE
                            , d4_slot_sched, d4_slot_phys
#endif
                        );
                    }
                }

                if (l2_rem_self and p_l2_self < p_l1_min) {
                    const uint32_t l2_limit_tasks = pool_block_to_tile_end<false>(p_l1_min) * kLocalL2;
                    const uint32_t task_idx = try_claim_task_lt(l2_self_ptr, l2_limit_tasks);
                    if (task_idx != 0xffffffffu) {
                        const uint32_t sel_m_block = task_idx / kLocalL2;
                        const uint32_t sel_n_cluster = self_d * kLocalL2 + task_idx % kLocalL2;
                        auto task_info = create_task_for_block(BlockPhase::Linear2, sel_m_block, sel_n_cluster, L2_SHAPE_N, L2_SHAPE_K
#if DG_ISOLATED_D4_LUT_ACTIVE
                            , d4_slot_sched, d4_slot_phys
#endif
                        );
                        wait_l1_tasks(last_l2_required_l1_tiles);
                        return task_info;
                    }
                }

                __nanosleep(32);
            }
            return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
        }

        while (true) {
            uint32_t sel_m_block = 0u, sel_n_cluster = 0u;
            if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                -- num_sched_l1_waves;

                if (not get_next_task_idx<kNumL1Clusters>(
                        workspace.get_l1_task_count_ptr(), num_total_l1_tiles, sel_m_block, sel_n_cluster)) {
                    num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }

                return create_task_for_block(BlockPhase::Linear1, sel_m_block, sel_n_cluster, L1_SHAPE_N, L1_SHAPE_K
#if DG_ISOLATED_D4_LUT_ACTIVE
                    , d4_slot_sched, d4_slot_phys
#endif
                );
            } else {
                if (not get_next_task_idx<kNumL2Clusters>(
                        workspace.get_l2_task_count_ptr(), num_total_l2_tiles, sel_m_block, sel_n_cluster))
                    break;

                if (num_sched_l1_waves != kNumSchedL1WavesDone) {
                    if (++ num_sched_l2_in_cycle >= kEffL2PerL1Ratio) {
                        num_sched_l2_in_cycle = 0;
                        num_sched_l1_waves = 1;
                    }
                }

                auto task_info = create_task_for_block(BlockPhase::Linear2, sel_m_block, sel_n_cluster, L2_SHAPE_N, L2_SHAPE_K
#if DG_ISOLATED_D4_LUT_ACTIVE
                    , d4_slot_sched, d4_slot_phys
#endif
                );

                wait_l1_tasks(sel_m_block + 1u);
                return task_info;
            }
        }
        return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
    }
#endif

    CUTLASS_DEVICE void publish_task(const task_info_t& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            task_info_full_barriers[sched_stage_idx].arrive_and_expect_tx(sizeof(task_info_t), lane_idx);
            ptx::st_async_cluster(
                task_infos + sched_stage_idx, task_info,
                lane_idx, task_info_full_barriers[sched_stage_idx]
            );
        }
        __syncwarp();
        advance_sched_pipeline();
    }

    template <BlockPhase kBlockPhase, uint32_t kShapeN, uint32_t kShapeK>
    CUTLASS_DEVICE void shared_mainloop(const uint32_t& num_tokens, const uint32_t& lane_idx, const uint32_t* task_count_ptr) {
        constexpr uint32_t kNumClusters = (kShapeN / BLOCK_N) / 2;
        DG_STATIC_ASSERT(kNumClusters % kNumLocalityDomains == 0, "Each domain must take whole shared clusters");
        const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
        while (true) {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            uint32_t m_block_idx, n_cluster_idx;
            if (not get_next_task_idx<kNumClusters>(task_count_ptr, num_m_blocks, m_block_idx, n_cluster_idx))
                break;

            const uint32_t valid_m = cute::min(num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
            // Shared-expert tasks always cover a whole pool block (row offset 0).
            const uint32_t task_m_field = kSubTileActive
                ? task_info_t::pack_sub_tile(0u, kCreditsPerPoolBlock) : m_block_idx;
            publish_task(task_info_t(kBlockPhase, 0, task_m_field, n_cluster_idx, m_block_idx, valid_m, kShapeN, kShapeK), lane_idx);
        }
    }

    CUTLASS_DEVICE void mainloop(
            const uint32_t& num_tokens,
            const uint32_t& rank_idx = 0,
            uint16_t* sched_cum_blocks = nullptr,
            uint8_t* sched_expert_order = nullptr,
            const uint8_t* sm_locality_domains = nullptr) {
        const auto lane_idx = ptx::get_lane_idx();
        sm_locality_domain_idx = (kNumLocalityDomains == 1 or sm_locality_domains == nullptr) ?
            0u : sm_locality_domains[ptx::get_sm_idx()];

        if constexpr (kHasShared) {
            shared_mainloop<BlockPhase::SharedLinear1, SHARED_L1_SHAPE_N, SHARED_L1_SHAPE_K>(
                num_tokens, lane_idx, workspace.get_shared_l1_task_count_ptr());
        }

        // Wait dispatch's results
        fetch_expert_recv_count();

#if DG_ISOLATED_D4_LUT_ACTIVE
        uint32_t d4_slot_sched[kNumExpertsPerLane] = {};
        uint32_t d4_slot_phys[kNumExpertsPerLane] = {};
        build_d4_schedule_plan(rank_idx, d4_slot_sched, d4_slot_phys, sched_cum_blocks, sched_expert_order);
#else
        (void)rank_idx;
        (void)sched_cum_blocks;
        (void)sched_expert_order;
#endif

#if DG_ISOLATED_D5_DEDUP && DG_TUNE_D5_SCHED
        uint32_t d5_tier0_end = 0u, d5_tier1_end = 0u;
        if (num_total_m_blocks > 0u and num_total_m_blocks <= kNumRingBlocks) {
            uint32_t b0 = 0u, b1 = 0u;
            if (cute::elect_one_sync()) {
                while (ptx::ld_acq(d5::plan_ready_ptr(workspace)) == 0u) {}
                b0 = *d5::tier0_count_ptr(workspace);
                b1 = *d5::tier1_count_ptr(workspace);
            }
            b0 = ptx::exchange(b0, 0);
            b1 = ptx::exchange(b1, 0);
            d5_tier0_end = b0;
            d5_tier1_end = b0 + b1;
        }
#endif

        task_info_t task_info;
        do {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
#if DG_ISOLATED_D5_DEDUP && DG_TUNE_D5_SCHED
            task_info = get_next_task_d5(
                d5_tier0_end, d5_tier1_end
    #if DG_ISOLATED_D4_LUT_ACTIVE
                , d4_slot_sched, d4_slot_phys
    #endif
            );
#else
            task_info = get_next_task(
    #if DG_ISOLATED_D4_LUT_ACTIVE
                d4_slot_sched, d4_slot_phys
    #endif
            );
#endif
            if (task_info.is_valid()) publish_task(task_info, lane_idx);
        } while (task_info.is_valid());

        if constexpr (kHasShared) {
            shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Sentinel: consumers exit `get_next_task()` on the first None without
        // calling `release_task_info()`, so publish one sentinel and return.
        task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
        publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
    }
};


} // namespace deep_gemm::sched
