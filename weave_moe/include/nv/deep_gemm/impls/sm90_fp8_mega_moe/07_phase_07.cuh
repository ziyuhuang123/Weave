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
