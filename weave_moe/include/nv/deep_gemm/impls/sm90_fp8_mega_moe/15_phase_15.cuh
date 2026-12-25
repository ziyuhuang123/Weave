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
                comm::sm90::grid_sync<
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
                comm::sm90::grid_sync<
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
            comm::sm90::nvlink_barrier<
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

