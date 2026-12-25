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

