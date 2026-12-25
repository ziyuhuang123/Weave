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

