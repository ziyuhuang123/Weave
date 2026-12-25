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

