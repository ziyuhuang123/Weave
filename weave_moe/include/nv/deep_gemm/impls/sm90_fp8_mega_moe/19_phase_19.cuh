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

