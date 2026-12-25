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

