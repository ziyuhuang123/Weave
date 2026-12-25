            const auto run_default_gemm_loop = [&]() {
                constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFPerExpert =
                    (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                constexpr uint32_t kL2SFPerExpert =
                    (kHidden / 128) * kL2SFKBlocks;
                nv_bfloat162 swap_final_bf16[kAccumPerThread / 2];
                if constexpr (kBF16ScaledAccum and kSwapABActive) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                        swap_final_bf16[i] = __float2bfloat162_rn(0.0f);
                }

                if constexpr (kWeaveSm90SwapPipe and kSwapABActive and BLOCK_K == 128 and kNumStages >= 3) {
                    auto run_swap_piped = [&]<uint32_t N_SWAP>() {
                        using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                        constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                        float swap_acc_0[kSwapAccum];
                        float swap_acc_1[kSwapAccum];

                        auto issue_swap = [&]<uint32_t kOff, uint32_t kCnt>(
                                              const uint32_t& s_idx, float* acc) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < kCnt; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_b[s_idx] + wg_n_idx * BLOCK_K + kOff + k * SwapWGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_a[s_idx] + kOff + k * SwapWGMMA::K, 1);
                                SwapWGMMA::wgmma(desc_a, desc_b, acc, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(acc[i]);
                        };

                        if (is_linear1_phase) {
                            auto promote_swap_l1 = [&](const uint32_t& s_idx, const float& g_sf, const float& u_sf,
                                                       float* acc) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                    ptx::warpgroup_fence_operand(acc[i]);
                                #pragma unroll
                                for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    const float scale_0 = token_0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[s_idx] + token_0) : 0.0f;
                                    const float scale_1 = token_1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[s_idx] + token_1) : 0.0f;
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

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t s0 = stage_idx;
                            float g0 = __ldg(wsf_base + gate_n * kL1SFKBlocks + 0);
                            float u0 = __ldg(wsf_base + up_n * kL1SFKBlocks + 0);
                            issue_swap.template operator()<0, BLOCK_K / SwapWGMMA::K>(s0, swap_acc_0);
                            advance_pipeline(k_block_idx);

                            const uint32_t num_pairs = num_k_blocks / 2u;
                            uint32_t s1 = 0;
                            float g1 = 0.0f, u1 = 0.0f;
                            for (uint32_t pair = 0; ; ++ pair) {
                                full_barriers[stage_idx]->wait(phase);
                                s1 = stage_idx;
                                g1 = __ldg(wsf_base + gate_n * kL1SFKBlocks + k_block_idx);
                                u1 = __ldg(wsf_base + up_n * kL1SFKBlocks + k_block_idx);
                                issue_swap.template operator()<0, BLOCK_K / SwapWGMMA::K>(s1, swap_acc_1);
                                advance_pipeline(k_block_idx);

                                ptx::warpgroup_wait<1>();
                                promote_swap_l1(s0, g0, u0, swap_acc_0);
                                arrive_empty_barrier(s0);

                                if (pair + 1u == num_pairs) break;

                                full_barriers[stage_idx]->wait(phase);
                                s0 = stage_idx;
                                g0 = __ldg(wsf_base + gate_n * kL1SFKBlocks + k_block_idx);
                                u0 = __ldg(wsf_base + up_n * kL1SFKBlocks + k_block_idx);
                                issue_swap.template operator()<0, BLOCK_K / SwapWGMMA::K>(s0, swap_acc_0);
                                advance_pipeline(k_block_idx);

                                ptx::warpgroup_wait<1>();
                                promote_swap_l1(s1, g1, u1, swap_acc_1);
                                arrive_empty_barrier(s1);
                            }
                            ptx::warpgroup_wait<0>();
                            promote_swap_l1(s1, g1, u1, swap_acc_1);
                            arrive_empty_barrier(s1);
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
                            float prev_wsf = __ldg(wsf_base + 0);
                            issue_swap.template operator()<0, (BLOCK_K / 2) / SwapWGMMA::K>(prev_s, swap_acc_0);
                            issue_swap.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / SwapWGMMA::K>(prev_s, swap_acc_1);
                            ptx::warpgroup_wait<1>();
                            promote_swap_l2(prev_s, 0u, prev_wsf, swap_acc_0);
                            advance_pipeline(k_block_idx);

                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const float curr_wsf = __ldg(wsf_base + k_block_idx);
                                issue_swap.template operator()<0, (BLOCK_K / 2) / SwapWGMMA::K>(curr_s, swap_acc_0);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(prev_s, 1u, prev_wsf, swap_acc_1);
                                arrive_empty_barrier(prev_s);

                                issue_swap.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / SwapWGMMA::K>(curr_s, swap_acc_1);
                                ptx::warpgroup_wait<1>();
                                promote_swap_l2(curr_s, 0u, curr_wsf, swap_acc_0);
                                prev_s = curr_s;
                                prev_wsf = curr_wsf;
                            }
                            ptx::warpgroup_wait<0>();
                            promote_swap_l2(prev_s, 1u, prev_wsf, swap_acc_1);
                            arrive_empty_barrier(prev_s);
                        }
                    };

                    const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                    if constexpr (BLOCK_M == 16) {
                        if (n_swap <= 8) run_swap_piped.template operator()<8>();
                        else             run_swap_piped.template operator()<16>();
                    } else if constexpr (BLOCK_M == 32) {
                        if (n_swap <= 8)       run_swap_piped.template operator()<8>();
                        else if (n_swap <= 16) run_swap_piped.template operator()<16>();
                        else if (n_swap <= 24) run_swap_piped.template operator()<24>();
                        else                   run_swap_piped.template operator()<32>();
                    } else {
                        if (n_swap <= 8)       run_swap_piped.template operator()<8>();
                        else if (n_swap <= 16) run_swap_piped.template operator()<16>();
                        else if (n_swap <= 32) run_swap_piped.template operator()<32>();
                        else                   run_swap_piped.template operator()<64>();
                    }
                } else {
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                     advance_pipeline(k_block_idx)) {
                float gate_sf = 0.0f, up_sf = 0.0f;
                float l2_sf_lo = 0.0f, l2_sf_hi = 0.0f;
                full_barriers[stage_idx]->wait(phase);

                // Read SF (must precede warpgroup_arrive; skipped under swapAB which loads per-token SF)
                float scale_a_0_lo = 0.0f, scale_a_1_lo = 0.0f;
                float scale_a_0_hi = 0.0f, scale_a_1_hi = 0.0f;  // Only used in L2 (per-64 K)
                if constexpr (not kSwapABActive) {
                    if (is_linear1_phase) {
                        scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                        scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                    } else {
                        // L2: SFA layout is (K=2, M=BLOCK_M) MN-major; first half SF at offset 0, second at BLOCK_M
                        scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                        scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                        scale_a_0_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r0);
                        scale_a_1_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r1);
                    }
                }

                // ----- Block (128, 128) weight SF (loaded directly from global) -----
                // L1 weight SF shape: (E, 2*IH/128, H/128) MN-major. The N axis is
                // [gate(IH/128), up(IH/128)]; with the gate/up gran-8 interleave on
                // the FP8 weight, each BLOCK_N=128 tile covers 64 rows of gate plus
                // 64 rows of up taken from the same original 128-row block, so:
                //     gate_sf_n = n_block_idx / 2
                //     up_sf_n   = (IH/128) + n_block_idx / 2
                //
                // L2 weight SF shape: (E, H/128, IH/128) MN-major. One scalar per
                // (BLOCK_N, BLOCK_K) tile, broadcast across all WGMMA accumulators.
                //
                if (is_linear1_phase) {
                    const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                    const uint32_t up_n   = kL1SFGateBlks + gate_n;
                    const float* base = l1_weights_sf +
                        local_expert_idx * kL1SFPerExpert + k_block_idx;
                    gate_sf = __ldg(base + gate_n * kL1SFKBlocks);
                    up_sf   = __ldg(base + up_n * kL1SFKBlocks);
                } else {
                    const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                    const float* base = l2_weights_sf +
                        local_expert_idx * kL2SFPerExpert + k_block_idx;
                    l2_sf_lo = __ldg(base + sf_n * kL2SFKBlocks);
                    if constexpr (WG_BLOCK_N > 128)
                        l2_sf_hi = __ldg(base + (sf_n + 1u) * kL2SFKBlocks);
                    else
                        l2_sf_hi = l2_sf_lo;
                }

                if (is_linear1_phase) {
                    if constexpr (kSwapABActive) {
                        auto run_swap_ab_l1 = [&]<uint32_t N_SWAP>() {
                            using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                            constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                            float swap_accum[kSwapAccum];

                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum; ++ i)
                                ptx::warpgroup_fence_operand(swap_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++ k) {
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

                            #pragma unroll
                            for (uint32_t i = 0; i < kSwapAccum / 4; ++ i) {
                                const uint32_t token_0 = i * 8 + col_idx * 2;
                                const uint32_t token_1 = token_0 + 1;
                                const float scale_0 = token_0 < valid_m ?
                                    ptx::ld_shared(smem_sfa[stage_idx] + token_0) : 0.0f;
                                const float scale_1 = token_1 < valid_m ?
                                    ptx::ld_shared(smem_sfa[stage_idx] + token_1) : 0.0f;
                                if constexpr (kBF16ScaledAccum) {
                                    swap_final_bf16[2 * i] = __hfma2(
                                        __floats2bfloat162_rn(
                                            swap_accum[4 * i], swap_accum[4 * i + 1]),
                                        __floats2bfloat162_rn(
                                            scale_0 * gate_sf, scale_1 * gate_sf),
                                        swap_final_bf16[2 * i]);
                                    swap_final_bf16[2 * i + 1] = __hfma2(
                                        __floats2bfloat162_rn(
                                            swap_accum[4 * i + 2], swap_accum[4 * i + 3]),
                                        __floats2bfloat162_rn(
                                            scale_0 * up_sf, scale_1 * up_sf),
                                        swap_final_bf16[2 * i + 1]);
                                } else {
                                    final_accum[i * 4 + 0] +=
                                        scale_0 * gate_sf * swap_accum[i * 4 + 0];
                                    final_accum[i * 4 + 2] +=
                                        scale_0 * up_sf * swap_accum[i * 4 + 2];
                                    final_accum[i * 4 + 1] +=
                                        scale_1 * gate_sf * swap_accum[i * 4 + 1];
                                    final_accum[i * 4 + 3] +=
                                        scale_1 * up_sf * swap_accum[i * 4 + 3];
                                }
                            }

                            arrive_empty_barrier(stage_idx);
                        };

                        const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                        if constexpr (BLOCK_M == 16) {
                            if (n_swap <= 8)       run_swap_ab_l1.template operator()<8>();
                            else                   run_swap_ab_l1.template operator()<16>();
                        } else if constexpr (BLOCK_M == 32) {
                            if (n_swap <= 8)       run_swap_ab_l1.template operator()<8>();
                            else if (n_swap <= 16) run_swap_ab_l1.template operator()<16>();
                            else if (n_swap <= 24) run_swap_ab_l1.template operator()<24>();
                            else                   run_swap_ab_l1.template operator()<32>();
#if !(defined(SM90_MOE_FULL_NSWAP) && SM90_MOE_FULL_NSWAP)
                        } else if constexpr (kIntermediateHidden <= 2048) {
                            // SWAPAB_FINE_LADDER: 8-token granularity, matching the
                            // large-IH path and eliminating the 0.366 -> 5.94e-04
                            // numerical drift source at BLOCK_N=256.
                            if (n_swap <= 8) {
                                run_swap_ab_l1.template operator()<8>();
                            } else if (n_swap <= 16) {
                                run_swap_ab_l1.template operator()<16>();
                            } else if (n_swap <= 24) {
                                run_swap_ab_l1.template operator()<24>();
                            } else if (n_swap <= 32) {
                                run_swap_ab_l1.template operator()<32>();
                            } else if (n_swap <= 40) {
                                run_swap_ab_l1.template operator()<40>();
                            } else if (n_swap <= 48) {
                                run_swap_ab_l1.template operator()<48>();
                            } else if (n_swap <= 56) {
                                run_swap_ab_l1.template operator()<56>();
                            } else {
                                run_swap_ab_l1.template operator()<64>();
                            }
#endif
                        } else {
                            switch (n_swap) {
                                case 8:  run_swap_ab_l1.template operator()<8>();  break;
                                case 16: run_swap_ab_l1.template operator()<16>(); break;
                                case 24: run_swap_ab_l1.template operator()<24>(); break;
                                case 32: run_swap_ab_l1.template operator()<32>(); break;
                                case 40: run_swap_ab_l1.template operator()<40>(); break;
                                case 48: run_swap_ab_l1.template operator()<48>(); break;
                                case 56: run_swap_ab_l1.template operator()<56>(); break;
                                default: run_swap_ab_l1.template operator()<64>(); break;
                            }
                        }
                    } else {
                        // Single per-128 K-block WGMMA group
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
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

                        arrive_empty_barrier(stage_idx);

                        // L1: gate/up alternate at gran=8 along N; each `i` block of 8
                        // cols belongs entirely to one of {gate, up}, so .x and .y
                        // share the same scalar.
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                            const float sb = (i & 1u) ? up_sf : gate_sf;
                            final_accum[i*4+0] += scale_a_0_lo * sb * accum[i*4+0];
                            final_accum[i*4+1] += scale_a_0_lo * sb * accum[i*4+1];
                            final_accum[i*4+2] += scale_a_1_lo * sb * accum[i*4+2];
                            final_accum[i*4+3] += scale_a_1_lo * sb * accum[i*4+3];
                        }
                    }
                } else {
                    if constexpr (kSwapABActive) {
                        auto run_swap_ab_l2 = [&]<uint32_t N_SWAP>() {
                            using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                            constexpr uint32_t kSwapAccum = SwapWGMMA::kNumAccum;
                            float swap_accum[kSwapAccum];

