#if defined(SM90_MOE_FAST_SWAP_EPI) && SM90_MOE_FAST_SWAP_EPI
                    {
                        // kSwapSFSubBlocks: one activation scale per 64 output columns,
                        // matching kL2ActsSFGranK. BLOCK_N=128 -> 1, BLOCK_N=256 -> 2.
                        constexpr uint32_t kSwapSFSubBlocks = L1_OUT_BLOCK_N / kL2ActsSFGranK;
                        constexpr uint32_t kNumSubwarps = kNumEpilogueThreads / 16u;
                        DG_STATIC_ASSERT(L1_OUT_BLOCK_N % 64u == 0u,
                                         "swapAB L1_OUT_BLOCK_N must be a multiple of 64");
                        DG_STATIC_ASSERT(kNumEpilogueThreads % 16u == 0u,
                                         "Epilogue threads must form whole 16-lane subwarps");
                        DG_STATIC_ASSERT(SMEM_CD_SWAP_L1_FP32_SIZE % 16u == 0u,
                                         "smem_cd_swap_l1_fp8 base must be 16-byte aligned");

                        const uint32_t subwarp_id = epilogue_thread_idx / 16u;
                        const uint32_t lane16 = lane_idx & 15u;
                        const uint32_t half_mask = 0xffffu << (lane_idx & 16u);
                        const uint32_t total_groups = valid_m * kSwapSFSubBlocks;
                        auto* sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();

                        for (uint32_t work_idx = subwarp_id; work_idx < total_groups; work_idx += kNumSubwarps) {
                            const uint32_t token = (kSwapSFSubBlocks == 1u) ? work_idx : (work_idx / kSwapSFSubBlocks);
                            const uint32_t group = (kSwapSFSubBlocks == 1u) ? 0u : (work_idx % kSwapSFSubBlocks);
                            const uint32_t col_base = group * 64u + lane16 * 4u;
                            const uint32_t swz_col = col_base ^ (((token >> 1) & 3u) << 3);
                            const float4 vals = *reinterpret_cast<const float4*>(
                                smem_cd_swap_l1_fp32 + token * L1_OUT_BLOCK_N + swz_col);

                            float amax = cute::max(
                                cute::max(cute::abs(vals.x), cute::abs(vals.y)),
                                cute::max(cute::abs(vals.z), cute::abs(vals.w)));
                            #pragma unroll
                            for (int offset = 8; offset >= 1; offset >>= 1) {
                                amax = cute::max(amax, __shfl_xor_sync(half_mask, amax, offset));
                            }

                            float2 amax_pair = {amax, amax};
                            float2 sf_pair, sf_inv_pair;
                            sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
                                amax_pair, sf_pair, sf_inv_pair);
                            const float sf = sf_pair.x;
                            const float sf_inv = sf_inv_pair.x;

                            if (lane16 == 0u) {
                                const uint32_t token_idx = pool_block_idx * BLOCK_M + token;
                                const uint32_t sf_group = n_block_idx * kSwapSFSubBlocks + group;
                                sf_base_ptr[sf_group * kSFPoolStrideTokens + token_idx] = sf;
                            }

                            const __nv_fp8x2_e4m3 pair_lo(make_float2(vals.x * sf_inv, vals.y * sf_inv));
                            const __nv_fp8x2_e4m3 pair_hi(make_float2(vals.z * sf_inv, vals.w * sf_inv));
                            const uint32_t packed_fp8 =
                                static_cast<uint32_t>(pair_lo.__x) |
                                (static_cast<uint32_t>(pair_hi.__x) << 16);
                            *reinterpret_cast<uint32_t*>(
                                smem_cd_swap_l1_fp8 + token * L1_OUT_BLOCK_N + col_base) = packed_fp8;
                        }
                        cute::tma_store_fence();
                    }
#else
                    for (uint32_t token = epilogue_thread_idx; token < valid_m; token += kNumEpilogueThreads) {
                        #pragma unroll
                        for (uint32_t group = 0; group < L1_OUT_BLOCK_N / 64u; ++ group) {
                            float amax = 0.0f;
                            #pragma unroll
                            for (uint32_t c = 0; c < 64u; ++ c) {
                                const float v = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + group * 64u + c];
                                amax = cute::max(amax, cute::abs(v));
                            }
                            float2 amax_pair = {amax, amax};
                            float2 sf_pair, sf_inv_pair;
                            sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
                                amax_pair, sf_pair, sf_inv_pair);
                            const float sf = sf_pair.x;
                            const float sf_inv = sf_inv_pair.x;

                            auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                            const uint32_t token_idx = pool_block_idx * BLOCK_M + token;
                            const uint32_t sf_group = n_block_idx * (L1_OUT_BLOCK_N / 64u) + group;
                            sf_base_ptr[sf_group * kSFPoolStrideTokens + token_idx] = sf;

                            #pragma unroll
                            for (uint32_t c = 0; c < 64u; c += 2u) {
                                const uint32_t col = group * 64u + c;
                                const float v0 = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + col + 0] * sf_inv;
                                const float v1 = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + col + 1] * sf_inv;
                                const __nv_fp8x2_e4m3 pair(make_float2(v0, v1));
                                auto* ptr = reinterpret_cast<uint16_t*>(
                                    smem_cd_swap_l1_fp8 + token * L1_OUT_BLOCK_N + col);
                                *ptr = pair.__x;
                            }
                        }
                    }
                    // v10: every writing thread orders its generic-proxy SMEM FP8
                    // stores before the async-proxy TMA store (the fse path above
                    // already does this; previously only the issuing thread fenced).
                    cute::tma_store_fence();
#endif

                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

                    if (epilogue_wg_idx == 0 and warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_idx;
                        cute::tma_store_fence();
                        if constexpr (kWeaveSm90AdaptBm) {
                            const uint32_t n_m_boxes = cute::max(1u, (valid_m + 15u) >> 4);
                            for (uint32_t mbx = 0; mbx < n_m_boxes; ++ mbx) {
                                cute::SM90_TMA_STORE_2D::copy(
                                    &tensor_map_l1_output,
                                    smem_cd_swap_l1_fp8 + mbx * 16u * L1_OUT_BLOCK_N,
                                    out_n_idx,
                                    m_idx + mbx * 16u);
                            }
                        } else {
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_l1_output,
                                smem_cd_swap_l1_fp8,
                                out_n_idx,
                                m_idx);
                        }
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                    ptx::tma_store_wait<0>();

                } else {
                    // L1 epilogue: SwiGLU, FP8 quantization, and TMA store
                    // Layout in `final_accum`:
                    //   16 chunks of 8 N-cols, each chunk = 4 floats per thread = (r0c0, r0c1, r1c0, r1c1).
                    //   Gate chunks: even (0, 2, ..., 14). Up chunks: odd (1, 3, ..., 15).
                    //   Pair `p` 鈭?[0, 8): gate chunk = 2p, up chunk = 2p+1.
                    //
                    // For each pair we produce 4 post-SwiGLU floats per thread, mapped to
                    // output cols (p*8 + col_idx*2 + {0,1}) for both r0 and r1.

                    constexpr uint32_t kNumPairs = kAccumPerThread / 8;
                    DG_STATIC_ASSERT(WG_L1_OUT_BLOCK_N % 64 == 0,
                                     "Each L1 consumer must cover complete 64-column SF groups");
                    constexpr uint32_t kNumSFGroups = WG_L1_OUT_BLOCK_N / 64;
                    float swiglu_r0[kNumPairs][2];
                    float swiglu_r1[kNumPairs][2];

                    // Per-row amax, one scale for each 64-col L1 output group.
                    float amax_r0[kNumSFGroups] = {};
                    float amax_r1[kNumSFGroups] = {};

                    // Compute SwiGLU + per-group amax.
                    #pragma unroll
                    for (uint32_t p = 0; p < kNumPairs; ++ p) {
                        const uint32_t gate = 2 * p, up = 2 * p + 1;
                        const uint32_t sf_group = p / 8;

                        auto clamp_gate = [](float& x) {
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                                x = cute::min(x, kActivationClamp);
                        };
                        auto clamp_up = [](float& x) {
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                                x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
                        };
                        float g_r0_c0 = final_accum[gate*4 + 0]; clamp_gate(g_r0_c0);
                        float g_r0_c1 = final_accum[gate*4 + 1]; clamp_gate(g_r0_c1);
                        float g_r1_c0 = final_accum[gate*4 + 2]; clamp_gate(g_r1_c0);
                        float g_r1_c1 = final_accum[gate*4 + 3]; clamp_gate(g_r1_c1);
                        float u_r0_c0 = final_accum[up*4   + 0]; clamp_up(u_r0_c0);
                        float u_r0_c1 = final_accum[up*4   + 1]; clamp_up(u_r0_c1);
                        float u_r1_c0 = final_accum[up*4   + 2]; clamp_up(u_r1_c0);
                        float u_r1_c1 = final_accum[up*4   + 3]; clamp_up(u_r1_c1);

                        auto silu = [](float x) {
                            const float e = kFastMath ? __expf(-x) : expf(-x);
                            const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
                            return x * sig;
                        };

                        if (valid_r0) {
                            swiglu_r0[p][0] = silu(g_r0_c0) * u_r0_c0;
                            swiglu_r0[p][1] = silu(g_r0_c1) * u_r0_c1;
                            amax_r0[sf_group] = cute::max(
                                amax_r0[sf_group],
                                cute::max(cute::abs(swiglu_r0[p][0]), cute::abs(swiglu_r0[p][1])));
                        } else {
                            swiglu_r0[p][0] = 0.0f;
                            swiglu_r0[p][1] = 0.0f;
                        }
                        if (valid_r1) {
                            swiglu_r1[p][0] = silu(g_r1_c0) * u_r1_c0;
                            swiglu_r1[p][1] = silu(g_r1_c1) * u_r1_c1;
                            amax_r1[sf_group] = cute::max(
                                amax_r1[sf_group],
                                cute::max(cute::abs(swiglu_r1[p][0]), cute::abs(swiglu_r1[p][1])));
                        } else {
                            swiglu_r1[p][0] = 0.0f;
                            swiglu_r1[p][1] = 0.0f;
                        }
                    }

                    float weight_r0 = 0.0f, weight_r1 = 0.0f;
                    // For large-capacity specializations, cached same-address
                    // loads avoid a shuffle dependency in this register-heavy path.
                    if constexpr (kNumMaxTokensPerRank <= 1024) {
                        const int topk_weight_src_lane = static_cast<int>(lane_idx - col_idx);
                        if (col_idx == 0) {
                            weight_r0 = valid_r0 ? *l1_topk_weights_buffer
                                .get_data_buffer(m_idx + row_offset_r0)
                                .template get_base_ptr<float>() : 0.0f;
                            weight_r1 = valid_r1 ? *l1_topk_weights_buffer
                                .get_data_buffer(m_idx + row_offset_r1)
                                .template get_base_ptr<float>() : 0.0f;
                        }
                        weight_r0 = __shfl_sync(0xffffffff, weight_r0, topk_weight_src_lane);
                        weight_r1 = __shfl_sync(0xffffffff, weight_r1, topk_weight_src_lane);
                    } else {
                        weight_r0 = valid_r0 ? *l1_topk_weights_buffer
                            .get_data_buffer(m_idx + row_offset_r0)
                            .template get_base_ptr<float>() : 0.0f;
                        weight_r1 = valid_r1 ? *l1_topk_weights_buffer
                            .get_data_buffer(m_idx + row_offset_r1)
                            .template get_base_ptr<float>() : 0.0f;
                    }
                    #pragma unroll
                    for (uint32_t p = 0; p < kNumPairs; ++ p) {
                        swiglu_r0[p][0] *= weight_r0;
                        swiglu_r0[p][1] *= weight_r0;
                        swiglu_r1[p][0] *= weight_r1;
                        swiglu_r1[p][1] *= weight_r1;
                    }
                    #pragma unroll
                    for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                        amax_r0[g] *= cute::abs(weight_r0);
                        amax_r1[g] *= cute::abs(weight_r1);
                    }
                    #pragma unroll
                    for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                        amax_r0[g] = math::warp_reduce<4, false>(amax_r0[g], sm90_moe_math::ReduceMax<float>());
                        amax_r1[g] = math::warp_reduce<4, false>(amax_r1[g], sm90_moe_math::ReduceMax<float>());
                    }

                    float sf_r0[kNumSFGroups], sf_inv_r0[kNumSFGroups];
                    float sf_r1[kNumSFGroups], sf_inv_r1[kNumSFGroups];
                    #pragma unroll
                    for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                        float2 amax_pair = {amax_r0[g], amax_r1[g]};
                        float2 sf_pair, sf_inv_pair;
                        sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
                            amax_pair, sf_pair, sf_inv_pair);
                        sf_r0[g] = sf_pair.x; sf_inv_r0[g] = sf_inv_pair.x;
                        sf_r1[g] = sf_pair.y; sf_inv_r1[g] = sf_inv_pair.y;
                    }

                    // Quantize and write to smem_cd_l1 (row-major, no swizzle).
                    if constexpr (kWeaveSm90DeferL1Tma) {
                        if (l1_tma_pending) {
                            if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                                ptx::tma_store_wait<0>();
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                            l1_tma_pending = false;
                        }
                    }
                    auto* smem_cd_l1_wg = smem_cd_l1
                        + smem_cd_l1_wg_offset;
                    #pragma unroll
                    for (uint32_t p = 0; p < kNumPairs; ++ p) {
                        const uint32_t sf_group = p / 8;
                        const float v00 = swiglu_r0[p][0] * sf_inv_r0[sf_group];
                        const float v01 = swiglu_r0[p][1] * sf_inv_r0[sf_group];
                        const float v10 = swiglu_r1[p][0] * sf_inv_r1[sf_group];
                        const float v11 = swiglu_r1[p][1] * sf_inv_r1[sf_group];

                        const __nv_fp8x2_e4m3 r0_pair(make_float2(v00, v01));
                        const __nv_fp8x2_e4m3 r1_pair(make_float2(v10, v11));

                        const uint32_t col = p * 8 + col_idx * 2;
                        auto* p0 = reinterpret_cast<uint16_t*>(
                            smem_cd_l1_wg + r_0 * WG_SMEM_CD_L1_STRIDE_N +
                            (kSplitNWarpgroups ? wg_l1_out_n_idx : 0) + col);
                        auto* p1 = reinterpret_cast<uint16_t*>(
                            smem_cd_l1_wg + r_1 * WG_SMEM_CD_L1_STRIDE_N +
                            (kSplitNWarpgroups ? wg_l1_out_n_idx : 0) + col);
                        if (valid_r0)
                            *p0 = r0_pair.__x;
                        if (valid_r1)
                            *p1 = r1_pair.__x;
                    }

                    // Write L2-activation SF as float, one value per 64 output columns.
                    if (col_idx == 0) {
                        auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                        const uint32_t token_r0 = pool_block_idx * BLOCK_M + row_offset_r0;
                        const uint32_t token_r1 = pool_block_idx * BLOCK_M + row_offset_r1;
                        const uint32_t base_k_sf_idx = (n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_idx) / 64u;
                        #pragma unroll
                        for (uint32_t g = 0; g < kNumSFGroups; ++ g) {
                            if (valid_r0)
                                sf_base_ptr[(base_k_sf_idx + g) * kSFPoolStrideTokens + token_r0] = sf_r0[g];
                            if (valid_r1)
                                sf_base_ptr[(base_k_sf_idx + g) * kSFPoolStrideTokens + token_r1] = sf_r1[g];
                        }
                    }

                    // Issue TMA store of the entire tile. Padding rows beyond
                    // `valid_m` are written with stale/garbage FP8 to the L1-output
                    // pool buffer, but they are never consumed downstream: the L2
                    // GEMM tile loads them, but its NVLink-scatter epilogue is
                    // gated by `m_idx_in_block >= valid_m`, and stale SF in the
                    // padding rows can produce NaN accumulators that simply stay
                    // in registers (only valid rows are converted to BF16 and
                    // STSM'd into smem). Using TMA for partial tiles is a large
                    // win for low-batch / decode where every tile is partial.
                    if constexpr (kSplitNWarpgroups) {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                            const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_l1_output,
                                smem_cd_l1,
                                out_n_idx,
                                m_idx);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                        if constexpr (kWeaveSm90DeferL1Tma) {
                            if (use_supertile) {
                                ptx::tma_store_wait<0>();
                            } else {
                                l1_tma_pending = true;
                            }
                        } else {
                            ptx::tma_store_wait<0>();
                        }
                    } else {
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                            const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_idx;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_l1_output,
                                smem_cd_l1_wg,
                                out_n_idx,
                                m_idx + row_block_offset);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                        ptx::tma_store_wait<0>();
                    }
                }
                } // end if (not use_hybrid_tail)
                if constexpr (kTailFuseMax > 0u) {
                    if (use_supertile) {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        const uint32_t tail_m = valid_m - BLOCK_M;
                        run_hybrid_tail_l1_epilogue.template operator()<kTailChunksConst, kTailH1OffConst>(
                            supertile_tail_final, m_idx + BLOCK_M, tail_m, true);
                    }
                }
                } // end if (row_block_offset < valid_m) on L1

