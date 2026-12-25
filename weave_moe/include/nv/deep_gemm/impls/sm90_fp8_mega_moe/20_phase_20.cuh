                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                const float curr_sa0_p0 = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r0);
                                const float curr_sa1_p0 = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r1);
                                const float curr_sa0_p1 = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_p1 = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r1);
                                const float curr_g_p0   = __ldg(wsf_gate + sf_k + 0u);
                                const float curr_u_p0   = __ldg(wsf_up + sf_k + 0u);
                                const float curr_g_p1   = __ldg(wsf_gate + sf_k + 1u);
                                const float curr_u_p1   = __ldg(wsf_up + sf_k + 1u);

                                issue_async_bk256.template operator()<0u, 0u, kTMATileK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                arrive_empty_barrier(prev_s);
                                promote_l1_buf(accum_1, prev_sa0_p1, prev_sa1_p1, prev_g_p1, prev_u_p1);

                                issue_async_bk256.template operator()<1u, 0u, kTMATileK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l1_buf(accum, curr_sa0_p0, curr_sa1_p0, curr_g_p0, curr_u_p0);

                                prev_s      = curr_s;
                                prev_sa0_p1 = curr_sa0_p1;
                                prev_sa1_p1 = curr_sa1_p1;
                                prev_g_p1   = curr_g_p1;
                                prev_u_p1   = curr_u_p1;
                            }
                            ptx::warpgroup_wait<0>();
                            arrive_empty_barrier(prev_s);
                            promote_l1_buf(accum_1, prev_sa0_p1, prev_sa1_p1, prev_g_p1, prev_u_p1);
                        } else {
                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* wsf_col = l2_weights_sf +
                                local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                            uint32_t k_block_idx = 0;
                            full_barriers[stage_idx]->wait(phase);
                            uint32_t prev_s = stage_idx;
                            const float sa0_0 = ptx::ld_shared(smem_sfa[prev_s] + 0u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_0 = ptx::ld_shared(smem_sfa[prev_s] + 0u * kL2SFAHalfStride + row_offset_r1);
                            const float sa0_1 = ptx::ld_shared(smem_sfa[prev_s] + 1u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_1 = ptx::ld_shared(smem_sfa[prev_s] + 1u * kL2SFAHalfStride + row_offset_r1);
                            const float sa0_2 = ptx::ld_shared(smem_sfa[prev_s] + 2u * kL2SFAHalfStride + row_offset_r0);
                            const float sa1_2 = ptx::ld_shared(smem_sfa[prev_s] + 2u * kL2SFAHalfStride + row_offset_r1);
                            float prev_sa0_3  = ptx::ld_shared(smem_sfa[prev_s] + 3u * kL2SFAHalfStride + row_offset_r0);
                            float prev_sa1_3  = ptx::ld_shared(smem_sfa[prev_s] + 3u * kL2SFAHalfStride + row_offset_r1);
                            const float wsf_p0 = __ldg(wsf_col + 0u);
                            float prev_wsf_p1  = __ldg(wsf_col + 1u);

                            issue_async_bk256.template operator()<0u, 0u, kL2ActsSFGranK / WGMMA::K>(prev_s, accum);
                            issue_async_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, sa0_0, sa1_0, wsf_p0);

                            issue_async_bk256.template operator()<1u, 0u, kL2ActsSFGranK / WGMMA::K>(prev_s, accum);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum_1, sa0_1, sa1_1, wsf_p0);

                            issue_async_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(prev_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, sa0_2, sa1_2, prev_wsf_p1);
                            advance_pipeline(k_block_idx);

                            for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                full_barriers[stage_idx]->wait(phase);
                                const uint32_t curr_s = stage_idx;
                                const uint32_t sf_k = k_block_idx * kNumTMATilesPerStage;
                                const float curr_sa0_0  = ptx::ld_shared(smem_sfa[curr_s] + 0u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_0  = ptx::ld_shared(smem_sfa[curr_s] + 0u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_1  = ptx::ld_shared(smem_sfa[curr_s] + 1u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_1  = ptx::ld_shared(smem_sfa[curr_s] + 1u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_2  = ptx::ld_shared(smem_sfa[curr_s] + 2u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_2  = ptx::ld_shared(smem_sfa[curr_s] + 2u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_sa0_3  = ptx::ld_shared(smem_sfa[curr_s] + 3u * kL2SFAHalfStride + row_offset_r0);
                                const float curr_sa1_3  = ptx::ld_shared(smem_sfa[curr_s] + 3u * kL2SFAHalfStride + row_offset_r1);
                                const float curr_wsf_p0 = __ldg(wsf_col + sf_k + 0u);
                                const float curr_wsf_p1 = __ldg(wsf_col + sf_k + 1u);

                                issue_async_bk256.template operator()<0u, 0u, kL2ActsSFGranK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                arrive_empty_barrier(prev_s);
                                promote_l2_buf(accum_1, prev_sa0_3, prev_sa1_3, prev_wsf_p1);

                                issue_async_bk256.template operator()<0u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum, curr_sa0_0, curr_sa1_0, curr_wsf_p0);

                                issue_async_bk256.template operator()<1u, 0u, kL2ActsSFGranK / WGMMA::K>(curr_s, accum);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum_1, curr_sa0_1, curr_sa1_1, curr_wsf_p0);

                                issue_async_bk256.template operator()<1u, kL2ActsSFGranK, kL2ActsSFGranK / WGMMA::K>(curr_s, accum_1);
                                ptx::warpgroup_wait<1>();
                                promote_l2_buf(accum, curr_sa0_2, curr_sa1_2, curr_wsf_p1);

                                prev_s      = curr_s;
                                prev_sa0_3  = curr_sa0_3;
                                prev_sa1_3  = curr_sa1_3;
                                prev_wsf_p1 = curr_wsf_p1;
                            }
                            ptx::warpgroup_wait<0>();
                            arrive_empty_barrier(prev_s);
                            promote_l2_buf(accum_1, prev_sa0_3, prev_sa1_3, prev_wsf_p1);
                        }
                    } else {
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                         advance_pipeline(k_block_idx)) {
                        full_barriers[stage_idx]->wait(phase);

                        if (is_linear1_phase) {
                            const uint32_t gate_n =
                                (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf +
                                local_expert_idx * kL1SFPerExpert;
                            #pragma unroll
                            for (uint32_t k_plane = 0;
                                 k_plane < kNumTMATilesPerStage; ++ k_plane) {
                                const float scale_a_0 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        k_plane * kL2SFAHalfStride + row_offset_r0);
                                const float scale_a_1 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        k_plane * kL2SFAHalfStride + row_offset_r1);
                                const uint32_t sf_k =
                                    k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float gate_sf =
                                    __ldg(base + gate_n * kL1SFKBlocks + sf_k);
                                const float up_sf =
                                    __ldg(base + up_n * kL1SFKBlocks + sf_k);
                                issue_wgmma.template operator()<
                                    kTMATileK / WGMMA::K>(k_plane, 0);
                                promote_l1(
                                    scale_a_0, scale_a_1, gate_sf, up_sf);
                            }
                        } else {
                            const uint32_t sf_n =
                                (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* base = l2_weights_sf +
                                local_expert_idx * kL2SFPerExpert;
                            #pragma unroll
                            for (uint32_t sf_group = 0;
                                 sf_group < kNumL2SFAKGroups; ++ sf_group) {
                                const uint32_t k_plane = sf_group / 2u;
                                const uint32_t k_offset =
                                    (sf_group & 1u) * kL2ActsSFGranK;
                                const uint32_t sf_k =
                                    k_block_idx * kNumTMATilesPerStage + k_plane;
                                const float scale_a_0 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        sf_group * kL2SFAHalfStride + row_offset_r0);
                                const float scale_a_1 = ptx::ld_shared(
                                    smem_sfa[stage_idx] +
                                        sf_group * kL2SFAHalfStride + row_offset_r1);
                                const float l2_sf_lo =
                                    __ldg(base + sf_n * kL2SFKBlocks + sf_k);
                                const float l2_sf_hi = WG_BLOCK_N > 128 ?
                                    __ldg(base +
                                          (sf_n + 1u) * kL2SFKBlocks + sf_k) :
                                    l2_sf_lo;
                                issue_wgmma.template operator()<
                                    kL2ActsSFGranK / WGMMA::K>(
                                        k_plane, k_offset);
                                promote_l2(scale_a_0, scale_a_1,
                                           l2_sf_lo, l2_sf_hi);
                            }
                        }
                        arrive_empty_barrier(stage_idx);
                    }
                    }

                    if constexpr (kBF16ScaledAccum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                            const float2 pair = __bfloat1622float2(final_bf16[i]);
                            final_accum[2 * i] = pair.x;
                            final_accum[2 * i + 1] = pair.y;
                        }
                    }
                }
            };

            const auto run_bf16_scaled_accum_gemm_loop = [&]() {
                DG_STATIC_ASSERT(not kBF16ScaledAccum or
                                 kSwapABActive or
                                 (WG_BLOCK_M == 64 and
                                  (WG_BLOCK_N == 128 or WG_BLOCK_N == 256) and
                                  not kSwapABActive),
                                 "BF16 scaled accumulation expects swap-AB or non-swap M64N128/N256");
                nv_bfloat162 final_bf16[kAccumPerThread / 2];
                #pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i)
                    final_bf16[i] = __float2bfloat162_rn(0.0f);

                constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                constexpr uint32_t kL1SFPerExpert =
                    (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                constexpr uint32_t kL2SFPerExpert =
                    (kHidden / 128) * kL2SFKBlocks;

                const auto issue_wgmma = [&]<uint32_t kOffset,
                                              uint32_t kNumWGMMAs>() {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                        ptx::warpgroup_fence_operand(accum[i]);
                    ptx::warpgroup_arrive();
                    #pragma unroll
                    for (uint32_t k = 0; k < kNumWGMMAs; ++ k) {
                        auto desc_a = mma::sm90::make_smem_desc(
                            smem_a[stage_idx] + row_block_offset * BLOCK_K +
                                kOffset + k * WGMMA::K, 1);
                        auto desc_b = mma::sm90::make_smem_desc(
                            smem_b[stage_idx] + wg_n_idx * BLOCK_K +
                                kOffset + k * WGMMA::K, 1);
                        WGMMA::wgmma(desc_a, desc_b, accum, k);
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
                    }
                };
                const auto promote_l2 = [&](const float& scale_a_0,
                                             const float& scale_a_1,
                                             const float& weight_sf_lo,
                                             const float& weight_sf_hi) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const bool high_n = WG_BLOCK_N > 128 and i >= 16u;
                        const float weight_sf = high_n ? weight_sf_hi : weight_sf_lo;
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
                    }
                };

                if constexpr (kWeaveSm90PipeWgmma and WG_BLOCK_N == 128 and BLOCK_K == 128 and kNumStages >= 3) {
                    float accum_1[kAccumPerThread];
                    const auto issue_async = [&]<uint32_t kOff, uint32_t kCnt>(
                                                 const uint32_t& s_idx, float* acc) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread; ++ i)
                            ptx::warpgroup_fence_operand(acc[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < kCnt; ++ k) {
                            auto desc_a = mma::sm90::make_smem_desc(
                                smem_a[s_idx] + row_block_offset * BLOCK_K + kOff + k * WGMMA::K, 1);
                            auto desc_b = mma::sm90::make_smem_desc(
                                smem_b[s_idx] + wg_n_idx * BLOCK_K + kOff + k * WGMMA::K, 1);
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
                        const uint32_t up_n = kL1SFGateBlks + gate_n;
                        const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                        uint32_t k_block_idx = 0;
                        full_barriers[stage_idx]->wait(phase);
                        uint32_t s0 = stage_idx;
                        float sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                        float sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                        float g0 = __ldg(base + gate_n * kL1SFKBlocks + 0);
                        float u0 = __ldg(base + up_n * kL1SFKBlocks + 0);
                        issue_async.template operator()<0, BLOCK_K / WGMMA::K>(s0, accum);
                        advance_pipeline(k_block_idx);

                        const uint32_t num_pairs = num_k_blocks / 2u;
                        uint32_t s1 = 0;
                        float sa0_1 = 0.0f, sa1_1 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                        for (uint32_t pair = 0; ; ++ pair) {
                            full_barriers[stage_idx]->wait(phase);
                            s1 = stage_idx;
                            sa0_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r0);
                            sa1_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r1);
                            g1 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                            u1 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                            issue_async.template operator()<0, BLOCK_K / WGMMA::K>(s1, accum_1);
                            advance_pipeline(k_block_idx);

                            ptx::warpgroup_wait<1>();
                            arrive_empty_barrier(s0);
                            promote_l1_buf(accum, sa0_0, sa1_0, g0, u0);

                            if (pair + 1u == num_pairs) break;

                            full_barriers[stage_idx]->wait(phase);
                            s0 = stage_idx;
                            sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                            sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                            g0 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                            u0 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                            issue_async.template operator()<0, BLOCK_K / WGMMA::K>(s0, accum);
                            advance_pipeline(k_block_idx);

                            ptx::warpgroup_wait<1>();
                            arrive_empty_barrier(s1);
                            promote_l1_buf(accum_1, sa0_1, sa1_1, g1, u1);
                        }
                        ptx::warpgroup_wait<0>();
                        arrive_empty_barrier(s1);
                        promote_l1_buf(accum_1, sa0_1, sa1_1, g1, u1);
                    } else {
                        const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                        const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                        uint32_t k_block_idx = 0;
                        full_barriers[stage_idx]->wait(phase);
                        uint32_t prev_s = stage_idx;
                        const float sa0_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r0);
                        const float sa1_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r1);
                        float prev_sa0_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r0);
                        float prev_sa1_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r1);
                        float prev_wsf = __ldg(base + 0);

                        issue_async.template operator()<0, (BLOCK_K / 2) / WGMMA::K>(prev_s, accum);
                        issue_async.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / WGMMA::K>(prev_s, accum_1);
                        ptx::warpgroup_wait<1>();
                        promote_l2_buf(accum, sa0_lo_0, sa1_lo_0, prev_wsf);
                        advance_pipeline(k_block_idx);

                        for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                            full_barriers[stage_idx]->wait(phase);
                            const uint32_t curr_s = stage_idx;
                            const float curr_sa0_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r0);
                            const float curr_sa1_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r1);
                            const float curr_sa0_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r0);
                            const float curr_sa1_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r1);
                            const float curr_wsf = __ldg(base + k_block_idx);

                            issue_async.template operator()<0, (BLOCK_K / 2) / WGMMA::K>(curr_s, accum);
                            ptx::warpgroup_wait<1>();
                            arrive_empty_barrier(prev_s);
                            promote_l2_buf(accum_1, prev_sa0_hi, prev_sa1_hi, prev_wsf);

