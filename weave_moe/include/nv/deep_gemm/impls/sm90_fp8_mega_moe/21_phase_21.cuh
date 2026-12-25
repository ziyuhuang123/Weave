                            issue_async.template operator()<BLOCK_K / 2, (BLOCK_K / 2) / WGMMA::K>(curr_s, accum_1);
                            ptx::warpgroup_wait<1>();
                            promote_l2_buf(accum, curr_sa0_lo, curr_sa1_lo, curr_wsf);

                            prev_s = curr_s;
                            prev_sa0_hi = curr_sa0_hi;
                            prev_sa1_hi = curr_sa1_hi;
                            prev_wsf = curr_wsf;
                        }
                        ptx::warpgroup_wait<0>();
                        arrive_empty_barrier(prev_s);
                        promote_l2_buf(accum_1, prev_sa0_hi, prev_sa1_hi, prev_wsf);
                    }
                } else {
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks;
                     advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    const float scale_a_0_lo =
                        ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                    const float scale_a_1_lo =
                        ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);

                    if (is_linear1_phase) {
                        const uint32_t gate_n =
                            (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                        const uint32_t up_n = kL1SFGateBlks + gate_n;
                        const float* base = l1_weights_sf +
                            local_expert_idx * kL1SFPerExpert + k_block_idx;
                        const float gate_sf =
                            __ldg(base + gate_n * kL1SFKBlocks);
                        const float up_sf =
                            __ldg(base + up_n * kL1SFKBlocks);
                        issue_wgmma.template operator()<
                            0, BLOCK_K / WGMMA::K>();
                        arrive_empty_barrier(stage_idx);
                        promote_l1(
                            scale_a_0_lo, scale_a_1_lo, gate_sf, up_sf);
                    } else {
                        const float scale_a_0_hi = ptx::ld_shared(
                            smem_sfa[stage_idx] + kL2SFAHalfStride +
                                row_offset_r0);
                        const float scale_a_1_hi = ptx::ld_shared(
                            smem_sfa[stage_idx] + kL2SFAHalfStride +
                                row_offset_r1);
                        const uint32_t sf_n =
                            (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                        const float* base = l2_weights_sf +
                            local_expert_idx * kL2SFPerExpert + k_block_idx;
                        const float l2_sf_lo =
                            __ldg(base + sf_n * kL2SFKBlocks);
                        const float l2_sf_hi = WG_BLOCK_N > 128 ?
                            __ldg(base + (sf_n + 1u) * kL2SFKBlocks) :
                            l2_sf_lo;
                        issue_wgmma.template operator()<
                            0, (BLOCK_K / 2) / WGMMA::K>();
                        promote_l2(
                            scale_a_0_lo, scale_a_1_lo, l2_sf_lo, l2_sf_hi);
                        issue_wgmma.template operator()<
                            BLOCK_K / 2, (BLOCK_K / 2) / WGMMA::K>();
                        arrive_empty_barrier(stage_idx);
                        promote_l2(
                            scale_a_0_hi, scale_a_1_hi, l2_sf_lo, l2_sf_hi);
                    }
                }
                }

                #pragma unroll
                for (uint32_t i = 0; i < kAccumPerThread / 2; ++ i) {
                    const float2 pair = __bfloat1622float2(final_bf16[i]);
                    final_accum[2 * i] = pair.x;
                    final_accum[2 * i + 1] = pair.y;
                }
            };

            // =========================================================================
            // C.3a: Pipelined FP32 Non-Swap 2-WG GEMM loop (BM=64, BN=256, WG_BN=128)
            //   Zero float* escapes; phase dead-eliminated via MegaMoEPhase::runs_*.
            //   kWeaveSm90Fp32Pipe == 1: L1 m64n128 single-buf + L2 m64n128 double-buf
            //   kWeaveSm90Fp32Pipe == 2: L1+L2 m64n128 double-buf (accum + accum_1)
            //   kWeaveSm90Fp32Pipe == 3: L1+L2 m64n128 single-buf + uniform descs + pre-wait scales
            // =========================================================================
            const auto run_fp32_piped_gemm_loop = [&]() {
                if constexpr (kWeaveSm90Fp32Pipe > 0) {
                    constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                    constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                    constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                    constexpr uint32_t kL1SFPerExpert =
                        (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                    constexpr uint32_t kL2SFPerExpert =
                        (kHidden / 128) * kL2SFKBlocks;

                    auto a_desc = mma::sm90::make_smem_desc(
                        smem_a[0] + row_block_offset * BLOCK_K, 1);
                    auto b_desc = mma::sm90::make_smem_desc(
                        smem_b[0] + wg_n_idx * BLOCK_K, 1);
                    const uint32_t a_desc_lo = __shfl_sync(0xffffffffu, a_desc.reg32_[0], 0);
                    const uint32_t b_desc_lo = __shfl_sync(0xffffffffu, b_desc.reg32_[0], 0);

#define DG_FP32_ISSUE_FULL(S_IDX, K_OFF, K_CNT, ACC_ARR) \
                    do { \
                        const uint32_t _ab = a_desc_lo + (S_IDX) * (SMEM_A_SIZE_PER_STAGE / 16u); \
                        const uint32_t _bb = b_desc_lo + (S_IDX) * (SMEM_B_SIZE_PER_STAGE / 16u); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                        ptx::warpgroup_arrive(); \
                        _Pragma("unroll") \
                        for (uint32_t _k = 0; _k < (K_CNT); ++ _k) { \
                            a_desc.reg32_[0] = _ab + ((K_OFF) + _k * WGMMA::K) / 16u; \
                            b_desc.reg32_[0] = _bb + ((K_OFF) + _k * WGMMA::K) / 16u; \
                            WGMMA::wgmma(a_desc, b_desc, (ACC_ARR), _k); \
                        } \
                        ptx::warpgroup_commit_batch(); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                    } while (0)

#define DG_FP32_PROM_L1(ACC_ARR, SG0, SU0, SG1, SU1) \
                    do { \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread / 4; ++ _i) { \
                            const float _s0 = (_i & 1u) ? (SU0) : (SG0); \
                            const float _s1 = (_i & 1u) ? (SU1) : (SG1); \
                            final_accum[_i * 4 + 0] += _s0 * (ACC_ARR)[_i * 4 + 0]; \
                            final_accum[_i * 4 + 1] += _s0 * (ACC_ARR)[_i * 4 + 1]; \
                            final_accum[_i * 4 + 2] += _s1 * (ACC_ARR)[_i * 4 + 2]; \
                            final_accum[_i * 4 + 3] += _s1 * (ACC_ARR)[_i * 4 + 3]; \
                        } \
                    } while (0)

#define DG_FP32_PROM_L2(ACC_ARR, S0, S1) \
                    do { \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread; ++ _i) \
                            ptx::warpgroup_fence_operand((ACC_ARR)[_i]); \
                        _Pragma("unroll") \
                        for (uint32_t _i = 0; _i < kAccumPerThread / 4; ++ _i) { \
                            final_accum[_i * 4 + 0] += (S0) * (ACC_ARR)[_i * 4 + 0]; \
                            final_accum[_i * 4 + 1] += (S0) * (ACC_ARR)[_i * 4 + 1]; \
                            final_accum[_i * 4 + 2] += (S1) * (ACC_ARR)[_i * 4 + 2]; \
                            final_accum[_i * 4 + 3] += (S1) * (ACC_ARR)[_i * 4 + 3]; \
                        } \
                    } while (0)

                    if (is_linear1_phase) {
                        if constexpr (MegaMoEPhase::runs_linear1) {
                            const uint32_t gate_n = (n_block_idx * BLOCK_N + wg_n_idx) / 256u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf + local_expert_idx * kL1SFPerExpert;

                            if constexpr (kWeaveSm90Fp32Pipe == 2) {
                                float accum_1[kAccumPerThread];
                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t s0 = stage_idx;
                                float sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                                float sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                                float g0 = __ldg(base + gate_n * kL1SFKBlocks + 0);
                                float u0 = __ldg(base + up_n * kL1SFKBlocks + 0);
                                DG_FP32_ISSUE_FULL(s0, 0u, BLOCK_K / WGMMA::K, accum);
                                float sg0_0 = sa0_0 * g0, su0_0 = sa0_0 * u0;
                                float sg1_0 = sa1_0 * g0, su1_0 = sa1_0 * u0;
                                advance_pipeline(k_block_idx);

                                bool last_is_1 = false;
                                uint32_t s1 = 0;
                                float sg0_1 = 0.0f, su0_1 = 0.0f, sg1_1 = 0.0f, su1_1 = 0.0f;
                                while (k_block_idx < num_k_blocks) {
                                    full_barriers[stage_idx]->wait(phase);
                                    s1 = stage_idx;
                                    const float sa0_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r0);
                                    const float sa1_1 = ptx::ld_shared(smem_sfa[s1] + row_offset_r1);
                                    const float g1 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u1 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    DG_FP32_ISSUE_FULL(s1, 0u, BLOCK_K / WGMMA::K, accum_1);
                                    sg0_1 = sa0_1 * g1; su0_1 = sa0_1 * u1;
                                    sg1_1 = sa1_1 * g1; su1_1 = sa1_1 * u1;
                                    advance_pipeline(k_block_idx);

                                    ptx::warpgroup_wait<1>();
                                    arrive_empty_barrier(s0);
                                    DG_FP32_PROM_L1(accum, sg0_0, su0_0, sg1_0, su1_0);
                                    last_is_1 = true;

                                    if (k_block_idx >= num_k_blocks) break;

                                    full_barriers[stage_idx]->wait(phase);
                                    s0 = stage_idx;
                                    sa0_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r0);
                                    sa1_0 = ptx::ld_shared(smem_sfa[s0] + row_offset_r1);
                                    g0 = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    u0 = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    DG_FP32_ISSUE_FULL(s0, 0u, BLOCK_K / WGMMA::K, accum);
                                    sg0_0 = sa0_0 * g0; su0_0 = sa0_0 * u0;
                                    sg1_0 = sa1_0 * g0; su1_0 = sa1_0 * u0;
                                    advance_pipeline(k_block_idx);

                                    ptx::warpgroup_wait<1>();
                                    arrive_empty_barrier(s1);
                                    DG_FP32_PROM_L1(accum_1, sg0_1, su0_1, sg1_1, su1_1);
                                    last_is_1 = false;
                                }
                                ptx::warpgroup_wait<0>();
                                if (last_is_1) {
                                    arrive_empty_barrier(s1);
                                    DG_FP32_PROM_L1(accum_1, sg0_1, su0_1, sg1_1, su1_1);
                                } else {
                                    arrive_empty_barrier(s0);
                                    DG_FP32_PROM_L1(accum, sg0_0, su0_0, sg1_0, su1_0);
                                }
                            } else {
                                // kWeaveSm90Fp32Pipe == 1 or 3: single-buf m64n128 + uniform descs + pre-wait scales
                                #pragma unroll 4
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float sa0 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                                    const float sa1 = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                                    const float g_sf = __ldg(base + gate_n * kL1SFKBlocks + k_block_idx);
                                    const float u_sf = __ldg(base + up_n * kL1SFKBlocks + k_block_idx);
                                    DG_FP32_ISSUE_FULL(stage_idx, 0u, BLOCK_K / WGMMA::K, accum);
                                    const float sg0 = sa0 * g_sf, su0 = sa0 * u_sf;
                                    const float sg1 = sa1 * g_sf, su1 = sa1 * u_sf;
                                    ptx::warpgroup_wait<0>();
                                    arrive_empty_barrier(stage_idx);
                                    DG_FP32_PROM_L1(accum, sg0, su0, sg1, su1);
                                }
                            }
                        }
                    } else {
                        if constexpr (MegaMoEPhase::runs_linear2) {
                            const uint32_t sf_n = (n_block_idx * BLOCK_N + wg_n_idx) / 128u;
                            const float* base = l2_weights_sf + local_expert_idx * kL2SFPerExpert + sf_n * kL2SFKBlocks;

                            if constexpr (kWeaveSm90Fp32Pipe == 1 or kWeaveSm90Fp32Pipe == 2) {
                                // Double-buffered L2 m64n128: hides ALL 64-K promotions behind WGMMA!
                                float accum_1[kAccumPerThread];
                                uint32_t k_block_idx = 0;
                                full_barriers[stage_idx]->wait(phase);
                                uint32_t prev_s = stage_idx;
                                const float wsf_0 = __ldg(base + 0);
                                const float s0_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r0) * wsf_0;
                                const float s1_lo_0 = ptx::ld_shared(smem_sfa[prev_s] + row_offset_r1) * wsf_0;
                                float prev_s0_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r0) * wsf_0;
                                float prev_s1_hi = ptx::ld_shared(smem_sfa[prev_s] + kL2SFAHalfStride + row_offset_r1) * wsf_0;

                                DG_FP32_ISSUE_FULL(prev_s, 0u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                DG_FP32_ISSUE_FULL(prev_s, BLOCK_K / 2u, (BLOCK_K / 2u) / WGMMA::K, accum_1);
                                ptx::warpgroup_wait<1>();
                                DG_FP32_PROM_L2(accum, s0_lo_0, s1_lo_0);
                                advance_pipeline(k_block_idx);

                                for (; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const uint32_t curr_s = stage_idx;
                                    const float c_wsf = __ldg(base + k_block_idx);
                                    const float c_s0_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r0) * c_wsf;
                                    const float c_s1_lo = ptx::ld_shared(smem_sfa[curr_s] + row_offset_r1) * c_wsf;
                                    const float c_s0_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r0) * c_wsf;
                                    const float c_s1_hi = ptx::ld_shared(smem_sfa[curr_s] + kL2SFAHalfStride + row_offset_r1) * c_wsf;

                                    DG_FP32_ISSUE_FULL(curr_s, 0u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                    ptx::warpgroup_wait<1>();
                                    arrive_empty_barrier(prev_s);
                                    DG_FP32_PROM_L2(accum_1, prev_s0_hi, prev_s1_hi);

                                    DG_FP32_ISSUE_FULL(curr_s, BLOCK_K / 2u, (BLOCK_K / 2u) / WGMMA::K, accum_1);
                                    ptx::warpgroup_wait<1>();
                                    DG_FP32_PROM_L2(accum, c_s0_lo, c_s1_lo);

                                    prev_s = curr_s;
                                    prev_s0_hi = c_s0_hi;
                                    prev_s1_hi = c_s1_hi;
                                }
                                ptx::warpgroup_wait<0>();
                                arrive_empty_barrier(prev_s);
                                DG_FP32_PROM_L2(accum_1, prev_s0_hi, prev_s1_hi);
                            } else {
                                // kWeaveSm90Fp32Pipe == 3: single-buf L2 m64n128 + uniform descs + pre-wait scales
                                #pragma unroll 4
                                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                                    full_barriers[stage_idx]->wait(phase);
                                    const float sa0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                                    const float sa1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                                    const float sa0_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r0);
                                    const float sa1_hi = ptx::ld_shared(smem_sfa[stage_idx] + kL2SFAHalfStride + row_offset_r1);
                                    const float w_sf = __ldg(base + k_block_idx);

                                    DG_FP32_ISSUE_FULL(stage_idx, 0u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                    const float s0_lo = sa0_lo * w_sf, s1_lo = sa1_lo * w_sf;
                                    ptx::warpgroup_wait<0>();
                                    DG_FP32_PROM_L2(accum, s0_lo, s1_lo);

                                    DG_FP32_ISSUE_FULL(stage_idx, BLOCK_K / 2u, (BLOCK_K / 2u) / WGMMA::K, accum);
                                    const float s0_hi = sa0_hi * w_sf, s1_hi = sa1_hi * w_sf;
                                    ptx::warpgroup_wait<0>();
                                    arrive_empty_barrier(stage_idx);
                                    DG_FP32_PROM_L2(accum, s0_hi, s1_hi);
                                }
                            }
                        }
                    }

#undef DG_FP32_ISSUE_FULL
#undef DG_FP32_PROM_L1
#undef DG_FP32_PROM_L2
                }
            };

            // =========================================================================
            // C.2 Hybrid Tail L1 & L2 Epilogues (array-ref, zero float* escape,
            // zero sw0/sw1 local arrays — reuses buf in-place to save 24 regs!).
            // =========================================================================
            const auto run_hybrid_tail_l1_epilogue = [&]<uint32_t kMaxChunks, uint32_t kH1Off, size_t kBufSize>(
                                                         float (&buf)[kBufSize],
                                                         const uint32_t& out_m_idx, const uint32_t& eff_m,
                                                         const bool& allow_defer) {
                if constexpr ((kHybridTailMax > 0u or kTailFuseMax > 0u) and MegaMoEPhase::runs_linear1) {
                    if constexpr (kWeaveSm90DeferL1Tma) {
                        if (l1_tma_pending) {
                            if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                                ptx::tma_store_wait<0>();
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                            l1_tma_pending = false;
                        }
                    }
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

                    const uint32_t num_chunks = (eff_m + 7u) / 8u;
                    const uint32_t out_col_0 = warp_idx_in_wg * 8u + row_idx;
                    const uint32_t out_col_1 = 32u + out_col_0;
                    // Rows 48..63 of smem_cd_l1 = 2048 B >= 2 WGs x 4 warps x 48 tokens x 4 B (1536 B).
                    float* const wg_amax_smem =
                        reinterpret_cast<float*>(smem_cd_l1 + 48u * L1_OUT_BLOCK_N) +
                        epilogue_wg_idx * 192u;

                    #pragma unroll
                    for (uint32_t i = 0u; i < kMaxChunks; ++ i) {
                        if (i < num_chunks) {
                            #pragma unroll
                            for (uint32_t s = 0u; s < 2u; ++ s) {
                                const uint32_t t = i * 8u + col_idx * 2u + s;
                                float v0 = 0.0f, v1 = 0.0f;
                                if (t < eff_m) {
                                    float g0 = buf[i * 4u + s];
                                    float u0 = buf[i * 4u + 2u + s];
                                    float g1 = buf[kH1Off + i * 4u + s];
                                    float u1 = buf[kH1Off + i * 4u + 2u + s];
                                    clamp_gate(g0); clamp_up(u0);
                                    clamp_gate(g1); clamp_up(u1);
                                    const float tw = __ldg(l1_topk_weights_buffer
                                        .get_data_buffer(out_m_idx + t)
                                        .template get_base_ptr<float>());
                                    v0 = silu(g0) * u0 * tw;
                                    v1 = silu(g1) * u1 * tw;
                                }
                                buf[i * 4u + s] = v0;
                                buf[kH1Off + i * 4u + s] = v1;
                                float wa = cute::max(cute::abs(v0), cute::abs(v1));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 4));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 8));
                                wa = cute::max(wa, __shfl_xor_sync(0xffffffffu, wa, 16));
                                if (row_idx == 0u and t < eff_m) {
                                    wg_amax_smem[t * 4u + warp_idx_in_wg] = wa;
                                }
                            }
                        }
                    }

                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

