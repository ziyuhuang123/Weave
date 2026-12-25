                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        uint32_t out_n_idx = n_block_idx * SHARED_L1_OUT_BLOCK_N;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_shared_l1_output,
                            shared_storage.smem_d.shared_l1[epilogue_wg_idx][tma_stage_idx],
                            out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify shared L2 arrival
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    ptx::red_add_rel(
                        workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                }
                __syncwarp();
            } else if (task_info.block_phase == sched::nvfp4::BlockPhase::Linear1) {
                // Wait L2 block empty
                const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * (pool_block_idx / kNumRingBlocks);
                while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks);

                // Per-expert L1 scales for the gate and up halves
                const float2 l1_alpha = l1_alphas == nullptr ?
                    make_float2(1.0f, 1.0f) : __ldg(l1_alphas + task_info.local_expert_idx);

                // Per-expert down-proj input scale for the intermediate NVFP4 requant.
                // `inv_global = 1 / a2_scale` normalizes the block SF into E4M3 range; the
                // matching `a2_scale` factor is folded back into the L2 alpha (see below).
                const float a2_scale = a2_scales == nullptr ?
                    1.0f : __ldg(a2_scales + task_info.local_expert_idx);
                if (a2_scales != nullptr and epilogue_warp_idx == 0 and lane_idx == 0) {
                    DG_DEVICE_ASSERT(isfinite(a2_scale) and a2_scale > 0.0f);
                }
                const float l2_input_scale_inv = kFastMath ?
                    math::fast_rcp(a2_scale) : 1.0f / a2_scale;

                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are in the same thread.
                // NVFP4 output: each warp covers 16 output channels, which is exactly one
                // 16-element SF group, so amax needs no cross-warp exchange.
                // NOTES: the top-k routing weight is NOT applied here. It is applied to the
                // L2 output before the combine write (see `Linear2` epilogue), matching the
                // standard MoE recipe: quantizing the *unweighted* intermediate keeps the
                // NVFP4 block scale well-conditioned (folding the small per-token weight in
                // before quantization would couple it into the E4M3 SF rounding).

                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Iterate all atoms in the store block
                    float2 activation_values[kNumAtomsPerStore][2];
                    float2 sf_inv_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load from TMEM
                        uint2 raw_values[4];
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               raw_values[0].x, raw_values[0].y, raw_values[1].x, raw_values[1].y);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               raw_values[2].x, raw_values[2].y, raw_values[3].x, raw_values[3].y);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Signal tensor memory consumed on the last atom
                        if (j == WG_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Apply SwiGLU: silu(gate) * up
                        auto fp32_values = reinterpret_cast<float2*>(raw_values);
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            // Apply the per-expert L1 scales before the non-linear activation
                            auto bf16_gate = __float22bfloat162_rn(__fmul2_rn(fp32_values[k * 2 + 0], {l1_alpha.x, l1_alpha.x}));
                            auto bf16_up =   __float22bfloat162_rn(__fmul2_rn(fp32_values[k * 2 + 1], {l1_alpha.y, l1_alpha.y}));

                            // Clamp
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                                bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                            }

                            // SwiGLU
                            auto gate = __bfloat1622float2(bf16_gate);
                            auto neg_gate_exp = make_float2(
                                kFastMath ? __expf(-gate.x) : expf(-gate.x),
                                kFastMath ? __expf(-gate.y) : expf(-gate.y));
                            const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                            if constexpr (kFastMath) {
                                gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                            } else {
                                gate = {gate.x / denom.x, gate.y / denom.y};
                            }
                            const auto up = __bfloat1622float2(bf16_up);
                            // Unweighted intermediate; the top-k weight is applied post-L2 (combine)
                            activation_values[i][k] = __fmul2_rn(gate, up);
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            thread_local_amax.x = cute::max(thread_local_amax.x, cute::abs(activation_values[i][k].x));
                            thread_local_amax.y = cute::max(thread_local_amax.y, cute::abs(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level): after this, each lane holds the amax of
                        // its own 2 tokens over the warp's 16 output channels (one SF group)
                        float2 amax = {
                            math::warp_reduce<4, true>(thread_local_amax.x, ReduceMax<float>()),
                            math::warp_reduce<4, true>(thread_local_amax.y, ReduceMax<float>())
                        };

                        // Calculate the NVFP4 E4M3 SF (block SF normalized by `1 / a2_scale`)
                        uint32_t sf_bytes;
                        get_nvfp4_e4m3_sf_and_sf_inv<kFastMath>(amax, l2_input_scale_inv, sf_inv_values[i], sf_bytes);

                        // Store SF to `buffer.l2_sf_buffer` as E4M3 (MN-major layout)
                        // Each lane < 4 holds SF for 2 rows (tokens `2 * lane_idx` and `2 * lane_idx + 1`)
                        // NOTES: `k_uint_idx = n_block_idx` since each BLOCK_N tile produces exactly
                        // 64 output elements = 4 SF groups = 1 packed `uint32_t` on L2's K
                        if (lane_idx < 4) {
                            const uint32_t k_uint_idx = n_block_idx, byte_idx = warp_idx_in_wg;
                            const uint32_t mn_stride = kNumSFRingTokens * sizeof(uint32_t);
                            const auto sf_base_ptr = buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
                            // NOTES: consecutive tokens (t, t + 1) are in the same 32-group, so `sf_idx` differs by 4
                            const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M
                                + transform_sf_token_idx(token_base_idx) + (lane_idx * 2) * 4;
                            const auto sf_addr = k_uint_idx * mn_stride + sf_ring_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
                            sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_bytes & 0xffu);
                            sf_base_ptr[sf_addr + 4 * static_cast<uint32_t>(sizeof(uint32_t))] = static_cast<uint8_t>(sf_bytes >> 8);
                        }
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Cast to packed E2M1 and store into shared memory
                    // Thread value layout: lane `t` holds 2 tokens (`2 * (t % 4) + {0, 1}`) at output
                    // channels `t / 4` (k = 0) and `t / 4 + 8` (k = 1) of the warp's 16-channel group.
                    // Adjacent channels live in lanes `t` and `t ^ 4`, so exchange and let the lanes
                    // with even `t / 4` pack both nibbles of each byte.
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const float2 sf_inv = sf_inv_values[i];
                        const float2 scaled_k0 = __fmul2_rn(activation_values[i][0], sf_inv);
                        const float2 scaled_k1 = __fmul2_rn(activation_values[i][1], sf_inv);

                        // Exchange with the adjacent-channel lane
                        const float2 paired_k0 = {
                            __shfl_xor_sync(0xffffffff, scaled_k0.x, 4),
                            __shfl_xor_sync(0xffffffff, scaled_k0.y, 4)
                        };
                        const float2 paired_k1 = {
                            __shfl_xor_sync(0xffffffff, scaled_k1.x, 4),
                            __shfl_xor_sync(0xffffffff, scaled_k1.y, 4)
                        };

                        if ((lane_idx & 4) == 0) {
                            // This lane holds even channels; the partner holds channel + 1
                            const uint32_t token_0 = i * ATOM_M + (lane_idx % 4) * 2;
                            const uint32_t byte_in_row_k0 = warp_idx_in_wg * 8 + (lane_idx >> 3);
                            const uint32_t byte_in_row_k1 = byte_in_row_k0 + 4;
                            const auto smem_base = shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx];

                            // Token `token_0`
                            smem_base[(token_0 + 0) * L1_OUT_BLOCK_N_BYTES + byte_in_row_k0] =
                                static_cast<uint8_t>(cvt_into_e2m1x2(paired_k0.x, scaled_k0.x));
                            smem_base[(token_0 + 0) * L1_OUT_BLOCK_N_BYTES + byte_in_row_k1] =
                                static_cast<uint8_t>(cvt_into_e2m1x2(paired_k1.x, scaled_k1.x));

                            // Token `token_0 + 1`
                            smem_base[(token_0 + 1) * L1_OUT_BLOCK_N_BYTES + byte_in_row_k0] =
                                static_cast<uint8_t>(cvt_into_e2m1x2(paired_k0.y, scaled_k0.y));
                            smem_base[(token_0 + 1) * L1_OUT_BLOCK_N_BYTES + byte_in_row_k1] =
                                static_cast<uint8_t>(cvt_into_e2m1x2(paired_k1.y, scaled_k1.y));
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N_BYTES;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output,
                            shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                            out_n_idx,
                            ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    ptx::red_add_rel(
                        workspace.get_l2_full_count_ptr(ring_block_idx), 1u);

                    // Increment L1 empty count for this physical slot (one per N block)
                    ptx::red_add(
                        workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                }
                __syncwarp();
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if (not task_info.is_shared()) {
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                        ptx::red_add(
                            workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
                    }
                    __syncwarp();
                }

                // Per-expert L2 scale (shared experts carry no quantization scales).
                // Fold in the down-proj input scale `a2_scale`: the intermediate NVFP4
                // requant stored block SFs normalized by `1 / a2_scale`, so the GEMM output
                // must be multiplied by `a2_scale` to recover the true magnitude.
                const bool l2_no_scale = task_info.is_shared();
                const float l2_alpha = (l2_no_scale or l2_alphas == nullptr) ?
                    1.0f : __ldg(l2_alphas + task_info.local_expert_idx);
                const float a2_scale = (l2_no_scale or a2_scales == nullptr) ?
                    1.0f : __ldg(a2_scales + task_info.local_expert_idx);
                const float l2_scale = l2_alpha * a2_scale;

                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    // TODO: check performance
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Apply the L2 per-tensor scale (weight_scale_2 * a2_scale)
                        #pragma unroll
                        for (uint32_t v = 0; v < ATOM_M; ++ v) {
                            const auto scaled = __fmul_rn(*reinterpret_cast<const float*>(&values[v]), l2_scale);
                            values[v] = *reinterpret_cast<const uint32_t*>(&scaled);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr
                        );
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        uint32_t dst_rank_idx, dst_token_idx, dst_topk_idx;
                        float topk_weight = 1.0f;
                        if (task_info.is_shared()) {
                            // Shared output stays local: the extra combine slot beyond top-k
                            dst_rank_idx = sym_buffer.rank_idx;
                            dst_token_idx = pool_m_idx + m_idx_in_block;
                            dst_topk_idx = kSharedCombineSlot;
                        } else {
                            const auto pool_token_idx = pool_m_idx + m_idx_in_block;
                            const auto src_metadata = *workspace.get_token_src_metadata_ptr(pool_token_idx);
                            dst_rank_idx = src_metadata.rank_idx;
                            dst_token_idx = src_metadata.token_idx;
                            dst_topk_idx = src_metadata.topk_idx;
                            topk_weight = *buffer.routed_topk_weights_buffer
                                .get_data_buffer(pool_token_idx).get_base_ptr<float>();
                        }

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Apply the per-token top-k routing weight here (post-L2), not before
                        // the intermediate quant. Shared-expert output carries no routing weight.
                        if (not task_info.is_shared()) {
                            const float2 w2 = {topk_weight, topk_weight};
                            auto* bf = reinterpret_cast<nv_bfloat162*>(&packed);
                            #pragma unroll
                            for (uint32_t q = 0; q < sizeof(float4) / sizeof(nv_bfloat162); ++ q)
                                bf[q] = __float22bfloat162_rn(__fmul2_rn(__bfloat1622float2(bf[q]), w2));
                        }

                        // Write into remote
                        const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // NVLink barrier (grid sync + cross-rank signal + grid sync): ~4 us
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumEpilogueThreads,
                             kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag>(
            workspace, sym_buffer, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        // 1 token, 1 topk latency: ~3 us
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

