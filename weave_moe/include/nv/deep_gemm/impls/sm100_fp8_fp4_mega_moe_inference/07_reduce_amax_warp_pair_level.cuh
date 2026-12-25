                            // Clamp
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                bf16_up = ptx::clamp_bf16x2_no_nan(bf16_up, {kActivationClamp, kActivationClamp});
                            }

                            // SwiGLU
                            auto gate = ptx::cvt_bf16x2_to_fp32x2(bf16_gate);
                            const auto neg_gate_exp = kFastMath ?
                                math::fast_exp_ftz(make_float2(-gate.x, -gate.y)) :
                                make_float2(expf(-gate.x), expf(-gate.y));
                            const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                            if constexpr (kFastMath) {
                                gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                            } else {
                                gate = {gate.x / denom.x, gate.y / denom.y};
                            }
                            const auto up = ptx::cvt_bf16x2_to_fp32x2(bf16_up);
                            activation_values[i][k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level)
                        amax_values[i].x = math::warp_reduce<4, true>(
                            thread_local_amax.x, math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            thread_local_amax.y, math::ReduceMax<float>());

                        // Reduce amax (warp-pair-level)
                        if (lane_idx < 4)
                            shared_storage.reduction.amax[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `shared_storage.reduction.amax`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Cast to FP8 E4M3 and store into shared memory
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Reduce amax (warp-pair-level)
                        const float2 wp_amax =
                            shared_storage.reduction.amax[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                        amax_values[i].x = fmaxf(amax_values[i].x, wp_amax.x);
                        amax_values[i].y = fmaxf(amax_values[i].y, wp_amax.y);

                        // Calculate SF
                        const uint2 sf_exp = {math::get_ue8m0_sf_exp(amax_values[i].x),
                                              math::get_ue8m0_sf_exp(amax_values[i].y)};
                        const float2 sf_inv = {math::get_ue8m0_sf_inv<float>(sf_exp.x),
                                               math::get_ue8m0_sf_inv<float>(sf_exp.y)};

                        // Cast
                        const float2 upper = __fmul2_rn(activation_values[i][0], sf_inv);
                        const float2 lower = __fmul2_rn(activation_values[i][1], sf_inv);
                        const auto fp8x4_values = __nv_fp8x4_e4m3(make_float4(upper.x, upper.y, lower.x, lower.y));

                        // STSM
                        uint32_t row = lane_idx;
                        uint32_t col = warp_idx_in_wg;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1.data[epilogue_wg_idx][tma_stage_idx])
                            + i * ATOM_M * L1_OUT_BLOCK_N
                            + row * L1_OUT_BLOCK_N
                            // Use 64B swizzle for SwiGLU, so divided by 2
                            + (col ^ (row / 2)) * kNumBankGroupBytes;
                        ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);

                        // Pack SF beside the L1 payload; the following WG barrier orders the reads.
                        if (warp_idx_in_wg % 2 == 0 and lane_idx < 4) {
                            const auto sf_ptr = reinterpret_cast<uint8_t*>(
                                &shared_storage.smem_d.l1.packed_sf[epilogue_wg_idx][i * ATOM_M + lane_idx * 2]) + warp_idx_in_wg / 2;
                            sf_ptr[0] = static_cast<uint8_t>(sf_exp.x);
                            sf_ptr[2] = static_cast<uint8_t>(sf_exp.y);
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    if (warp_idx_in_wg == 0) {
                        // Store the FP8 payload with TMA
                        if (cute::elect_one_sync()) {
                            uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                            const auto tensor_map_l1_output_ptr = task_info.is_shared() ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(
                                tensor_map_l1_output_ptr,
                                shared_storage.smem_d.l1.data[epilogue_wg_idx][tma_stage_idx],
                                out_n_idx,
                                m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                    } else if (warp_idx_in_wg == 1) {
                        // Store the packed SFs
                        const auto sf_ptr = task_info.is_shared() ?
                            buffer.shared_l2_sf_buffer.get_base_ptr<uint16_t>() : buffer.l2_sf_buffer.get_base_ptr<uint16_t>();
                        const uint64_t sf_stride = task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens;
                        for (uint32_t row_idx = lane_idx; row_idx < STORE_BLOCK_M; row_idx += 32) {
                            const uint32_t token_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_idx;
                            const auto sf_token_idx = block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(token_idx);
                            sf_ptr[(n_block_idx / 2 * sf_stride + sf_token_idx) * 2 + n_block_idx % 2] =
                                shared_storage.smem_d.l1.packed_sf[epilogue_wg_idx][row_idx];
                        }
                    }
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        ptx::red_add_rel(
                            workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    } else {
                        L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

                        // Increment L1 empty count for this physical slot (one per N block)
                        ptx::red_add(
                            workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                    }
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

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M_L2; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 >= valid_m) {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Read the source metadata of this warp's rows before the TMEM loads to overlap the latency
                    layout::inference::TokenSrcMetadata cached_src_metadata[kNumAtomsPerStoreL2];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStoreL2; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            cached_src_metadata[j] = task_info.is_shared() ?
                                layout::inference::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk) :
                                *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStoreL2; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M +
                            s * STORE_BLOCK_M_L2 + i * ATOM_M;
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
                        if (s == WG_BLOCK_M / STORE_BLOCK_M_L2 - 1 and i == STORE_BLOCK_M_L2 / ATOM_M - 1) {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M_L2 * kSwizzleCDMode +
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
                    for (uint32_t j = 0; j < kNumAtomsPerStoreL2; ++ j) {
                        const uint32_t row_in_store = j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M_L2 * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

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

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the reduction storage
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);
        constexpr uint32_t kNumMaxRegistersForBuffer = (kIs20Warp or kNumEpilogueRegisters < 160u) ? 64u : 128u;

        // 2 load stages per warp + shared FP32 RMSNorm weights (output written directly via coalesced global stores)
        constexpr uint32_t kNumRMSWeightsSmemBytes = kWithRMSNorm ? kHidden * sizeof(float) : 0;
        constexpr uint32_t kNumChunks =
            (2 * kNumEpilogueWarps * kNumHiddenBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes and
             kHidden <= 32 * kNumMaxRegistersForBuffer) ? 1u :
            ((not kWithRMSNorm) and kIs20Warp and (kHidden > 64 * kNumMaxRegistersForBuffer) and (kHidden % 1024u == 0u)) ? 4u : 2u;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");
        DG_STATIC_ASSERT(2 * kNumEpilogueWarps * kNumChunkBytes + kNumRMSWeightsSmemBytes <= kNumReusableSmemBytes,
                         "Combine buffers exceed reusable shared memory");

        // Per-warp 2-stage load buffers, followed by shared FP32 RMSNorm weights
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto smem_rms_weights = math::advance_ptr<float>(
            smem_buffer, kNumEpilogueWarps * 2 * kNumChunkBytes);
        uint32_t rms_stage_idx = 0;

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");

        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::red_add_rel_sys(sym_buffer.map(workspace.get_combine_ready_count_ptr(sym_buffer.rank_idx), epilogue_thread_idx), uint64_t(1));

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Cache RMSNorm weights once as FP32 in shared memory for all epilogue warps
        if constexpr (kWithRMSNorm) {
            for (uint32_t i = epilogue_thread_idx; i < kHidden; i += kNumEpilogueThreads)
                smem_rms_weights[i] = static_cast<float>(rms_weights[i]);
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        }

        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        // RMSNorm keeps a token's chunks in adjacent warps of the same CTA
        constexpr uint32_t kNumWarpsPerCombineGroup = kWithRMSNorm ? kNumChunks : 1;
        constexpr uint32_t kNumCombineStride = kNumSMs * kNumEpilogueWarps;
        DG_STATIC_ASSERT(kNumCombineStride % kNumChunks == 0, "Combine stride must preserve chunk index");
        const uint32_t combine_group_idx = epilogue_warp_idx / kNumWarpsPerCombineGroup * kNumSMs + sm_idx;
        const uint32_t first_token_chunk_idx = combine_group_idx * kNumWarpsPerCombineGroup +
                                               epilogue_warp_idx % kNumWarpsPerCombineGroup;
        const uint32_t chunk_idx = first_token_chunk_idx % kNumChunks;
        const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

        // Order local shared-expert generic stores before async TMA loads if shared experts are active
        if constexpr (kNumSharedExperts > 0)
            ptx::fence_async_global();

        using ready_mask_t = cute::conditional_t<(kNumRanks <= 32u), uint32_t, uint64_t>;
        // Per-slot wait keeps peer pointers live across the combine accumulators; use eager cached wait
        // when epilogue register headroom is tight (e.g. 128-reg accumulators with <=168 epilogue regs).
        constexpr bool kWaitPerSlot = (kNumUint4PerLane * 8u + 48u <= kNumEpilogueRegisters) and not kHasShared;
        ready_mask_t known_ready_ranks = 0;
        for (uint32_t token_chunk_idx = first_token_chunk_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumCombineStride) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Cache already-ready peer ranks across token chunks and wait per-slot when register budget allows
            // (sgl-project/DeepGEMM #147 75cfbcd + #160 a96d065).
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const uint32_t peer_rank = is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0u;
            const ready_mask_t peer_rank_bit = (kWaitPerSlot and kNumRanks <= 64 and is_routed) ? (ready_mask_t(1) << peer_rank) : ready_mask_t(0);
            const auto peer_ready_ptr = workspace.get_combine_ready_count_ptr(peer_rank);
            // Without per-slot wait the mask is never updated, so keep is_lane_ready independent of it
            // (lets the compiler drop the cross-chunk caching machinery on tight epilogue budgets).
            bool is_lane_ready = not is_routed or (kWaitPerSlot and ((known_ready_ranks & peer_rank_bit) != 0));
            const auto record_ready_ranks = [&]() {
                if constexpr (kWaitPerSlot) {
                    if constexpr (kNumRanks <= 32) {
                        known_ready_ranks |= __reduce_or_sync(
                            0xffffffff, is_lane_ready ? static_cast<uint32_t>(peer_rank_bit) : 0u);
                    } else if constexpr (kNumRanks <= 64) {
                        const uint64_t ready_bit = is_lane_ready ? static_cast<uint64_t>(peer_rank_bit) : 0ull;
                        known_ready_ranks |=
                            static_cast<uint64_t>(__reduce_or_sync(0xffffffff, static_cast<uint32_t>(ready_bit))) |
                            (static_cast<uint64_t>(__reduce_or_sync(0xffffffff, static_cast<uint32_t>(ready_bit >> 32))) << 32);
                    }
                }
            };
            const auto wait_slot_ready = [&](const uint32_t& slot_idx) {
                if constexpr (kWaitPerSlot) {
                    if ((__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx) & 1u)
                        return;
                    comm::wait_until([&]() {
                        if (not is_lane_ready)
                            is_lane_ready = ptx::ld_acq_sys(peer_ready_ptr) == 0;
                        return (__ballot_sync(0xffffffff, is_lane_ready) >> slot_idx & 1u) != 0;
                    }, [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
                    ptx::fence_async_global();
                    record_ready_ranks();
                }
            };
            if constexpr (not kWaitPerSlot) {
                if (not __all_sync(0xffffffff, is_lane_ready)) {
                    comm::wait_until([&]() {
                        if (not is_lane_ready)
                            is_lane_ready = ptx::ld_acq_sys(peer_ready_ptr) == 0;
                        return __all_sync(0xffffffff, is_lane_ready);
                    }, [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
                    ptx::fence_async_global();
                }
            }

            // Move mask and load
            uint32_t mask = total_mask;
            const auto move_mask_and_load = [&](const uint32_t& i) {
                if (mask) {
                    // Shared slot goes first, then routed slots in top-k order
                    const uint32_t slot_idx = (mask >> kNumTopk) ? kNumTopk : __ffs(mask) - 1;
                    mask ^= 1 << slot_idx;
                    if constexpr (kWaitPerSlot)
                        wait_slot_ready(slot_idx);

