                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                sm90_v0_accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf0[l]);
                        }
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                sm90_v0_accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf1[l]);
                        }
                    }
                    if (mask) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));
                        uint4 v0[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                sm90_v0_accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf0[l]);
                        }
                    }

                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y,
                        static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                            output_chunk_byte_offset);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                casted_bf16[l] = __float22bfloat162_rn(
                                    reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(
                                dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                } else {
                    uint32_t mask = cached_mask;
                    const auto move_mask_and_load = [&](const uint32_t& i) {
                        if (mask) {
                            const uint32_t slot_idx = __ffs(mask) - 1;
                            mask ^= 1u << slot_idx;
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                const auto src_ptr = math::advance_ptr<uint8_t>(
                                    combine_token_buffer.get_rank_buffer(slot_idx)
                                                        .get_data_buffer(token_idx).get_base_ptr(),
                                    input_chunk_byte_offset);
                                ptx::tma_load_1d(
                                    combine_load_buffer[i], src_ptr,
                                    combine_load_barriers[i], kRunInputBytes);
                                ptx::mbarrier_arrive_and_set_tx(
                                    combine_load_barriers[i], kRunInputBytes);
                            }
                            __syncwarp();
                            return true;
                        }
                        return false;
                    };

                    bool do_reduce = move_mask_and_load(load_stage_idx);
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (do_reduce) {
                        do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const uint32_t vector_idx = j * 32 + lane_idx;
                            const auto packed = *reinterpret_cast<const uint4*>(
                                combine_load_buffer[load_stage_idx] +
                                vector_idx * kInputVectorBytes);
                            const auto bf16_values =
                                reinterpret_cast<const nv_bfloat162*>(&packed);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                sm90_v0_accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf16_values[l]);
                        }
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                    }

                    #pragma unroll
                    for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(
                                reduced[j * kNumBF16PairsPerVector + l]);

                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                       casted.x, casted.y, casted.z, casted.w);
                    }
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        ptx::tma_store_1d(
                            math::advance_ptr(
                                y,
                                static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                                    output_chunk_byte_offset),
                            combine_store_buffer, kRunOutputBytes);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
        };

        if constexpr (kSmemStreamCombineActive) {
            // Already reduced above: mid-kernel sweep + whole-CTA leftover pass.
        } else if constexpr (kCombineSyncChunkActive) {
            // Chunked Dedup Combine Sync: stream Combine Reduce per G-token chunk
            // as soon as all contributing ranks have sent their deduplicated rows,
            // overlapping directly with tail Scatter with zero global barrier!
            // The per-chunk (token, sub-chunk) work partition is shared with the
            // WEAVE_REDUCE_WARPS streaming Reduce warps (see stream_reduce_token_range).
            // Tier-3 gate: when CTA-0 disables the dedicated Reduce lanes, the
            // epilogue warps cover every item with the epi-only stride.
            const uint32_t my_warp_gid = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
            if constexpr (kAllWarpHead)
                (void)await_policy_epoch();
            const uint32_t stream_stride = weave::stream_reduce_stride(
                weave_control, kTotalStreamWarps, kNumSMs * kNumEpilogueWarps);
            const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
            bool prof_started = false;

            for (uint32_t c_base = 0u; c_base < num_chunks; c_base += 64u) {
                const uint32_t n_batch = cute::min(64u, num_chunks - c_base);
                uint64_t pending = (n_batch == 64u) ? ~0ull : ((1ull << n_batch) - 1ull);
                while (pending != 0ull) {
                    bool progressed = false;
                    uint64_t scan = pending;
                    while (scan != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan)) - 1);
                        scan &= (scan - 1ull);
                        const uint32_t c = c_base + bit;
                        uint32_t is_ready = 0u;
                        if (lane_idx == 0u) {
                            uint32_t cur = 0u;
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                         : "=r"(cur)
                                         : "l"(workspace.get_combine_chunk_ready_ptr(c))
                                         : "memory");
                            const uint32_t tgt = *workspace.get_combine_chunk_target_ptr(c);
                            is_ready = (cur >= tgt) ? 1u : 0u;
                        }
                        is_ready = __shfl_sync(0xffffffffu, is_ready, 0);
                        if (is_ready) {
                            if (not prof_started) {
                                prof_started = true;
                                SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(
                                    MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
                            }
                            pending &= ~(1ull << bit);
                            progressed = true;
                            const uint32_t tok_lo = c * kCombineSyncChunk;
                            const uint32_t tok_hi = cute::min(tok_lo + kCombineSyncChunk, num_tokens);
                            stream_reduce_token_range(my_warp_gid, tok_lo, tok_hi, stream_stride);
                        }
                    }
                    if (not progressed) {
                        __nanosleep(200);
                    }
                }
            }
            if (not prof_started) {
                SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(
                    MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            }
        } else if constexpr (kWeaveSm90AllIdleCombActive) {
            // The NVLink before-combine barrier + dispatch sync above already
            // ordered every peer scatter; rendezvous with the frontend warps
            // so the whole CTA reduces with one shared work partition.
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_all_idle_reg_combine(
                sm_idx * kAllCombWarpsPerSM + kNumDispatchWarps + kNumMMANonEpilogueWarps + epilogue_warp_idx,
                kNumSMs * kAllCombWarpsPerSM);
        } else if constexpr (kWeaveSm90FastComb or kEarlyStreamReduceActive) {
            constexpr uint32_t kTotalEpiWarps = kNumSMs * kNumEpilogueWarps;
            constexpr uint32_t kFineChunks = kHidden / 256u;
            if constexpr (kWeaveSm90RegComb) {
                constexpr uint32_t kHalfFineCand =
                    ((kHidden / 256u) % 2u == 0u) ? (kHidden / 512u) : kFineChunks;
                constexpr uint32_t kDualVecChunks =
                    (kHalfFineCand >= kNumChunks) ? kHalfFineCand : kFineChunks;
                if (num_tokens * kFineChunks <= kTotalEpiWarps) {
                    run_flattened_combine.template operator()<kFineChunks>();
                } else if (kWeaveSm90RegCombMode >= 2 or num_tokens * 2u <= kTotalEpiWarps) {
                    run_flattened_combine.template operator()<kDualVecChunks>();
                } else {
                    run_flattened_combine.template operator()<kNumChunks>();
                }
            } else {
                constexpr uint32_t kMedCandidate =
                    ((kHidden / 256u) % 4u == 0u) ? 4u : (((kHidden / 256u) % 2u == 0u) ? 2u : 1u);
                constexpr uint32_t kMedChunks = kMedCandidate > kNumChunks ? kMedCandidate : kNumChunks;

                if (num_tokens * kMedChunks <= kTotalEpiWarps / 2u) {
                    run_flattened_combine.template operator()<kFineChunks>();
                } else if (num_tokens * kNumChunks < kTotalEpiWarps) {
                    run_flattened_combine.template operator()<kMedChunks>();
                } else {
                    run_flattened_combine.template operator()<kNumChunks>();
                }
            }
        } else {
            for (uint32_t token_idx = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
                 token_idx < num_tokens;
                 token_idx += kNumSMs * kNumEpilogueWarps) {
                const uint32_t total_mask = compute_token_combine_mask(token_idx);

                for (uint32_t chunk = 0; chunk < kNumChunks; ++ chunk) {
                    const uint32_t input_chunk_byte_offset = chunk * kInputChunkBytes;
                    const uint32_t output_chunk_byte_offset = chunk * kOutputChunkBytes;

                    uint32_t mask = total_mask;
                    const auto move_mask_and_load = [&](const uint32_t& i) {
                        if (mask) {
                            const uint32_t slot_idx = __ffs(mask) - 1;
                            mask ^= 1 << slot_idx;
                            __syncwarp();
                            if (cute::elect_one_sync()) {
                                const auto src_ptr = math::advance_ptr<uint8_t>(
                                    combine_token_buffer.get_rank_buffer(slot_idx)
                                                        .get_data_buffer(token_idx).get_base_ptr(),
                                    input_chunk_byte_offset);
                                ptx::tma_load_1d(
                                    combine_load_buffer[i], src_ptr,
                                    combine_load_barriers[i], kInputChunkBytes);
                                ptx::mbarrier_arrive_and_set_tx(
                                    combine_load_barriers[i], kInputChunkBytes);
                            }
                            __syncwarp();
                            return true;
                        }
                        return false;
                    };

                    bool do_reduce = move_mask_and_load(load_stage_idx);

                    float2 reduced[kNumVectorsPerLane * kNumBF16PairsPerVector] = {};
                    while (do_reduce) {
                        do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumVectorsPerLane; ++ j) {
                            const uint32_t vector_idx = j * 32 + lane_idx;
                            const auto packed = *reinterpret_cast<const uint4*>(
                                combine_load_buffer[load_stage_idx] +
                                vector_idx * kInputVectorBytes);
                            const auto bf16_values =
                                reinterpret_cast<const nv_bfloat162*>(&packed);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                sm90_v0_accumulate(
                                    reduced[j * kNumBF16PairsPerVector + l],
                                    bf16_values[l]);
                        }
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                    }

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumVectorsPerLane; ++ j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(
                                reduced[j * kNumBF16PairsPerVector + l]);

                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                       casted.x, casted.y, casted.z, casted.w);
                    }
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        ptx::tma_store_1d(
                            math::advance_ptr(
                                y,
                                static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes +
                                    output_chunk_byte_offset),
                            combine_store_buffer, kOutputChunkBytes);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
        }
        SM90_MOE_PROF_COMBINE_END_AND_CLOSE(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        if constexpr (kCombineSyncChunkActive) {
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        }
    }
    } // end kRoleMode == 0/2/3
