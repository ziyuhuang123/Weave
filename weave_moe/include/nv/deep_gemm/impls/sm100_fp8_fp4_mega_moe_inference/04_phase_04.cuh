        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t phys_expert_idx = 0;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;
        uint32_t expert_block_m = 0;

        // A batch pulls one whole token per lane, unless a token is wider than one pull: then a batch is one token
        constexpr uint32_t kNumGlobalWarps = kActiveDispatchSMs * kNumDispatchWarps;
        constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
        constexpr uint32_t kNumSFUint32 = kHidden / 128;
        constexpr uint32_t kNumSFIters = math::constexpr_ceil_div(kNumPullTokens * kNumSFUint32, 32u);
        constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
        DG_STATIC_ASSERT(0 < kNumPullTokens and kNumPullTokens <= 32, "Invalid pull tokens");
        DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");
        DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
        DG_STATIC_ASSERT(kNumChunks == 1 or kNumPullTokens == 1, "A multi-token batch requires one chunk");

        // One batched lane owns one token: remote rank, saved source index, pool token and M-block tail flag
        uint32_t stored_rank_idx = 0, stored_pool_token_idx = 0;
        uint32_t stored_src_token_topk_idx = 0;
        bool stored_is_last_token_in_block = false;

        // Single-token values are uniform; wider batches broadcast from their owner lanes.
        const auto get_stored_value = [&](const auto& value, const uint32_t pull_token_idx) {
            return kNumPullTokens == 1 ? value : ptx::exchange(value, pull_token_idx);
        };
        const auto wait_ring_slot = [&](const uint32_t pool_token_idx) {
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;
            const uint32_t target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(pool_block_idx % kNumRingBlocks);
                while (ptx::ld_acq(empty_ptr) < target)
                    spin_backoff();
                return true;
            }
            return false;
        };
        // WEAVE_DEDUP_MODE: per-warp direct-mapped cache of the source tokens this warp already
        // pulled. A hit copies payload/SF from the local ring slot instead of crossing the
        // interconnect again; the per-topk weight is still read from the source rank because it
        // differs per expert hit. Only single-token TMA pulls are deduplicated (the host gates this).
        constexpr uint32_t kDedupEntries = 4u;
        uint32_t dedup_key[kDedupMode != 0u ? kDedupEntries : 1u] = {};
        uint32_t dedup_pool[kDedupMode != 0u ? kDedupEntries : 1u] = {};

        const auto batched_pull = [&]() {
            const uint32_t num_current_pull_tokens = kNumPullTokens == 1 ? 1u : num_pull_tokens;
            const uint32_t src_token_topk_idx = stored_src_token_topk_idx;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;
            // A cached slot is reusable only while it has not been overwritten by a later ring
            // generation, and only after this warp's own earlier pull of it has drained.
            uint32_t dedup_pool_idx = ~0u;
            if constexpr (kDedupMode != 0u and kNumPullTokens == 1u) {
                const uint32_t key = ((stored_rank_idx << 24) | src_token_idx) + 1u;
                const uint32_t idx = src_token_idx & (kDedupEntries - 1u);
                if (dedup_key[idx] == key and dedup_pool[idx] < stored_pool_token_idx and
                    dedup_pool[idx] / kNumRingTokens == stored_pool_token_idx / kNumRingTokens)
                    dedup_pool_idx = dedup_pool[idx];
            }
            const auto src_base_ptr = dedup_pool_idx != ~0u
                ? buffer.l1_token_buffer.get_data_buffer(dedup_pool_idx % kNumRingTokens).get_base_ptr()
                : sym_buffer.map(
                    buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), stored_rank_idx);
            // SF word source for a dedup hit: the local ring's SF page of the cached slot.
            const uint32_t dedup_sf_ring_token_idx = dedup_pool_idx != ~0u
                ? ((dedup_pool_idx / BLOCK_M) % kNumRingBlocks) * SF_BLOCK_M +
                  transform_sf_token_idx_in_block(dedup_pool_idx % BLOCK_M)
                : 0u;
            // Order the earlier pull's async stores before this TMA re-read of the same ring slot.
            if (dedup_pool_idx != ~0u)
                ptx::fence_async_global();

            if constexpr (kRegPullBytes > 0u) {
                // Zero-SMEM Register-Direct Pull: 32-lane coalesced ld.global.nc.L2::256B.v4.u32 -> st.global.cg.v4.u32
                constexpr uint32_t kVecPerRegChunk = kRegPullBytes / (32u * sizeof(uint4));
                constexpr uint32_t kNumRegChunks = kHidden / kRegPullBytes;
                constexpr uint32_t kSFPerLane = math::constexpr_ceil_div(kNumSFUint32, 32u);
                DG_STATIC_ASSERT(kRegPullBytes % (32u * sizeof(uint4)) == 0u, "Invalid reg pull chunk bytes");
                DG_STATIC_ASSERT(kHidden % kRegPullBytes == 0u, "kRegPullBytes must divide kHidden");
                DG_STATIC_ASSERT(kNumPullTokens == 1u, "Register-direct pull requires kNumPullTokens == 1");

                // Order generic stores after the previous wave's TMA reads on ring wrap (#174 / #135)
                if (wait_ring_slot(stored_pool_token_idx))
                    ptx::fence_async_global();

                const auto* src_u4 = reinterpret_cast<const uint4*>(src_base_ptr);
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                auto* dst_u4 = reinterpret_cast<uint4*>(dst_base_ptr);

                uint4 regs[kVecPerRegChunk];
                #pragma unroll 1
                for (uint32_t c = 0; c + 1u < kNumRegChunks; ++ c) {
                    const uint32_t chunk_u4 = c * (kRegPullBytes / sizeof(uint4));
                    #pragma unroll
                    for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                        asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                                     : "=r"(regs[v].x), "=r"(regs[v].y), "=r"(regs[v].z), "=r"(regs[v].w)
                                     : "l"(src_u4 + chunk_u4 + v * 32u + lane_idx));
                    }
                    #pragma unroll
                    for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                        asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(dst_u4 + chunk_u4 + v * 32u + lane_idx),
                                        "r"(regs[v].x), "r"(regs[v].y), "r"(regs[v].z), "r"(regs[v].w)
                                     : "memory");
                    }
                }

                // Overlap last payload chunk with remote SF and weight loads to collapse NVLink RTTs
                constexpr uint32_t kLastChunkU4 = (kNumRegChunks - 1u) * (kRegPullBytes / sizeof(uint4));
                #pragma unroll
                for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(regs[v].x), "=r"(regs[v].y), "=r"(regs[v].z), "=r"(regs[v].w)
                                 : "l"(src_u4 + kLastChunkU4 + v * 32u + lane_idx));
                }

                const auto remote_sf_ptr = sym_buffer.map(
                    buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(), stored_rank_idx);
                uint32_t sf_regs[kSFPerLane] = {};
                #pragma unroll
                for (uint32_t i = 0; i < kSFPerLane; ++ i) {
                    const uint32_t j = i * 32u + lane_idx;
                    if (j < kNumSFUint32) {
                        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(sf_regs[i]) : "l"(remote_sf_ptr + j));
                    }
                }

                float remote_weight = 0.0f;
                if (lane_idx == 0u) {
                    const auto* remote_w_ptr = sym_buffer.map(
                        buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, stored_rank_idx);
                    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(remote_weight) : "l"(remote_w_ptr));
                }

                #pragma unroll
                for (uint32_t v = 0; v < kVecPerRegChunk; ++ v) {
                    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(dst_u4 + kLastChunkU4 + v * 32u + lane_idx),
                                    "r"(regs[v].x), "r"(regs[v].y), "r"(regs[v].z), "r"(regs[v].w)
                                 : "memory");
                }

                const uint32_t ring_block_idx = (stored_pool_token_idx / BLOCK_M) % kNumRingBlocks;
                const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx_in_block(stored_pool_token_idx % BLOCK_M);
                #pragma unroll
                for (uint32_t i = 0; i < kSFPerLane; ++ i) {
                    const uint32_t j = i * 32u + lane_idx;
                    if (j < kNumSFUint32)
                        __stcg(local_sf_ptr + static_cast<uint64_t>(j) * kNumSFRingTokens + sf_ring_token_idx, sf_regs[i]);
                }

                if (lane_idx == 0u) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = remote_weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                }
                // Order each lane's generic token & SF stores before the TMA async proxy reads in consumer CTAs
                ptx::fence_async_global();
                __syncwarp();
                if (cute::elect_one_sync()) {
                    ptx::red_add_rel(workspace.get_l1_full_count_ptr(ring_block_idx),
                        stored_is_last_token_in_block ? BLOCK_M - (stored_pool_token_idx % BLOCK_M) : 1u);
                }
                __syncwarp();
                num_pull_tokens = 0;
                return;
            } else {

            // Match the original single-token ring wait before issuing its chunks.
            if constexpr (kNumPullTokens == 1)
                wait_ring_slot(stored_pool_token_idx);
            const auto issue_pull = [&](const uint32_t chunk_idx, const uint32_t pull_token_idx, void* src_ptr) {
                ptx::tma_load_1d(
                    pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(),
                    math::advance_ptr(src_ptr, chunk_idx * kNumBytesPerPull), pull_mbarrier, kNumBytesPerPull);
            };

            // With the chunk chain (kPullChain == 1) every chunk of the token is in flight at once
            // (one SMEM slot per chunk): one load round trip and one store drain per token instead of
            // kNumChunks serialized load -> store round trips. The token weight and SF words are
            // issued before the payload so their latency hides under it.
            constexpr bool kPullChainParallel = (kNumPullTokens == 1u and kPullChain == 1u);
            float weight = 0.0f;
            uint32_t pulled_sf[kNumSFIters];
            if constexpr (kPullChainParallel) {
                const auto remote_sf_ptr = sym_buffer.map(
                    buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(), stored_rank_idx);
                const auto remote_weight_ptr = sym_buffer.map(
                    buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, stored_rank_idx);
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    const uint32_t sf_col_idx = sf_batch_idx * 32 + lane_idx;
                    pulled_sf[sf_batch_idx] = 0u;
                    if (sf_col_idx < kNumSFUint32) {
                        const uint32_t* sf_addr = dedup_pool_idx != ~0u
                            ? local_sf_ptr + static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + dedup_sf_ring_token_idx
                            : remote_sf_ptr + sf_col_idx;
                        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(pulled_sf[sf_batch_idx]) : "l"(sf_addr));
                    }
                }
                asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(weight) : "l"(remote_weight_ptr));

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t chunk_idx = 0; chunk_idx < kNumChunks; ++ chunk_idx)
                        issue_pull(chunk_idx, chunk_idx, src_base_ptr);
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumChunks * kNumBytesPerPull);
                    uint32_t payload_phase = pull_mbarrier_phase;
                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, payload_phase);
                    const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                    #pragma unroll
                    for (uint32_t chunk_idx = 0; chunk_idx < kNumChunks; ++ chunk_idx) {
                        ptx::tma_store_1d(
                            math::advance_ptr(dst_base_ptr, chunk_idx * kNumBytesPerPull),
                            pull_buffer.get_data_buffer(chunk_idx).get_base_ptr(), kNumBytesPerPull);
                    }
                    cute::tma_store_arrive();
                }
            } else if constexpr (kNumPullTokens == 1) {
                // Original serialized chain: one SMEM slot, so each chunk waits for the previous store.
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t chunk_idx = 0; chunk_idx < kNumChunks; ++ chunk_idx) {
                        issue_pull(chunk_idx, 0, src_base_ptr);
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                        if (chunk_idx + 1 < kNumChunks) {
                            uint32_t chunk_phase = pull_mbarrier_phase ^ (chunk_idx & 1u);
                            ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, chunk_phase);
                            ptx::tma_store_1d(math::advance_ptr(dst_base_ptr, chunk_idx * kNumBytesPerPull),
                                              pull_buffer.get_data_buffer(0).get_base_ptr(), kNumBytesPerPull);
                            cute::tma_store_arrive();
                            ptx::tma_store_wait<0>();
                        }
                    }
                }
            } else {
                // Broadcast one address, then issue TMA from the elected thread.
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto src_ptr = ptx::exchange(src_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        if (pull_token_idx < num_current_pull_tokens)
                            issue_pull(0, pull_token_idx, src_ptr);
                    }
                    __syncwarp();
                }
                if (cute::elect_one_sync())
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, num_current_pull_tokens * kNumBytesPerPull);
            }
            __syncwarp();

            if constexpr (kNumPullTokens > 1) {
                if (lane_idx < num_current_pull_tokens)
                    wait_ring_slot(stored_pool_token_idx);
                __syncwarp();
            }

            // Weight read for the paths that did not issue it before the payload chain.
            if constexpr (not kPullChainParallel) {
                if (kNumPullTokens == 1 or lane_idx < num_current_pull_tokens)
                    weight = *sym_buffer.map(
                        buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, stored_rank_idx);
            }

            // Issue all remote SF loads before local __stcg stores so multi-iteration SFs share one NVLink RTT
            // with the weight load and TMA pull (sgl-project/DeepGEMM #163 5121415, #160 a96d065, #179 6697ec1).
            if constexpr (kNumPullTokens == 1) {
                if constexpr (not kPullChainParallel) {
                    const auto remote_sf_ptr = sym_buffer.map(
                        buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(), stored_rank_idx);
                    #pragma unroll
                    for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                        const uint32_t sf_col_idx = sf_batch_idx * 32 + lane_idx;
                        const uint32_t* sf_addr = dedup_pool_idx != ~0u
                            ? local_sf_ptr + static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + dedup_sf_ring_token_idx
                            : remote_sf_ptr + sf_col_idx;
                        pulled_sf[sf_batch_idx] = sf_col_idx < kNumSFUint32 ? *sf_addr : 0u;
                    }
                }
                const uint32_t ring_block_idx = (stored_pool_token_idx / BLOCK_M) % kNumRingBlocks;
                const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                    transform_sf_token_idx_in_block(stored_pool_token_idx % BLOCK_M);
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    const uint32_t sf_col_idx = sf_batch_idx * 32 + lane_idx;
                    if (sf_col_idx < kNumSFUint32)
                        __stcg(local_sf_ptr + static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + sf_ring_token_idx, pulled_sf[sf_batch_idx]);
                }
            } else {
                uint32_t pulled_sf[kNumSFIters];
                uint64_t sf_dst_idx[kNumSFIters];
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    const uint32_t sf_idx = sf_batch_idx * 32 + lane_idx;
                    const uint32_t pull_token_idx = cute::min(sf_idx / kNumSFUint32, kNumPullTokens - 1);
                    const uint32_t sf_col_idx = sf_idx % kNumSFUint32;
                    const uint32_t rank_idx = get_stored_value(stored_rank_idx, pull_token_idx);
                    const uint32_t token_idx = get_stored_value(src_token_idx, pull_token_idx);
                    const uint32_t pool_token_idx = get_stored_value(stored_pool_token_idx, pull_token_idx);
                    pulled_sf[sf_batch_idx] = 0u;
                    sf_dst_idx[sf_batch_idx] = ~0ull;
                    if (sf_idx < num_current_pull_tokens * kNumSFUint32) {
                        const auto remote_sf_ptr = sym_buffer.map(
                            buffer.input_sf_buffer.get_data_buffer(token_idx).get_base_ptr<uint32_t>(), rank_idx);
                        const uint32_t ring_block_idx = (pool_token_idx / BLOCK_M) % kNumRingBlocks;
                        const uint32_t sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                            transform_sf_token_idx_in_block(pool_token_idx % BLOCK_M);
                        pulled_sf[sf_batch_idx] = remote_sf_ptr[sf_col_idx];
                        sf_dst_idx[sf_batch_idx] = static_cast<uint64_t>(sf_col_idx) * kNumSFRingTokens + sf_ring_token_idx;
                    }
                }
                #pragma unroll
                for (uint32_t sf_batch_idx = 0; sf_batch_idx < kNumSFIters; ++ sf_batch_idx) {
                    if (sf_dst_idx[sf_batch_idx] != ~0ull)
                        __stcg(local_sf_ptr + sf_dst_idx[sf_batch_idx], pulled_sf[sf_batch_idx]);
                }
            }
            __syncwarp();

            // Keep single-token metadata in the same elected block as its payload stores (the parallel
            // chain issued all of them above; the serialized chain finishes its last chunk here).
            if constexpr (kNumPullTokens == 1) {
                if (cute::elect_one_sync()) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                    if constexpr (not kPullChainParallel) {
                        uint32_t last_phase = pull_mbarrier_phase ^ ((kNumChunks - 1u) & 1u);
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, last_phase);
                        ptx::tma_store_1d(
                            math::advance_ptr(buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr(),
                                              (kNumChunks - 1u) * kNumBytesPerPull),
                            pull_buffer.get_data_buffer(0).get_base_ptr(), kNumBytesPerPull);
                        cute::tma_store_arrive();
                    }
                }
            } else {
                if (lane_idx < num_current_pull_tokens) {
                    *buffer.l1_topk_weights_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).template get_base_ptr<float>() = weight;
                    *workspace.get_token_src_metadata_ptr(stored_pool_token_idx) =
                        layout::inference::TokenSrcMetadata(stored_rank_idx, src_token_idx, src_topk_idx);
                }
                __syncwarp();
                const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(stored_pool_token_idx % kNumRingTokens).get_base_ptr();
                #pragma unroll
                for (uint32_t pull_token_idx = 0; pull_token_idx < kNumPullTokens; ++ pull_token_idx) {
                    const auto dst_ptr = ptx::exchange(dst_base_ptr, pull_token_idx);
                    if (cute::elect_one_sync()) {
                        uint32_t batch_phase = pull_mbarrier_phase;
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, batch_phase);
                        if (pull_token_idx < num_current_pull_tokens) {
                            ptx::tma_store_1d(dst_ptr,
                                pull_buffer.get_data_buffer(pull_token_idx).get_base_ptr(), kNumBytesPerPull);
                        }
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }
            }
            // Drain every elected issuer before publishing readiness.
            ptx::tma_store_wait<0>();
            __syncwarp();
            if (kNumPullTokens == 1 ? cute::elect_one_sync() : lane_idx < num_current_pull_tokens) {
                // The last valid token also accounts for the block's padding
                ptx::red_add_rel(workspace.get_l1_full_count_ptr((stored_pool_token_idx / BLOCK_M) % kNumRingBlocks),
                    stored_is_last_token_in_block ? BLOCK_M - (stored_pool_token_idx % BLOCK_M) : 1u);
            }
            __syncwarp();
            // Remember this source token for the warp's later expert hits (payload + SF are drained
            // and published above, so a later local copy reads complete data).
            if constexpr (kDedupMode != 0u and kNumPullTokens == 1u) {
                const uint32_t idx = src_token_idx & (kDedupEntries - 1u);
                dedup_key[idx] = ((stored_rank_idx << 24) | src_token_idx) + 1u;
                dedup_pool[idx] = stored_pool_token_idx;
            }
            // One mbarrier completion per batch for the parallel chain and multi-token batches; the
            // serialized chain completes once per chunk.
            pull_mbarrier_phase ^= (kPullChainParallel or kNumPullTokens > 1u) ? 1u : (kNumChunks & 1u);
            num_pull_tokens = 0;
            }
        };

