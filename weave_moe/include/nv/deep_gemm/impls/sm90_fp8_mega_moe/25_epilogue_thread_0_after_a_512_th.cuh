                if constexpr (kWeaveSm90InterleaveActive) {
                    // v10 zero-stall L1 -> L2 readiness signal (modes 5/6, split-N WGs).
                    // Under kSplitNWarpgroups the whole tile is ONE TMA store issued by
                    // epilogue thread 0 after a 512-thread barrier that already ordered
                    // every warp's SMEM tile + generic SF writes; thread 0's own
                    // tma_store_wait<0> then proves the store is complete.  So the second
                    // 512-thread barrier is redundant and is skipped, and the K-block bit
                    // is published with a fire-and-forget red.release (no returned old
                    // value: the old atom made warp 0 -- hence WG0's next WGMMA -- wait one
                    // full gpu-scope round trip per L1 tile).
                    constexpr bool kFastL1Signal =
                        kWeaveSm90KbDepInterleave and kSplitNWarpgroups;
                    if constexpr (not kFastL1Signal)
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (epilogue_thread_idx == 0u) {
                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                        constexpr uint32_t kL1BlockNs = L1_SHAPE_N / BLOCK_N;
                        constexpr uint32_t kL2BlockNs = L2_SHAPE_N / BLOCK_N;
                        if constexpr (kWeaveSm90KbDepInterleave) {
                            if constexpr (L1_OUT_BLOCK_N == BLOCK_K) {
                                const uint32_t bit = 1u << n_block_idx;
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(interleave_ready_mb_queue + pool_block_idx), "r"(bit)
                                             : "memory");
                            } else if constexpr (L1_OUT_BLOCK_N == 2u * BLOCK_K) {
                                const uint32_t bits = 3u << (2u * n_block_idx);
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(interleave_ready_mb_queue + pool_block_idx), "r"(bits)
                                             : "memory");
                            } else {
                                DG_STATIC_ASSERT(2u * L1_OUT_BLOCK_N == BLOCK_K, "Unsupported L1_OUT_BLOCK_N / BLOCK_K ratio");
                                uint32_t* mask_arr = ((n_block_idx & 1u) == 0u) ? interleave_ready_mb_queue : interleave_l1_done_base;
                                const uint32_t bit = 1u << (n_block_idx >> 1);
                                asm volatile("red.release.gpu.global.or.b32 [%0], %1;"
                                             :: "l"(mask_arr + pool_block_idx), "r"(bit)
                                             : "memory");
                            }
                            // Launch-wide L1 completion count (TMA-A L2 fast path):
                            // one fire-and-forget release per L1 tile, after the
                            // fence that ordered this tile's completed TMA store.
                            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                                         :: "l"(workspace.get_l1_tiles_done_count_ptr()) : "memory");
                        } else {
                            uint32_t* const ready_mb_write_ptr = workspace.get_shared_l1_task_count_ptr();
                            uint32_t* const ready_l2_avail_ptr = workspace.get_shared_l2_task_count_ptr();
                            if constexpr (kWeaveSm90InterleaveMode == 3) {
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + pool_block_idx, 1u);
                                if (prev + 1u == kL1BlockNs) {
                                    const uint32_t q_slot = ptx::atomic_add(ready_mb_write_ptr, 1u);
                                    const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_block_idx & 0xfffffu);
                                    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                 :: "l"(interleave_ready_mb_queue + q_slot), "r"(packed)
                                                 : "memory");
                                    ptx::atomic_add_rel(ready_l2_avail_ptr, kL2BlockNs);
                                }
                            } else if constexpr (kWeaveSm90InterleaveMode == 4 and kWeaveSm90HotColdMode == 0) {
                                const uint32_t mb = smem_expert_cache->m_blocks[local_expert_idx];
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + local_expert_idx, 1u);
                                if (prev + 1u == mb * kL1BlockNs) {
                                    const uint32_t wave_idx = local_expert_idx / kNumExpertsPerWave;
                                    const uint32_t wave_e_lo = wave_idx * kNumExpertsPerWave;
                                    const uint32_t wave_mb_base = smem_expert_cache->pool_block_offset[wave_e_lo];
                                    const uint32_t q_off = ptx::atomic_add(interleave_wave_cursor_base + wave_idx, mb);
                                    for (uint32_t m_b = 0u; m_b < mb; ++ m_b) {
                                        const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_b & 0xfffffu);
                                        asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                     :: "l"(interleave_ready_mb_queue + wave_mb_base + q_off + m_b), "r"(packed)
                                                     : "memory");
                                    }
                                }
                            } else {
                                const uint32_t mb = smem_expert_cache->m_blocks[local_expert_idx];
                                const uint32_t prev = ptx::atomic_add_rel(
                                    interleave_l1_done_base + local_expert_idx, 1u);
                                if (prev + 1u == mb * kL1BlockNs) {
                                    const uint32_t q_base = ptx::atomic_add(ready_mb_write_ptr, mb);
                                    for (uint32_t m_b = 0u; m_b < mb; ++ m_b) {
                                        const uint32_t packed = ((local_expert_idx + 1u) << 20) | (m_b & 0xfffffu);
                                        asm volatile("st.global.release.gpu.u32 [%0], %1;"
                                                     :: "l"(interleave_ready_mb_queue + q_base + m_b), "r"(packed)
                                                     : "memory");
                                    }
                                    ptx::atomic_add_rel(ready_l2_avail_ptr, mb * kL2BlockNs);
                                }
                            }
                        }
                    }
                }
            } else {
                // L2 epilogue: BF16 cast and NVLink scatter
                constexpr uint32_t kNumRowsPerWarp = WG_BLOCK_M / 8;

                if constexpr (kHybridTailMax > 0u) {
                    if (use_hybrid_tail) {
                        constexpr uint32_t kHtChunks = (kHybridTailMax <= 24u) ? 3u : 6u;
                        constexpr uint32_t kHtH1Off  = (kHybridTailMax <= 24u) ? 12u : 24u;
                        run_hybrid_tail_l2_epilogue.template operator()<kHtChunks, kHtH1Off>(final_accum, m_idx, valid_m);
                    }
                }
                if (not use_hybrid_tail) {
                if constexpr (kScatDispActive and not kHbmScatQueueActive) {
                    if (valid_m > 0u) {
                        if (not scat_slot_free) {
                            sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                            scat_slot_free = true;
                        }
                        if (epilogue_warp_idx == 0 and lane_idx == 0) {
                            const uint32_t main_m = (kTailFuseMax > 0u and valid_m > BLOCK_M) ? BLOCK_M : valid_m;
                            ptx::st_shared(scat_meta_ptr, m_idx, n_block_idx, main_m, 0u);
                        }
                        if (row_block_offset < valid_m) {
                            if constexpr (kSwapABActive) {
                                auto store_scat_u16 = [&](const uint32_t& token,
                                                          const uint32_t& col,
                                                          const float& value) {
                                    const nv_bfloat16 bf = __float2bfloat16_rn(value);
                                    const uint16_t raw = *reinterpret_cast<const uint16_t*>(&bf);
                                    const uint32_t idx = get_scat_l2_elem_idx(epilogue_wg_idx, token, col);
                                    asm volatile("st.shared.u16 [%0], %1;"
                                                 :: "l"(__cvta_generic_to_shared(smem_scat_l2 + idx)),
                                                    "h"(raw));
                                };
                                auto store_l2_swap_chunk = [&](const uint32_t& i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    if (token_0 < valid_m) {
                                        store_scat_u16(token_0, r_0, final_accum[i * 4 + 0]);
                                        store_scat_u16(token_0, r_1, final_accum[i * 4 + 2]);
                                    }
                                    if (token_1 < valid_m) {
                                        store_scat_u16(token_1, r_0, final_accum[i * 4 + 1]);
                                        store_scat_u16(token_1, r_1, final_accum[i * 4 + 3]);
                                    }
                                };
                                const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                                store_l2_swap_chunk(0);
                                if (valid_m > 8) {
                                    #pragma unroll
                                    for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                        if (i < num_swap_token_chunks)
                                            store_l2_swap_chunk(i);
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                                    const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                                    auto write_scat_pair = [&](const uint32_t& row,
                                                               const uint32_t& col,
                                                               float value0,
                                                               float value1) {
                                        const uint32_t packed = math::cast_into_bf16_and_pack(value0, value1);
                                        const uint32_t idx = get_scat_l2_elem_idx(epilogue_wg_idx, row, col);
                                        ptx::st_shared(reinterpret_cast<const uint32_t*>(smem_scat_l2 + idx), packed);
                                    };
                                    if (valid_r0) {
                                        write_scat_pair(r_0, chunk_lo * 8 + col_idx * 2,
                                            final_accum[chunk_lo * 4 + 0],
                                            final_accum[chunk_lo * 4 + 1]);
                                        write_scat_pair(r_0, chunk_hi * 8 + col_idx * 2,
                                            final_accum[chunk_hi * 4 + 0],
                                            final_accum[chunk_hi * 4 + 1]);
                                    }
                                    if (valid_r1) {
                                        write_scat_pair(r_1, chunk_lo * 8 + col_idx * 2,
                                            final_accum[chunk_lo * 4 + 2],
                                            final_accum[chunk_lo * 4 + 3]);
                                        write_scat_pair(r_1, chunk_hi * 8 + col_idx * 2,
                                            final_accum[chunk_hi * 4 + 2],
                                            final_accum[chunk_hi * 4 + 3]);
                                    }
                                }
                            }
                        }
                        __syncwarp();
                        if (lane_idx == 0) {
                            sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
                        }
                        scat_ever_used = true;
                        scat_slot_free = false;
                    }
                } else if (row_block_offset < valid_m) {
                if constexpr (kDirectL2Scatter) {
                    DG_STATIC_ASSERT(WG_BLOCK_N == 128, "Direct L2 scatter only supports N128");

                    auto scatter_direct_row = [&](const uint32_t& row_offset, const bool& valid_row,
                                                  const uint32_t& row_accum_offset) {
                        if (valid_row) {
                            uint32_t dst_rank_idx = 0, dst_token_idx = 0, dst_topk_idx = 0;
                            const uint32_t row_group_base = lane_idx - col_idx;
                            if (col_idx == 0) {
                                const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + row_offset);
                                dst_rank_idx = src_metadata.rank_idx;
                                dst_token_idx = src_metadata.token_idx;
                                dst_topk_idx = kWeaveSm90DedupScatReq ? (src_metadata.topk_idx & 0xffu) : src_metadata.topk_idx;
                            }
                            const uint32_t row_group_mask = 0xfu << row_group_base;
                            const int src_lane = static_cast<int>(row_group_base);
                            dst_rank_idx = __shfl_sync(row_group_mask, dst_rank_idx, src_lane);
                            dst_token_idx = __shfl_sync(row_group_mask, dst_token_idx, src_lane);
                            dst_topk_idx = __shfl_sync(row_group_mask, dst_topk_idx, src_lane);
                            const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                            auto dst_base = math::advance_ptr<uint8_t>(
                                dst_token.get_base_ptr(), n_idx * kCombineElementBytes);
                            auto mapped_dst_base = sym_buffer.map(dst_base, dst_rank_idx);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                                const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                                const uint32_t col_lo = chunk_lo * 8 + col_idx * 2;
                                const uint32_t col_hi = chunk_hi * 8 + col_idx * 2;
                                const uint32_t packed_lo = math::cast_into_bf16_and_pack(
                                    final_accum[chunk_lo * 4 + row_accum_offset + 0],
                                    final_accum[chunk_lo * 4 + row_accum_offset + 1]);
                                const uint32_t packed_hi = math::cast_into_bf16_and_pack(
                                    final_accum[chunk_hi * 4 + row_accum_offset + 0],
                                    final_accum[chunk_hi * 4 + row_accum_offset + 1]);
                                *reinterpret_cast<uint32_t*>(
                                    mapped_dst_base + col_lo * sizeof(nv_bfloat16)) = packed_lo;
                                *reinterpret_cast<uint32_t*>(
                                    mapped_dst_base + col_hi * sizeof(nv_bfloat16)) = packed_hi;
                            }
                        }
                    };

                    scatter_direct_row(row_offset_r0, valid_r0, 0);
                    scatter_direct_row(row_offset_r1, valid_r1, 2);
                } else {
                    auto store_l2_scalar = [&](const uint32_t& elem_idx, const float& value) {
                        smem_cd_l2[elem_idx] = __float2bfloat16_rn(value);
                    };
                    auto store_l2_pair = [&](const uint32_t& elem_idx,
                                             float value0, float value1) {
                        *reinterpret_cast<uint32_t*>(smem_cd_l2 + elem_idx) =
                            math::cast_into_bf16_and_pack(value0, value1);
                    };
                    if constexpr (kSwapABActive) {
                        constexpr bool kSwapL2XorSwz = kWeaveSm90FastSwapEpi and not kWeaveSm90FastSwapL2;
                        const uint32_t wg_smem_base =
                            epilogue_wg_idx * WG_BLOCK_M * kL2SmemStrideN;
                        const uint32_t r0_col = kSwapL2XorSwz ? (r_0 ^ (col_idx * 16u)) : r_0;
                        const uint32_t r1_col = kSwapL2XorSwz ? (r_1 ^ (col_idx * 16u)) : r_1;
                        auto store_value = [&](const uint32_t& token,
                                               const uint32_t& col,
                                               const float value) {
                            store_l2_scalar(
                                wg_smem_base + token * kL2SmemStrideN + col,
                                value);
                        };

                        auto store_l2_swap_chunk = [&](const uint32_t& i) {
                            const uint32_t token_0 = i * 8 + col_idx * 2;
                            const uint32_t token_1 = token_0 + 1;
                            if (token_0 < valid_m) {
                                store_value(token_0, r0_col, final_accum[i * 4 + 0]);
                                store_value(token_0, r1_col, final_accum[i * 4 + 2]);
                            }
                            if (token_1 < valid_m) {
                                store_value(token_1, r0_col, final_accum[i * 4 + 1]);
                                store_value(token_1, r1_col, final_accum[i * 4 + 3]);
                            }
                        };

                        const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                        store_l2_swap_chunk(0);
                        if (valid_m > 8) {
                            #pragma unroll
                            for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                if (i < num_swap_token_chunks)
                                    store_l2_swap_chunk(i);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                            const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;
                            auto write_pair = [&](const uint32_t row,
                                                  const uint32_t col,
                                                  const float value0,
                                                  const float value1) {
                                const uint32_t elem_idx =
                                    epilogue_wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                                    row * WG_BLOCK_N + col;
                                store_l2_pair(elem_idx, value0, value1);
                            };
                            if (valid_r0) {
                                write_pair(r_0, chunk_lo * 8 + col_idx * 2,
                                    final_accum[chunk_lo * 4 + 0],
                                    final_accum[chunk_lo * 4 + 1]);
                                write_pair(r_0, chunk_hi * 8 + col_idx * 2,
                                    final_accum[chunk_hi * 4 + 0],
                                    final_accum[chunk_hi * 4 + 1]);
                            }
                            if (valid_r1) {
                                write_pair(r_1, chunk_lo * 8 + col_idx * 2,
                                    final_accum[chunk_lo * 4 + 2],
                                    final_accum[chunk_lo * 4 + 3]);
                                write_pair(r_1, chunk_hi * 8 + col_idx * 2,
                                    final_accum[chunk_hi * 4 + 2],
                                    final_accum[chunk_hi * 4 + 3]);
                            }
                        }
                    }

                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Scatter to remote ranks via NVLink (one row per warp-pair)
                    // Each warpgroup-warp covers 8 unique rows x 2 (r_0 + r_1 doubled by warps)
                    // Lane group of 16 within a warp ->1 row.
                    const uint32_t row_in_warp_block = lane_idx / 16;  // 0 or 1
                    const uint32_t lane_in_row = lane_idx % 16;
                    const uint32_t cols_per_lane = WG_BLOCK_N / 16;
                    static_assert(WG_BLOCK_N == 64 or WG_BLOCK_N == 128 or WG_BLOCK_N == 256,
                                  "L2 scatter supports per-WG N64/N128/N256");

                    const uint32_t half_mask = 0xffffu << (row_in_warp_block * 16u);
                    const uint32_t half_base_lane = row_in_warp_block * 16u;
                    const uint32_t l2_wg_tile_idx = n_idx / WG_BLOCK_N;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_wg = (kWeaveSm90FastSwapEpi or kWeaveSm90FastSwapL2)
                            ? (j * 8u + warp_idx_in_wg * 2u + row_in_warp_block)
                            : (warp_idx_in_wg * (kNumRowsPerWarp * 2) + j * 2 + row_in_warp_block);
                        const uint32_t m_idx_in_block = row_block_offset + row_in_wg;
                        if (m_idx_in_block >= valid_m) break;

                        const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + m_idx_in_block);
                        const uint32_t dst_rank_idx = src_metadata.rank_idx;
                        const uint32_t dst_token_idx = src_metadata.token_idx;
                        const uint32_t raw_topk_meta = src_metadata.topk_idx;
                        const uint32_t dst_topk_idx = kWeaveSm90DedupScatReq ? (raw_topk_meta & 0xffu) : raw_topk_meta;

                        constexpr bool kSwapL2XorSwz = kSwapABActive and kWeaveSm90FastSwapEpi and not kWeaveSm90FastSwapL2;
                        const uint32_t l2_smem_col = kSwapL2XorSwz
                            ? ((lane_in_row * cols_per_lane) ^ (((row_in_wg >> 1) & 3u) << 4))
                            : (lane_in_row * cols_per_lane);
                        const uint32_t smem_elem_idx =
                            epilogue_wg_idx * WG_BLOCK_M * kL2SmemStrideN +
                            row_in_wg * kL2SmemStrideN + l2_smem_col;
                        auto smem_ptr = static_cast<uint8_t*>(smem_cd_base) + smem_elem_idx * kCombineElementBytes;
                        constexpr uint32_t kScatterBytesPerLane =
                            (WG_BLOCK_N / 16) * kCombineElementBytes;

                        if constexpr (kHbmScatQueueActive) {
                            const uint32_t dup_count_raw = (raw_topk_meta >> 16) & 0xffu;
                            const uint32_t dup_count = dup_count_raw == 0u ? 1u : dup_count_raw;
                            const uint32_t leader_topk_idx = (raw_topk_meta >> 8) & 0xffu;
                            const uint32_t slot = hbm_scatter_slot_idx(dst_rank_idx, dst_token_idx);
                            auto* const stage_ptr =
                                hbm_stage_base +
                                static_cast<uint64_t>(slot) * kHidden * sizeof(nv_bfloat16) +
                                n_idx * sizeof(nv_bfloat16) +
                                lane_in_row * kScatterBytesPerLane;

                            auto write_stage_vec = [&]() {
                                if constexpr (kScatterBytesPerLane == 32u) {
                                    reinterpret_cast<uint4*>(stage_ptr)[0] =
                                        reinterpret_cast<const uint4*>(smem_ptr)[0];
                                    reinterpret_cast<uint4*>(stage_ptr)[1] =
                                        reinterpret_cast<const uint4*>(smem_ptr)[1];
                                } else if constexpr (kScatterBytesPerLane == 16u) {
                                    *reinterpret_cast<uint4*>(stage_ptr) =
                                        *reinterpret_cast<const uint4*>(smem_ptr);
                                } else {
                                    DG_STATIC_ASSERT(kScatterBytesPerLane == 8u,
                                                     "Unexpected HBM scatter width");
                                    *reinterpret_cast<uint2*>(stage_ptr) =
                                        *reinterpret_cast<const uint2*>(smem_ptr);
                                }
                            };

                            if (dup_count == 1u) {
                                // Fast path: unique (dst_rank, dst_token) on this rank ->
                                // zero cnt_ptr atomics, zero spin-waits, single GPU release.
                                write_stage_vec();
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    const uint32_t prev_done = ptx::atomic_add_acq_rel_gpu(
                                        hbm_chunks_done_base + slot, 1u);
                                    if (prev_done + 1u == kHbmScatterChunks) {
                                        hbm_chunks_done_base[slot] = 0u;
                                        hbm_enqueue_descriptor(slot, dst_rank_idx,
                                                               dst_token_idx, leader_topk_idx);
                                    }
                                }
                                __syncwarp(half_mask);
                                continue;
                            }

                            const uint32_t chunk_idx = n_idx / WG_BLOCK_N;
                            uint32_t* const cnt_ptr =
                                hbm_chunk_count_base + slot * hbm_max_chunks + chunk_idx;
                            uint32_t ticket = 0u;
                            if (lane_in_row == 0u) {
                                ticket = ptx::atomic_add(cnt_ptr, 1u) & 0xffffu;
                            }
                            ticket = __shfl_sync(half_mask, ticket, half_base_lane);

