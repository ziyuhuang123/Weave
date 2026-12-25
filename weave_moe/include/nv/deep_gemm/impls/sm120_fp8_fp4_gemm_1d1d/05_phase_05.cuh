                        if constexpr (kGranKA < BLOCK_K or kGranKB < BLOCK_K) {
                            const uint32_t sf_step = (kb * kKSteps + ks);
                            if constexpr (kIsFP4) {
                                const uint32_t sf_byte_a = (sf_step * MMA_K / kGranKA) % 4;
                                const uint32_t sf_byte_b = (sf_step * MMA_K / kGranKB) % 4;
                                #pragma unroll
                                for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                    auto packed = sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id);
                                    if constexpr (kGranKB <= 32)
                                        sfb_bytes[buf][nt] = sm120_mma::extract_sf_pair(packed, sf_byte_b);
                                    else {
                                        uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_b);
                                        sfb_bytes[buf][nt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                                    }
                                }
                                #pragma unroll
                                for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                                    auto packed = sm120::load_sf(smem_sfa[stage],
                                        (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8);
                                    if constexpr (kGranKA <= 32)
                                        sfa_bytes[buf][mt] = sm120_mma::extract_sf_pair(packed, sf_byte_a);
                                    else {
                                        uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_a);
                                        sfa_bytes[buf][mt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                                    }
                                }
                            } else {
                                const uint32_t sf_byte_a = (sf_step * MMA_K / kGranKA) % 4;
                                const uint32_t sf_byte_b = (sf_step * MMA_K / kGranKB) % 4;
                                #pragma unroll
                                for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt)
                                    sfb_bytes[buf][nt] = sm120_mma::extract_sf_byte(
                                        sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id), sf_byte_b);
                                #pragma unroll
                                for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                                    sfa_bytes[buf][mt] = sm120_mma::extract_sf_byte(
                                        sm120::load_sf(smem_sfa[stage],
                                            (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8), sf_byte_a);
                            }
                        }
                    };

                    auto compute_kstep = [&](int buf) {
                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            const sf_t sfa = (kGranKA >= BLOCK_K) ? sfa_hoisted[mt] : sfa_bytes[buf][mt];
                            #pragma unroll
                            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                float (&d)[4] = *reinterpret_cast<float(*)[4]>(&accum[(mt * kNTilesPerWarp + nt) * MMA_ACCUM]);
                                const sf_t sfb = (kGranKB >= BLOCK_K) ? sfb_hoisted[nt] : sfb_bytes[buf][nt];
                                if constexpr (kAIsFP4)
                                    sm120_mma::fp4_fp8_mixed_mma_block_scaled(d, a_frag[buf][mt], b_tile[buf][nt], sfa, sfb);
                                else if constexpr (kBIsFP4)
                                    sm120_mma::fp8_fp4_mixed_mma_block_scaled(d, a_frag[buf][mt], b_tile[buf][nt], sfa, sfb);
                                else if constexpr (kIsFP4)
                                    sm120_mma::fp4_mma_block_scaled(d, a_frag[buf][mt], b_tile[buf][nt], sfa, sfb);
                                else
                                    sm120_mma::fp8_mma_block_scaled(d, a_frag[buf][mt], b_tile[buf][nt], sfa, sfb);
                            }
                        }
                    };

                    load_kstep(0, 0);
                    #pragma unroll
                    for (uint32_t ks = 0; ks < kKSteps; ++ks) {
                        int cur = ks & 1;
                        int nxt = (ks + 1) & 1;
                        if (ks < kKSteps - 1)
                            load_kstep(nxt, ks + 1);
                        compute_kstep(cur);
                    }
                }

                // Order shared-memory reads before the producer reuses this stage.
                cutlass::arch::fence_view_async_shared();
                if (lane_idx == 0)
                    empty_barriers[stage]->arrive();
            }
            } // else (!kUseSFMajorLoop) — original path

            // Epilogue
            if constexpr (kSplitKFactor > 1) {
                // Split-K: write FP32 partials to workspace
                const uint32_t m_base_sk = m_block_idx * BLOCK_M;
                const uint32_t n_base_sk = n_block_idx * BLOCK_N;
                float* ws = gmem_workspace + static_cast<int64_t>(scheduler.split_k_idx) * shape_m * shape_n;

                #pragma unroll
                for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                    #pragma unroll
                    for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                        const uint32_t ai = (mt * kNTilesPerWarp + nt) * MMA_ACCUM;
                        const uint32_t col = n_base_sk + (n_tile_base + nt) * MMA_N + thread_id * 2;
                        const uint32_t row0 = m_base_sk + (m_tile_base + mt) * MMA_M + group_id;
                        const uint32_t row1 = row0 + 8;

                        if (row0 < shape_m) {
                            auto idx = static_cast<int64_t>(row0) * shape_n + col;
                            if (col < shape_n)     ws[idx]     = accum[ai + 0];
                            if (col + 1 < shape_n) ws[idx + 1] = accum[ai + 1];
                        }
                        if (row1 < shape_m) {
                            auto idx = static_cast<int64_t>(row1) * shape_n + col;
                            if (col < shape_n)     ws[idx]     = accum[ai + 2];
                            if (col + 1 < shape_n) ws[idx + 1] = accum[ai + 3];
                        }
                    }
                }
            } else {
            // Normal epilogue (non-split-K)
            epilogue.apply_values(*reinterpret_cast<uint32_t(*)[kAccumPerWarp]>(accum));
            constexpr bool kEpilogueGroupOffset = not is_m_grouped_contiguous(kGemmType);
            const uint32_t m_base = scheduler.template get_global_idx<kEpilogueGroupOffset>(
                kGemmType == GemmType::MGroupedMasked ? shape_cd_m : shape_m, BLOCK_M, m_block_idx);
            const uint32_t n_base = n_block_idx * BLOCK_N;
            const uint32_t total_shape_m = kGemmType == GemmType::MGroupedMasked
                ? scheduler.current_group_idx * shape_cd_m + shape_m
                : is_k_grouped_contiguous(kGemmType) ? shape_m * (scheduler.current_group_idx + 1) : shape_m;

            auto read_cd = [&](const cd_dtype_t& x) -> float {
                if constexpr (cute::is_same_v<cd_dtype_t, float>) return x;
                else return static_cast<float>(x);
            };

            constexpr bool kIsBatchedEpilogue = (kGemmType == GemmType::Batched);
            const int64_t cd_m_stride = static_cast<int64_t>(stride_cd_m);
            const int64_t cd_batch_offset = kIsBatchedEpilogue
                ? static_cast<int64_t>(scheduler.current_group_idx) * stride_cd_batch : 0;
            auto c_index = [&](int64_t idx) {
                if constexpr (kGemmType == GemmType::Normal) {
                    if (stride_cd_n == 0)
                        return (idx / cd_m_stride) * (stride_c_m != 0 ? stride_c_m : cd_m_stride) + idx % cd_m_stride;
                }
                return idx;
            };

            if constexpr (kUseTMAStoreEpilogue) {
                #pragma unroll
                for (uint32_t ms = 0; ms < kNumEpiMSubs; ++ms) {
                    const uint32_t epi_m_start = ms * kEpiSubM;

                    if (math_warp_idx == 0 and lane_idx == 0)
                        cute::tma_store_wait<0>();
                    cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

                    #pragma unroll
                    for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                        const uint32_t local_row0 = (m_tile_base + mt) * MMA_M + group_id;
                        const uint32_t local_row1 = local_row0 + 8;
                        if (local_row0 >= epi_m_start and local_row0 < epi_m_start + kEpiSubM) {
                            const uint32_t sub_row0 = local_row0 - epi_m_start;
                            const uint32_t sub_row1 = sub_row0 + 8;
                            #pragma unroll
                            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                const uint32_t ai = (mt * kNTilesPerWarp + nt) * MMA_ACCUM;
                                const uint32_t local_col = (n_tile_base + nt) * MMA_N + thread_id * 2;
                                float v0 = accum[ai + 0], v1 = accum[ai + 1];
                                float v2 = accum[ai + 2], v3 = accum[ai + 3];

                                // Batched accumulation is handled by SM90_TMA_REDUCE_ADD_3D
                                // (adds SMEM to the existing global C). Reading gmem_c here
                                // too would double-count, so only the non-batched path (plain
                                // SM90_TMA_STORE_2D) reads and accumulates in registers.
                                // NOTE: relies on the invariant below that batched+accumulation
                                // ALWAYS uses SM90_TMA_REDUCE_ADD_3D. If that dispatch ever
                                // becomes a plain STORE, this skip would drop the accumulation.
                                if constexpr (kWithAccumulation and not kIsBatchedEpilogue) {
                                    const uint32_t gr0 = m_base + local_row0, gr1 = m_base + local_row1;
                                    const uint32_t gc = epilogue_type_t::template apply_index_n<MMA_N>(
                                        n_base + (n_tile_base + nt) * MMA_N) + thread_id * 2;
                                    if (gr0 < total_shape_m and gc + 1 < shape_n) {
                                        const auto ci = cd_batch_offset + static_cast<int64_t>(gr0) * cd_m_stride + gc;
                                        v0 += read_cd(gmem_c[c_index(ci)]); v1 += read_cd(gmem_c[c_index(ci) + 1]);
                                    } else if (gr0 < total_shape_m and gc < shape_n) {
                                        const auto ci = cd_batch_offset + static_cast<int64_t>(gr0) * cd_m_stride + gc;
                                        v0 += read_cd(gmem_c[c_index(ci)]);
                                    }
                                    if (gr1 < total_shape_m and gc + 1 < shape_n) {
                                        const auto ci = cd_batch_offset + static_cast<int64_t>(gr1) * cd_m_stride + gc;
                                        v2 += read_cd(gmem_c[c_index(ci)]); v3 += read_cd(gmem_c[c_index(ci) + 1]);
                                    } else if (gr1 < total_shape_m and gc < shape_n) {
                                        const auto ci = cd_batch_offset + static_cast<int64_t>(gr1) * cd_m_stride + gc;
                                        v2 += read_cd(gmem_c[c_index(ci)]);
                                    }
                                }

                                const uint32_t sub_tile = local_col / kTMAStoreInnerDim;
                                const uint32_t col_in_sub = local_col % kTMAStoreInnerDim;
                                const uint32_t col_byte_in_sub = col_in_sub * sizeof(cd_dtype_t);
                                const uint32_t sw0 = col_byte_in_sub ^ (((sub_row0 >> kSwizzleCDShift) & kSwizzleCDMask) << 4);
                                const uint32_t sw1 = col_byte_in_sub ^ (((sub_row1 >> kSwizzleCDShift) & kSwizzleCDMask) << 4);
                                cd_dtype_t p0[2] = {cd_dtype_t(v0), cd_dtype_t(v1)};
                                cd_dtype_t p1[2] = {cd_dtype_t(v2), cd_dtype_t(v3)};
                                auto* smem_d_bytes = reinterpret_cast<char*>(smem_d_base);
                                const uint32_t sub_base = sub_tile * kSwizzleCDMode * kEpiSubM;
                                using pair_store_t = cute::conditional_t<sizeof(cd_dtype_t) <= 2, uint32_t, uint64_t>;
                                *reinterpret_cast<pair_store_t*>(smem_d_bytes + sub_base + sub_row0 * kSwizzleCDMode + sw0) =
                                    *reinterpret_cast<const pair_store_t*>(p0);
                                *reinterpret_cast<pair_store_t*>(smem_d_bytes + sub_base + sub_row1 * kSwizzleCDMode + sw1) =
                                    *reinterpret_cast<const pair_store_t*>(p1);
                            }
                        }
                    }

                    cute::tma_store_fence();
                    cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

                    if (math_warp_idx == 0 and lane_idx == 0) {
                        const uint32_t batch_store_idx = kIsBatchedEpilogue ? scheduler.current_group_idx : 0;
                        #pragma unroll
                        for (uint32_t ts = 0; ts < kNumTMAStores; ++ts) {
                            auto* smem_src = reinterpret_cast<char*>(smem_d_base) + ts * kSwizzleCDMode * kEpiSubM;
                            const uint32_t n_store = epilogue_type_t::template apply_index_n<kTMAStoreInnerDim>(
                                n_base + ts * kTMAStoreInnerDim);
                            if constexpr (kIsBatchedEpilogue) {
                                if constexpr (kWithAccumulation)
                                    cute::SM90_TMA_REDUCE_ADD_3D::copy(
                                        &tensor_map_cd, smem_src,
                                        n_store, m_base + epi_m_start, batch_store_idx);
                                else
                                    cute::SM90_TMA_STORE_3D::copy(
                                        &tensor_map_cd, smem_src,
                                        n_store, m_base + epi_m_start, batch_store_idx);
                            } else {
                                cute::SM90_TMA_STORE_2D::copy(
                                    &tensor_map_cd, smem_src,
                                    n_store, m_base + epi_m_start);
                            }
                        }
                        cute::tma_store_arrive();
                    }
                } // ms loop
            } else {
                auto store_pair = [&](cd_dtype_t* ptr, float a, float b) {
                    if constexpr (cute::is_same_v<cd_dtype_t, float>) {
                        *reinterpret_cast<float2*>(ptr) = make_float2(a, b);
                    } else {
                        ptr[0] = cd_dtype_t(a);
                        ptr[1] = cd_dtype_t(b);
                    }
                };

                auto row_is_valid = [&](const uint32_t& row) -> bool {
                    if constexpr (kGemmType == GemmType::MGroupedContiguous) {
                        return __ldg(grouped_layout + row) >= 0;
                    } else if constexpr (kGemmType == GemmType::MGroupedMasked) {
                        return row - scheduler.current_group_idx * shape_m <
                               static_cast<uint32_t>(__ldg(grouped_layout + scheduler.current_group_idx));
                    } else {
                        return true;
                    }
                };

                const bool can_pair = (stride_cd_n == 0);
                const int64_t cd_n_stride = can_pair ? 1 : static_cast<int64_t>(stride_cd_n);

                #pragma unroll
                for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                    #pragma unroll
                    for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                        const uint32_t ai = (mt * kNTilesPerWarp + nt) * MMA_ACCUM;
                        const uint32_t nt_global = n_tile_base + nt;
                        const uint32_t logical_col = n_base + nt_global * MMA_N + thread_id * 2;
                        const uint32_t col = epilogue_type_t::template apply_index_n<MMA_N>(n_base + nt_global * MMA_N) + thread_id * 2;
                        const uint32_t row0 = m_base + (m_tile_base + mt) * MMA_M + group_id;
                        const uint32_t row1 = row0 + 8;

                        if (can_pair) {
                            // Pair store, with a single-element tail for odd shape_n
                            if (row0 < total_shape_m and logical_col < shape_n and row_is_valid(row0)) {
                                auto idx = cd_batch_offset + static_cast<int64_t>(row0) * cd_m_stride + col;
                                float v0 = accum[ai + 0], v1 = accum[ai + 1];
                                if constexpr (kWithAccumulation) { v0 += read_cd(gmem_c[c_index(idx)]); if (logical_col + 1 < shape_n) v1 += read_cd(gmem_c[c_index(idx) + 1]); }
                                if (logical_col + 1 < shape_n) store_pair(&gmem_d[idx], v0, v1);
                                else                   gmem_d[idx] = cd_dtype_t(v0);
                            }
                            if (row1 < total_shape_m and logical_col < shape_n and row_is_valid(row1)) {
                                auto idx = cd_batch_offset + static_cast<int64_t>(row1) * cd_m_stride + col;
                                float v2 = accum[ai + 2], v3 = accum[ai + 3];
                                if constexpr (kWithAccumulation) { v2 += read_cd(gmem_c[c_index(idx)]); if (logical_col + 1 < shape_n) v3 += read_cd(gmem_c[c_index(idx) + 1]); }
                                if (logical_col + 1 < shape_n) store_pair(&gmem_d[idx], v2, v3);
                                else                   gmem_d[idx] = cd_dtype_t(v2);
                            }
                        } else {
                            // Strided store: per-element N bounds check (handles shape_n=1)
                            auto store_value = [&](int64_t idx, float value) {
                                if constexpr (kWithAccumulation)
                                    value += read_cd(gmem_c[c_index(idx)]);
                                gmem_d[idx] = cd_dtype_t(value);
                            };
                            if (row0 < total_shape_m and row_is_valid(row0)) {
                                auto base = cd_batch_offset + static_cast<int64_t>(row0) * cd_m_stride;
                                if (logical_col < shape_n)
                                    store_value(base + static_cast<int64_t>(col) * cd_n_stride, accum[ai + 0]);
                                if (logical_col + 1 < shape_n)
                                    store_value(base + static_cast<int64_t>(col + 1) * cd_n_stride, accum[ai + 1]);
                            }
                            if (row1 < total_shape_m and row_is_valid(row1)) {
                                auto base = cd_batch_offset + static_cast<int64_t>(row1) * cd_m_stride;
                                if (logical_col < shape_n)
                                    store_value(base + static_cast<int64_t>(col) * cd_n_stride, accum[ai + 2]);
                                if (logical_col + 1 < shape_n)
                                    store_value(base + static_cast<int64_t>(col + 1) * cd_n_stride, accum[ai + 3]);
                            }
                        }
                    }
                }
            }
            } // end else (non-split-K epilogue)
        } // persistent loop

        // Final TMA store drain
        if constexpr (kUseTMAStoreEpilogue and kSplitKFactor == 1) {
            if (math_warp_idx == 0 and lane_idx == 0)
                cute::tma_store_wait<0>();
        }
    }

    // Signal completion for PDL (allows dependent reduce kernel to start)
    if constexpr (kSplitKFactor > 1) {
        cudaTriggerProgrammaticLaunchCompletion();
    }

