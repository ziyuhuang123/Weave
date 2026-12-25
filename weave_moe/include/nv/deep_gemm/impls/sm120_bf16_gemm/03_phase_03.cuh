                if (math_warp_idx == 0 and lane_idx == 0) {
                    const uint32_t batch_store_idx = kIsBatchedEpilogue ? scheduler.current_group_idx : 0;
                    #pragma unroll
                    for (uint32_t ts = 0; ts < kNumTMAStores; ++ts) {
                        auto* smem_src = reinterpret_cast<char*>(smem_d_base) + ts * kSwizzleCDMode * BLOCK_M;
                        const uint32_t n_store = epilogue_type_t::template apply_index_n<kTMAStoreInnerDim>(
                            n_base + ts * kTMAStoreInnerDim);
                        if constexpr (kIsBatchedEpilogue) {
                            if constexpr (kWithAccumulation)
                                cute::SM90_TMA_REDUCE_ADD_3D::copy(
                                    &tensor_map_cd, smem_src,
                                    n_store, m_base, batch_store_idx);
                            else
                                cute::SM90_TMA_STORE_3D::copy(
                                    &tensor_map_cd, smem_src,
                                    n_store, m_base, batch_store_idx);
                        } else {
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_cd, smem_src,
                                n_store, m_base);
                        }
                    }
                    cute::tma_store_arrive();
                }
            } else {
                auto store_pair = [&](cd_dtype_t* ptr, float a, float b) {
                    if constexpr (cute::is_same_v<cd_dtype_t, float>) {
                        *reinterpret_cast<float2*>(ptr) = make_float2(a, b);
                    } else {
                        ptr[0] = cd_dtype_t(a);
                        ptr[1] = cd_dtype_t(b);
                    }
                };

                #pragma unroll
                for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                    #pragma unroll
                    for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                        const uint32_t ai = (mt * kNTilesPerWarp + nt) * MMA_ACCUM;
                        const uint32_t nt_global_base = n_base + (n_tile_base + nt) * MMA_N;
                        const uint32_t col = epilogue_type_t::template apply_index_n<MMA_N>(nt_global_base) + thread_id * 2;
                        const uint32_t row0 = m_base + (m_tile_base + mt) * MMA_M + group_id;
                        const uint32_t row1 = row0 + 8;

                        if (row0 < total_shape_m and col + 1 < shape_n) {
                            auto idx = cd_batch_offset + static_cast<int64_t>(row0) * cd_m_stride + col;
                            float v0 = accum[ai + 0], v1 = accum[ai + 1];
                            if constexpr (kWithAccumulation) { v0 += read_cd(gmem_c[c_index(idx)]); v1 += read_cd(gmem_c[c_index(idx) + 1]); }
                            store_pair(&gmem_d[idx], v0, v1);
                        } else if (row0 < total_shape_m and col < shape_n) {
                            auto idx = cd_batch_offset + static_cast<int64_t>(row0) * cd_m_stride + col;
                            float v0 = accum[ai + 0];
                            if constexpr (kWithAccumulation) v0 += read_cd(gmem_c[c_index(idx)]);
                            gmem_d[idx] = cd_dtype_t(v0);
                        }
                        if (row1 < total_shape_m and col + 1 < shape_n) {
                            auto idx = cd_batch_offset + static_cast<int64_t>(row1) * cd_m_stride + col;
                            float v2 = accum[ai + 2], v3 = accum[ai + 3];
                            if constexpr (kWithAccumulation) { v2 += read_cd(gmem_c[c_index(idx)]); v3 += read_cd(gmem_c[c_index(idx) + 1]); }
                            store_pair(&gmem_d[idx], v2, v3);
                        } else if (row1 < total_shape_m and col < shape_n) {
                            auto idx = cd_batch_offset + static_cast<int64_t>(row1) * cd_m_stride + col;
                            float v2 = accum[ai + 2];
                            if constexpr (kWithAccumulation) v2 += read_cd(gmem_c[c_index(idx)]);
                            gmem_d[idx] = cd_dtype_t(v2);
                        }
                    }
                }
            }
        } // persistent loop

        if constexpr (kUseTMAStoreEpilogue) {
            if (math_warp_idx == 0 and lane_idx == 0)
                cute::tma_store_wait<0>();
        }
    }

