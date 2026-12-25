                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                            sm120::load_a_fragment(a_frag[0][mt], smem_a[stage], a_ctx[mt], lane_idx, ks_base, kLdmK);

                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt)
                            sm120::load_b_per_ntile_x4(b_nt[nt], smem_b[stage], b_ctx[nt], lane_idx, kp, kLdmK * 2);

                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                            sm120::load_a_fragment(a_frag[1][mt], smem_a[stage], a_ctx[mt], lane_idx, ks_base + 1, kLdmK);

                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            #pragma unroll
                            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                float (&d)[4] = *reinterpret_cast<float(*)[4]>(&accum[(mt * kNTilesPerWarp + nt) * MMA_ACCUM]);
                                if constexpr (kIsFP4)
                                    sm120_mma::fp4_mma_block_scaled(d, a_frag[0][mt], b_nt[nt][0], b_nt[nt][1], sfa_hoisted[mt], sfb_hoisted[nt]);
                                else
                                    sm120_mma::fp8_mma_block_scaled(d, a_frag[0][mt], b_nt[nt][0], b_nt[nt][1], sfa_hoisted[mt], sfb_hoisted[nt]);
                            }
                        }

                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            #pragma unroll
                            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                float (&d)[4] = *reinterpret_cast<float(*)[4]>(&accum[(mt * kNTilesPerWarp + nt) * MMA_ACCUM]);
                                if constexpr (kIsFP4)
                                    sm120_mma::fp4_mma_block_scaled(d, a_frag[1][mt], b_nt[nt][2], b_nt[nt][3], sfa_hoisted[mt], sfb_hoisted[nt]);
                                else
                                    sm120_mma::fp8_mma_block_scaled(d, a_frag[1][mt], b_nt[nt][2], b_nt[nt][3], sfa_hoisted[mt], sfb_hoisted[nt]);
                            }
                        }
                    }
                } else {
                    // Fallback path for non-SF-major (MN-major B, mixed FP8×FP4) — unchanged
                    const uint32_t sf_byte_a_base = ((sf_tile * kSFTileKBlocks + kb_inner) * BLOCK_K / kGranKA) % 4;
                    const uint32_t sf_byte_b_base = ((sf_tile * kSFTileKBlocks + kb_inner) * BLOCK_K / kGranKB) % 4;
                    sm120::SwizzleContext<kSwizzleBMode> b_ctx[kBKMajor ? kNTilesPerWarp : 1];
                    if constexpr (kBKMajor) {
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                            int b_row = (lane_idx & 7) + (n_tile_base + nt) * 8;
                            b_ctx[nt].init(b_row, kSMEMKBytes);
                        }
                    }
                    uint32_t a_frag[2][kMTilesPerWarp][4];
                    uint32_t b_tile[2][kNTilesPerWarp][2];
                    sf_t sfa_bytes[2][kMTilesPerWarp];
                    sf_t sfb_bytes[2][kNTilesPerWarp];
                    sf_t sfa_hoisted[kMTilesPerWarp];
                    sf_t sfb_hoisted[kNTilesPerWarp];

                    if constexpr (kGranKB >= BLOCK_K) {
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                            auto packed = sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id);
                            if constexpr (kIsFP4) {
                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_b_base);
                                sfb_hoisted[nt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                            } else {
                                sfb_hoisted[nt] = sm120_mma::extract_sf_byte(packed, sf_byte_b_base);
                            }
                        }
                    }
                    if constexpr (kGranKA >= BLOCK_K) {
                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            auto packed = sm120::load_sf(smem_sfa[stage],
                                (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8);
                            if constexpr (kIsFP4) {
                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_a_base);
                                sfa_hoisted[mt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                            } else {
                                sfa_hoisted[mt] = sm120_mma::extract_sf_byte(packed, sf_byte_a_base);
                            }
                        }
                    }

                    auto load_kstep = [&](int buf, uint32_t ks) {
                        if constexpr (kBKMajor) {
                            if constexpr (kBIsFP4) {
                                #pragma unroll
                                for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                    sm120::load_b_fragment_b4x16_p64(b_tile[buf][nt], smem_b[stage], b_ctx[nt], lane_idx, ks, kLdmK);
                                    b_tile[buf][nt][0] <<= 2;
                                    b_tile[buf][nt][1] <<= 2;
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt)
                                    sm120::load_b_fragment_x2(b_tile[buf][nt], smem_b[stage], b_ctx[nt], lane_idx, ks, kLdmK);
                            }
                        } else {
                            static constexpr uint32_t kBSwizzleB = kSwizzleBMode > 0 ? (__builtin_ctz(kSwizzleBMode) - 4) : 0;
                            static constexpr uint32_t kBSwizzleMask = kSwizzleBMode > 0 ? ((1u << kBSwizzleB) - 1) : 0;
                            static constexpr uint32_t kBSwizzleRowShift = kSwizzleBMode > 0 ? (7 - __builtin_ctz(BLOCK_N)) : 0;
                            #pragma unroll
                            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                const uint32_t n_col = (n_tile_base + nt) * MMA_N + group_id;
                                uint8_t v[8];
                                #pragma unroll
                                for (uint32_t i = 0; i < 4; ++i) {
                                    const uint32_t k = ks * MMA_K + thread_id * 4 + i;
                                    const uint32_t xor_bits = kSwizzleBMode > 0
                                        ? (((k >> kBSwizzleRowShift) & kBSwizzleMask) << 4) : 0;
                                    v[i] = static_cast<uint8_t>(smem_b[stage][k * BLOCK_N + (n_col ^ xor_bits)]);
                                }
                                #pragma unroll
                                for (uint32_t i = 0; i < 4; ++i) {
                                    const uint32_t k = ks * MMA_K + 16 + thread_id * 4 + i;
                                    const uint32_t xor_bits = kSwizzleBMode > 0
                                        ? (((k >> kBSwizzleRowShift) & kBSwizzleMask) << 4) : 0;
                                    v[4+i] = static_cast<uint8_t>(smem_b[stage][k * BLOCK_N + (n_col ^ xor_bits)]);
                                }
                                b_tile[buf][nt][0] = v[0] | (uint32_t(v[1]) << 8) | (uint32_t(v[2]) << 16) | (uint32_t(v[3]) << 24);
                                b_tile[buf][nt][1] = v[4] | (uint32_t(v[5]) << 8) | (uint32_t(v[6]) << 16) | (uint32_t(v[7]) << 24);
                            }
                        }
                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                            if constexpr (kAIsFP4) {
                                sm120::load_a_fragment_b4x16(a_frag[buf][mt], smem_a[stage], a_ctx[mt], lane_idx, ks, kLdmK);
                                a_frag[buf][mt][0] <<= 2; a_frag[buf][mt][1] <<= 2;
                                a_frag[buf][mt][2] <<= 2; a_frag[buf][mt][3] <<= 2;
                            } else {
                                sm120::load_a_fragment(a_frag[buf][mt], smem_a[stage], a_ctx[mt], lane_idx, ks, kLdmK);
                            }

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

                // Release stage
                // Order shared-memory reads before the producer reuses this stage.
                cutlass::arch::fence_view_async_shared();
                if (lane_idx == 0)
                    empty_barriers[stage]->arrive();
            }); // kb_inner (cute::for_each)
            } // sf_tile (SF-major main body)

            // SF-major tail: remaining K-blocks (0 to kSFTileKBlocks-1).
            // Since kUseSFMajorLoop implies kGranK >= BLOCK_K, SF hoisting is always valid.
            for (uint32_t kb = kb_tail_start; kb < num_k_blocks; ++kb) {
                CUTE_TIE_DECL(get_pipeline(iter_idx++), stage, phase);
                full_barriers[stage]->wait(phase);

                const uint32_t sf_byte_a_base = (kb * BLOCK_K / kGranKA) % 4;
                const uint32_t sf_byte_b_base = (kb * BLOCK_K / kGranKB) % 4;

                if constexpr (kUsePerNTileX4) {
                    uint32_t b_nt[kNTilesPerWarp][4];
                    uint32_t a_frag[2][kMTilesPerWarp][4];
                    sf_t sfb_hoisted[kNTilesPerWarp];
                    sf_t sfa_hoisted[kMTilesPerWarp];
                    sf_t sfb_step[kNTilesPerWarp];
                    sf_t sfa_step[2][kMTilesPerWarp];

                    if constexpr (kGranKB >= BLOCK_K) {
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                            auto packed = sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id);
                            if constexpr (kIsFP4) {
                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_b_base);
                                sfb_hoisted[nt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                            } else {
                                sfb_hoisted[nt] = sm120_mma::extract_sf_byte(packed, sf_byte_b_base);
                            }
                        }
                    }
                    if constexpr (kGranKA >= BLOCK_K) {
                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            auto packed = sm120::load_sf(smem_sfa[stage],
                                (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8);
                            if constexpr (kIsFP4) {
                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_a_base);
                                sfa_hoisted[mt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                            } else {
                                sfa_hoisted[mt] = sm120_mma::extract_sf_byte(packed, sf_byte_a_base);
                            }
                        }
                    }

                    static constexpr uint32_t kKStepPairs_tail = kKSteps / 2;
                    #pragma unroll
                    for (uint32_t kp = 0; kp < kKStepPairs_tail; ++kp) {
                        const uint32_t ks_base = kp * 2;
                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                            sm120::load_a_fragment(a_frag[0][mt], smem_a[stage], a_ctx[mt], lane_idx, ks_base, kLdmK);
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt)
                            sm120::load_b_per_ntile_x4(b_nt[nt], smem_b[stage], b_ctx[nt], lane_idx, kp, kLdmK * 2);

                        auto load_sf_for_step_tail = [&](uint32_t ks, int sf_buf) {
                            if constexpr (kGranKA < BLOCK_K or kGranKB < BLOCK_K) {
                                const uint32_t sf_step = kb * kKSteps + ks;
                                if constexpr (kIsFP4) {
                                    const uint32_t sf_byte_b = (sf_step * MMA_K / kGranKB) % 4;
                                    const uint32_t sf_byte_a = (sf_step * MMA_K / kGranKA) % 4;
                                    if constexpr (kGranKB < BLOCK_K) {
                                        #pragma unroll
                                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                            auto packed = sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id);
                                            if constexpr (kGranKB <= 32)
                                                sfb_step[nt] = sm120_mma::extract_sf_pair(packed, sf_byte_b);
                                            else {
                                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_b);
                                                sfb_step[nt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                                            }
                                        }
                                    }
                                    if constexpr (kGranKA < BLOCK_K) {
                                        #pragma unroll
                                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                                            auto packed = sm120::load_sf(smem_sfa[stage],
                                                (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8);
                                            if constexpr (kGranKA <= 32)
                                                sfa_step[sf_buf][mt] = sm120_mma::extract_sf_pair(packed, sf_byte_a);
                                            else {
                                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_a);
                                                sfa_step[sf_buf][mt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                                            }
                                        }
                                    }
                                } else {
                                    const uint32_t sf_byte_b = (sf_step * MMA_K / kGranKB) % 4;
                                    const uint32_t sf_byte_a = (sf_step * MMA_K / kGranKA) % 4;
                                    if constexpr (kGranKB < BLOCK_K) {
                                        #pragma unroll
                                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt)
                                            sfb_step[nt] = sm120_mma::extract_sf_byte(
                                                sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id), sf_byte_b);
                                    }
                                    if constexpr (kGranKA < BLOCK_K) {
                                        #pragma unroll
                                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                                            sfa_step[sf_buf][mt] = sm120_mma::extract_sf_byte(
                                                sm120::load_sf(smem_sfa[stage],
                                                    (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8), sf_byte_a);
                                    }
                                }
                            }
                        };

                        load_sf_for_step_tail(ks_base, 0);

                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt)
                            sm120::load_a_fragment(a_frag[1][mt], smem_a[stage], a_ctx[mt], lane_idx, ks_base + 1, kLdmK);

                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            const sf_t sfa0 = (kGranKA >= BLOCK_K) ? sfa_hoisted[mt] : sfa_step[0][mt];
                            #pragma unroll
                            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                float (&d)[4] = *reinterpret_cast<float(*)[4]>(&accum[(mt * kNTilesPerWarp + nt) * MMA_ACCUM]);
                                const sf_t sfb = (kGranKB >= BLOCK_K) ? sfb_hoisted[nt] : sfb_step[nt];
                                if constexpr (kIsFP4)
                                    sm120_mma::fp4_mma_block_scaled(d, a_frag[0][mt], b_nt[nt][0], b_nt[nt][1], sfa0, sfb);
                                else
                                    sm120_mma::fp8_mma_block_scaled(d, a_frag[0][mt], b_nt[nt][0], b_nt[nt][1], sfa0, sfb);
                            }
                        }

                        load_sf_for_step_tail(ks_base + 1, 1);

                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            const sf_t sfa1 = (kGranKA >= BLOCK_K) ? sfa_hoisted[mt] : sfa_step[1][mt];
                            #pragma unroll
                            for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                                float (&d)[4] = *reinterpret_cast<float(*)[4]>(&accum[(mt * kNTilesPerWarp + nt) * MMA_ACCUM]);
                                const sf_t sfb = (kGranKB >= BLOCK_K) ? sfb_hoisted[nt] : sfb_step[nt];
                                if constexpr (kIsFP4)
                                    sm120_mma::fp4_mma_block_scaled(d, a_frag[1][mt], b_nt[nt][2], b_nt[nt][3], sfa1, sfb);
                                else
                                    sm120_mma::fp8_mma_block_scaled(d, a_frag[1][mt], b_nt[nt][2], b_nt[nt][3], sfa1, sfb);
                            }
                        }
                    }
                } else {
                    sm120::SwizzleContext<kSwizzleBMode> b_ctx[kBKMajor ? kNTilesPerWarp : 1];
                    if constexpr (kBKMajor) {
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                            int b_row = (lane_idx & 7) + (n_tile_base + nt) * 8;
                            b_ctx[nt].init(b_row, kSMEMKBytes);
                        }
                    }
                    uint32_t a_frag[2][kMTilesPerWarp][4];
                    uint32_t b_tile[2][kNTilesPerWarp][2];
                    sf_t sfa_bytes[2][kMTilesPerWarp];
                    sf_t sfb_bytes[2][kNTilesPerWarp];
                    sf_t sfa_hoisted[kMTilesPerWarp];
                    sf_t sfb_hoisted[kNTilesPerWarp];

                    if constexpr (kGranKB >= BLOCK_K) {
                        #pragma unroll
                        for (uint32_t nt = 0; nt < kNTilesPerWarp; ++nt) {
                            auto packed = sm120::load_sf(smem_sfb[stage], (n_tile_base + nt) * MMA_N + group_id);
                            if constexpr (kIsFP4) {
                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_b_base);
                                sfb_hoisted[nt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                            } else {
                                sfb_hoisted[nt] = sm120_mma::extract_sf_byte(packed, sf_byte_b_base);
                            }
                        }
                    }
                    if constexpr (kGranKA >= BLOCK_K) {
                        #pragma unroll
                        for (uint32_t mt = 0; mt < kMTilesPerWarp; ++mt) {
                            auto packed = sm120::load_sf(smem_sfa[stage],
                                (m_tile_base + mt) * MMA_M + group_id + (thread_id & 1) * 8);
                            if constexpr (kIsFP4) {
                                uint8_t b = sm120_mma::extract_sf_byte(packed, sf_byte_a_base);
                                sfa_hoisted[mt] = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
                            } else {
                                sfa_hoisted[mt] = sm120_mma::extract_sf_byte(packed, sf_byte_a_base);
                            }
                        }
                    }

