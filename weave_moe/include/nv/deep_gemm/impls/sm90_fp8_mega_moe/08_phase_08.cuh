            // =========================================================================
            constexpr uint32_t kLag = cute::max(1u, cute::min(static_cast<uint32_t>(WEAVE_TASKQ_LAG), kNumExpertsPerRank));
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t head_l1 = smem_expert_cache->l1_tile_prefix[kLag];
            const uint32_t direct_l1 = cute::min(kNumSMs, head_l1);
            uint32_t tag = (sm_idx < direct_l1) ? sm_idx : 0xfffffffeu;

            while (true) {
                if (tag == 0xfffffffeu) {
                    if (total_vtasks <= direct_l1)
                        break;
                    tag = 0xffffffffu;
                    if (role_id == 1) {
                        dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                        if (lane_idx == 0) {
                            const uint32_t vtask = direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                            if (vtask < total_vtasks) {
                                if (vtask < head_l1) {
                                    tag = vtask;
                                } else {
                                    uint32_t j_lo = 0u, j_hi = kNumExpertsPerRank;
                                    while (j_hi - j_lo > 1u) {
                                        const uint32_t j_mid = (j_lo + j_hi) >> 1;
                                        const uint32_t f_mid =
                                            smem_expert_cache->l1_tile_prefix[cute::min(kNumExpertsPerRank, j_mid + kLag)] +
                                            smem_expert_cache->l2_tile_prefix[j_mid];
                                        if (f_mid <= vtask) j_lo = j_mid;
                                        else j_hi = j_mid;
                                    }
                                    const uint32_t f_j =
                                        smem_expert_cache->l1_tile_prefix[cute::min(kNumExpertsPerRank, j_lo + kLag)] +
                                        smem_expert_cache->l2_tile_prefix[j_lo];
                                    const uint32_t off = vtask - f_j;
                                    const uint32_t l2_cnt =
                                        smem_expert_cache->l2_tile_prefix[j_lo + 1u] - smem_expert_cache->l2_tile_prefix[j_lo];
                                    if (off < l2_cnt) {
                                        tag = 0x80000000u | (smem_expert_cache->l2_tile_prefix[j_lo] + off);
                                    } else {
                                        tag = smem_expert_cache->l1_tile_prefix[j_lo + kLag] + (off - l2_cnt);
                                    }
                                }
                            } else {
                                tag = 0xffffffffu;
                            }
                            ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                            dyn_ready_barriers[dyn_slot]->arrive();
                        }
                        tag = __shfl_sync(0xffffffff, tag, 0);
                    } else {
                        dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                        tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                        if (lane_idx == 0)
                            dyn_free_barriers[dyn_slot]->arrive();
                    }
                    advance_dyn_ring();
                    if (tag == 0xffffffffu)
                        break;
                }

                const bool is_l1 = (tag & 0x80000000u) == 0u;
                const uint32_t tile_id = tag & 0x7fffffffu;
                const uint32_t* const tile_prefix =
                    is_l1 ? smem_expert_cache->l1_tile_prefix : smem_expert_cache->l2_tile_prefix;
                uint32_t lo = 0u, hi = kNumExpertsPerRank;
                while (hi - lo > 1u) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (tile_prefix[mid] <= tile_id) lo = mid;
                    else hi = mid;
                }
                const uint32_t local_tile = tile_id - tile_prefix[lo];
                const uint32_t local_expert_idx = smem_expert_cache->exec_expert[lo];
                const uint32_t num_m_blocks = smem_expert_cache->m_blocks[local_expert_idx];
                const uint32_t recv_tokens = smem_expert_cache->recv_tokens[local_expert_idx];
                const uint32_t pool_block_offset = smem_expert_cache->pool_block_offset[local_expert_idx];
                const uint32_t phase_block_ns = is_l1 ? kL1BlockNs : kL2BlockNs;
                const uint32_t phase_block_ks = is_l1 ? kL1BlockKs : kL2BlockKs;
                uint32_t m_block_idx, n_block_idx;
                if constexpr (kWeaveSm90Mcast == 2u) {
                    const uint32_t pair_m = num_m_blocks & ~1u;
                    const uint32_t pair_tiles = pair_m * phase_block_ns;
                    if (local_tile < pair_tiles) {
                        const uint32_t raw_gm = is_l1
                            ? (kWeaveSm90L1GroupM > 1u ? kWeaveSm90L1GroupM : 2u)
                            : (kWeaveSm90L2GroupM > 1u ? kWeaveSm90L2GroupM : 2u);
                        const uint32_t even_gm = (raw_gm >= 2u) ? (raw_gm & ~1u) : 2u;
                        const uint32_t tiles_per_group = even_gm * phase_block_ns;
                        const uint32_t group_id = local_tile / tiles_per_group;
                        const uint32_t in_group = local_tile - group_id * tiles_per_group;
                        const uint32_t group_base_m = group_id * even_gm;
                        const uint32_t rem_m = pair_m - group_base_m;
                        const uint32_t eff_gm = rem_m < even_gm ? rem_m : even_gm;
                        n_block_idx = in_group / eff_gm;
                        m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                    } else {
                        m_block_idx = pair_m;
                        n_block_idx = local_tile - pair_tiles;
                    }
                } else {
                    const uint32_t grp_m = kWeaveSm90SwizzleTiles ? (is_l1 ? kWeaveSm90L1GroupM : kWeaveSm90L2GroupM) : 0u;
                    const bool phase_nmajor = is_l1 ? MegaMoEPhase::l1_nmajor_schedule : MegaMoEPhase::l2_nmajor_schedule;
                    if (grp_m > 1u) {
                        const uint32_t tiles_per_group = grp_m * phase_block_ns;
                        const uint32_t group_id = local_tile / tiles_per_group;
                        const uint32_t in_group = local_tile - group_id * tiles_per_group;
                        const uint32_t group_base_m = group_id * grp_m;
                        const uint32_t rem_m = num_m_blocks - group_base_m;
                        const uint32_t eff_gm = rem_m >= grp_m ? grp_m : rem_m;
                        n_block_idx = in_group / eff_gm;
                        m_block_idx = group_base_m + (in_group - n_block_idx * eff_gm);
                    } else if (phase_nmajor) {
                        n_block_idx = local_tile / num_m_blocks;
                        m_block_idx = local_tile - n_block_idx * num_m_blocks;
                    } else {
                        m_block_idx = local_tile / phase_block_ns;
                        n_block_idx = local_tile - m_block_idx * phase_block_ns;
                    }
                }
                const uint32_t ebm = kWeaveSm90AdaptBm ? smem_expert_cache->expert_bm[local_expert_idx] : BLOCK_M;
                const uint32_t m_start = m_block_idx * ebm;
                const uint32_t valid_m = (kTailFuseMax > 0u and m_block_idx + 1u == num_m_blocks)
                    ? (m_start < recv_tokens ? (recv_tokens - m_start) : 0u)
                    : (m_start < recv_tokens ? cute::min(recv_tokens - m_start, ebm) : 0u);
                SM90_MOE_PROF_INTERLEAVE_TILE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, is_l1);
                func(is_l1, local_expert_idx, phase_block_ks, m_block_idx, n_block_idx,
                     pool_block_offset + m_block_idx, valid_m);
                SM90_MOE_PROF_INTERLEAVE_TILE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, is_l1);
                tag = 0xfffffffeu;
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 6) {
            // =========================================================================
            // Mode 6: Wave-Lagged EPW Pipelining (L1(w+1) before L2(w))!
            //   - W <= 1: exact Mode-5 [L1(0), L2(0)] virtual-task order.
            //   - W >= 2: 2*W sub-waves:
            //       s=0        -> L1(0)
            //       s=1        -> L1(1)
            //       even s>=2  -> L2((s-2)/2)   (except the final sub-wave)
            //       odd  s>=3  -> L1((s+1)/2)
            //       s=2W-1     -> L2(W-1)
            //     hence every L2(w) is lagged by at least one full sub-wave.
            //   - Same Mode-5 K-block bitmask release/wait and workspace cleanup.
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t w0_e_hi = cute::min(kNumExpertsPerRank, kNumExpertsPerWave);
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, smem_expert_cache->l1_tile_prefix[w0_e_hi]);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            while (true) {
                uint32_t tag = 0xffffffffu;
                const uint32_t cta_rank = (kWeaveSm90Mcast == 2u) ? cute::block_rank_in_cluster() : 0u;
                if (role_id == 1 and (kWeaveSm90Mcast != 2u or cta_rank == 0u)) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, kWeaveSm90Mcast);
                        if (vtask < total_vtasks) {
                            if constexpr (kNumExpertWaves <= 1u) {
                                // Exact Mode-5 single-wave order: all L1(0), then all L2(0).
                                if (vtask < total_l1_tiles) {
                                    tag = vtask;
                                } else {
                                    tag = 0x80000000u | (vtask - total_l1_tiles);
                                }
                            } else {
                                uint32_t cum = 0u;
                                #pragma unroll 1
                                for (uint32_t s = 0u; s < 2u * kNumExpertWaves; ++ s) {
                                    bool is_l2 = false;
                                    uint32_t w = 0u;
                                    if (s == 0u) {
                                        is_l2 = false; w = 0u;
                                    } else if (s == 1u) {
                                        is_l2 = false; w = 1u;
                                    } else if (s == 2u * kNumExpertWaves - 1u) {
                                        is_l2 = true; w = kNumExpertWaves - 1u;
                                    } else if ((s & 1u) == 0u) {
                                        is_l2 = true; w = (s - 2u) >> 1;
                                    } else {
                                        is_l2 = false; w = (s + 1u) >> 1;
                                    }
                                    const uint32_t e_lo = w * kNumExpertsPerWave;
                                    const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                                    const uint32_t cnt_s = is_l2
                                        ? (smem_expert_cache->l2_tile_prefix[e_hi] - smem_expert_cache->l2_tile_prefix[e_lo])
                                        : (smem_expert_cache->l1_tile_prefix[e_hi] - smem_expert_cache->l1_tile_prefix[e_lo]);
                                    if (vtask < cum + cnt_s) {
                                        const uint32_t in_sub = vtask - cum;
                                        tag = is_l2
                                            ? (0x80000000u | (smem_expert_cache->l2_tile_prefix[e_lo] + in_sub))
                                            : (smem_expert_cache->l1_tile_prefix[e_lo] + in_sub);
                                        break;
                                    }
                                    cum += cnt_s;
                                }
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        dyn_ready_barriers[dyn_slot]->arrive();
                        if constexpr (kWeaveSm90Mcast == 2u) {
                            const uint32_t peer_tag = (tag == 0xffffffffu) ? 0xffffffffu : (tag + 1u);
                            dsmem_publish_peer_ring(dyn_slot, peer_tag);
                        }
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    if (lane_idx == 0) {
                        if constexpr (kWeaveSm90Mcast == 2u)
                            dyn_free_barriers[dyn_slot]->arrive(0u);
                        else
                            dyn_free_barriers[dyn_slot]->arrive();
                    }
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2_direct_tile(tag & 0x7fffffffu);
                }
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 5) {
            // =========================================================================
            // Mode 5: Official B300-Style `epw` Wave Alternation + `L2KBlockDependency`!
            //   - Tasks alternate per `epw` wave: [Wave w: L1(epw)] -> [Wave w: L2(epw)].
            //   - TMA Warp B claims `vtask` via `atomicAdd` with ZERO global-memory spin,
            //     immediately prefetching L2 weights from HBM while L1 tiles finish!
            //   - TMA Warp A waits ONLY on `1u << k_block_idx` in `interleave_ready_mb_queue`
            //     inside the L2 K-loop, streaming hot L2-cached activations K-block by K-block!
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            const uint32_t w0_e_hi = cute::min(kNumExpertsPerRank, kNumExpertsPerWave);
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, smem_expert_cache->l1_tile_prefix[w0_e_hi]);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            while (true) {
                uint32_t tag = 0xffffffffu;
                if (role_id == 1) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (vtask < total_vtasks) {
                            uint32_t w_lo = 0u, w_hi = kNumExpertWaves;
                            while (w_hi - w_lo > 1u) {
                                const uint32_t w_mid = (w_lo + w_hi) >> 1;
                                const uint32_t e_mid = w_mid * kNumExpertsPerWave;
                                const uint32_t v_mid =
                                    smem_expert_cache->l1_tile_prefix[e_mid] +
                                    smem_expert_cache->l2_tile_prefix[e_mid];
                                if (v_mid <= vtask) w_lo = w_mid;
                                else w_hi = w_mid;
                            }
                            const uint32_t e_lo = w_lo * kNumExpertsPerWave;
                            const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                            const uint32_t v_base =
                                smem_expert_cache->l1_tile_prefix[e_lo] +
                                smem_expert_cache->l2_tile_prefix[e_lo];
                            const uint32_t in_wave = vtask - v_base;
                            const uint32_t w_l1 =
                                smem_expert_cache->l1_tile_prefix[e_hi] -
                                smem_expert_cache->l1_tile_prefix[e_lo];
                            if (in_wave < w_l1) {
                                tag = smem_expert_cache->l1_tile_prefix[e_lo] + in_wave;
                            } else {
                                tag = 0x80000000u | (smem_expert_cache->l2_tile_prefix[e_lo] + (in_wave - w_l1));
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        dyn_ready_barriers[dyn_slot]->arrive();
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    if (lane_idx == 0)
                        dyn_free_barriers[dyn_slot]->arrive();
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2_direct_tile(tag & 0x7fffffffu);
                }
            }
            return;
        }

        if constexpr (kWeaveSm90InterleaveMode == 4 and kWeaveSm90HotColdMode == 0) {
            // =========================================================================
            // Mode 4: Expert-Per-Wave (kNumExpertsPerWave = epw) Interleaved L1/L2 atomicAdd!
            // Virtual task stream:
            //   [Wave 0: L1(epw)] -> [Wave 0: Ready-L2(epw)] ->
            //   [Wave 1: L1(epw)] -> [Wave 1: Ready-L2(epw)] -> ...
            // Single lock-free atomicAdd cursor with ZERO grid_sync hard boundaries!
            // =========================================================================
            const uint32_t total_vtasks = total_l1_tiles + total_l2_tiles;
            uint32_t first_wave_l1 = 0u;
            #pragma unroll 1
            for (uint32_t w = 0u; w < kNumExpertWaves; ++ w) {
                const uint32_t e_lo = w * kNumExpertsPerWave;
                const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                const uint32_t wl1 = smem_expert_cache->l1_tile_prefix[e_hi] - smem_expert_cache->l1_tile_prefix[e_lo];
                if (wl1 > 0u) {
                    first_wave_l1 = wl1;
                    break;
                }
            }
            const uint32_t wave0_direct_l1 = cute::min(kNumSMs, first_wave_l1);
            if (sm_idx < wave0_direct_l1) {
                dispatch_interleaved_l1(sm_idx);
            }
            if (total_vtasks <= wave0_direct_l1)
                return;

            while (true) {
                uint32_t tag = 0xffffffffu;
                uint32_t packed_aux = 0u;
                if (role_id == 1) {
                    dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                    if (lane_idx == 0) {
                        const uint32_t vtask = wave0_direct_l1 + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (vtask < total_vtasks) {
                            uint32_t w_lo = 0u, w_hi = kNumExpertWaves;
                            while (w_hi - w_lo > 1u) {
                                const uint32_t w_mid = (w_lo + w_hi) >> 1;
                                const uint32_t e_mid = w_mid * kNumExpertsPerWave;
                                const uint32_t v_mid =
                                    smem_expert_cache->l1_tile_prefix[e_mid] +
                                    smem_expert_cache->l2_tile_prefix[e_mid];
                                if (v_mid <= vtask) w_lo = w_mid;
                                else w_hi = w_mid;
                            }
                            const uint32_t e_lo = w_lo * kNumExpertsPerWave;
                            const uint32_t e_hi = cute::min(kNumExpertsPerRank, e_lo + kNumExpertsPerWave);
                            const uint32_t v_base =
                                smem_expert_cache->l1_tile_prefix[e_lo] +
                                smem_expert_cache->l2_tile_prefix[e_lo];
                            const uint32_t in_wave = vtask - v_base;
                            const uint32_t w_l1 =
                                smem_expert_cache->l1_tile_prefix[e_hi] -
                                smem_expert_cache->l1_tile_prefix[e_lo];
                            if (in_wave < w_l1) {
                                tag = smem_expert_cache->l1_tile_prefix[e_lo] + in_wave;
                            } else {
                                const uint32_t in_wave_l2 = in_wave - w_l1;
                                const uint32_t wave_mb_base = smem_expert_cache->pool_block_offset[e_lo];
                                const uint32_t r_mb = wave_mb_base + (in_wave_l2 / kL2BlockNs);
                                do {
                                    packed_aux = ptx::ld_acq(interleave_ready_mb_queue + r_mb);
                                } while (packed_aux == 0u);
                                tag = 0x80000000u | in_wave_l2;
                            }
                        } else {
                            tag = 0xffffffffu;
                        }
                        ptx::st_shared(smem_expert_cache->dyn_tile_ring + dyn_slot, tag);
                        ptx::st_shared(smem_expert_cache->dyn_aux_ring + dyn_slot, packed_aux);
                        dyn_ready_barriers[dyn_slot]->arrive();
                    }
                    tag = __shfl_sync(0xffffffff, tag, 0);
                    packed_aux = __shfl_sync(0xffffffff, packed_aux, 0);
                } else {
                    dyn_ready_barriers[dyn_slot]->wait(dyn_phase);
                    tag = ptx::ld_shared(smem_expert_cache->dyn_tile_ring + dyn_slot);
                    packed_aux = ptx::ld_shared(smem_expert_cache->dyn_aux_ring + dyn_slot);
                    if (lane_idx == 0)
                        dyn_free_barriers[dyn_slot]->arrive();
                }
                advance_dyn_ring();
                if (tag == 0xffffffffu)
                    break;
                if ((tag & 0x80000000u) == 0u) {
                    dispatch_interleaved_l1(tag);
                } else {
                    dispatch_interleaved_l2(tag & 0x7fffffffu, packed_aux);
                }
            }
            return;
        }

        // Modes 1..3: Global Ready-L2 / Balanced / M-Block Interleaved atomicAdd
        if (sm_idx < total_l1_tiles) {
            dispatch_interleaved_l1(sm_idx);
        }

