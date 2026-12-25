        while (true) {
            uint32_t tag = 0xffffffffu;
            uint32_t packed_aux = 0u;
            if (role_id == 1) {
                dyn_free_barriers[dyn_slot]->wait(dyn_phase ^ 1u);
                if (lane_idx == 0) {
                    auto try_claim_ready_l2 = [&]() -> bool {
                        uint32_t cur_l2 = ptx::ld_volatile(l2_cursor_ptr);
                        const uint32_t avail_l2 = ptx::ld_acq(ready_l2_avail_ptr);
                        while (cur_l2 < avail_l2) {
                            const uint32_t old = atomicCAS(l2_cursor_ptr, cur_l2, cur_l2 + 1u);
                            if (old == cur_l2) {
                                tag = 0x80000000u | cur_l2;
                                return true;
                            }
                            cur_l2 = old;
                        }
                        return false;
                    };
                    auto try_claim_l1 = [&]() -> bool {
                        if (total_l1_tiles <= kNumSMs)
                            return false;
                        if (kNumSMs + ptx::ld_volatile(l1_cursor_ptr) >= total_l1_tiles)
                            return false;
                        const uint32_t my_l1 = kNumSMs + ptx::atomic_add(l1_cursor_ptr, 1u);
                        if (my_l1 < total_l1_tiles) {
                            tag = my_l1;
                            return true;
                        }
                        return false;
                    };

                    constexpr bool kBalancedSplit = (kWeaveSm90InterleaveMode == 2 or kWeaveSm90InterleaveMode == 3);
                    const bool prefer_l2 = kBalancedSplit ? ((sm_idx & 1u) == 0u) : true;
                    bool claimed = false;
                    if (prefer_l2) {
                        claimed = try_claim_ready_l2();
                        if (not claimed) claimed = try_claim_l1();
                    } else {
                        claimed = try_claim_l1();
                        if (not claimed) claimed = try_claim_ready_l2();
                    }

                    if (not claimed) {
                        // All L1 tiles have now been claimed across the grid; claim remaining L2 tile via atomicAdd!
                        const uint32_t my_l2 = ptx::atomic_add(l2_cursor_ptr, 1u);
                        if (my_l2 < total_l2_tiles) {
                            tag = 0x80000000u | my_l2;
                        } else {
                            tag = 0xffffffffu;
                        }
                    }

                    if (tag != 0xffffffffu and (tag & 0x80000000u) != 0u) {
                        const uint32_t r_mb = (tag & 0x7fffffffu) / kL2BlockNs;
                        do {
                            packed_aux = ptx::ld_acq(interleave_ready_mb_queue + r_mb);
                        } while (packed_aux == 0u);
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
    };

    const auto for_each_selected_block_role = [&](const int role_id, const uint32_t& fused_tid, auto&& func) {
        if constexpr (MegaMoEPhase::is_fused) {
            // The ONLY fused path: barrier-free L1<->L2 interleave.  Every L2 tile
            // waits only on the K-block readiness bits of the L1 tiles it consumes
            // (red.release.gpu.or by the L1 epilogue, ld.acquire by TMA-A).
            run_interleaved_l1_l2_blocks(role_id, fused_tid, func);
        } else if constexpr (MegaMoEPhase::runs_linear1) {
            SM90_MOE_PROF_ROLE_PHASE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
            run_single_phase_blocks(true, role_id, func);
            SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, true);
        } else {
            SM90_MOE_PROF_ROLE_PHASE_BEGIN(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
            run_single_phase_blocks(false, role_id, func);
            SM90_MOE_PROF_ROLE_PHASE_END(MegaMoEPhase, sm_idx, role_id, fused_tid, false);
        }
    };

    // Converts a cleanup range (pool block offset in this phase's BLOCK_M units and
    // #m-blocks) into l1_full_count units (WEAVE_BLOCK_M_L1) for the split L2 kernel
    // of a decoupled-BLOCK_M launch.  Identity when both phases share BLOCK_M.
    const auto to_l1_count_units = [&](uint32_t& pool_off, uint32_t& num_mb, const uint32_t num_tokens_e) {
        if constexpr (kL1CountBlockM != BLOCK_M) {
            pool_off = (pool_off * BLOCK_M) / kL1CountBlockM;
            num_mb = math::ceil_div(num_tokens_e, kL1CountBlockM);
        }
    };

    const auto cleanup_workspace = [&]() {
        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if constexpr (kWeaveSm90DedupDisp) {
            constexpr uint32_t kDedupWords = kNumRanks * kNumMaxTokensPerRank;
            auto* dedup_base = workspace.get_l1_empty_count_ptr(0);
            auto* dedup_vec = reinterpret_cast<uint4*>(dedup_base);
            const uint32_t gtid = sm_idx * kNumDispatchThreads + thread_idx;
            const uint32_t gstride = kNumSMs * kNumDispatchThreads;
            for (uint32_t q = gtid; q < kDedupWords / 4u; q += gstride) {
                uint4 cur;
                asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(cur.x), "=r"(cur.y), "=r"(cur.z), "=r"(cur.w)
                             : "l"(dedup_vec + q));
                if ((cur.x | cur.y | cur.z | cur.w) != 0u) {
                    dedup_vec[q] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr ((kDedupWords % 4u) != 0u) {
                for (uint32_t idx = (kDedupWords & ~3u) + gtid; idx < kDedupWords; idx += gstride) {
                    uint32_t w = 0u;
                    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w) : "l"(dedup_base + idx));
                    if (w != 0u) {
                        dedup_base[idx] = 0u;
                    }
                }
            }
        }
        if (sm_idx == 0) {
            if constexpr (kWeaveSm90DynSched) {
                if (thread_idx == 0) {
                    if constexpr (kWeaveSm90FastClean) {
                        uint32_t* l1_tc = workspace.get_l1_task_count_ptr();
                        uint32_t* l2_tc = workspace.get_l2_task_count_ptr();
                        if (*l1_tc != 0u) *l1_tc = 0u;
                        if (*l2_tc != 0u) *l2_tc = 0u;
                    } else {
                        *workspace.get_l1_task_count_ptr() = 0u;
                        *workspace.get_l2_task_count_ptr() = 0u;
                    }
                    if constexpr (kWeaveSm90InterleaveActive) {
                        *workspace.get_shared_l1_task_count_ptr() = 0u;
                        *workspace.get_shared_l2_task_count_ptr() = 0u;
                        *workspace.get_l1_tiles_done_count_ptr() = 0u;
                    }
                }
                if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode == 4) {
                    for (uint32_t w = thread_idx; w < kNumExpertWaves; w += kNumDispatchThreads) {
                        interleave_wave_cursor_base[w] = 0u;
                    }
                }
            }
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
        } else if constexpr (kWeaveSm90FastClean) {
            DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                uint32_t num_recv_tokens = 0u;
                if constexpr (kWeaveSm90UseExpertCache) {
                    num_recv_tokens = smem_expert_cache->recv_tokens[i];
                } else {
                    num_recv_tokens = scheduler.get_num_tokens(i);
                }

                // Always clear expert_recv_count_sum_ptr(i) because upper 32 bits hold (kNumSMs * kNumRanks).
                if (warp_idx == 0 and lane_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                }

                // Skip pool offset reduction, stats atomic, and l1_full_count loop when expert received 0 tokens.
                if (num_recv_tokens > 0u) {
                    if constexpr (MegaMoEPhase::one_warp_cleanup) {
                        if (warp_idx == 0) {
                            uint32_t num_recv_m_blocks = 0u;
                            uint32_t cleanup_pool_block_offset = 0u;
                            if constexpr (kWeaveSm90UseExpertCache) {
                                num_recv_m_blocks = (kTailFuseMax > 0u)
                                    ? math::ceil_div(num_recv_tokens, BLOCK_M)
                                    : smem_expert_cache->m_blocks[i];
                                cleanup_pool_block_offset = smem_expert_cache->pool_block_offset[i];
                            } else {
                                num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                                cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                            }
                            to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);
                            if (lane_idx == 0 and cumulative_local_expert_recv_stats != nullptr) {
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                            }
                            if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                                if (lane_idx == 0) interleave_l1_done_base[i] = 0u;
                            }
                            for (uint32_t j = lane_idx; j < num_recv_m_blocks; j += 32u) {
                                *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                                if constexpr (kWeaveSm90InterleaveActive) {
                                    interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                    if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                        interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                    }
                                }
                            }
                            __syncwarp();
                        }
                    } else {
                        uint32_t num_recv_m_blocks = 0u;
                        uint32_t cleanup_pool_block_offset = 0u;
                        if constexpr (kWeaveSm90UseExpertCache) {
                            num_recv_m_blocks = (kTailFuseMax > 0u)
                                ? math::ceil_div(num_recv_tokens, BLOCK_M)
                                : smem_expert_cache->m_blocks[i];
                            cleanup_pool_block_offset = smem_expert_cache->pool_block_offset[i];
                        } else {
                            num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                            cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                        }
                        to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);
                        if (warp_idx == 1) {
                            if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr) {
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                            }
                            __syncwarp();
                        }
                        if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                            if (thread_idx == 0) interleave_l1_done_base[i] = 0u;
                        }
                        for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                            *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                            if constexpr (kWeaveSm90InterleaveActive) {
                                interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                    interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }
        } else {
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const auto num_recv_tokens = static_cast<uint32_t>(
                    *workspace.get_expert_recv_count_sum_ptr(i));
                uint32_t num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);
                uint32_t cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);
                to_l1_count_units(cleanup_pool_block_offset, num_recv_m_blocks, num_recv_tokens);

                if constexpr (!MegaMoEPhase::one_warp_cleanup)
                    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if constexpr (MegaMoEPhase::one_warp_cleanup) {
                    if (warp_idx == 0) {
                        if (lane_idx == 0) {
                            *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                            if (cumulative_local_expert_recv_stats != nullptr)
                                ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                        }
                    }
                } else {
                    if (warp_idx == 0) {
                        *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                    } else if (warp_idx == 1) {
                        if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                            ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                        __syncwarp();
                    }
                }

                if constexpr (MegaMoEPhase::one_warp_cleanup) {
                    if (warp_idx == 0) {
                        if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                            if (lane_idx == 0 and num_recv_tokens > 0u) interleave_l1_done_base[i] = 0u;
                        }
                        for (uint32_t j = lane_idx; j < num_recv_m_blocks; j += 32) {
                            *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                            if constexpr (kWeaveSm90InterleaveActive) {
                                interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                                if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                    interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                                }
                            }
                        }
                        __syncwarp();
                    }
                } else {
                    if constexpr (kWeaveSm90InterleaveActive and kWeaveSm90InterleaveMode >= 1 and kWeaveSm90InterleaveMode <= 4 and kWeaveSm90InterleaveMode != 3) {
                        if (thread_idx == 0 and num_recv_tokens > 0u) interleave_l1_done_base[i] = 0u;
                    }
                    for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                        *workspace.get_l1_full_count_ptr(cleanup_pool_block_offset + j) = 0;
                        if constexpr (kWeaveSm90InterleaveActive) {
                            interleave_ready_mb_queue[cleanup_pool_block_offset + j] = 0u;
                            if constexpr (kWeaveSm90InterleaveMode == 3 or (kWeaveSm90KbDepInterleave and (2u * L1_OUT_BLOCK_N == BLOCK_K))) {
                                interleave_l1_done_base[cleanup_pool_block_offset + j] = 0u;
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
    };

    constexpr bool kSwizzleScatL2 = ((WG_BLOCK_N % 64u) == 0u);
    const auto get_scat_l2_elem_idx = [](const uint32_t& wg_idx,
                                         const uint32_t& row_in_wg,
                                         const uint32_t& col_in_wg) -> uint32_t {
        if constexpr (kSwizzleScatL2) {
            const uint32_t chunk = col_in_wg >> 3;
            const uint32_t rem   = col_in_wg & 7u;
            const uint32_t row_swz = kSwapABActive ? ((row_in_wg >> 1) & 7u) : (row_in_wg & 7u);
            return wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                   row_in_wg * WG_BLOCK_N +
                   ((chunk ^ row_swz) << 3) + rem;
        } else {
            return wg_idx * WG_BLOCK_M * WG_BLOCK_N +
                   row_in_wg * WG_BLOCK_N + col_in_wg;
        }
    };

    // ---- Global HBM/L2 dedup scatter staging -------------------------------
    // Each logical (dst_rank, token) owns one full BF16 hidden vector in local
    // HBM.  FC2 epilogues merge duplicate local-expert hits per WG-sized column
    // chunk and the final chunk publishes one descriptor to a global FIFO.
    constexpr uint32_t kHbmScatterChunks = kHidden / WG_BLOCK_N;
    DG_STATIC_ASSERT(kHidden % WG_BLOCK_N == 0,
                     "Scatter staging expects whole WG column chunks");
    DG_STATIC_ASSERT((WG_BLOCK_N % 16u) == 0u,
                     "Scatter staging expects 16-lane row coverage");
    DG_STATIC_ASSERT(kHbmScatterChunks <= kHidden / 64u,
                     "Scatter chunk counter capacity must cover WG chunks");

    auto* const hbm_stage_base = reinterpret_cast<uint8_t*>(workspace.get_scatter_stage_ptr());
    auto* const hbm_queue_desc = workspace.get_scatter_queue_desc_ptr();
    auto* const hbm_queue_ready = workspace.get_scatter_queue_ready_ptr();
    auto* const hbm_chunk_count_base = workspace.get_scatter_chunk_count_ptr();
    auto* const hbm_chunks_done_base = workspace.get_scatter_chunks_done_ptr();
    auto* const hbm_queue_tail = workspace.get_scatter_queue_tail_ptr();
    auto* const hbm_queue_head = workspace.get_scatter_queue_head_ptr();
    auto* const hbm_queue_completed = workspace.get_scatter_queue_completed_ptr();
    auto* const hbm_epilogue_done = workspace.get_scatter_epilogue_done_ptr();
    const uint32_t hbm_max_chunks = workspace.get_max_scatter_chunks();

    // Per-token streaming-Combine counters for the comm_owned SMEM engine.  Both
    // arrays live in the HBM scatter-queue control region, which the workspace
    // allocates unconditionally and this path never otherwise touches:
    //   arrival[token * kStreamRowBlocks + col_block] -- on the DESTINATION rank,
    //       counts the top-k rows whose col_block slice has landed;
    //   claim[token] -- local bitmask of column blocks already reduced.
    // arrival needs num_tokens * kStreamRowBlocks words, so it must take the
    // per-slot x per-chunk counter array (num_scatter_slots * max_scatter_chunks);
    // the flat num_scatter_slots array is only wide enough for claim.
    auto* const stream_arrival = workspace.get_scatter_chunk_count_ptr();
    auto* const stream_claim = workspace.get_scatter_chunks_done_ptr();
    DG_STATIC_ASSERT((not kSmemStreamCombineActive) or
                     (kNumMaxTokensPerRank * kStreamRowBlocks <=
                          kNumRanks * kNumMaxTokensPerRank * (kHidden / 64u) and
                      kNumMaxTokensPerRank <= kNumRanks * kNumMaxTokensPerRank),
                     "Streaming Combine arrival/claim words must fit the scatter control region");

    const auto hbm_scatter_slot_idx = [](const uint32_t& dst_rank,
                                         const uint32_t& dst_token) -> uint32_t {
        return dst_rank * kNumMaxTokensPerRank + dst_token;
    };

    const auto hbm_enqueue_descriptor = [&](const uint32_t& slot,
                                            const uint32_t& dst_rank,
                                            const uint32_t& dst_token,
                                            const uint32_t& dst_topk) {
        const uint32_t ticket = ptx::atomic_add(hbm_queue_tail, 1u);
        auto* desc = hbm_queue_desc + ticket;
        desc->dst_rank = dst_rank;
        desc->token = dst_token;
        desc->topk = dst_topk;
        desc->reserved = slot;
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(hbm_queue_ready + ticket), "r"(1u) : "memory");
    };

    // Non-blocking probe of a scatter-handoff mbarrier phase (7.2a gap Reduce):
    // try_wait with a short suspend hint returns true once the phase completed,
    // false after <= ~128 ns, so the caller can interleave Reduce work.  The
    // result is per lane; the caller makes it warp-uniform and flips the parity.
    const auto scat_bar_try_wait = [](cutlass::arch::ClusterTransactionBarrier* bar,
                                      const uint32_t parity) -> bool {
        uint32_t done;
        asm volatile(
            "{\n\t"
            ".reg .pred P1;\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, 128;\n\t"
            "selp.u32 %0, 1, 0, P1;\n\t"
            "}\n\t"
            : "=r"(done)
            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(parity)
            : "memory");
        return done != 0u;
    };

