                            uint32_t is_chunk_last = 0u;
                            if (ticket == 0u) {
                                write_stage_vec();
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    // Merge init-done (0x40000000) and contributor-done (0x00010000)
                                    // into ONE release atomic instead of two separate fence+atomic pairs!
                                    const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x40010000u);
                                    is_chunk_last =
                                        ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                }
                            } else {
                                if (lane_in_row == 0u) {
                                    while ((ptx::ld_acq(cnt_ptr) & 0x40000000u) == 0u) {
                                        __nanosleep(50);
                                    }
                                }
                                __syncwarp(half_mask);
                                auto* stage_bf162 = reinterpret_cast<__nv_bfloat162*>(stage_ptr);
                                const auto* smem_bf162 =
                                    reinterpret_cast<const __nv_bfloat162*>(smem_ptr);
                                #pragma unroll
                                for (uint32_t p = 0; p < kScatterBytesPerLane / 4u; ++p) {
                                    atomicAdd(stage_bf162 + p, smem_bf162[p]);
                                }
                                asm volatile("fence.release.gpu;" ::: "memory");
                                __syncwarp(half_mask);
                                if (lane_in_row == 0u) {
                                    const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x00010000u);
                                    is_chunk_last =
                                        ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                }
                            }
                            is_chunk_last = __shfl_sync(half_mask, is_chunk_last, half_base_lane);
                            if (is_chunk_last) {
                                if (lane_in_row == 0u) {
                                    // Lock-free local-dedup memory-order hardening (merged
                                    // from 7e33e16): every duplicate hit publishes its bf16x2
                                    // merge with fence.release.gpu + atom.release on cnt_ptr,
                                    // so the last contributor must ACQUIRE cnt_ptr before
                                    // releasing hbm_chunks_done.  Without this acquire the comm
                                    // warp that later drains the queue could read the staging
                                    // slot before a peer epilogue warpgroup's merge is visible.
                                    (void)ptx::ld_acq(cnt_ptr);
                                    asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                    const uint32_t prev_done = ptx::atomic_add_acq_rel_gpu(
                                        hbm_chunks_done_base + slot, 1u);
                                    if (prev_done + 1u == kHbmScatterChunks) {
                                        hbm_chunks_done_base[slot] = 0u;
                                        hbm_enqueue_descriptor(slot, dst_rank_idx,
                                                               dst_token_idx, leader_topk_idx);
                                    }
                                    *cnt_ptr = 0u;
                                }
                            }
                            __syncwarp(half_mask);
                            continue;
                        }
                        if constexpr (not kScatterOwnerComm) {
                        if constexpr (kDedupScatActive) {
                            const uint32_t dup_count = (raw_topk_meta >> 16) & 0xffu;
                            const uint32_t leader_topk_idx = (raw_topk_meta >> 8) & 0xffu;
                            if (dst_rank_idx != sym_buffer.rank_idx and dup_count >= 2u) {
                                uint32_t* cnt_ptr = workspace.get_src_token_topk_idx_ptr(
                                    l2_wg_tile_idx / 6u,
                                    dst_rank_idx,
                                    (2u + (l2_wg_tile_idx % 6u)) * kNumMaxTokensPerRank + dst_token_idx);
                                uint32_t ticket = 0u;
                                if (lane_in_row == 0u) {
                                    ticket = ptx::atomic_add(cnt_ptr, 1u) & 0xffu;
                                }
                                ticket = __shfl_sync(half_mask, ticket, half_base_lane);

                                auto* stage_base = reinterpret_cast<uint8_t*>(l1_token_buffer.get_base_ptr()) +
                                    (static_cast<uint64_t>(dst_rank_idx * kNumMaxTokensPerRank + dst_token_idx) *
                                     kHidden * kCombineElementBytes) +
                                    n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane;

                                if (ticket == 0u) {
                                    if constexpr (kScatterBytesPerLane == 32) {
                                        reinterpret_cast<uint4*>(stage_base)[0] = reinterpret_cast<const uint4*>(smem_ptr)[0];
                                        reinterpret_cast<uint4*>(stage_base)[1] = reinterpret_cast<const uint4*>(smem_ptr)[1];
                                    } else if constexpr (kScatterBytesPerLane == 16) {
                                        *reinterpret_cast<uint4*>(stage_base) = *reinterpret_cast<const uint4*>(smem_ptr);
                                    } else {
                                        *reinterpret_cast<uint2*>(stage_base) = *reinterpret_cast<const uint2*>(smem_ptr);
                                    }
                                    __syncwarp(half_mask);
                                    if (lane_in_row == 0u) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        ptx::atomic_add_rel(cnt_ptr, 0x40010000u);
                                    }
                                    __syncwarp(half_mask);
                                } else {
                                    if (lane_in_row == 0u) {
                                        while ((ptx::ld_acq(cnt_ptr) & 0x40000000u) == 0u) {}
                                    }
                                    __syncwarp(half_mask);
                                    auto* stage_bf162 = reinterpret_cast<__nv_bfloat162*>(stage_base);
                                    const auto* smem_bf162 = reinterpret_cast<const __nv_bfloat162*>(smem_ptr);
                                    #pragma unroll
                                    for (uint32_t p = 0; p < kScatterBytesPerLane / 4u; ++ p) {
                                        atomicAdd(stage_bf162 + p, smem_bf162[p]);
                                    }
                                    __syncwarp(half_mask);
                                    uint32_t is_last = 0u;
                                    if (lane_in_row == 0u) {
                                        asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        const uint32_t prev_fin = ptx::atomic_add_rel(cnt_ptr, 0x00010000u);
                                        is_last = ((((prev_fin >> 16) & 0xffu) + 1u) == dup_count) ? 1u : 0u;
                                        if (is_last) {
                                            (void)ptx::ld_acq(cnt_ptr);
                                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                                        }
                                    }
                                    is_last = __shfl_sync(half_mask, is_last, half_base_lane);
                                    if (is_last) {
                                        const auto dst_token = combine_token_buffer.get_rank_buffer(leader_topk_idx)
                                                               .get_data_buffer(dst_token_idx);
                                        auto dst_ptr = math::advance_ptr<uint8_t>(
                                            dst_token.get_base_ptr(),
                                            n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane);
                                        auto mapped_dst_ptr = sym_buffer.map(dst_ptr, dst_rank_idx);
                                        if constexpr (kScatterBytesPerLane == 32) {
                                            const auto p0 = reinterpret_cast<const uint4*>(stage_base)[0];
                                            const auto p1 = reinterpret_cast<const uint4*>(stage_base)[1];
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            reinterpret_cast<uint4*>(mapped_dst_ptr)[0] = p0;
                                            reinterpret_cast<uint4*>(mapped_dst_ptr)[1] = p1;
                                        } else if constexpr (kScatterBytesPerLane == 16) {
                                            const auto p0 = *reinterpret_cast<const uint4*>(stage_base);
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            *reinterpret_cast<uint4*>(mapped_dst_ptr) = p0;
                                        } else {
                                            const auto p0 = *reinterpret_cast<const uint2*>(stage_base);
                                            __syncwarp(half_mask);
                                            if (lane_in_row == 0u) *cnt_ptr = 0u;
                                            *reinterpret_cast<uint2*>(mapped_dst_ptr) = p0;
                                        }
                                    }
                                }
                                continue;
                            }
                        }

                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        auto dst_ptr = math::advance_ptr<uint8_t>(
                            dst_token.get_base_ptr(),
                            n_idx * kCombineElementBytes + lane_in_row * kScatterBytesPerLane);
                        auto mapped_dst_ptr = sym_buffer.map(dst_ptr, dst_rank_idx);

                        if constexpr (kScatterBytesPerLane == 32) {
                            const auto packed0 = *reinterpret_cast<uint4*>(smem_ptr);
                            const auto packed1 = *(reinterpret_cast<uint4*>(smem_ptr) + 1);
                            reinterpret_cast<uint4*>(mapped_dst_ptr)[0] = packed0;
                            reinterpret_cast<uint4*>(mapped_dst_ptr)[1] = packed1;
                        } else if constexpr (kScatterBytesPerLane == 16) {
                            const auto packed = *reinterpret_cast<uint4*>(smem_ptr);
                            *reinterpret_cast<uint4*>(mapped_dst_ptr) = packed;
                        } else if constexpr (kScatterBytesPerLane == 8) {
                            const auto packed = *reinterpret_cast<uint2*>(smem_ptr);
                            *reinterpret_cast<uint2*>(mapped_dst_ptr) = packed;
                        } else {
                            DG_STATIC_ASSERT(kScatterBytesPerLane == 4,
                                             "Unexpected L2 scatter width");
                            *reinterpret_cast<uint32_t*>(mapped_dst_ptr) =
                                *reinterpret_cast<uint32_t*>(smem_ptr);
                        }
                        } // end if constexpr (not kScatterOwnerComm)
                    }

                    if constexpr (kWeaveSm90FastSwapL2 and not kWeaveSm90InterleaveActive) {
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                    } else if constexpr (not kWeaveSm90InterleaveActive) {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    }
                }
                } // end if (row_block_offset < valid_m) on L2
                } // end if (not use_hybrid_tail) on L2
                if constexpr (kTailFuseMax > 0u) {
                    if (use_supertile) {
                        const uint32_t tail_m = valid_m - BLOCK_M;
                        run_hybrid_tail_l2_epilogue.template operator()<kTailChunksConst, kTailH1OffConst>(
                            supertile_tail_final, m_idx + BLOCK_M, tail_m);
                    }
                }
                if constexpr (kWeaveSm90InterleaveActive and
                              (not kScatDispActive or kHbmScatQueueActive) and
                              (not kDirectL2Scatter)) {
                    // CTA-wide barrier protects smem_cd_base across interleaved L2 -> L1
                    // transitions (only where the L2 tile is staged in smem_cd_base).
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }
            }
            SM90_MOE_PROF_TILE_STORE_END(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx,
                                    is_linear1_phase, local_expert_idx, m_block_idx, n_block_idx,
                                    kScatterOwnerComm);
        });

        if constexpr (kWeaveSm90DeferL1Tma) {
            if (l1_tma_pending) {
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                l1_tma_pending = false;
            }
        }

        if constexpr (!MegaMoEPhase::runs_linear2) {
            SM90_MOE_PROF_MATH_CLOSE(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            return;
        }

        if constexpr (kHbmScatQueueActive) {
            // Every epilogue warpgroup has published its staging chunks. Signal
            // the throttled drainer; under chunked combine sync we skip the
            // rendezvous and stream Combine concurrently with tail Scatter.
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            if (epilogue_thread_idx == 0u) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                ptx::red_add_rel(hbm_epilogue_done, 1u);
            }
            if constexpr (not kCombineSyncChunkActive) {
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads,
                                    kDispatchWithEpilogueBarrierIdx);
            }
        } else if constexpr (kScatDispActive) {
            if (not scat_slot_free) {
                sm90_fp8_mega_moe_scat_bar_wait(scat_free_bar, math_scat_phase);
                scat_slot_free = true;
            }
            if (epilogue_warp_idx == 0 and lane_idx == 0) {
                ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 1u);
            }
            __syncwarp();
            if (lane_idx == 0) {
                sm90_fp8_mega_moe_scat_bar_arrive(scat_ready_bar);
            }
            ptx::sync_unaligned(kScatHandoffSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        } // end kRoleMode != 3 (GEMM + Epilogue/Scatter)
        if constexpr (!MegaMoEPhase::runs_linear2 or kRoleMode == 2) {
            return;
        }

        // Combine
        if constexpr (kSmemStreamCombineActive) {
            // Zero-grid_sync Scatter -> Combine handoff.  This CTA's own last
            // GEMM2 tile has been handed to its scatter warps (scat_meta.w = 1
            // above, ordered by the post-terminate Dispatch<->Epilogue
            // rendezvous), so the whole CTA meets at the CTA-local all-warp
            // barrier and enters the ready-gated tail at once: NO all-SM grid
            // sync and NO cross-rank before-combine NVLink barrier.  Every item
            // is reduced only after its arrival counter (published by the
            // peers' scatter warps) shows all of its top-k rows.
            const uint32_t epi_warp_in_cta =
                kNumDispatchWarps + kNumMMANonEpilogueWarps + epilogue_warp_idx;
            SM90_MOE_PROF_CHUNKED_COMBINE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            // Release the mid-kernel Reduce warps (WEAVE_REDUCE_WARPS > 0) from
            // their streaming sweep (they poll scat_meta.w >= 2); the scatter
            // warps read scat_meta for the last time before the post-terminate
            // rendezvous, so overwriting it here is race-free.
            if (epilogue_warp_idx == 0 and lane_idx == 0)
                ptx::st_shared(scat_meta_ptr, 0u, 0u, 0u, 2u);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            run_stream_smem_tail_combine(epi_warp_in_cta);
            ptx::sync_unaligned(kNumCTAThreads, kAllWarpCombineBarrierIdx);
            // Paired with dispatch's post-tail sync: it may now clean workspace.
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        } else if constexpr (not kCombineSyncChunkActive) {
            // NVLink barrier first: signals remote ranks that this rank's GEMM
            // outputs (NVLink scatter targets) are fully written.
            SM90_MOE_PROF_BEFORE_BAR2(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
            comm::sm90::nvlink_barrier<
                kNumRanks, kNumSMs, kNumEpilogueThreads,
                kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );
            SM90_MOE_PROF_AFTER_BAR2(MegaMoEPhase, sm_idx, epilogue_thread_idx);
            // Sync with dispatch (paired with dispatch's pre-cleanup sync) so that
            // dispatch may now safely clean workspace state.
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            SM90_MOE_PROF_COMBINE_BEGIN(MegaMoEPhase, sm_idx, epilogue_wg_idx, warp_idx_in_wg, lane_idx);
        }

        constexpr uint32_t kNumChunks = kCombineNumChunks;
        constexpr uint32_t kInputChunkBytes = kCombineInputChunkBytes;
        constexpr uint32_t kOutputChunkBytes = kCombineOutputChunkBytes;
        constexpr uint32_t kElemsPerVector = 8;
        constexpr uint32_t kInputVectorBytes = kElemsPerVector * kCombineElementBytes;
        constexpr uint32_t kNumVectorsPerLane =
            kCombineChunkElems / (32 * kElemsPerVector);
        constexpr uint32_t kNumBF16PairsPerVector = kElemsPerVector / 2;
        DG_STATIC_ASSERT(kInputChunkBytes % 16 == 0,
                         "Combine input chunk must be TMA-aligned");
        DG_STATIC_ASSERT(kOutputChunkBytes % 16 == 0,
                         "Combine output chunk must be TMA-aligned");
        DG_STATIC_ASSERT(kCombineChunkElems % (32 * kElemsPerVector) == 0,
                         "Combine chunk must distribute evenly across a warp");
        DG_STATIC_ASSERT(kNumTopk <= 32, "Top-k must fit in a single warp");

        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint8_t>(
                smem_buffer,
                (epilogue_warp_idx + i * kNumEpilogueWarps) * kInputChunkBytes);
        });
        const auto combine_store_buffer = math::advance_ptr<uint4>(smem_buffer,
            2 * kNumEpilogueWarps * kInputChunkBytes +
                epilogue_warp_idx * kOutputChunkBytes);

        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        const auto compute_token_combine_mask = [&](const uint32_t& token_idx) -> uint32_t {
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
            uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);
            if constexpr (kDedupScatActive) {
                bool keep_slot = false;
                if (stored_topk_slot_idx >= 0) {
                    const uint32_t slot_dst_rank = static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank;
                    const uint32_t peer_mask = __match_any_sync(total_mask, slot_dst_rank);
                    const uint32_t leader_lane = static_cast<uint32_t>(__ffs(peer_mask) - 1);
                    keep_slot = kHbmScatQueueActive
                        ? (lane_idx == leader_lane)
                        : ((slot_dst_rank == sym_buffer.rank_idx) or (lane_idx == leader_lane));
                }
                total_mask = __ballot_sync(0xffffffff, keep_slot);
            }
            return total_mask;
        };

        const auto run_flattened_combine = [&]<uint32_t kRunChunks>() {
            constexpr uint32_t kRunChunkElems = kHidden / kRunChunks;
            constexpr uint32_t kRunInputBytes = kCombineInputHiddenBytes / kRunChunks;
            constexpr uint32_t kRunOutputBytes = kCombineOutputHiddenBytes / kRunChunks;
            constexpr uint32_t kRunVecsPerLane = kRunChunkElems / (32u * kElemsPerVector);
            DG_STATIC_ASSERT(kRunInputBytes <= kInputChunkBytes and kRunOutputBytes <= kOutputChunkBytes,
                             "Flattened combine chunk exceeds warp SMEM staging buffer");

            const uint32_t total_items = num_tokens * kRunChunks;
            const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
            uint32_t cached_token = 0xffffffffu;
            uint32_t cached_mask = 0u;
            for (uint32_t work_id = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
                 work_id < total_items;
                 work_id += kNumSMs * kNumEpilogueWarps) {
                const uint32_t token_idx = work_id / kRunChunks;
                const uint32_t chunk = work_id - token_idx * kRunChunks;
                if (token_idx != cached_token) {
                    cached_token = token_idx;
                    cached_mask = compute_token_combine_mask(token_idx);
                }
                const uint32_t input_chunk_byte_offset = chunk * kRunInputBytes;
                const uint32_t output_chunk_byte_offset = chunk * kRunOutputBytes;

                if constexpr (kWeaveSm90RegComb and kRunVecsPerLane <= 2u) {
                    uint32_t mask = cached_mask;
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t slot1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);

                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot1)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                input_chunk_byte_offset));

                        uint4 v0[kRunVecsPerLane];
                        uint4 v1[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j)
                            v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);

