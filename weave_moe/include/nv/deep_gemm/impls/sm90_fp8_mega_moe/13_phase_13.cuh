        if constexpr (MegaMoEPhase::runs_linear2 and not MegaMoEPhase::runs_linear1) {
            SM90_MOE_PROF_SPLIT_L2_PROLOGUE_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            if constexpr (kScatDispActive) {
                if constexpr (kWeaveSm90UseExpertCache) {
                    populate_smem_expert_cache();
                    ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
                } else {
                    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                }
                SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
                run_dispatch_l2_scatter_loop([]() { return false; });
                if constexpr (kWeaveSm90UseExpertCache) {
                    load_scheduler_from_expert_cache();
                } else {
                    scheduler.fetch_expert_recv_count();
                }
                ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            } else {
                if constexpr (kWeaveSm90UseExpertCache) {
                    populate_smem_expert_cache();
                    ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
                    if constexpr (not kWeaveSm90FastClean) {
                        load_scheduler_from_expert_cache();
                    }
                } else {
                    scheduler.fetch_expert_recv_count();
                    ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
                }
                SM90_MOE_PROF_SPLIT_L2_PROLOGUE_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            }
            ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
            SM90_MOE_PROF_DISP_CLEANUP_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, true);
            cleanup_workspace();
            SM90_MOE_PROF_DISP_CLEANUP_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            comm::sm90::nvlink_barrier<
                kNumRanks, kNumSMs, kNumDispatchThreads,
                kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag,
                comm::BarrierTimeoutPolicy::TrapOnly>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                true, false);
            SM90_MOE_PROF_DISP_BAR3_END(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
            SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
            return;
        }
        SM90_MOE_PROF_NOTIFY_BEGIN(MegaMoEPhase, sm_idx, warp_idx, lane_idx);

        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const uint32_t active_disp_sms = kWeaveSm90CompactNotify
            ? cute::min(kNumSMs, cute::max(1u, math::ceil_div(num_tokens, kNumDispatchWarps * kNumTokensPerWarp)))
            : kNumSMs;

        if (not kWeaveSm90CompactNotify or sm_idx < active_disp_sms) {
            // Count tokens per expert
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    const int expert_idx = static_cast<int>(
                        __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
                    if (expert_idx >= 0)
                        atomicAdd_block(smem_expert_count + expert_idx, 1);
                }
                __syncwarp();
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Stake out per-expert SM offsets via global atomic
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                if constexpr (kGridFreeNotify) {
                    // Low 32 bits: slot cursor.  The high 32 bits count the SMs
                    // that have FINISHED their remote sends (bumped below).
                    smem_expert_count[i] = atomicAdd(
                        reinterpret_cast<uint32_t*>(workspace.get_expert_send_count_ptr(i)),
                        smem_expert_count[i]);
                } else {
                    const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
                    smem_expert_count[i] = static_cast<uint32_t>(
                        ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
                }
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Write source token-topk indices (and optional pushed weights / dedup_scat metadata) to remote ranks
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                const bool in_range = (i + (lane_idx / kNumTopk) < num_tokens) and (lane_idx < kNumActivateLanes);
                const int expert_idx = in_range ? static_cast<int>(
                    __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx)) : -1;
                const bool valid_route = expert_idx >= 0;
                uint32_t active_mask = 0u;
                if constexpr (kWeaveSm90DedupScatReq) {
                    active_mask = __ballot_sync(0xffffffff, valid_route);
                }
                if (valid_route) {
                    const uint32_t token_topk_idx = i * kNumTopk + lane_idx;
                    const uint32_t dst_rank_idx = static_cast<uint32_t>(expert_idx) / kNumExpertsPerRank;
                    const auto dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
                    const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                        static_cast<uint32_t>(expert_idx) % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                    uint32_t packed_send = token_topk_idx;
                    if constexpr (kWeaveSm90DedupScatReq) {
                        const uint32_t group_id = lane_idx / kNumTopk;
                        const uint32_t peer_mask = __match_any_sync(active_mask, (group_id << 8) | dst_rank_idx);
                        const uint32_t dup_count = static_cast<uint32_t>(__popc(peer_mask));
                        const uint32_t leader_topk = static_cast<uint32_t>(__ffs(peer_mask) - 1) - group_id * kNumTopk;
                        packed_send = (dup_count << 26) | (leader_topk << 21) | token_topk_idx;
                        if constexpr (kCombineSyncChunkActive) {
                            const uint32_t my_topk_in_group = lane_idx - group_id * kNumTopk;
                            if (my_topk_in_group == leader_topk) {
                                const uint32_t chunk_id = (i + group_id) / kCombineSyncChunk;
                                ptx::atomic_add(
                                    workspace.get_combine_chunk_send_cnt_ptr(dst_rank_idx, chunk_id), 1u);
                            }
                        }
                    }
                    *sym_buffer.map(dst_ptr, dst_rank_idx) = packed_send;
                    if constexpr (kWeaveSm90FastPull) {
                        const uint32_t weight_bits = __float_as_uint(
                            __ldg(input_topk_weights_buffer.get_base_ptr<float>() + token_topk_idx));
                        *sym_buffer.map(dst_ptr + kNumMaxTokensPerRank, dst_rank_idx) = weight_bits;
                    }
                }
                __syncwarp();
            }

            if constexpr (kGridFreeNotify) {
                // Per-expert local SM completion counter (replaces the Notify
                // grid_sync + the before-dispatch-pull NVLink barrier).  After the
                // CTA bar.sync every dispatch thread fences its CTA's remote
                // packed_send / weight stores at sys scope (cumulative over the
                // bar.sync) and bumps the HIGH 32 bits of expert i's send word
                // with a gpu-scope release.  The SM that completes the count
                // (active_disp_sms) is the last local contributor of expert i: it
                // acquires, reads the final slot cursor (low 32 bits), writes the
                // per-(src rank, expert) count to the destination rank and
                // publishes (1 << 32) | count to the destination's per-expert sum
                // with red.release.sys.  The receiver waits until the high word
                // of its sum reaches kNumRanks (populate_smem_expert_cache).
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                ptx::fence_acq_rel_sys();
                #pragma unroll 1
                for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                    auto* const send_word = reinterpret_cast<uint32_t*>(workspace.get_expert_send_count_ptr(i));
                    const uint32_t prev_sms = ptx::atomic_add_rel(send_word + 1, 1u);
                    if (prev_sms + 1u == active_disp_sms) {
                        ptx::fence_acq_rel_sys();
                        const uint64_t local_cnt = ptx::ld_volatile(send_word);
                        const auto dst_rank_idx = i / kNumExpertsPerRank;
                        const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                        *sym_buffer.map(
                            workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                            dst_rank_idx) = local_cnt;
                        const uint64_t send_packet = (1ull << 32) | local_cnt;
                        auto* dst_sum_ptr = sym_buffer.map(
                            workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx);
                        asm volatile("red.release.sys.global.add.u64 [%0], %1;"
                                     :: "l"(dst_sum_ptr), "l"(send_packet) : "memory");
                    }
                }
            }
        }

        uint32_t active_d_warps = kNumDispatchWarps;
        uint32_t hetero_pull_start = sm_idx * kNumDispatchWarps + warp_idx;
        uint32_t hetero_pull_stride = kNumSMs * kNumDispatchWarps;
        uint32_t* hetero_cnt_ptr = nullptr;
        if constexpr (kWeaveSm90HeteroD8D4) {
            uint32_t hw_smid = sm_idx;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(hw_smid));
            const uint32_t norm_smid = (hw_smid < kNumSMs) ? hw_smid : (hw_smid % kNumSMs);
            if constexpr (kNumDispatchWarps == 6u) {
                if constexpr (kWeaveSm90DMaskMode == 1) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 6u : 2u;
                } else if constexpr (kWeaveSm90DMaskMode == 2) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 6u : 2u;
                } else if constexpr (kWeaveSm90DMaskMode == 3) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 6u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 4) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 6u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 5) {
                    active_d_warps = ((hw_smid & 3u) != 3u) ? 6u : 2u;
                }
            } else if constexpr (kNumDispatchWarps == 2u) {
                if constexpr (kWeaveSm90DMaskMode == 1) {
                    active_d_warps = ((hw_smid & 1u) == 0u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 2) {
                    active_d_warps = (norm_smid < (kNumSMs / 2u)) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 3) {
                    active_d_warps = ((hw_smid & 3u) == 0u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 4) {
                    active_d_warps = ((hw_smid & 3u) != 3u) ? 2u : 0u;
                } else if constexpr (kWeaveSm90DMaskMode == 5) {
                    active_d_warps = (norm_smid >= (kNumSMs / 2u)) ? 2u : 0u;
                }
            } else {
                const bool is_d8_sm = (kWeaveSm90DMaskMode == 1) ? ((hw_smid & 1u) == 0u) : (norm_smid < (kNumSMs / 2u));
                active_d_warps = is_d8_sm ? 8u : 4u;
            }
            // Isolated slot in Workspace 128B header padding [48..51] --zero overlap with ring buffers!
            hetero_cnt_ptr = math::advance_ptr<uint32_t>(workspace.base, 48u);
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            if (warp_idx == 0 and lane_idx == 0) {
                const uint32_t w_base = (active_d_warps > 0u)
                    ? ptx::atomic_add_rel(hetero_cnt_ptr, active_d_warps)
                    : 0u;
                ptx::st_shared(smem_expert_count + 0, w_base);
            }
        }

        if constexpr (not kGridFreeNotify) {
        comm::sm90::grid_sync<
            kNumSMs, kDispatchGridSyncIndex,
            comm::BarrierTimeoutPolicy::TrapOnly>(
            workspace, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
        );

        if constexpr (kWeaveSm90HeteroD8D4) {
            if (warp_idx == 0 and lane_idx == 0) {
                ptx::st_shared(smem_expert_count + 1, ptx::ld_acq(hetero_cnt_ptr));
            }
        }

        if (sm_idx == 0) {
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const auto expert_status = *workspace.get_expert_send_count_ptr(i);
                const uint64_t local_cnt = expert_status & 0xffffffffull;
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = local_cnt;
                if constexpr (kWeaveSm90CompactNotify) {
                    const uint64_t send_packet = (static_cast<uint64_t>(kNumSMs) << 32) | local_cnt;
                    auto* dst_sum_ptr = sym_buffer.map(
                        workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx);
                    asm volatile("red.release.sys.global.add.u64 [%0], %1;" :: "l"(dst_sum_ptr), "l"(send_packet) : "memory");
                } else {
                    ptx::atomic_add_sys(
                        sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                        expert_status);
                }
            }
            if constexpr (kCombineSyncChunkActive) {
                const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
                for (uint32_t c = thread_idx; c < num_chunks; c += kNumDispatchThreads) {
                    uint32_t target_ranks = 0u;
                    for (uint32_t sr = 0u; sr < kNumRanks; ++sr) {
                        auto* send_ptr = workspace.get_combine_chunk_send_cnt_ptr(sr, c);
                        const uint32_t cnt = *send_ptr;
                        *send_ptr = 0u;
                        if (cnt > 0u) {
                            *sym_buffer.map(
                                workspace.get_combine_chunk_expected_ptr(sym_buffer.rank_idx, c),
                                sr) = cnt;
                            ++target_ranks;
                        }
                    }
                    *workspace.get_combine_chunk_target_ptr(c) = target_ranks;
                }
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        if constexpr (kWeaveSm90HeteroD8D4) {
            hetero_pull_start = ptx::ld_shared(smem_expert_count + 0) + warp_idx;
            hetero_pull_stride = ptx::ld_shared(smem_expert_count + 1);
        }

        SM90_MOE_PROF_BEFORE_BAR1(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
        comm::sm90::nvlink_barrier<
            kNumRanks, kNumSMs, kNumDispatchThreads,
            kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag,
            comm::BarrierTimeoutPolicy::TrapOnly>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            false, true);
        SM90_MOE_PROF_AFTER_BAR1(MegaMoEPhase, sm_idx, warp_idx, lane_idx);
        } // not kGridFreeNotify

        // CTA 0 evaluates Eq.(1)-(3) on the live post-dispatch histogram and
        // publishes one decision.  Populate SMEM expert cache first so all 78 SMs
        // overlap their cache loads, compute m_out in parallel across warp 0, and
        // avoid single-thread serial scans over 512 global counters.
        if constexpr (kWeaveSm90UseExpertCache) {
            populate_smem_expert_cache();
        }
        if constexpr (kAllWarpHead) {
            // v10 asynchronous policy: publish the SMEM expert cache to the other
            // dispatch warps, then release TMA + Math+Epi at once.  Only SM 0 /
            // warp 0 evaluates the CTA-0 policy below; nobody waits for it here.
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }
        if constexpr (kNeedCta0Policy) {
            if (warp_idx == 0u and (not kAllWarpHead or sm_idx == 0u)) {
                const uint32_t weave_epoch = weave_epoch_base + 1u;
                if (sm_idx == 0u) {
                    uint32_t recv_total = 0u;
                    if constexpr (kWeaveSm90UseExpertCache) {
                        uint32_t recv_lane = 0u;
                        for (uint32_t e = lane_idx; e < kNumExpertsPerRank; e += 32u)
                            recv_lane += smem_expert_cache->recv_tokens[e];
                        recv_total = __reduce_add_sync(0xffffffffu, recv_lane);
                    }
                    if (lane_idx == 0u) {
                        if constexpr (kGridFreeNotify) {
                            auto* const entry_cnt = workspace.get_weave_entry_count_ptr();
                            const auto t_wait = clock64();
                            while (ptx::ld_acq(entry_cnt) < kNumSMs) {
                                if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                    asm volatile("trap;");
                            }
                            *entry_cnt = 0u;
                        }
                        const weave::WorkloadSpec wl{
                            kNumExpertsPerRank,
                            static_cast<uint32_t>(kHidden),
                            static_cast<uint32_t>(kIntermediateHidden)};
                        const weave::WeaveKnobs knobs = weave::default_weave_knobs(
                            weave::HardwareArch::H20_SM90, weave::PrecisionMode::FP8xFP8);
                        const weave::MeasuredProfile prof = weave::get_measured_profile(
                            kNumSMs, BLOCK_M, kNumDispatchWarps);
                        if constexpr (kWeaveSm90UseExpertCache) {
                            (void)weave::cta0_select_and_publish(
                                weave_control, weave::HardwareArch::H20_SM90, prof, wl, knobs,
                                smem_expert_cache->recv_tokens, recv_total, weave_epoch);
                        } else {
                            (void)weave::cta0_select_from_packed_hist(
                                weave_control, weave::HardwareArch::H20_SM90, prof, wl, knobs,
                                workspace.get_expert_recv_count_sum_ptr(), 0u, weave_epoch);
                        }
                    }
                } else if (lane_idx == 0u) {
                    (void)weave::wait_policy_epoch(weave_control, weave_epoch);
                }
            }
            if constexpr (not kAllWarpHead) {
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
            }
        }

        if constexpr (kWeaveSm90HeteroD8D4) {
            if (sm_idx == 0 and warp_idx == 0 and lane_idx == 0) {
                *hetero_cnt_ptr = 0u;
            }
        }

        // Sync with TMA & epilogue warps before pulling tokens (the v10
        // all-warp head already released them right after the expert cache).
        if constexpr (not kAllWarpHead) {
            ptx::sync_unaligned(kPreGemmSyncThreads, kDispatchWithEpilogueBarrierIdx);
        }

        if constexpr (kWeaveSm90HeteroD8D4 and not MegaMoEPhase::is_fused) {
            if (warp_idx >= active_d_warps) {
                SM90_MOE_PROF_DISP_CLOSE(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
                return;
            }
        }

        // Token / SF pull loop
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = dispatch_barriers[warp_idx];

        if constexpr (kWeaveSm90UseExpertCache) {
            load_scheduler_from_expert_cache();
        } else {
            scheduler.fetch_expert_recv_count();
        }

