        // The prefix locate beats the incremental walk only when a warp owns at most one token,
        // which is exactly the decode regime (kPullLocate == 2 picks it at run time). With many
        // tokens per warp the walk amortizes over the slots it skips, while every locate pays a
        // full group scan plus two warp prefix sums.
        const uint32_t num_recv_tokens = scheduler.get_total_num_tokens();
        const bool use_locate = kPullLocate == 1u or (kPullLocate == 2u and num_recv_tokens <= kNumGlobalWarps);
        // WEAVE_V_HEAD: the dispatch warps of SMs outside the pull set lend a bounded head quota.
        // They take the first kVHead tokens each, so the first GEMM1 tiles see their data while the
        // regular pull set keeps its strided order over the remaining tokens. The host guarantees
        // kVHead > 0 only when 0 < kDispatchActiveSMs < kNumSMs, so helper warps exist.
        constexpr uint32_t kNumHelperWarps = (kNumSMs - kActiveDispatchSMs) * kNumDispatchWarps;
        const uint32_t head_end = kVHead > 0u ? cute::min(kVHead * kNumHelperWarps, num_recv_tokens) : 0u;
        const bool is_helper = kVHead > 0u and sm_idx >= kActiveDispatchSMs;
        const uint32_t helper_warp_id = (sm_idx - kActiveDispatchSMs) * kNumDispatchWarps + warp_idx;
        // Helpers interleave over the head region (stride kNumHelperWarps, at most kVHead tokens
        // each) so a short head still spreads over every helper warp instead of filling a few.
        const uint32_t pull_begin = is_helper ? helper_warp_id
                                              : head_end + sm_idx * kNumDispatchWarps + warp_idx;
        const uint32_t pull_end = is_helper ? head_end : num_recv_tokens;
        const uint32_t pull_stride = is_helper ? kNumHelperWarps : kNumGlobalWarps;
        if (is_helper or sm_idx < kActiveDispatchSMs)
        for (uint32_t token_idx = pull_begin; ; token_idx += pull_stride) {
            // Finish all tokens owned by this warp
            if (token_idx >= pull_end) {
                if (num_pull_tokens > 0)
                    batched_pull();
                break;
            }
            int old_expert_idx = current_expert_idx;
            if (use_locate) {
                // Jump straight to the expert owning this token instead of walking every expert slot
                uint32_t located_expert_idx, located_start_idx, located_end_idx, located_block_offset;
                if (not scheduler.locate_token(token_idx, located_expert_idx, located_start_idx,
                                               located_end_idx, located_block_offset)) {
                    if (num_pull_tokens > 0)
                        batched_pull();
                    break;
                }
                current_expert_idx = static_cast<int>(located_expert_idx);
                expert_start_idx = located_start_idx;
                expert_end_idx = located_end_idx;
                expert_pool_block_offset = located_block_offset;
            } else {
                // Advance expert until within the range
                while (token_idx >= expert_end_idx) {
                    if (++ current_expert_idx >= kNumExpertsPerRank)
                        break;

                    // Update pool block offset for the new expert
                    expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                    // Move start and end to the next expert
                    expert_start_idx = expert_end_idx;
                    expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
                }

                // Finish all tokens
                if (current_expert_idx >= kNumExpertsPerRank) {
                    if (num_pull_tokens > 0)
                        batched_pull();
                    break;
                }
            }

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                phys_expert_idx = scheduler.get_expert_id(current_expert_idx);
                expert_block_m = scheduler.get_expert_block_m(current_expert_idx);
                // A rank's slot may land after its contribution to the sum; acquire its arrival word
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    uint64_t value = 0;
                    while (j < kNumRanks and ((value = ptx::ld_acq_sys(workspace.get_expert_recv_count_ptr(j, phys_expert_idx))) >> 32) != 1)
                        spin_backoff();
                    stored_rank_count[i] = static_cast<uint32_t>(value);
                }
                __syncwarp();
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true) {
                // Compute active count and min across all ranks
                // NOTES: reduce within each lane first, then warp-reduce once
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                // Hit in the current round
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                // Move into the next round
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Keep one token descriptor per lane; flush the batch once every stage slot is claimed
            if (kNumPullTokens == 1 or lane_idx == num_pull_tokens) {
                stored_rank_idx = current_rank_in_expert_idx;
                // Source slots are published independently of the counts.
                uint32_t source;
                while ((source = ptx::ld_volatile(workspace.get_src_token_topk_idx_ptr(
                    phys_expert_idx, current_rank_in_expert_idx, token_idx_in_rank))) == 0);
                stored_src_token_topk_idx = source - 1;
                const uint32_t expert_m_block_idx = token_idx_in_expert / expert_block_m;
                const uint32_t token_idx_in_block = token_idx_in_expert % expert_block_m;
                stored_pool_token_idx = (expert_pool_block_offset + expert_m_block_idx) * BLOCK_M + token_idx_in_block;
                // The expert may end before the block is full
                stored_is_last_token_in_block = token_idx_in_block + 1 == expert_block_m or
                                                token_idx + 1 == expert_end_idx;
            }
            if constexpr (kNumPullTokens == 1) {
                batched_pull();
            } else {
                __syncwarp();
                if (++ num_pull_tokens == kNumPullTokens)
                    batched_pull();
            }
        }

        // Clean workspace for the next usage, and also do cumulative stats
        // NOTES: it is overlapped with combine reduction epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumDeviceLocalityDomains; ++ i) {
                    workspace.get_l1_task_count_ptr()[i] = workspace.get_l2_task_count_ptr()[i] = 0;
                    workspace.get_shared_l1_task_count_ptr()[i] = workspace.get_shared_l2_task_count_ptr()[i] = 0;
                }
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else {
            // Other SMs: clean blocks (walk LPT-sorted slots -> physical expert IDs)
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const uint32_t cleanup_phys_expert_idx = scheduler.get_expert_id(i);
                // Expert token count (cached at fetch time) before clearing
                const auto num_recv_tokens = scheduler.get_num_tokens(i);
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(cleanup_phys_expert_idx) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + cleanup_phys_expert_idx, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }


                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
            // Clear used source slots and counts across dispatch warps
            for (uint32_t pair_idx = (sm_idx - 1) * kNumDispatchWarps + warp_idx;
                 pair_idx < kNumExperts; pair_idx += (kNumSMs - 1) * kNumDispatchWarps) {
                const auto count_ptr = workspace.get_expert_recv_count_ptr(pair_idx % kNumRanks, pair_idx / kNumRanks);
                // Empty experts skip the pull-side arrival wait
                uint64_t count;
                while (((count = ptx::ld_volatile(count_ptr)) >> 32) != 1);
                const uint32_t num_source_tokens = static_cast<uint32_t>(count);
                for (uint32_t source_idx = lane_idx; source_idx < num_source_tokens; source_idx += 32)
                    *workspace.get_src_token_topk_idx_ptr(pair_idx / kNumRanks, pair_idx % kNumRanks, source_idx) = 0;
                __syncwarp();
                *count_ptr = 0;
            }
        }

        // Wait for all ranks to finish cleaning
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* Before the NVLink barrier, there is a grid sync */ true,
            /* At the end of kernel does not need to sync */ false
        );
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto num_tma_rows = task_info.get_umma_aligned_valid_m() / 2;
            auto tensor_map_a_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                    task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                  /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            if (num_tma_rows < LOAD_BLOCK_M)
                tensor_map_a_ptr = &partial_act_maps.maps[static_cast<uint32_t>(task_info.block_phase) - 1]
                    [num_tma_rows / layout::inference::MegaMoEPartialActMaps::kRowStep - 1];
            const auto tensor_map_sfa_ptr = task_info.block_phase == mega_moe::inference::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*task_info.block_phase == mega_moe::inference::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = math::ceil_div(task_info.shape_k, BLOCK_K);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (task_info.block_phase == mega_moe::inference::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens)
                    spin_backoff();
                // N=1 is the native per-tile publication. Explicit 0 waits for the whole expert;
                // N>1 waits for the rest of its N-tile group. Both are bounded by num_m_blocks, so
