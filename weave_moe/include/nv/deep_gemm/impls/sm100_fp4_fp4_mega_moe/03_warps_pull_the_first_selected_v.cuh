        // -----------------------------------------------------------------
#if WEAVE_RUNTIME_POLICY
        if (thread_idx == 0u) {
            auto* const control = workspace.get_weave_policy_control_ptr();
            const uint32_t weave_epoch = shared_storage.weave_epoch_base + 1u;
            weave::PolicyDecision decision{};
            bool policy_ok = false;
            if (sm_idx == 0u) {
                const weave::WorkloadSpec wl{
                    kNumExpertsPerRank,
                    static_cast<uint32_t>(kHidden),
                    static_cast<uint32_t>(kIntermediateHidden)};
                const weave::WeaveKnobs knobs =
                    weave::default_weave_knobs(weave::HardwareArch::B300_SM100, weave::PrecisionMode::NVFP4);
                const weave::MeasuredProfile prof =
                    weave::get_measured_profile(kNumSMs, BLOCK_M, kNumDispatchWarps);
                decision = weave::cta0_select_from_packed_hist(
                    control, weave::HardwareArch::B300_SM100, prof, wl, knobs,
                    workspace.get_expert_recv_count_sum_ptr(),
                    0u, weave_epoch);
                policy_ok = weave::policy_is_valid(decision);
            } else {
                (void) weave::load_published_policy(control);
                policy_ok = weave::wait_and_copy_policy(
                    control, weave_epoch, &decision);
            }
            if (policy_ok) {
                shared_storage.weave_policy = decision;
                shared_storage.weave_policy_ready = 1u;
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
#endif

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];

        // Cache expert token counts in registers (same pattern as scheduler)
        scheduler.fetch_expert_recv_count();

        // Head/middle temporal split from the CTA-0 decision: all dispatch
        // warps pull the first selected_v_head tasks, then only N_c warps per
        // SM remain in the pull queue.
#if WEAVE_RUNTIME_POLICY
        const bool weave_policy_ok = shared_storage.weave_policy_ready != 0u;
        const uint32_t weave_comm_warps_per_sm = weave_policy_ok
            ? weave::r_comm_units(shared_storage.weave_policy.selected_r_mask)
            : kNumDispatchWarps;
        const uint32_t active_pull_warps =
            weave_comm_warps_per_sm == 0u ? 1u :
            (weave_comm_warps_per_sm < kNumDispatchWarps
                 ? weave_comm_warps_per_sm : kNumDispatchWarps);
        const uint32_t selected_v_head = weave_policy_ok
            ? shared_storage.weave_policy.selected_v_head : 0u;
#else
        constexpr uint32_t active_pull_warps = kNumDispatchWarps;
        constexpr uint32_t selected_v_head = 0u;
#endif
        uint32_t weave_total_tokens = 0u;
        for (uint32_t weave_e = 0u; weave_e < kNumExpertsPerRank; ++weave_e)
            weave_total_tokens += scheduler.get_num_tokens(weave_e);
        const uint32_t head_pull_end = selected_v_head == 0u
            ? weave_total_tokens
            : cute::min(selected_v_head, weave_total_tokens);

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // SM 0 streaming scheduler & independent partial-SM dispatch throttle:
        // with WEAVE_SM0_STREAM_SCHED = 1,
        // SM 0 leaves the pull queue and SMs 1..N-1 own the dense warp-start
        // range; with WEAVE_DISPATCH_ACTIVE_SMS = D > 0, only D SMs pull
        // remote tokens while the rest proceed to the GEMM / cleanup barriers.
        constexpr bool kSm0StreamSchedActive = WEAVE_SM0_STREAM_SCHED != 0;
        constexpr uint32_t kMaxPullSms = kSm0StreamSchedActive ? (kNumSMs - 1u) : kNumSMs;
        constexpr uint32_t kActiveDispatchSMs =
            (WEAVE_DISPATCH_ACTIVE_SMS == 0 or static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS) > kMaxPullSms)
                ? kMaxPullSms : static_cast<uint32_t>(WEAVE_DISPATCH_ACTIVE_SMS);
        const uint32_t pull_sm_idx = kSm0StreamSchedActive
            ? (sm_idx == 0u ? kNumSMs : sm_idx - 1u) : sm_idx;
        const uint32_t initial_pull_warp_idx =
            ((kSm0StreamSchedActive and sm_idx == 0u) or pull_sm_idx >= kActiveDispatchSMs)
                ? 0xffffffffu : pull_sm_idx * kNumDispatchWarps + warp_idx;
        constexpr uint32_t kNumGlobalWarps = kActiveDispatchSMs * kNumDispatchWarps;
        const bool split_middle_pull = active_pull_warps < kNumDispatchWarps;
        const uint32_t head_end_limit = split_middle_pull ? head_pull_end : 0xffffffffu;
        uint32_t cur_pull_stride = kNumGlobalWarps;
        bool pull_in_head = split_middle_pull and (initial_pull_warp_idx != 0xffffffffu);
        for (uint32_t token_idx = initial_pull_warp_idx; ; token_idx += cur_pull_stride) {
            if (pull_in_head and token_idx >= head_end_limit) {
                pull_in_head = false;
                if (warp_idx >= active_pull_warps)
                    break;
                token_idx = head_end_limit + pull_sm_idx * active_pull_warps + warp_idx;
                cur_pull_stride = kActiveDispatchSMs * active_pull_warps;
            }
            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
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
            if (current_expert_idx >= kNumExpertsPerRank)
                break;
            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    // TODO: this is not coalesced
                    stored_rank_count[i] = j < kNumRanks ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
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
                // The per-rank receive-count snapshot can be transiently all-zero for a
                // token that the summed histogram still reports. Without this guard the
                // selector divides by zero (slot_idx % 0) and wedges the CTA.
                if (num_active_ranks == 0u) {
                    current_rank_in_expert_idx = 0u;
                    token_idx_in_rank = token_idx_in_expert;
                    break;
                }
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

            // Read source token-topk index (written by remote dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            // Hidden bytes are divided into chunks
            constexpr uint32_t kNumHiddenFP4Bytes = kHidden / 2;
            constexpr uint32_t kNumChunks = kNumHiddenFP4Bytes / kNumBytesPerPull;
            DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kNumHiddenFP4Bytes, "kNumBytesPerPull must divide hidden bytes");

            // TMA load token from remote rank and store into local
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;

            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            const auto l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (l1_empty_count_target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(pool_block_idx % kNumRingBlocks);
                while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
            }

            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
            const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).get_base_ptr();
            const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull),
                    pull_buffer.get_base_ptr(), kNumBytesPerPull
                );
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if (cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumChunks; ++ i) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(),
                        math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                        pull_mbarrier, kNumBytesPerPull
                    );
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                    i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                }
            }
            __syncwarp();

            // Issue the routing-weight peer read now so its round trip overlaps the
            // data TMA and the SF read below (it is only consumed after both).
            float early_weight = 1.0f;
            if constexpr (kPullEarlyWeight) {
                if (cute::elect_one_sync())
                    early_weight = *sym_buffer.map(
                        buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                        current_rank_in_expert_idx);
            }

            // Load and store SF (overlaps with last chunk's TMA load from remote)
            // NOTES: 1 E4M3 SF byte per 16 elements, 4 packed per `uint32_t`
            constexpr uint32_t kNumSFUint32 = kHidden / (kGranK * 4);
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % (kGranK * 4) == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                current_rank_in_expert_idx);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync()) {
                // Load weights (already in flight since the data TMA when kPullEarlyWeight)
                const float weight = kPullEarlyWeight ? early_weight : *sym_buffer.map(
                    buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                    current_rank_in_expert_idx);
                // Write source metadata for combine write-back (logical pool token)
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {current_rank_in_expert_idx, src_token_idx, src_topk_idx};
                *buffer.routed_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() = weight;

                // Complete last chunk's store
                issue_and_wait_pull_store(kNumChunks - 1);
                const bool is_last_token = (token_idx == expert_end_idx - 1);
                ptx::red_add_rel(
                    workspace.get_l1_full_count_ptr(pool_block_idx % kNumRingBlocks),
                    is_last_token ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u
                );
            }
            __syncwarp();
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
                *workspace.get_l1_task_count_ptr() = 0;
                *workspace.get_l2_task_count_ptr() = 0;
                *workspace.get_shared_l1_task_count_ptr() = 0;
                *workspace.get_shared_l2_task_count_ptr() = 0;
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                // Read expert token count before clearing
                const auto num_recv_tokens = static_cast<uint32_t>(
                    *workspace.get_expert_recv_count_sum_ptr(i));
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                // Clean per-rank token count
                for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                    *workspace.get_expert_recv_count_ptr(j, i) = 0;
                __syncwarp();

                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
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
            const auto tensor_map_a_ptr = task_info.block_phase == sched::nvfp4::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                          task_info.block_phase == sched::nvfp4::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                          task_info.block_phase == sched::nvfp4::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                        /*task_info.block_phase == sched::nvfp4::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            const auto tensor_map_sfa_ptr = task_info.block_phase == sched::nvfp4::BlockPhase::Linear2
                ? &tensor_map_l2_acts_sf : &tensor_map_l1_acts_sf;
            const auto num_k_blocks = math::ceil_div(task_info.shape_k, task_info.is_shared() ? SHARED_BLOCK_K : BLOCK_K);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            // NOTES: `SharedLinear1` reads the resident local BF16 tokens, no wait needed
            if (task_info.block_phase == sched::nvfp4::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens);
            } else if (task_info.block_phase == sched::nvfp4::BlockPhase::Linear2) {
                const auto ptr = workspace.get_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (L2_SHAPE_K / BLOCK_N) * 2 * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_blocks);
            } else if (task_info.block_phase == sched::nvfp4::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
            }

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                // NOTES: routed token data offsets on K are in packed FP4 bytes,
                // shared token offsets are in BF16 elements
                uint32_t m_idx = block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * (task_info.is_shared() ? SHARED_BLOCK_K : BLOCK_K_BYTES);
                uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / (kGranK * 4));

