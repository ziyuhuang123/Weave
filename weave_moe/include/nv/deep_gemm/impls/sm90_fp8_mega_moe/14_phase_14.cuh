        WeaveSm90DedupDeferredEntry* my_dedup_fifo = smem_dedup_fifo_base + warp_idx * kDedupFifoCap;
        uint32_t fifo_head = 0u, fifo_tail = 0u, fifo_count = 0u;
        const auto copy_local_pool_token = [&](
            const uint32_t& dst_pool_idx, const uint32_t& src_pool_idx,
            const uint32_t& src_rank, const uint32_t& src_tok,
            const uint32_t& topk_meta, const uint32_t& w_bits,
            const uint32_t& m_blk_pool_idx) {
            const auto* src_vec = reinterpret_cast<const uint4*>(
                l1_token_buffer.get_data_buffer(src_pool_idx).get_base_ptr());
            auto* dst_vec = reinterpret_cast<uint4*>(
                l1_token_buffer.get_data_buffer(dst_pool_idx).get_base_ptr());
            #pragma unroll
            for (uint32_t v = lane_idx; v < kHidden / 16u; v += 32u) {
                dst_vec[v] = src_vec[v];
            }
            constexpr uint32_t kNumSFFloatsLocal = kHidden / 128u;
            auto* local_sf_ptr = l1_sf_buffer.get_base_ptr<float>();
            #pragma unroll
            for (uint32_t s = lane_idx; s < kNumSFFloatsLocal; s += 32u) {
                local_sf_ptr[s * kSFPoolStrideTokens + dst_pool_idx] =
                    local_sf_ptr[s * kSFPoolStrideTokens + src_pool_idx];
            }
            if (lane_idx == 0) {
                *l1_topk_weights_buffer.get_data_buffer(dst_pool_idx).get_base_ptr<float>() =
                    __uint_as_float(w_bits);
                *workspace.get_token_src_metadata_ptr(dst_pool_idx) =
                    {src_rank, src_tok, topk_meta};
            }
            __syncwarp();
            if (lane_idx == 0) {
                ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_blk_pool_idx), 1u);
            }
            __syncwarp();
        };
        const auto drain_one_dedup_fifo = [&](const bool& block_until_ready) -> bool {
            if (fifo_count == 0u) return false;
            const WeaveSm90DedupDeferredEntry ent = my_dedup_fifo[fifo_head];
            uint32_t* dptr = workspace.get_l1_empty_count_ptr(0) +
                             ent.src_rank_idx * kNumMaxTokensPerRank + ent.src_token_idx;
            uint32_t ready = 0u;
            if (lane_idx == 0) {
                if (block_until_ready) {
                    while ((ptx::ld_acq(dptr) & 0x80000000u) == 0u) {}
                    ready = 1u;
                } else {
                    ready = (ptx::ld_acq(dptr) & 0x80000000u) ? 1u : 0u;
                }
            }
            ready = __shfl_sync(0xffffffff, ready, 0);
            if (not ready) return false;
            copy_local_pool_token(
                ent.pool_token_idx, ent.leader_pool_idx,
                ent.src_rank_idx, ent.src_token_idx,
                ent.packed_topk_meta, ent.weight_bits, ent.m_block_pool_idx);
            fifo_head = (fifo_head + 1u) & (kDedupFifoCap - 1u);
            -- fifo_count;
            return true;
        };

        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int      current_expert_idx = -1;
        int      pull_exec_slot = -1;   // v10 kPullExecOrder: position in exec_expert[]
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // Consume the CTA-0 decision: all warps pull the first V_head tasks,
        // then only the selected N_c communication warps per SM remain active.
        // v10: under the all-warp head the decision is NOT read here (CTA 0 may
        // still be evaluating it); the pull keeps its compiled defaults and the
        // later consumers wait for the published epoch themselves.
        weave::PolicyDecision weave_policy{};
        if constexpr (not kAllWarpHead)
            weave_policy = weave::load_published_policy(weave_control);
        const bool weave_policy_ok = weave::policy_is_valid(weave_policy);
        uint32_t total_recv_tokens = 0u;
        #pragma unroll
        for (uint32_t e = 0u; e < kNumExpertsPerRank; ++e) {
            total_recv_tokens += scheduler.get_num_tokens(e);
        }
        const uint32_t policy_comm_warps = weave_policy_ok
            ? weave::r_comm_units(weave_policy.selected_r_mask)
            : kNumDispatchWarps;
        const uint32_t active_pull_warps = policy_comm_warps == 0u ? 1u :
            (policy_comm_warps < active_d_warps ? policy_comm_warps : active_d_warps);
        const uint32_t selected_v_head = weave_policy_ok
            ? weave_policy.selected_v_head : 0u;
        const uint32_t head_pull_end = selected_v_head == 0u
            ? total_recv_tokens
            : (selected_v_head < total_recv_tokens ? selected_v_head : total_recv_tokens);

        constexpr bool kSm0StreamSchedActive = WEAVE_SM0_STREAM_SCHED != 0;
        const bool is_dispatch_pull_sm =
            kSm0StreamSchedActive ? (sm_idx != 0u) : DispatchSmPol::is_active(sm_idx);
        const uint32_t pull_sm_idx = kSm0StreamSchedActive
            ? (sm_idx == 0u ? kNumSMs : sm_idx - 1u)
            : DispatchSmPol::active_rank(sm_idx);
        const uint32_t pull_num_sms = kSm0StreamSchedActive
            ? (kNumSMs - 1u) : kDispatchActiveSms;
        uint32_t pull_token_start = kWeaveSm90HeteroD8D4
            ? hetero_pull_start
            : (pull_sm_idx * kNumDispatchWarps + warp_idx);
        if (not kWeaveSm90HeteroD8D4 and not is_dispatch_pull_sm) {
            pull_token_start = 0xffffffffu;
        }
        const uint32_t pull_token_stride = kWeaveSm90HeteroD8D4
            ? hetero_pull_stride
            : (pull_num_sms * kNumDispatchWarps);
        // v10 all-warp head: this dispatch warp first owns head slot L - 1 of the
        // global (warp, SM) slot space shared with the TMA / Math+Epi warps, then
        // the tail [head_end, total) on the ordinary dispatch-warp stride.
        // v13: compact (dispatch-active) slot space; non-dispatch SMs never pull
        // (warp_runs_pull below requires is_dispatch_pull_sm).
        const uint32_t awh_lin = head_warp_rank(warp_idx) * kDispatchActiveSms + pull_sm_idx;
        const uint32_t awh_head_end = cute::min(kHeadQuota, total_recv_tokens);
        const bool awh_in_head = kAllWarpHead and is_dispatch_pull_sm and
                                 awh_lin != 0u and (awh_lin - 1u) < awh_head_end;
        if constexpr (kAllWarpHead) {
            pull_token_start = awh_in_head
                ? (awh_lin - 1u)
                : (awh_head_end + pull_sm_idx * kNumDispatchWarps + warp_idx);
        }
        const bool warp_runs_pull =
            (not (kWeaveSm90HeteroD8D4 and MegaMoEPhase::is_fused) or warp_idx < active_d_warps) and
            (kWeaveSm90HeteroD8D4 or is_dispatch_pull_sm) and
            (pull_token_stride > 0u);
        if (warp_idx == 0u or warp_runs_pull) {
            SM90_MOE_PROF_BEFORE_PULL(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);
        }
        if (warp_runs_pull) {
        constexpr uint32_t kHeadPullChunk = WEAVE_HEAD_PULL_CHUNK;
        const uint32_t effective_head_pull_end = kAllWarpHead ? awh_head_end : (kHeadPullChunk == 0u
            ? head_pull_end : cute::min(head_pull_end, kHeadPullChunk));
        // Two-phase V_head partition.  Head: tokens [0, V_head) are strided over all
        // kNumDispatchWarps warps of the pull SMs.  Tail: tokens [V_head, total) are
        // re-strided over only the first active_pull_warps (N_c) warps, so the helper
        // warps can leave without dropping the tokens of their old stride.
        const bool pull_two_phase = kAllWarpHead ? awh_in_head : ((not kWeaveSm90HeteroD8D4) and
            (active_pull_warps < kNumDispatchWarps) and (effective_head_pull_end < total_recv_tokens));
        bool pull_in_head = pull_two_phase;
        uint32_t cur_pull_stride = (kAllWarpHead and awh_in_head) ? kHeadSlots : pull_token_stride;
        for (uint32_t token_idx = pull_token_start; ; token_idx += cur_pull_stride) {
            if (pull_in_head and token_idx >= effective_head_pull_end) {
                pull_in_head = false;
                if (warp_idx >= active_pull_warps) break;
                token_idx = effective_head_pull_end + pull_sm_idx * active_pull_warps + warp_idx;
                cur_pull_stride = pull_num_sms * active_pull_warps;
            }
            if (kWeaveSm90HeteroD8D4 and token_idx >= effective_head_pull_end and warp_idx >= active_pull_warps) break;
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if constexpr (kPullExecOrder) {
                    if (++ pull_exec_slot >= static_cast<int>(kNumExpertsPerRank)) {
                        current_expert_idx = static_cast<int>(kNumExpertsPerRank);
                        break;
                    }
                    current_expert_idx = static_cast<int>(smem_expert_cache->exec_expert[pull_exec_slot]);
                } else {
                    if (++ current_expert_idx >= kNumExpertsPerRank)
                        break;
                }
                expert_pool_block_offset += (kPoolBlockM == BLOCK_M)
                    ? math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M)
                    : math::ceil_div(expert_end_idx - expert_start_idx, kPoolBlockM) * (kPoolBlockM / BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }
            if (current_expert_idx >= kNumExpertsPerRank)
                break;

            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    const uint32_t phys_r =
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
                        (j < kNumRanks) ? ((sym_buffer.rank_idx + j) % kNumRanks) : j;
#else
                        j;
#endif
                    if constexpr (kWeaveSm90CacheRankCounts) {
                        stored_rank_count[i] = j < kNumRanks ?
                            static_cast<uint32_t>(smem_expert_cache->get_rank_count(
                                static_cast<uint32_t>(current_expert_idx), phys_r)) : 0u;
                    } else {
                        stored_rank_count[i] = j < kNumRanks ?
                            static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(phys_r, current_expert_idx)) : 0;
                    }
                }
            }

            // Round-robin rank selection (identical to SM100)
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
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
                    current_rank_in_expert_idx = (sym_buffer.rank_idx + current_rank_in_expert_idx) % kNumRanks;
#endif
                    break;
                }
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            const auto* slot_meta_ptr = workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t raw_token_topk_idx = *slot_meta_ptr;
            const uint32_t src_token_topk_idx = kWeaveSm90DedupScatReq ? (raw_token_topk_idx & 0x1fffffu) : raw_token_topk_idx;
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;
            const uint32_t packed_topk_meta = kWeaveSm90DedupScatReq
                ? (((raw_token_topk_idx >> 26) << 16) | (((raw_token_topk_idx >> 21) & 0x1fu) << 8) | src_topk_idx)
                : src_topk_idx;
            uint32_t pool_token_idx, m_block_pool_idx;
            if constexpr (kWeaveSm90AdaptBm) {
                const uint32_t cur_ebm = smem_expert_cache->expert_bm[current_expert_idx];
                const uint32_t cur_pool_base = smem_expert_cache->pool_block_offset[current_expert_idx];
                const uint32_t mb_in_exp = token_idx_in_expert / cur_ebm;
                const uint32_t in_mb = token_idx_in_expert - mb_in_exp * cur_ebm;
                m_block_pool_idx = cur_pool_base + mb_in_exp;
                pool_token_idx = m_block_pool_idx * BLOCK_M + in_mb;
            } else {
                pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
                m_block_pool_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;
            }
            constexpr uint32_t kNumSFFloats = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFFloats > 0 and kHidden % 128 == 0, "Invalid SF");

            if constexpr (kWeaveSm90FastPull) {
                const uint32_t pushed_weight_bits = *(slot_meta_ptr + kNumMaxTokensPerRank);
                auto* local_sf_ptr = l1_sf_buffer.get_base_ptr<float>();

                if (current_rank_in_expert_idx == sym_buffer.rank_idx) {
                    // Direct local-rank HBM/L2 vectorized copy (bypasses SMEM + 2x TMA + mbarrier)
                    const auto* src_vec = reinterpret_cast<const uint4*>(
                        input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr());
                    auto* dst_vec = reinterpret_cast<uint4*>(
                        l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
                    #pragma unroll
                    for (uint32_t v = lane_idx; v < kHidden / 16u; v += 32u) {
                        dst_vec[v] = src_vec[v];
                    }
                    const auto* local_in_sf = input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>();
                    #pragma unroll
                    for (uint32_t s = lane_idx; s < kNumSFFloats; s += 32u) {
                        local_sf_ptr[s * kSFPoolStrideTokens + pool_token_idx] = local_in_sf[s];
                    }
                    if (lane_idx == 0) {
                        *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() =
                            __uint_as_float(pushed_weight_bits);
                        *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                            {current_rank_in_expert_idx, src_token_idx, packed_topk_meta};
                    }
                    __syncwarp();
                    if (lane_idx == 0) {
                        ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
                    }
                    __syncwarp();
                } else {
                    uint32_t dedup_prev = 0u;
                    uint32_t* dedup_ptr = nullptr;
                    if constexpr (kWeaveSm90DedupDisp) {
                        dedup_ptr = workspace.get_l1_empty_count_ptr(0) +
                                    current_rank_in_expert_idx * kNumMaxTokensPerRank + src_token_idx;
                        if (lane_idx == 0) {
                            dedup_prev = atomicCAS(dedup_ptr, 0u, 0x40000000u | pool_token_idx);
                        }
                        dedup_prev = __shfl_sync(0xffffffff, dedup_prev, 0);
                    }

