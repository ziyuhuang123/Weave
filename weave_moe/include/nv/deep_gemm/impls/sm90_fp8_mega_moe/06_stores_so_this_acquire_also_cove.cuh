    const auto populate_smem_expert_cache = [&]() {
        if (warp_idx == 0) {
            uint32_t run_pool = 0u, run_l1 = 0u, run_l2 = 0u;
            if (lane_idx == 0) {
                smem_expert_cache->pool_block_offset[0] = 0u;
                smem_expert_cache->l1_tile_prefix[0] = 0u;
                smem_expert_cache->l2_tile_prefix[0] = 0u;
            }
            for (uint32_t base_e = 0; base_e < kNumExpertsPerRank; base_e += 32u) {
                const uint32_t e = base_e + lane_idx;
                uint32_t cnt = 0u;
                if (e < kNumExpertsPerRank) {
                    uint64_t v = 0;
                    if constexpr (kGridFreeNotify) {
                        // Per-expert cross-rank readiness: every source rank's
                        // last local SM published (1 << 32) | count with a sys
                        // release after its packed_send / weight / recv-count
                        // stores, so this acquire also covers those.
                        const auto t_wait = clock64();
                        do {
                            v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                            if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                asm volatile("trap;");
                        } while (static_cast<uint32_t>(v >> 32) != kNumRanks);
                    } else if constexpr (MegaMoEPhase::runs_linear1) {
                        v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                    } else {
                        const auto t_wait = clock64();
                        do {
                            v = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e));
                            if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                                asm volatile("trap;");
                        } while (static_cast<uint32_t>(v >> 32) != kNumSMs * kNumRanks);
                    }
                    cnt = static_cast<uint32_t>(v);
                }
                const uint32_t raw_mb = math::ceil_div(cnt, BLOCK_M);
                const uint32_t rem_m = cnt & (BLOCK_M - 1u);
                const uint32_t mb = (kTailFuseMax > 0u and cnt > BLOCK_M and
                                     rem_m > 0u and rem_m <= kTailFuseMax)
                    ? (raw_mb - 1u) : raw_mb;
                const uint32_t ebm = (kWeaveSm90AdaptBm and cnt > 0u) ? (((math::ceil_div(cnt, mb) + 15u) >> 4) << 4) : BLOCK_M;
                const uint32_t l1_t = mb * (L1_SHAPE_N / BLOCK_N);
                const uint32_t l2_t = mb * (L2_SHAPE_N / BLOCK_N);
                // Pool blocks (BLOCK_M units) reserved for this expert: padded to kPoolBlockM.
                const uint32_t pool_mb = (kPoolBlockM == BLOCK_M) ? raw_mb
                    : math::ceil_div(cnt, kPoolBlockM) * (kPoolBlockM / BLOCK_M);
                uint32_t scan_mb = pool_mb, scan_l1 = l1_t, scan_l2 = l2_t;
                #pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const uint32_t n_mb = __shfl_up_sync(0xffffffff, scan_mb, offset);
                    const uint32_t n_l1 = __shfl_up_sync(0xffffffff, scan_l1, offset);
                    const uint32_t n_l2 = __shfl_up_sync(0xffffffff, scan_l2, offset);
                    if (static_cast<int>(lane_idx) >= offset) {
                        scan_mb += n_mb;
                        scan_l1 += n_l1;
                        scan_l2 += n_l2;
                    }
                }
                if (e < kNumExpertsPerRank) {
                    smem_expert_cache->recv_tokens[e] = cnt;
                    smem_expert_cache->m_blocks[e] = mb;
                    smem_expert_cache->expert_bm[e] = ebm;
                    smem_expert_cache->pool_block_offset[e + 1] = run_pool + scan_mb;
                    if constexpr (not kWeaveSm90HotColdActive) {
                        smem_expert_cache->exec_expert[e] = e;
                        smem_expert_cache->l1_tile_prefix[e + 1] = run_l1 + scan_l1;
                        smem_expert_cache->l2_tile_prefix[e + 1] = run_l2 + scan_l2;
                    }
                }
                run_pool += __shfl_sync(0xffffffff, scan_mb, 31);
                run_l1   += __shfl_sync(0xffffffff, scan_l1, 31);
                run_l2   += __shfl_sync(0xffffffff, scan_l2, 31);
            }
            __syncwarp();
            if constexpr (kWeaveSm90HotColdActive) {
                // In-register bitonic sort of all kNumExpertsPerRank experts by M-block
                // count (LPT), then optional hot+cold pairing.  64 experts fit 2 keys per
                // lane, 128 experts fit 4; both stay inside one warp with no SMEM scratch.
                constexpr uint32_t kKeys = kWeaveSm90HotColdKeys;
                constexpr uint32_t kIdMask = kNumExpertsPerRank - 1u;
                uint32_t kv[kKeys];
                #pragma unroll
                for (uint32_t t = 0; t < kKeys; ++t) {
                    const uint32_t i = lane_idx * kKeys + t;
                    kv[t] = (i < kNumExpertsPerRank)
                        ? ((smem_expert_cache->m_blocks[i] << 16) | (kIdMask - i))
                        : 0u;
                }
                for (uint32_t k = 2u; k <= kNumExpertsPerRank; k <<= 1) {
                    for (uint32_t j = (k >> 1); j > 0u; j >>= 1) {
                        if (j < kKeys) {
                            #pragma unroll
                            for (uint32_t t = 0; t < kKeys; ++t) {
                                const uint32_t u = t ^ j;
                                if (u > t) {
                                    const uint32_t i = lane_idx * kKeys + t;
                                    const bool desc = ((i & k) == 0u);
                                    if ((kv[t] < kv[u]) == desc) {
                                        const uint32_t tmp = kv[t]; kv[t] = kv[u]; kv[u] = tmp;
                                    }
                                }
                            }
                        } else {
                            const uint32_t lane_xor = j / kKeys;
                            const bool low_lane = ((lane_idx & lane_xor) == 0u);
                            #pragma unroll
                            for (uint32_t t = 0; t < kKeys; ++t) {
                                const uint32_t i = lane_idx * kKeys + t;
                                const uint32_t peer = __shfl_xor_sync(0xffffffff, kv[t], lane_xor);
                                const bool desc = ((i & k) == 0u);
                                if ((kv[t] < peer) == (desc == low_lane)) kv[t] = peer;
                            }
                        }
                    }
                }
                // Descending LPT order into exec_expert (execution slot -> raw expert id).
                #pragma unroll
                for (uint32_t t = 0; t < kKeys; ++t) {
                    const uint32_t i = lane_idx * kKeys + t;
                    if (i < kNumExpertsPerRank)
                        smem_expert_cache->exec_expert[i] = kIdMask - (kv[t] & kIdMask);
                }
                __syncwarp();
                if constexpr (kWeaveSm90HotColdMode == 2) {
                    // Pair the hottest with the coldest inside every wave so no wave is
                    // all-cold: slot 2i <- LPT[i], slot 2i+1 <- LPT[E-1-i].
                    uint32_t tmp[kKeys];
                    #pragma unroll
                    for (uint32_t t = 0; t < kKeys; ++t) {
                        const uint32_t i = lane_idx * kKeys + t;
                        tmp[t] = (i < kNumExpertsPerRank)
                            ? smem_expert_cache->exec_expert[
                                  (i & 1u) == 0u ? (i >> 1) : (kNumExpertsPerRank - 1u - (i >> 1))]
                            : 0u;
                    }
                    __syncwarp();
                    #pragma unroll
                    for (uint32_t t = 0; t < kKeys; ++t) {
                        const uint32_t i = lane_idx * kKeys + t;
                        if (i < kNumExpertsPerRank) smem_expert_cache->exec_expert[i] = tmp[t];
                    }
                    __syncwarp();
                }
                uint32_t ord_l1 = 0u, ord_l2 = 0u;
                for (uint32_t base_o = 0u; base_o < kNumExpertsPerRank; base_o += 32u) {
                    const uint32_t o = base_o + lane_idx;
                    const uint32_t mb_o = (o < kNumExpertsPerRank)
                        ? smem_expert_cache->m_blocks[smem_expert_cache->exec_expert[o]]
                        : 0u;
                    uint32_t s_l1 = mb_o * (L1_SHAPE_N / BLOCK_N);
                    uint32_t s_l2 = mb_o * (L2_SHAPE_N / BLOCK_N);
                    #pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        const uint32_t n_l1 = __shfl_up_sync(0xffffffff, s_l1, offset);
                        const uint32_t n_l2 = __shfl_up_sync(0xffffffff, s_l2, offset);
                        if (static_cast<int>(lane_idx) >= offset) { s_l1 += n_l1; s_l2 += n_l2; }
                    }
                    if (o < kNumExpertsPerRank) {
                        smem_expert_cache->l1_tile_prefix[o + 1] = ord_l1 + s_l1;
                        smem_expert_cache->l2_tile_prefix[o + 1] = ord_l2 + s_l2;
                    }
                    ord_l1 += __shfl_sync(0xffffffff, s_l1, 31);
                    ord_l2 += __shfl_sync(0xffffffff, s_l2, 31);
                }
                __syncwarp();
            }
        } else if constexpr (kWeaveSm90CacheRankCounts) {
            DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Rank count cache expects >= 2 dispatch warps");
            constexpr uint32_t kRankCacheLoadThreads = (kNumDispatchWarps - 1u) * 32u;
            constexpr uint32_t kTotalRankExpertEntries = kNumRanks * kNumExpertsPerRank;
            const uint32_t rc_tid = (warp_idx - 1u) * 32u + lane_idx;
            #pragma unroll 4
            for (uint32_t idx = rc_tid; idx < kTotalRankExpertEntries; idx += kRankCacheLoadThreads) {
                const uint32_t r = idx / kNumExpertsPerRank;
                const uint32_t e = idx - r * kNumExpertsPerRank;
                if constexpr (kGridFreeNotify) {
                    // No Notify grid_sync / NVLink barrier orders this load after
                    // the source ranks' count stores: acquire expert e's per-rank
                    // readiness word first (high 32 bits == kNumRanks means every
                    // source rank's red.release.sys -- issued after its plain store
                    // of recv_count(src, e) -- is visible).  Without it this load
                    // races warp 0's wait and reads 0 (fresh buffer) or the
                    // previous launch's count.
                    const auto t_wait = clock64();
                    while (static_cast<uint32_t>(
                               ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e)) >> 32) != kNumRanks) {
                        if (clock64() - t_wait >= comm::kNumTimeoutCycles)
                            asm volatile("trap;");
                    }
                }
                const uint32_t cnt = static_cast<uint32_t>(
                    ptx::ld_volatile(workspace.get_expert_recv_count_ptr(r, e)));
                smem_expert_cache->set_rank_count(e, r, static_cast<uint16_t>(cnt));
            }
            __syncwarp();
        }
    };

    // =========================================================================
    // v10 all-warp Head Dispatch (WEAVE_V_HEAD) role-interleaved slot mapping.
    // =========================================================================

    // Role-interleaved head slot order.  The CTA warps are [Dispatch x kHD][TMA-A,
    // TMA-B][WG0 x4][WG1 x4]...; rank r enumerates them round-robin over the role
    // groups (D0, TMA-A, WG0.w0, WG1.w0, WG2.w0, WG3.w0, D1, TMA-B, WG0.w1, ...), and
    // L = r * kNumSMs + sm_idx.  With a quota below the slot count (auto = N/2) every
    // role -- both Dispatch warps, both TMA warps and all four Math WGs -- still owns
    // head tokens on every SM, instead of only the lowest-numbered CTA warps.
    const auto head_warp_rank = [&](const uint32_t w) -> uint32_t {
        constexpr uint32_t kHD = kNumDispatchThreads / 32u;
        constexpr uint32_t kHN = kNumNonEpilogueThreads / 32u;
        constexpr uint32_t kHG = kNumEpilogueThreads / 128u;      // Math WGs, 4 warps each
        uint32_t g, j;
        if (w < kHD) { g = 0u; j = w; }
        else if (w < kHD + kHN) { g = 1u; j = w - kHD; }
        else { g = 2u + (w - kHD - kHN) / 4u; j = (w - kHD - kHN) % 4u; }
        const auto gsize = [&](const uint32_t gg) -> uint32_t {
            return gg == 0u ? kHD : (gg == 1u ? kHN : 4u);
        };
        uint32_t r = 0u;
        #pragma unroll
        for (uint32_t gg = 0u; gg < 2u + kHG; ++ gg) {
            r += cute::min(gsize(gg), j);                  // all ranks of rounds < j
            r += (gg < g and gsize(gg) > j) ? 1u : 0u;     // earlier groups of round j
        }
        return r;
    };

    // Per-warp inclusive token prefix of the local experts (kHeadEPL experts per
    // lane, contiguous), from the SMEM expert cache.  Returns the received total.
    const auto head_token_prefix = [&](uint32_t (&pfx)[kHeadEPL]) -> uint32_t {
        uint32_t run = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) {
            const uint32_t e = lane_idx * kHeadEPL + j;
            run += (e < kNumExpertsPerRank)
                ? smem_expert_cache->recv_tokens[kPullExecOrder ? smem_expert_cache->exec_expert[e] : e] : 0u;
            pfx[j] = run;
        }
        uint32_t incl = run;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane_idx >= off) incl += n;
        }
        const uint32_t excl = incl - run;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) pfx[j] += excl;
        return __shfl_sync(0xffffffffu, incl, 31);
    };

    // One head token, register-direct (kVecs uint4 per lane in flight per round).
    // Identical pool slot, SF layout, metadata and dedup leader protocol as the
    // dispatch-warp fast pull; a dedup follower whose leader is still in flight
    // re-pulls the (bit-identical) row instead of waiting, so no helper ever
    // blocks on another warp.
    constexpr uint32_t kVecs = 4u;   // uint4 loads in flight per lane per round (register-direct, 16 regs)
    const auto head_pull_one = [&](const uint32_t token_idx, const uint32_t (&pfx)[kHeadEPL]) {
        uint32_t cnt_le = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < kHeadEPL; ++ j) cnt_le += (pfx[j] <= token_idx) ? 1u : 0u;
        const uint32_t e_slot = __reduce_add_sync(0xffffffffu, cnt_le);
        const uint32_t e = kPullExecOrder ? smem_expert_cache->exec_expert[e_slot] : e_slot;
        uint32_t expert_start = 0u;
        if (e_slot > 0u) {
            const uint32_t owner = (e_slot - 1u) / kHeadEPL, sel = (e_slot - 1u) % kHeadEPL;
            uint32_t mine = 0u;
            #pragma unroll
            for (uint32_t j = 0u; j < kHeadEPL; ++ j) mine = (j == sel) ? pfx[j] : mine;
            expert_start = __shfl_sync(0xffffffffu, mine, owner);
        }
        // Round-robin rank selection (identical to the dispatch warps, R <= 32).
        const uint32_t phys_r =
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
            (lane_idx < kNumRanks) ? ((sym_buffer.rank_idx + lane_idx) % kNumRanks) : lane_idx;
#else
            lane_idx;
#endif
        uint32_t remaining = lane_idx < kNumRanks
            ? static_cast<uint32_t>(smem_expert_cache->get_rank_count(e, phys_r)) : 0u;
        uint32_t offset = 0u, slot_idx = token_idx - expert_start;
        uint32_t rank_sel = 0u, token_idx_in_rank = 0u;
        while (true) {
            const uint32_t active = __ballot_sync(0xffffffffu, remaining > 0u);
            const uint32_t num_active = __popc(active);
            const uint32_t length = __reduce_min_sync(0xffffffffu, remaining > 0u ? remaining : 0xffffffffu);
            const uint32_t num_round = length * num_active;
            if (slot_idx < num_round) {
                rank_sel = __fns(active, 0, slot_idx % num_active + 1u);
                token_idx_in_rank = offset + slot_idx / num_active;
                break;
            }
            slot_idx -= num_round;
            offset += length;
            remaining -= cute::min(remaining, length);
        }
#if defined(SM90_MOE_DEDUP_TIER) && SM90_MOE_DEDUP_TIER
        rank_sel = (sym_buffer.rank_idx + rank_sel) % kNumRanks;
#endif
        const auto* slot_meta_ptr = workspace.get_src_token_topk_idx_ptr(e, rank_sel, token_idx_in_rank);
        const uint32_t raw_token_topk_idx = *slot_meta_ptr;
        const uint32_t src_token_topk_idx = kWeaveSm90DedupScatReq ? (raw_token_topk_idx & 0x1fffffu) : raw_token_topk_idx;
        const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
        const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;
        const uint32_t packed_topk_meta = kWeaveSm90DedupScatReq
            ? (((raw_token_topk_idx >> 26) << 16) | (((raw_token_topk_idx >> 21) & 0x1fu) << 8) | src_topk_idx)
            : src_topk_idx;
        const uint32_t token_idx_in_expert = token_idx - expert_start;
        const uint32_t pool_base = smem_expert_cache->pool_block_offset[e];
        uint32_t pool_token_idx, m_block_pool_idx;
        if constexpr (kWeaveSm90AdaptBm) {
            const uint32_t cur_ebm = smem_expert_cache->expert_bm[e];
            const uint32_t mb_in_exp = token_idx_in_expert / cur_ebm;
            m_block_pool_idx = pool_base + mb_in_exp;
            pool_token_idx = m_block_pool_idx * BLOCK_M + (token_idx_in_expert - mb_in_exp * cur_ebm);
        } else {
            pool_token_idx = pool_base * BLOCK_M + token_idx_in_expert;
            m_block_pool_idx = pool_base + token_idx_in_expert / BLOCK_M;
        }
        const uint32_t pushed_weight_bits = *(slot_meta_ptr + kNumMaxTokensPerRank);
        constexpr uint32_t kNumSFFloatsH = kHidden / 128u;
        constexpr uint32_t kTokVecs = kHidden / 16u;
        auto* local_sf_ptr = l1_sf_buffer.get_base_ptr<float>();
        auto* dst_vec = reinterpret_cast<uint4*>(l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr());
        const auto copy_row = [&](const uint4* src_vec, const float* src_sf, const uint32_t sf_stride) {
            #pragma unroll
            for (uint32_t base_v = 0u; base_v < kTokVecs; base_v += 32u * kVecs) {
                uint4 regs[kVecs];
                #pragma unroll
                for (uint32_t r = 0u; r < kVecs; ++ r) {
                    const uint32_t v = base_v + r * 32u + lane_idx;
                    if (v < kTokVecs) regs[r] = __ldcg(src_vec + v);
                }
                #pragma unroll
                for (uint32_t r = 0u; r < kVecs; ++ r) {
                    const uint32_t v = base_v + r * 32u + lane_idx;
                    if (v < kTokVecs) dst_vec[v] = regs[r];
                }
            }
            if (sf_stride == 0u) {
                if (lane_idx < kNumSFFloatsH / 4u) {
                    const float4 sf4 = ptx::ld_global(reinterpret_cast<const float4*>(src_sf) + lane_idx);
                    const uint32_t base_s = lane_idx * 4u;
                    local_sf_ptr[(base_s + 0u) * kSFPoolStrideTokens + pool_token_idx] = sf4.x;
                    local_sf_ptr[(base_s + 1u) * kSFPoolStrideTokens + pool_token_idx] = sf4.y;
                    local_sf_ptr[(base_s + 2u) * kSFPoolStrideTokens + pool_token_idx] = sf4.z;
                    local_sf_ptr[(base_s + 3u) * kSFPoolStrideTokens + pool_token_idx] = sf4.w;
                }
            } else {
                #pragma unroll
                for (uint32_t s = lane_idx; s < kNumSFFloatsH; s += 32u)
                    local_sf_ptr[s * kSFPoolStrideTokens + pool_token_idx] = src_sf[s * sf_stride];
            }
            if (lane_idx == 0u) {
                *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() =
                    __uint_as_float(pushed_weight_bits);
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {rank_sel, src_token_idx, packed_topk_meta};
            }
            __syncwarp();
        };
        uint32_t* dedup_ptr = nullptr;
        bool publish_leader = false;
        if (rank_sel == static_cast<uint32_t>(sym_buffer.rank_idx)) {
            copy_row(reinterpret_cast<const uint4*>(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr()),
                     input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(), 0u);
        } else {
            uint32_t dedup_prev = 0u;
            if constexpr (kWeaveSm90DedupDisp) {
                dedup_ptr = workspace.get_l1_empty_count_ptr(0) + rank_sel * kNumMaxTokensPerRank + src_token_idx;
                if (lane_idx == 0u)
                    dedup_prev = atomicCAS(dedup_ptr, 0u, 0x40000000u | pool_token_idx);
                dedup_prev = __shfl_sync(0xffffffffu, dedup_prev, 0);
            }
            if (kWeaveSm90DedupDisp and (dedup_prev & 0x80000000u) != 0u) {
                // Leader already published the row into the local pool.
                if (lane_idx == 0u) (void)ptx::ld_acq(dedup_ptr);
                __syncwarp();
                const uint32_t src_pool = dedup_prev & 0x3fffffffu;
                copy_row(reinterpret_cast<const uint4*>(l1_token_buffer.get_data_buffer(src_pool).get_base_ptr()),
                         local_sf_ptr + src_pool, kSFPoolStrideTokens);
            } else {
                // Unique pull, dedup leader, or follower of an in-flight leader.
                publish_leader = kWeaveSm90DedupDisp and dedup_prev == 0u;
                copy_row(reinterpret_cast<const uint4*>(sym_buffer.map(
                             input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), rank_sel)),
                         sym_buffer.map(input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(), rank_sel),
                         0u);
            }
        }
        if (lane_idx == 0u) {
            if (publish_leader) {
                asm volatile("st.release.gpu.global.u32 [%0], %1;"
                             :: "l"(dedup_ptr), "r"(0x80000000u | pool_token_idx) : "memory");
            }
            ptx::red_add_rel(workspace.get_l1_full_count_ptr(m_block_pool_idx), 1u);
        }
        __syncwarp();
    };

