#pragma once

#if DG_ISOLATED_D4_LUT_ACTIVE
    static CUTLASS_DEVICE uint32_t get_slot_divergent(
            const uint32_t (&arr)[kNumExpertsPerLane],
            const uint32_t& expert_idx) {
        const uint32_t src_lane = expert_idx & 31u;
        const uint32_t src_slice = expert_idx >> 5;
        uint32_t res = 0;
        #pragma unroll
        for (uint32_t j = 0; j < kNumExpertsPerLane; ++ j) {
            const uint32_t v = __shfl_sync(0xffffffffu, arr[j], src_lane);
            if (j == src_slice)
                res = v;
        }
        return res;
    }

    CUTLASS_DEVICE void build_d4_schedule_plan(
            const uint32_t& rank_idx,
            uint32_t (&d4_slot_sched)[kNumExpertsPerLane],
            uint32_t (&d4_slot_phys)[kNumExpertsPerLane],
            uint16_t* sched_cum_blocks,
            uint8_t* sched_expert_order) {
        (void)sched_cum_blocks;
        (void)sched_expert_order;
        DG_STATIC_ASSERT(kNumExpertsPerRank <= 256u, "D4 supports up to 256 local experts");
        const uint32_t lane_idx = ptx::get_lane_idx();

        // Every LUT entry packs `off` into 12 bits, `blk` into 8 bits and `tok`
        // into the upper 20 bits.  `off`/`s_off` are running sums bounded by
        // num_total_m_blocks, so one check per field covers all branches below.
        DG_DEVICE_ASSERT(num_total_m_blocks <= 0xfffu);
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t e = i * 32u + lane_idx;
            const uint32_t tok = (e < kNumExpertsPerRank) ? stored_num_tokens_per_expert[i] : 0u;
            DG_DEVICE_ASSERT(tok <= 0xfffffu);
            DG_DEVICE_ASSERT(math::ceil_div(tok, select_expert_bm<BLOCK_M>(tok)) <= 0xffu);
        }

        constexpr uint32_t kRawEpw = static_cast<uint32_t>(DG_ISOLATED_D4_EPW);
        constexpr bool kUseInlineStatic = (kRawEpw >= 100u);
        constexpr uint32_t kCleanEpw = kUseInlineStatic ? (kRawEpw - 100u) : kRawEpw;
        constexpr uint32_t kEffEpw = (kCleanEpw < kNumExpertsPerRank) ? kCleanEpw : kNumExpertsPerRank;

        if ((DG_ISOLATED_D4_STATIC == 0 and not kUseInlineStatic and kEffEpw <= 1u) or (num_total_m_blocks > kNumRingBlocks)) {
            uint32_t running_phys = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const uint32_t e = i * 32u + lane_idx;
                const uint32_t tok = (e < kNumExpertsPerRank) ? stored_num_tokens_per_expert[i] : 0u;
                const uint32_t blk = math::ceil_div(tok, select_expert_bm<BLOCK_M>(tok));
                const uint32_t incl = math::warp_inclusive_sum(blk, lane_idx);
                const uint32_t off = running_phys + incl - blk;
                running_phys += ptx::exchange(incl, 31);
                d4_slot_sched[i] = ((e & 0xffu) << 20) | ((blk & 0xffu) << 12) | (off & 0xfffu);
                d4_slot_phys[i] = (tok << 12) | (off & 0xfffu);
            }
            return;
        }

        #if defined(DG_ISOLATED_D4_HAS_STATIC_TABLE)
        if constexpr (DG_ISOLATED_D4_STATIC != 0) {
            uint32_t orig_phys[kNumExpertsPerLane];
            uint32_t running_phys = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const uint32_t e = i * 32u + lane_idx;
                const uint32_t tok = (e < kNumExpertsPerRank) ? stored_num_tokens_per_expert[i] : 0u;
                const uint32_t blk = math::ceil_div(tok, select_expert_bm<BLOCK_M>(tok));
                const uint32_t incl = math::warp_inclusive_sum(blk, lane_idx);
                const uint32_t off = running_phys + incl - blk;
                running_phys += ptx::exchange(incl, 31);
                orig_phys[i] = (tok << 12) | (off & 0xfffu);
            }
            uint32_t sched_running = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const uint32_t s = i * 32u + lane_idx;
                const uint32_t ord_e = (s < kNumExpertsPerRank) ?
                    static_cast<uint32_t>(kD4StaticExpertOrder[rank_idx][s]) : 0u;
                const uint32_t p_pack = (s < kNumExpertsPerRank) ? get_slot_divergent(orig_phys, ord_e) : 0u;
                const uint32_t ord_tok = p_pack >> 12;
                const uint32_t ord_blk = math::ceil_div(ord_tok, select_expert_bm<BLOCK_M>(ord_tok));
                const uint32_t incl = math::warp_inclusive_sum(ord_blk, lane_idx);
                const uint32_t s_off = sched_running + incl - ord_blk;
                sched_running += ptx::exchange(incl, 31);
                d4_slot_sched[i] = ((ord_e & 0xffu) << 20) | ((ord_blk & 0xffu) << 12) | (s_off & 0xfffu);
                d4_slot_phys[i] = p_pack;
            }
            return;
        }
        #else
        (void)rank_idx;
        #endif

        if constexpr (kEffEpw == 64u and (kNumExpertsPerRank == 64u or kNumExpertsPerRank == 128u)) {
            uint32_t running_phys = 0;
            uint32_t sched_running = 0;
            #pragma unroll
            for (uint32_t g = 0; g < kNumExpertsPerLane; g += 2u) {
                uint32_t key0 = 0u, val0 = 0u, phys0 = 0u;
                uint32_t key1 = 0u, val1 = 0u, phys1 = 0u;
                {
                    const uint32_t e0 = g * 32u + lane_idx;
                    const uint32_t tok0 = stored_num_tokens_per_expert[g];
                    const uint32_t blk0 = math::ceil_div(tok0, select_expert_bm<BLOCK_M>(tok0));
                    const uint32_t incl0 = math::warp_inclusive_sum(blk0, lane_idx);
                    const uint32_t poff0 = running_phys + incl0 - blk0;
                    running_phys += ptx::exchange(incl0, 31);
                    key0 = (DG_ISOLATED_D4_MODE == 1)
                        ? ((blk0 << 20) | (127u - (e0 & 127u)))
                        : ((blk0 << 20) | (cute::min(tok0, 0x1fffu) << 7) | (127u - (e0 & 127u)));
                    val0 = (blk0 << 8) | e0;
                    phys0 = (tok0 << 12) | (poff0 & 0xfffu);

                    const uint32_t e1 = (g + 1u) * 32u + lane_idx;
                    const uint32_t tok1 = stored_num_tokens_per_expert[g + 1u];
                    const uint32_t blk1 = math::ceil_div(tok1, select_expert_bm<BLOCK_M>(tok1));
                    const uint32_t incl1 = math::warp_inclusive_sum(blk1, lane_idx);
                    const uint32_t poff1 = running_phys + incl1 - blk1;
                    running_phys += ptx::exchange(incl1, 31);
                    key1 = (DG_ISOLATED_D4_MODE == 1)
                        ? ((blk1 << 20) | (127u - (e1 & 127u)))
                        : ((blk1 << 20) | (cute::min(tok1, 0x1fffu) << 7) | (127u - (e1 & 127u)));
                    val1 = (blk1 << 8) | e1;
                    phys1 = (tok1 << 12) | (poff1 & 0xfffu);
                }
                #pragma unroll
                for (uint32_t k = 2u; k <= 32u; k <<= 1) {
                    const bool d0 = (k == 32u) ? true : ((lane_idx & k) == 0u);
                    const bool d1 = (k == 32u) ? false : ((lane_idx & k) == 0u);
                    #pragma unroll
                    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                        const uint32_t pk0 = __shfl_xor_sync(0xffffffffu, key0, j);
                        const uint32_t pv0 = __shfl_xor_sync(0xffffffffu, val0, j);
                        const uint32_t pp0 = __shfl_xor_sync(0xffffffffu, phys0, j);
                        const uint32_t pk1 = __shfl_xor_sync(0xffffffffu, key1, j);
                        const uint32_t pv1 = __shfl_xor_sync(0xffffffffu, val1, j);
                        const uint32_t pp1 = __shfl_xor_sync(0xffffffffu, phys1, j);
                        const bool up = (lane_idx & j) != 0u;
                        if ((d0 != up) ? (pk0 > key0) : (pk0 < key0)) { key0 = pk0; val0 = pv0; phys0 = pp0; }
                        if ((d1 != up) ? (pk1 > key1) : (pk1 < key1)) { key1 = pk1; val1 = pv1; phys1 = pp1; }
                    }
                }
                if (key1 > key0) {
                    const uint32_t tk = key0, tv = val0, tp = phys0;
                    key0 = key1; val0 = val1; phys0 = phys1;
                    key1 = tk; val1 = tv; phys1 = tp;
                }
                #pragma unroll
                for (uint32_t j = 16u; j > 0u; j >>= 1) {
                    const uint32_t pk0 = __shfl_xor_sync(0xffffffffu, key0, j);
                    const uint32_t pv0 = __shfl_xor_sync(0xffffffffu, val0, j);
                    const uint32_t pp0 = __shfl_xor_sync(0xffffffffu, phys0, j);
                    const uint32_t pk1 = __shfl_xor_sync(0xffffffffu, key1, j);
                    const uint32_t pv1 = __shfl_xor_sync(0xffffffffu, val1, j);
                    const uint32_t pp1 = __shfl_xor_sync(0xffffffffu, phys1, j);
                    const bool up = (lane_idx & j) != 0u;
                    if ((!up) ? (pk0 > key0) : (pk0 < key0)) { key0 = pk0; val0 = pv0; phys0 = pp0; }
                    if ((!up) ? (pk1 > key1) : (pk1 < key1)) { key1 = pk1; val1 = pv1; phys1 = pp1; }
                }
                const uint32_t m = static_cast<uint32_t>(
                    __popc(__ballot_sync(0xffffffffu, (val0 >> 8) > 0u)) +
                    __popc(__ballot_sync(0xffffffffu, (val1 >> 8) > 0u)));
                const bool is_last_win = ((g + 2u) >= kNumExpertsPerLane);
                #pragma unroll
                for (uint32_t i = 0; i < 2u; ++ i) {
                    const uint32_t p = i * 32u + lane_idx;
                    uint32_t src_r = p;
                    if (p < m and not (DG_ISOLATED_D4_MODE == 2 and is_last_win))
                        src_r = ((p & 1u) == 0u) ? (p >> 1) : (m - 1u - (p >> 1));
                    const uint32_t v_lo = __shfl_sync(0xffffffffu, val0, src_r & 31u);
                    const uint32_t v_hi = __shfl_sync(0xffffffffu, val1, src_r & 31u);
                    const uint32_t pval = (src_r < 32u) ? v_lo : v_hi;
                    const uint32_t p_lo = __shfl_sync(0xffffffffu, phys0, src_r & 31u);
                    const uint32_t p_hi = __shfl_sync(0xffffffffu, phys1, src_r & 31u);
                    const uint32_t pphys = (src_r < 32u) ? p_lo : p_hi;
                    const uint32_t pblk = pval >> 8;
                    const uint32_t pexp = pval & 0xffu;
                    const uint32_t incl = math::warp_inclusive_sum(pblk, lane_idx);
                    const uint32_t s_off = sched_running + incl - pblk;
                    sched_running += ptx::exchange(incl, 31);
                    d4_slot_sched[g + i] = (pexp << 20) | ((pblk & 0xffu) << 12) | (s_off & 0xfffu);
                    d4_slot_phys[g + i] = pphys;
                }
            }
            return;
        }

        constexpr uint32_t kWinEpw = (kEffEpw > 32u) ? 32u : kEffEpw;
        DG_STATIC_ASSERT(kWinEpw == 0u or kWinEpw == 1u or kWinEpw == 2u or kWinEpw == 4u or
                         kWinEpw == 8u or kWinEpw == 16u or kWinEpw == 32u,
                         "DG_ISOLATED_D4_EPW must be power of two in {1,2,4,8,16,32,64}");
        uint32_t running_phys = 0;
        uint32_t sched_running = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t e = i * 32u + lane_idx;
            const uint32_t tok = (e < kNumExpertsPerRank) ? stored_num_tokens_per_expert[i] : 0u;
            const uint32_t blk = math::ceil_div(tok, select_expert_bm<BLOCK_M>(tok));
            const uint32_t incl_phys = math::warp_inclusive_sum(blk, lane_idx);
            const uint32_t poff = running_phys + incl_phys - blk;
            running_phys += ptx::exchange(incl_phys, 31);

            uint32_t kv_key = (DG_ISOLATED_D4_MODE == 1)
                ? ((blk << 20) | (127u - (e & 127u)))
                : ((blk << 20) | (cute::min(tok, 0x1fffu) << 7) | (127u - (e & 127u)));
            if (e >= kNumExpertsPerRank)
                kv_key = 0u;
            uint32_t kv_val = (blk << 8) | (e & 0xffu);
            uint32_t kv_phys = (tok << 12) | (poff & 0xfffu);

            #pragma unroll
            for (uint32_t k = 2u; k <= kWinEpw; k <<= 1) {
                const bool dir_desc = (k == kWinEpw) ? true : ((lane_idx & k) == 0u);
                #pragma unroll
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    const uint32_t partner_key = __shfl_xor_sync(0xffffffffu, kv_key, j);
                    const uint32_t partner_val = __shfl_xor_sync(0xffffffffu, kv_val, j);
                    const uint32_t partner_phys = __shfl_xor_sync(0xffffffffu, kv_phys, j);
                    const bool upper_lane = (lane_idx & j) != 0u;
                    const bool want_max = (dir_desc != upper_lane);
                    const bool swap = want_max ? (partner_key > kv_key) : (partner_key < kv_key);
                    if (swap) {
                        kv_key = partner_key;
                        kv_val = partner_val;
                        kv_phys = partner_phys;
                    }
                }
            }

            const uint32_t w_base = lane_idx & ~(kWinEpw - 1u);
            const uint32_t p = lane_idx & (kWinEpw - 1u);
            const uint32_t full_active = __ballot_sync(0xffffffffu, (kv_val >> 8) > 0u);
            constexpr uint32_t kWinMask = (kWinEpw == 32u) ? 0xffffffffu : ((1u << kWinEpw) - 1u);
            const uint32_t m = static_cast<uint32_t>(__popc((full_active >> w_base) & kWinMask));

            uint32_t src_r = p;
            if (p < m) {
                if constexpr (DG_ISOLATED_D4_MODE == 2) {
                    const bool is_last_win = (i * 32u + w_base + kWinEpw >= kNumExpertsPerRank);
                    if (not is_last_win)
                        src_r = ((p & 1u) == 0u) ? (p >> 1) : (m - 1u - (p >> 1));
                } else {
                    src_r = ((p & 1u) == 0u) ? (p >> 1) : (m - 1u - (p >> 1));
                }
            }
            const uint32_t paired_val = __shfl_sync(0xffffffffu, kv_val, w_base + src_r);
            const uint32_t paired_phys = __shfl_sync(0xffffffffu, kv_phys, w_base + src_r);
            const uint32_t paired_blk = paired_val >> 8;
            const uint32_t paired_exp = paired_val & 0xffu;

            const uint32_t incl = math::warp_inclusive_sum(paired_blk, lane_idx);
            const uint32_t s_off = sched_running + incl - paired_blk;
            sched_running += ptx::exchange(incl, 31);
            d4_slot_sched[i] = (paired_exp << 20) | ((paired_blk & 0xffu) << 12) | (s_off & 0xfffu);
            d4_slot_phys[i] = paired_phys;
        }
    }
#endif

    CUTLASS_DEVICE task_info_t create_task_for_block(
            const BlockPhase& block_phase,
            const uint32_t& sched_m_block,
            const uint32_t& n_cluster_idx,
            const uint32_t& shape_n,
            const uint32_t& shape_k
#if DG_ISOLATED_D4_LUT_ACTIVE
            , const uint32_t (&d4_slot_sched)[kNumExpertsPerLane]
            , const uint32_t (&d4_slot_phys)[kNumExpertsPerLane]
#endif
            ) const {
#if DG_ISOLATED_D4_READYQ
        if (num_total_m_blocks <= kNumRingBlocks) {
            uint32_t packed = 0u;
            if (cute::elect_one_sync()) {
                do {
                    packed = ptx::ld_acq(workspace.get_d4_ready_queue_ptr(sched_m_block));
                } while (packed == 0u);
            }
            packed = ptx::exchange(packed, 0);
            const uint32_t expert_idx = (packed >> 24) & 0x7fu;
            const uint32_t m_in_expert = (packed >> 12) & 0xfffu;
            const uint32_t pool_blk = packed & 0xfffu;
            const uint32_t num_tok = get_num_tokens(expert_idx);
            const uint32_t expert_bm = select_expert_bm<BLOCK_M>(num_tok);
            const uint32_t valid_m = cute::min(num_tok - m_in_expert * expert_bm, expert_bm);
            return task_info_t(block_phase, expert_idx, m_in_expert, n_cluster_idx, pool_blk, valid_m, shape_n, shape_k);
        }
#endif

#if DG_ISOLATED_D4_LUT_ACTIVE
        {
            task_info_t result(block_phase, 0, 0, n_cluster_idx, sched_m_block, 0, shape_n, shape_k);
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const uint32_t s_pack = d4_slot_sched[i];
                const uint32_t s_off = s_pack & 0xfffu;
                const uint32_t s_blks = (s_pack >> 12) & 0xffu;
                const bool is_owner = (sched_m_block >= s_off) and (sched_m_block < s_off + s_blks);
                const uint32_t owner_mask = __ballot_sync(0xffffffffu, is_owner);
                if (owner_mask) {
                    const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                    const uint32_t p_pack = d4_slot_phys[i];
                    const uint32_t owner_m_in_exp = sched_m_block - s_off;
                    const uint32_t owner_exp = s_pack >> 20;
                    const uint32_t owner_pool_blk = (p_pack & 0xfffu) + owner_m_in_exp;
                    const uint32_t owner_tok = p_pack >> 12;
                    const uint32_t expert_bm = select_expert_bm<BLOCK_M>(owner_tok);
                    const uint32_t owner_valid_m = cute::min(owner_tok - owner_m_in_exp * expert_bm, expert_bm);
                    result.local_expert_idx = ptx::exchange(owner_exp, owner_lane_idx);
                    result.m_block_idx = ptx::exchange(owner_m_in_exp, owner_lane_idx);
                    result.pool_block_idx = ptx::exchange(owner_pool_blk, owner_lane_idx);
                    result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
                }
            }
            return result;
        }
#else
        const uint32_t lane_idx = ptx::get_lane_idx();
        const uint32_t m_block_idx = sched_m_block;
        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);
        #if DG_ISOLATED_D5_DEDUP == 1
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t expert_bm = select_expert_bm<BLOCK_M>(num_tokens);
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, expert_bm);
            const uint32_t lane_pool_block_offset = stored_lane_block_offset[i];
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;
                const uint32_t owner_valid_m = cute::min(num_tokens - owner_m_block_idx * expert_bm, expert_bm);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
                return result;
            }
        }
        #else
        if constexpr (kSubTileActive) {
            // `m_block_idx` is a tile index in the phase's own tile space.
            const bool is_l1 = (block_phase == BlockPhase::Linear1);
            uint32_t tile_base = 0, pool_base = 0, l1_tile_base = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const uint32_t expert_idx = i * 32 + lane_idx;
                const uint32_t num_tokens = stored_num_tokens_per_expert[i];
                const uint32_t l1_bm = get_tile_bm<true>(num_tokens);
                const uint32_t tile_bm = is_l1 ? l1_bm : get_tile_bm<false>(num_tokens);
                const uint32_t num_tiles = math::ceil_div(num_tokens, tile_bm);
                const uint32_t num_pool_blocks = math::ceil_div(num_tokens, BLOCK_M);
                const uint32_t num_l1_tiles = math::ceil_div(num_tokens, l1_bm);
                const uint32_t inc_tiles = math::warp_inclusive_sum(num_tiles, lane_idx);
                const uint32_t inc_pool = math::warp_inclusive_sum(num_pool_blocks, lane_idx);
                const uint32_t inc_l1 = math::warp_inclusive_sum(num_l1_tiles, lane_idx);
                const uint32_t lane_tile_offset = tile_base + inc_tiles - num_tiles;
                const bool is_owner = expert_idx < kNumExpertsPerRank and
                    m_block_idx >= lane_tile_offset and m_block_idx < lane_tile_offset + num_tiles;
                const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

                if (owner_mask) {
                    const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                    const uint32_t tile_in_expert = m_block_idx - lane_tile_offset;
                    const uint32_t row_in_expert = tile_in_expert * tile_bm;
                    const uint32_t row_offset = row_in_expert % BLOCK_M;
                    const uint32_t owner_pool_block = pool_base + inc_pool - num_pool_blocks + row_in_expert / BLOCK_M;
                    const uint32_t owner_valid_m = cute::min(num_tokens - row_in_expert, tile_bm);
                    // The expert's last tile also credits the empty remainder of its pool block.
                    const uint32_t credits = (tile_in_expert + 1u == num_tiles) ?
                        (BLOCK_M - row_offset) / 32u : tile_bm / 32u;
                    const uint32_t pool_rows_end = cute::min(num_tokens, (row_in_expert / BLOCK_M + 1u) * BLOCK_M);
                    const uint32_t required_l1_tiles = l1_tile_base + inc_l1 - num_l1_tiles +
                        math::ceil_div(pool_rows_end, l1_bm);
                    result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                    result.m_block_idx = ptx::exchange(task_info_t::pack_sub_tile(row_offset, credits), owner_lane_idx);
                    result.pool_block_idx = ptx::exchange(owner_pool_block, owner_lane_idx);
                    result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
                    last_l2_required_l1_tiles = ptx::exchange(required_l1_tiles, owner_lane_idx);
                }
                tile_base += ptx::exchange(inc_tiles, 31);
                pool_base += ptx::exchange(inc_pool, 31);
                l1_tile_base += ptx::exchange(inc_l1, 31);
            }
            return result;
        }
        uint32_t block_offset = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t expert_bm = select_expert_bm<BLOCK_M>(num_tokens);
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, expert_bm);
            const uint32_t inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_pool_block_offset = block_offset + inclusive_num_m_blocks - num_m_blocks;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;
                const uint32_t owner_valid_m = cute::min(num_tokens - owner_m_block_idx * expert_bm, expert_bm);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
            }
            block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
        #endif
        return result;
#endif
    }
