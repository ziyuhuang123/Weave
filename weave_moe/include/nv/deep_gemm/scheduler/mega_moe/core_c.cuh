#pragma once

    CUTLASS_DEVICE task_info_t create_task(
            const BlockPhase& block_phase,
            const uint32_t& task_idx,
            const uint32_t& num_clusters,
            const uint32_t& shape_n,
            const uint32_t& shape_k
#if DG_ISOLATED_D4_LUT_ACTIVE
            , const uint32_t (&d4_slot_sched)[kNumExpertsPerLane]
            , const uint32_t (&d4_slot_phys)[kNumExpertsPerLane]
#endif
            ) const {
        return create_task_for_block(
            block_phase, task_idx / num_clusters, task_idx % num_clusters, shape_n, shape_k
#if DG_ISOLATED_D4_LUT_ACTIVE
            , d4_slot_sched, d4_slot_phys
#endif
        );
    }

    static CUTLASS_DEVICE uint32_t get_next_task_idx(const uint32_t* global_task_count_ptr) {
        uint32_t result = 0;
        if (cute::elect_one_sync())
            result = ptx::atomic_add(global_task_count_ptr, 1u);
        return ptx::exchange(result, 0);
    }

    // Claim one task from the queue of `locality_domain_idx`. Domain counters
    // are spaced by 24 bytes (6 uint32 words) in layout::Workspace so domain 1
    // sits past the D2/D4 control words at [44..51].
    static CUTLASS_DEVICE uint32_t get_next_local_task_idx(
            const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx) {
        uint32_t result = 0;
        if (cute::elect_one_sync())
            result = ptx::atomic_add(task_count_ptr + 6u * locality_domain_idx, 1u);
        return ptx::exchange(result, 0);
    }

    template <uint32_t kNumClusters>
    static CUTLASS_DEVICE bool get_next_task_idx_for_domain(
            const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx,
            const uint32_t& num_m_blocks, uint32_t& m_block_idx, uint32_t& n_cluster_idx) {
        constexpr uint32_t kNumLocalClusters = kNumClusters / kNumLocalityDomains;
        const uint32_t task_idx = get_next_local_task_idx(task_count_ptr, locality_domain_idx);
        if (task_idx >= num_m_blocks * kNumLocalClusters)
            return false;
        m_block_idx = task_idx / kNumLocalClusters;
        n_cluster_idx = locality_domain_idx * kNumLocalClusters + task_idx % kNumLocalClusters;
        return true;
    }

    // Domain-local claim first; steal from the peer only when the whole device
    // has at least kNumMinStealWaves waves of work, so small problems stay
    // die-local and do not pay cross-die latency.
    template <uint32_t kNumClusters>
    CUTLASS_DEVICE bool get_next_task_idx(
            const uint32_t* task_count_ptr, const uint32_t& num_m_blocks,
            uint32_t& m_block_idx, uint32_t& n_cluster_idx) const {
        if (get_next_task_idx_for_domain<kNumClusters>(
                task_count_ptr, sm_locality_domain_idx, num_m_blocks, m_block_idx, n_cluster_idx))
            return true;
        return kNumLocalityDomains > 1 and
               num_m_blocks * kNumClusters >= kNumMinStealWaves * (kNumSMs / 2) and
               get_next_task_idx_for_domain<kNumClusters>(
                   task_count_ptr, sm_locality_domain_idx ^ 1, num_m_blocks, m_block_idx, n_cluster_idx);
    }

    // Atomically claims a task index from `counter_ptr` only while `*counter_ptr < limit_tasks`.
    // Returns the claimed index on success, or `0xffffffffu` if the limit was already reached.
    static CUTLASS_DEVICE uint32_t try_claim_task_lt(
            const uint32_t* counter_ptr, const uint32_t& limit_tasks) {
        uint32_t result = 0xffffffffu;
        if (cute::elect_one_sync()) {
            uint32_t cur = ptx::ld_volatile(counter_ptr);
            while (cur < limit_tasks) {
                const uint32_t prev = ptx::atomic_cas(counter_ptr, cur, cur + 1u);
                if (prev == cur) {
                    result = cur;
                    break;
                }
                cur = prev;
            }
        }
        return ptx::exchange(result, 0);
    }

    // Maps a phase-local tile index to its enclosing pool block index
    // (returns `num_total_m_blocks` once `tile_idx` is past the phase's last tile).
    template <bool kIsL1>
    CUTLASS_DEVICE uint32_t tile_to_pool_block(const uint32_t& tile_idx) const {
        const uint32_t total_tiles = kIsL1 ? num_total_l1_tiles : num_total_l2_tiles;
        if (tile_idx >= total_tiles)
            return num_total_m_blocks;
        const uint32_t lane_idx = ptx::get_lane_idx();
        uint32_t tile_base = 0u, pool_base = 0u;
        uint32_t pool_block = num_total_m_blocks;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t expert_idx = i * 32u + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t tile_bm = get_tile_bm<kIsL1>(num_tokens);
            const uint32_t num_tiles = math::ceil_div(num_tokens, tile_bm);
            const uint32_t num_pool_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t inc_tiles = math::warp_inclusive_sum(num_tiles, lane_idx);
            const uint32_t inc_pool = math::warp_inclusive_sum(num_pool_blocks, lane_idx);
            const uint32_t lane_tile_offset = tile_base + inc_tiles - num_tiles;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                tile_idx >= lane_tile_offset and tile_idx < lane_tile_offset + num_tiles;
            const uint32_t owner_mask = __ballot_sync(0xffffffffu, is_owner);
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t row_in_expert = (tile_idx - lane_tile_offset) * tile_bm;
                const uint32_t owner_pool_block = pool_base + inc_pool - num_pool_blocks + row_in_expert / BLOCK_M;
                pool_block = ptx::exchange(owner_pool_block, owner_lane_idx);
            }
            tile_base += ptx::exchange(inc_tiles, 31);
            pool_base += ptx::exchange(inc_pool, 31);
        }
        return pool_block;
    }

    // Returns the exact number of phase-local tiles belonging to pool blocks `< pool_block_limit`.
    template <bool kIsL1>
    CUTLASS_DEVICE uint32_t pool_block_to_tile_end(const uint32_t& pool_block_limit) const {
        const uint32_t total_tiles = kIsL1 ? num_total_l1_tiles : num_total_l2_tiles;
        if (pool_block_limit >= num_total_m_blocks)
            return total_tiles;
        const uint32_t lane_idx = ptx::get_lane_idx();
        uint32_t tile_base = 0u, pool_base = 0u;
        uint32_t tile_end = total_tiles;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t expert_idx = i * 32u + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t tile_bm = get_tile_bm<kIsL1>(num_tokens);
            const uint32_t num_tiles = math::ceil_div(num_tokens, tile_bm);
            const uint32_t num_pool_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t inc_tiles = math::warp_inclusive_sum(num_tiles, lane_idx);
            const uint32_t inc_pool = math::warp_inclusive_sum(num_pool_blocks, lane_idx);
            const uint32_t lane_pool_offset = pool_base + inc_pool - num_pool_blocks;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                pool_block_limit >= lane_pool_offset and pool_block_limit < lane_pool_offset + num_pool_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffffu, is_owner);
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t blk_in_expert = pool_block_limit - lane_pool_offset;
                const uint32_t owner_tile_end = tile_base + inc_tiles - num_tiles + blk_in_expert * (BLOCK_M / tile_bm);
                tile_end = ptx::exchange(owner_tile_end, owner_lane_idx);
            }
            tile_base += ptx::exchange(inc_tiles, 31);
            pool_base += ptx::exchange(inc_pool, 31);
        }
        return tile_end;
    }

    // An L2 K block may only start after every domain has published the L1 N
    // blocks of that M block. Counters are per domain, so wait on each half.
    CUTLASS_DEVICE void wait_l1_tasks(const uint32_t& num_m_blocks_done) const {
        constexpr uint32_t kNumLocalL1Clusters = kNumL1Clusters / kNumLocalityDomains;
        const uint32_t num_required_l1_tasks = num_m_blocks_done * kNumLocalL1Clusters;
        if constexpr (kL2KBlockDep != 0u and not kSubTileActive) {
            // Tight 1 L2 <-> 1 L1 alternation: an L2 K block waits only for
            // the L1 N subtiles of its own locality domain.
            while (ptx::ld_volatile(
                       workspace.get_l1_task_count_ptr(sm_locality_domain_idx)) <
                   num_required_l1_tasks) {}
        } else {
            #pragma unroll
            for (uint32_t d = 0; d < kNumLocalityDomains; ++ d)
                while (ptx::ld_volatile(workspace.get_l1_task_count_ptr(d)) < num_required_l1_tasks) {}
        }
    }
