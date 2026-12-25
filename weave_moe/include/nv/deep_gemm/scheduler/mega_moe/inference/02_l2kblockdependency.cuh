
// Each finished L1 N block toggles its bit in `l2_full_mask`, so L2 K blocks can start as soon as they are fed
// NOTES: the mask parity per ring generation relies on the ring capacity, see `get_num_max_live_pool_blocks`
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t kSpinBackoffNs = 0>
struct L2KBlockDependency {
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1BlockNsPerL2KBlock = BLOCK_K / (BLOCK_N / 2);
    static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    DG_STATIC_ASSERT(kNumL1BlockNs <= 64, "Too many L1 N blocks for the L2 readiness mask");
    DG_STATIC_ASSERT(BLOCK_K % (BLOCK_N / 2) == 0, "Invalid L1/L2 shape relationship");

    const uint64_t* mask_ptr;
    uint64_t expected_mask, pending_mask = kFullMask;

    CUTLASS_DEVICE L2KBlockDependency(const uint64_t* mask_ptr, const uint32_t& generation_idx):
        mask_ptr(mask_ptr), expected_mask(generation_idx & 1 ? 0ull : kFullMask) {}

    CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
    }

    // Re-read the mask only when the K block is not fed yet
    CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << (k_block_idx * kNumL1BlockNsPerL2KBlock);
        if (pending_mask & k_block_mask) {
            do {
                pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;
                if (pending_mask & k_block_mask) {
                    if constexpr (kSpinBackoffNs > 0u)
                        __nanosleep(kSpinBackoffNs);
                }
            } while (pending_mask & k_block_mask);
            ptx::fence_async_global();
        }
    }
};

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumRingBlocks, uint32_t kNumLocalityDomains,
          uint32_t kNumSharedExperts = 0,
          bool kEnableLPTSwizzle = false,
          uint32_t kSchedScanMode = 0,
          uint32_t kSpinBackoffNs = 0,
          uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
          uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
          uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
          uint32_t kNumL1Clusters = kNumL1BlockNs / 2,
          uint32_t kNumL2Clusters = kNumL2BlockNs / 2>
struct MegaMoEScheduler {
    static constexpr bool kHasShared = kNumSharedExperts > 0;
    // #162 bucketed LPT ordering regresses fp8xfp4 decode: the per-launch bucket sort dominates short
    // kernels (qwen3.5-35b S=1024 EP4 measured 0.846x vs 09e7d8e). Disabled by default. The #170
    // N-outer task swizzle and L2 weight EVICT_LAST reuse hint stay (0-spill, prefill-positive).
    static constexpr bool kEnableLPT = false;
    static constexpr uint32_t kSwizzleGroupM = (kEnableLPTSwizzle and not kHasShared) ? 4u : 1u;
    static constexpr uint32_t SHARED_L1_SHAPE_N = L1_SHAPE_N * kNumSharedExperts;
    static constexpr uint32_t SHARED_L1_SHAPE_K = L1_SHAPE_K;
    static constexpr uint32_t SHARED_L2_SHAPE_N = L2_SHAPE_N;
    static constexpr uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts;
    using task_info_t = TaskInfo<kHasShared>;

    DG_STATIC_ASSERT(L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");

    // NOTES: N block counts must be even so that 2 adjacent CTAs in a cluster
    // always land on the same m_block_idx with n_block_idx differing by 1
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumRingBlocks > 0, "Invalid ring buffer config");

    // Workspace
    const layout::inference::Workspace& workspace;

    // Scheduler configs
    static constexpr uint32_t kNumScheduleStages = 2;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t sched_stage_idx = 0;
    uint32_t sched_phase = 0;
    Barrier* task_info_full_barriers = nullptr;
    Barrier* task_info_empty_barriers = nullptr;
    task_info_t* task_infos = nullptr;
    uint32_t* sched_pool_offsets = nullptr;

    // Pre-cached per-expert token counts, balanced block strides, and (when LPT is active) sorted physical expert IDs.
    // Layout: slot (i * 32 + lane_idx) holds its token count, block stride, and physical local_expert_idx.
    // Past 8 experts per lane the stride array is dropped and derived on demand: a second
    // kNumExpertsPerLane-wide array costs 14 registers at E=896/EP2, which is what pushed
    // create_task past the scheduler warp's budget (132/140 B spilled vs 8/32 B official).
    static constexpr bool kCacheBlockM = kNumExpertsPerLane <= 8u;
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};
    uint32_t stored_block_m[kCacheBlockM ? kNumExpertsPerLane : 1u] = {};
    uint32_t stored_expert_id[kEnableLPT ? kNumExpertsPerLane : 1u] = {};
    // Inclusive pool-block offset of slot (i * 32 + lane), fixed once the recv counts are known.
    // Caching it turns create_task's per-iteration warp prefix sum (5 dependent shuffles) into a
    // register read (mode 3) or a shared-memory read (mode 4).
    uint32_t stored_pool_offset_incl[kSchedScanMode == 3u ? kNumExpertsPerLane : 1u] = {};
    uint32_t num_total_m_blocks = 0;

    // Total received tokens on this rank, cached at fetch time so a dispatch warp can leave the pull
    // loop as soon as its index passes the end instead of walking the remaining expert slots.
    uint32_t num_total_recv_tokens = 0;

    // Per-scheduler warmup waves; all CTA-pair schedulers together form one global wave.
    static constexpr uint32_t kNumSchedL1WavesDone = 0xffffffffu;
    uint32_t num_sched_l1_waves = 0;

    // Locality domain affinity. When a queue is drained, we try work stealing to ensure load balancing.
    // But when there are few tasks, we disable work stealing to avoid cross-die latency.
    static constexpr uint32_t kNumMinStealWaves = 2;
    DG_STATIC_ASSERT(kNumLocalityDomains == 1 or kNumLocalityDomains == kNumDeviceLocalityDomains, "Invalid locality domain count");
    DG_STATIC_ASSERT(kNumL1Clusters % kNumLocalityDomains == 0 and kNumL2Clusters % kNumLocalityDomains == 0, "Each domain must take whole clusters");
    uint32_t sm_locality_domain_idx = 0;

    CUTLASS_DEVICE explicit MegaMoEScheduler(const layout::inference::Workspace& workspace):
        workspace(workspace) {}

    CUTLASS_DEVICE MegaMoEScheduler(const layout::inference::Workspace& workspace,
                                    Barrier* task_info_full_barriers,
                                    Barrier* task_info_empty_barriers,
                                    task_info_t* task_infos,
                                    uint32_t* sched_pool_offsets = nullptr):
        workspace(workspace),
        task_info_full_barriers(task_info_full_barriers),
        task_info_empty_barriers(task_info_empty_barriers),
        task_infos(task_infos),
        sched_pool_offsets(sched_pool_offsets) {}

    // Global-counter polling has no hardware suspend; back it off when configured (power/clock).
    CUTLASS_DEVICE static void spin_backoff() {
        if constexpr (kSpinBackoffNs > 0u)
            __nanosleep(kSpinBackoffNs);
    }

    CUTLASS_DEVICE void advance_sched_pipeline() {
        DG_STATIC_ASSERT(kNumScheduleStages == 2, "Invalid stages");
        sched_stage_idx ^= 1;
        sched_phase ^= sched_stage_idx == 0;
    }

    CUTLASS_DEVICE bool get_next_task(task_info_t& task_info) {
        task_info_full_barriers[sched_stage_idx].wait(sched_phase);
        // Acquire loads order the subsequent slot release after the reads complete,
        // avoiding a CTA-wide fence that would stall on unrelated remote combine stores
        // (sgl-project/DeepGEMM #145, commit 398a2ac).
        DG_STATIC_ASSERT(sizeof(task_info_t) == 2 * sizeof(uint4), "Invalid task info size");
        const auto slot = reinterpret_cast<const uint4*>(task_infos + sched_stage_idx);
        auto dst = reinterpret_cast<uint4*>(&task_info);
        dst[0] = ptx::ld_acquire_cta_shared(slot);
        dst[1] = ptx::ld_acquire_cta_shared(slot + 1);
        advance_sched_pipeline();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        task_info_empty_barriers[sched_stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    CUTLASS_DEVICE uint32_t get_expert_id(const uint32_t& slot_idx) const {
        if constexpr (not kEnableLPT)
            return slot_idx;
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (slot_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_expert_id[i] : valid_value;
        }
        return ptx::exchange(valid_value, slot_idx % 32);
    }

    // Balanced stride of one expert's tokens across its M blocks, in one 16-row-aligned step.
    CUTLASS_DEVICE static uint32_t balanced_block_m(const uint32_t& num_tokens) {
        const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
        return cute::max(math::align(math::ceil_div(num_tokens, cute::max(num_m_blocks, 1u)), 16u), 16u);
    }

    CUTLASS_DEVICE uint32_t slot_block_m(const uint32_t& slot, const uint32_t& num_tokens) const {
        if constexpr (kCacheBlockM)
            return stored_block_m[slot];
        else
            return balanced_block_m(num_tokens);
    }

    CUTLASS_DEVICE uint32_t get_expert_block_m(const uint32_t& expert_idx) const {
        if constexpr (not kCacheBlockM)
            return balanced_block_m(get_num_tokens(expert_idx));
        uint32_t value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i)
            value = expert_idx == i * 32 + ptx::get_lane_idx() ? stored_block_m[i] : value;
        return ptx::exchange(value, expert_idx % 32);
    }

    // Get pool block offset for a given expert index from a per-lane token count array.
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {
        uint32_t num_blocks = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    // Locate the expert owning pool slot `token_idx` (slots are ordered by expert, each expert's
    // slots contiguous) with a two-level prefix lookup: 32-expert groups (one expert per lane per
    // group) are summed first, then a warp scan inside the group. Replaces the linear
    // `expert_end_idx` accumulation from expert 0, which cost every pull warp a dependent
    // shuffle-add chain of up to kNumExpertsPerRank steps before its first pull.
    // Returns false when `token_idx` is past the last slot.
    CUTLASS_DEVICE bool locate_token(const uint32_t& token_idx, uint32_t& expert_idx, uint32_t& start_idx,
                                     uint32_t& end_idx, uint32_t& pool_block_offset) const {
        const uint32_t lane_idx = ptx::get_lane_idx();
        uint32_t tok_prefix = 0, blk_prefix = 0;
        // Fully unrolled so `stored_num_tokens_per_expert[gi]` keeps static indices (a dynamic
        // index would move the whole per-lane table to local memory). `token_idx` is warp-uniform,
        // so the early return is uniform.
        #pragma unroll
        for (uint32_t gi = 0; gi < kNumExpertsPerLane; ++ gi) {
            const bool group_valid = gi * 32u + lane_idx < kNumExpertsPerRank;
            const uint32_t count = group_valid ? stored_num_tokens_per_expert[gi] : 0u;
            const uint32_t group_tokens = __reduce_add_sync(0xffffffff, count);
            if (token_idx < tok_prefix + group_tokens) {
                const uint32_t local_idx = token_idx - tok_prefix;
                const uint32_t incl_tokens = math::warp_inclusive_sum(count, lane_idx);
                const uint32_t incl_blocks = math::warp_inclusive_sum(group_valid ? math::ceil_div(count, BLOCK_M) : 0u, lane_idx);
                // First lane whose inclusive token count exceeds `local_idx` (it has a non-zero count).
                const uint32_t owner = __popc(__ballot_sync(0xffffffff, incl_tokens <= local_idx));
                const uint32_t owner_count = ptx::exchange(count, owner);
                expert_idx = gi * 32u + owner;
                start_idx = tok_prefix + ptx::exchange(incl_tokens, owner) - owner_count;
                end_idx = start_idx + owner_count;
                pool_block_offset = blk_prefix + ptx::exchange(incl_blocks, owner) - math::ceil_div(owner_count, BLOCK_M);
                return true;
            }
            tok_prefix += group_tokens;
            blk_prefix += __reduce_add_sync(0xffffffff, group_valid ? math::ceil_div(count, BLOCK_M) : 0u);
        }
        return false;
    }

    CUTLASS_DEVICE uint32_t get_total_num_tokens() const { return num_total_recv_tokens; }

    CUTLASS_DEVICE void fetch_expert_recv_count() {
        const uint32_t lane_idx = ptx::get_lane_idx();
        uint32_t raw_tokens[kNumExpertsPerLane] = {};
        uint32_t num_m_blocks_arr[kEnableLPT ? kNumExpertsPerLane : 1u] = {};
        uint32_t lane_max_nb = 0u;
        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + lane_idx;
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                    if (static_cast<uint32_t>(value >> 32) != kNumRanks)
                        spin_backoff();
                } while (static_cast<uint32_t>(value >> 32) != kNumRanks);
            }
            raw_tokens[i] = static_cast<uint32_t>(value);
            stored_num_tokens_per_expert[i] = raw_tokens[i];
            if constexpr (kEnableLPT) {
                stored_expert_id[i] = expert_idx;
                num_m_blocks_arr[i] = math::ceil_div(raw_tokens[i], BLOCK_M);
                lane_max_nb = cute::max(lane_max_nb, num_m_blocks_arr[i]);
            }
        }
        __syncwarp();

        // Dynamic bucketed LPT expert ordering (sgl-project/DeepGEMM #162 ca17027 + #170 bb94f52):
        // order slots by descending `num_m_blocks` when multi-block skew is present (`max_m_blocks >= 3`).
        if constexpr (kEnableLPT) {
            const uint32_t max_m_blocks = __reduce_max_sync(0xffffffffu, lane_max_nb);
            if (max_m_blocks >= 3u) {
                const auto get_kth_set_bit = [](const uint32_t& mask, const uint32_t& k) {
                    uint32_t pos = 0;
                    #pragma unroll
                    for (uint32_t step = 16; step > 0; step /= 2)
                        pos += __popc(mask & ((1u << (pos + step)) - 1u)) <= k ? step : 0u;
                    return pos;
                };
                uint32_t src_lane[kNumExpertsPerLane] = {}, src_half[kNumExpertsPerLane] = {};
                uint32_t num_slotted = 0;
                for (uint32_t b = max_m_blocks, has_bucket = 1u; has_bucket; ) {
                    uint32_t lane_next = 0u;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                        const bool is_valid = i * 32u + lane_idx < kNumExpertsPerRank;
                        const uint32_t mask = __ballot_sync(0xffffffffu, is_valid and num_m_blocks_arr[i] == b);
                        const uint32_t num_in_mask = __popc(mask);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumExpertsPerLane; ++ j) {
                            const uint32_t slot = j * 32u + lane_idx;
                            if (slot >= num_slotted and slot < num_slotted + num_in_mask) {
                                src_lane[j] = get_kth_set_bit(mask, slot - num_slotted);
                                src_half[j] = i;
                            }
                        }
                        num_slotted += num_in_mask;
                        if (is_valid and num_m_blocks_arr[i] < b)
                            lane_next = cute::max(lane_next, num_m_blocks_arr[i] + 1u);
                    }
                    const uint32_t next = __reduce_max_sync(0xffffffffu, lane_next);
                    has_bucket = next > 0u;
                    b = next - 1u;
                }
                #pragma unroll
                for (uint32_t j = 0; j < kNumExpertsPerLane; ++ j) {
                    uint32_t num_tokens = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                        const uint32_t value = __shfl_sync(0xffffffffu, raw_tokens[i], src_lane[j]);
                        num_tokens = src_half[j] == i ? value : num_tokens;
                    }
                    if (j * 32u + lane_idx < kNumExpertsPerRank) {
                        stored_expert_id[j] = src_half[j] * 32u + src_lane[j];
                        stored_num_tokens_per_expert[j] = num_tokens;
                    }
                }
                __syncwarp();
            }
        }

        num_total_m_blocks = 0;
        uint32_t pool_offset_base = 0, lane_num_tokens = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t num_m_blocks = math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
            // Balance an expert's tokens across its blocks with one 16-row-aligned stride
            if constexpr (kCacheBlockM)
                stored_block_m[i] = balanced_block_m(stored_num_tokens_per_expert[i]);
            if constexpr (kSchedScanMode >= 3u) {
                const uint32_t incl = math::warp_inclusive_sum(num_m_blocks, lane_idx);
                if constexpr (kSchedScanMode == 3u)
                    stored_pool_offset_incl[i] = pool_offset_base + incl;
                else
                    sched_pool_offsets[i * 32 + lane_idx] = pool_offset_base + incl;
                pool_offset_base += ptx::exchange(incl, 31);
            }
            num_total_m_blocks += __reduce_add_sync(0xffffffff, num_m_blocks);
            lane_num_tokens += stored_num_tokens_per_expert[i];
        }
        __syncwarp();
        const uint32_t lane_token_sum = math::warp_inclusive_sum(lane_num_tokens, lane_idx);
        num_total_recv_tokens = ptx::exchange(lane_token_sum, 31);
        __syncwarp();

        const uint32_t num_total_l1_tasks = num_total_m_blocks * kNumL1Clusters;
        const uint32_t num_total_l1_waves = math::ceil_div(num_total_l1_tasks, kNumSMs / 2);
        const uint32_t min_l1_warmup_waves = get_num_l1_warmup_waves(
            num_total_m_blocks, kNumSMs / 2, kNumL1Clusters, kNumL2Clusters, static_cast<int>(kSwizzleGroupM));
        // Issue every L1 task before the first L2 task when little L1 work is left after the warmup waves
        // (sgl-project/DeepGEMM #157 ba39c5f + #179 6697ec1): at most 1 extra L1 wave, or up to 4 with decode
        // tiles (BLOCK_M <= 64), provided every pool block has its own ring slot.
        constexpr uint32_t kMaxDecodeL1FirstExtraWaves = 4;
        constexpr uint32_t kMaxL1FirstExtraWaves = BLOCK_M <= 64 ? kMaxDecodeL1FirstExtraWaves : 1;
        // #157 L1-first cap also regresses fp8xfp4 decode; keep the baseline interleaved schedule.
        const bool is_l1_first = false;
        num_sched_l1_waves = is_l1_first ? num_total_l1_waves : cute::min(min_l1_warmup_waves, num_total_l1_waves);
        // Past the L1-first cap, still advance a short resident L1 tail while leaving a wave for L1/L2 overlap
        if (not is_l1_first and num_total_m_blocks <= kNumRingBlocks and num_total_l1_waves > 1 and
                num_total_l1_waves <= min_l1_warmup_waves + kNumScheduleStages)
            num_sched_l1_waves = cute::max(num_sched_l1_waves, cute::min(kNumScheduleStages + 1, num_total_l1_waves - 1));
    }

    template <uint32_t kNumClusters>
    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,
                                           const uint32_t& linear_m_block,
                                           const uint32_t& local_n_cluster_idx,
                                           const uint32_t& domain_idx,
                                           const uint32_t& shape_n,
                                           const uint32_t& shape_k,
                                           uint32_t* out_chunk_end_block = nullptr) const {
        constexpr uint32_t kNumLocalClusters = kNumClusters / kNumLocalityDomains;
        const uint32_t lane_idx = ptx::get_lane_idx();
        const uint32_t base_n_cluster = domain_idx * kNumLocalClusters + local_n_cluster_idx;

