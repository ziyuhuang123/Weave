// ---------------------------------------------------------------------------
// Adapted from deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
//         deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh, MIT License,
// with optimizations absorbed from sgl-project/DeepGEMM (MIT License):
//   - commit 398a2ac (#145): acquire-load task-info slot reads (drop CTA fence)
//   - commit ba39c5f (#157) + 6697ec1 (#179): late shared L2 for BLOCK_M >= 192.  The L1-first
//     wave cap is disabled (is_l1_first = false): it regressed fp8xfp4 decode vs 09e7d8e.
//   - commit ca17027 (#162) + bb94f52 (#170): N-outer L2 weight swizzle (kSwizzleGroupM = 4).
//     Bucketed LPT expert ordering is disabled (kEnableLPT = false): its per-launch bucket
//     sort dominated short decode kernels.  A/B showed the swizzle itself is harmless.
// Copied by tools/import_upstream_v2.py --profile fp8; include root rewritten to
// <deep_gemm/v2_inference/...> so this kernel compiles in isolation from v1/v2.
// ---------------------------------------------------------------------------
#pragma once

#include <algorithm>
#include <limits>

#include <cutlass/arch/barrier.h>
#include <deep_gemm/v2_inference/common/cute_tie.cuh>
#include <deep_gemm/v2_inference/common/math.cuh>
#include <deep_gemm/v2_inference/common/types.cuh>
#include <deep_gemm/v2_inference/common/exception.cuh>
#include <deep_gemm/v2_inference/layout/mega_moe_inference.cuh>
#include <deep_gemm/v2_inference/ptx/ld_st.cuh>
#include <deep_gemm/v2_inference/ptx/utils.cuh>

namespace deep_gemm::mega_moe::inference {

// Get minimal L1 warmup waves to ensure no L1 -> L2 deadlock
// constexpr func, no runtime overhead in kernel
CUTLASS_HOST_DEVICE constexpr
int get_num_l1_warmup_waves(
    const int& num_total_m_blocks,
    const int& num_clusters,
    const int& num_l1_n_clusters,
    const int& num_l2_n_clusters,
    const int& max_group_m = 4) {
    // The first L2 wave may touch multiple M blocks (plus up to `max_group_m - 1` swizzled peers in
    // the last expert M-group); all their L1 N tasks must be issued first.
    const int num_first_l2_wave_m_blocks =
        math::constexpr_ceil_div(num_clusters, num_l2_n_clusters) + (max_group_m - 1);
    const int num_l1_warmup_clusters_for_first_l2_wave = math::constexpr_ceil_div(
        num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);

    // When each M block has more L1 tasks than L2 tasks, the interleaved schedule
    // leaves `(num_l1_pair_n_blocks - num_l2_pair_n_blocks)` extra L1 tasks behind
    // per M block. To avoid deadlock, no L2 task for an M block (or its `max_group_m`
    // swizzled chunk) should be scheduled before those L1 tasks have been issued.
    const int num_interleave_cluster_diff_per_m_block =
        num_l1_n_clusters > num_l2_n_clusters ? num_l1_n_clusters - num_l2_n_clusters : 0;
    const int trailing_m_blocks = num_total_m_blocks > 0 ? num_total_m_blocks - 1 : 0;
    const int num_warmup_waves_for_interleave_schedule = math::constexpr_ceil_div(
        max_group_m * num_l1_n_clusters + trailing_m_blocks * num_interleave_cluster_diff_per_m_block,
        num_clusters) + 1;

    // TODO: may delay combine NVLink
    return cute::max(num_l1_warmup_clusters_for_first_l2_wave, num_warmup_waves_for_interleave_schedule);
}

// Host-side ring capacity helper for the MegaMoE schedule.
CUTLASS_HOST_DEVICE constexpr int get_num_max_live_pool_blocks(
    const int& num_total_m_blocks,
    const int& num_sms,
    const int& hidden,
    const int& intermediate_hidden) {
    constexpr int kMegaMoEBlockN = 128;
    constexpr int kNumCTAsPerCluster = 2;
    constexpr int kMaxSwizzleGroupM = 4;

    DG_UNIFIED_ASSERT(intermediate_hidden > 0 and intermediate_hidden <= std::numeric_limits<int>::max() / 2);
    DG_UNIFIED_ASSERT((intermediate_hidden * 2) % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    DG_UNIFIED_ASSERT(hidden > 0);
    DG_UNIFIED_ASSERT(hidden % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    const int num_clusters = num_sms / kNumCTAsPerCluster;
    const int num_l1_n_clusters = intermediate_hidden * 2 / (kNumCTAsPerCluster * kMegaMoEBlockN);
    const int num_l2_n_clusters = hidden / (kNumCTAsPerCluster * kMegaMoEBlockN);
    // Leave room for ceil-div rounding in the task and warmup-wave arithmetic.
    DG_UNIFIED_ASSERT(num_total_m_blocks > 0 and num_clusters > 0);
    DG_UNIFIED_ASSERT(std::max(num_total_m_blocks, num_clusters) <=
                      (std::numeric_limits<int>::max() - num_clusters) / std::max(num_l1_n_clusters, num_l2_n_clusters));
    const int num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
    const int num_l1_waves = math::constexpr_ceil_div(num_l1_clusters, num_clusters);
    const int num_min_l1_warmup_waves = get_num_l1_warmup_waves(
        num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters, kMaxSwizzleGroupM);
    const int num_l1_warmup_waves = cute::min(num_min_l1_warmup_waves, num_l1_waves);
    const int num_l1_warmup_clusters = cute::min(num_l1_warmup_waves * num_clusters, num_l1_clusters);
    const int num_live_blocks_after_warmup = math::constexpr_ceil_div(num_l1_warmup_clusters, num_l1_n_clusters);

    // Conservative closed-form bound for the L2/L1 alternating tail. If L1 advances faster in
    // M-block space (B1 < B2), live blocks can grow by about total_m_blocks * (B2 - B1) / B2.
    // Add one global-wave margin plus `kMaxSwizzleGroupM - 1` for intra-expert N-outer swizzling.
    const int frontier_growth = num_l2_n_clusters > num_l1_n_clusters ?
        math::constexpr_ceil_div(
            num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters) : 0;
    const int wave_margin = math::constexpr_ceil_div(
        num_clusters, cute::min(num_l1_n_clusters, num_l2_n_clusters)) + (kMaxSwizzleGroupM - 1);
    return cute::min(num_total_m_blocks, num_live_blocks_after_warmup + frontier_growth + wave_margin);
}

// Computation phase for the current block
enum class BlockPhase : uint32_t {
    None = 0,
    Linear1 = 1,
    Linear2 = 2,
    SharedLinear1 = 3,
    SharedLinear2 = 4
};

template <bool kHasSharedExperts>
struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t local_expert_idx;
    uint16_t m_block_idx;
    uint16_t num_m_blocks;
    uint32_t n_cluster_idx;
    uint32_t pool_block_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;

    CUTLASS_HOST_DEVICE
    TaskInfo(): TaskInfo(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0, 0) {}

    CUTLASS_HOST_DEVICE
    TaskInfo(const BlockPhase& block_phase,
             const uint32_t& local_expert_idx,
             const uint32_t& m_block_idx,
             const uint32_t& pair_n_block_idx,
             const uint32_t& pool_block_idx,
             const uint32_t& valid_m,
             const uint32_t& shape_n,
             const uint32_t& shape_k,
             const uint32_t& num_m_blocks = 1):
        block_phase(block_phase),
        local_expert_idx(local_expert_idx),
        m_block_idx(static_cast<uint16_t>(m_block_idx)),
        num_m_blocks(static_cast<uint16_t>(num_m_blocks)),
        n_cluster_idx(pair_n_block_idx),
        pool_block_idx(pool_block_idx),
        valid_m(valid_m), shape_n(shape_n), shape_k(shape_k) {}

    CUTLASS_DEVICE
    uint32_t is_valid() const {
        return (block_phase != BlockPhase::None);
    }

    CUTLASS_DEVICE
    uint32_t get_umma_aligned_valid_m() const {
        return math::align(valid_m, 16u);
    }

    CUTLASS_DEVICE uint32_t is_shared() const {
        return kHasSharedExperts ? (block_phase > BlockPhase::Linear2) : false;
    }
};

DG_STATIC_ASSERT(sizeof(mega_moe::inference::TaskInfo<true>) == sizeof(mega_moe::inference::TaskInfo<false>), "Invalid layout");

#if defined(__CUDACC__) or defined(__CLION_IDE__)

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

        task_info_t result(block_phase, 0, 0, base_n_cluster, linear_m_block, 0, shape_n, shape_k, 1);
        uint32_t chunk_end_block = linear_m_block + 1u;
        // Pool block offsets are non-decreasing in slot order and an empty expert (num_m_blocks == 0)
        // never owns a block, so the owner is unique and every later slot starts strictly above it:
        // the scan may stop there (mode 1). Mode 2 repeats the full scan to price scheduler work.
        // Modes 3/4 read the offset cached at fetch time instead of re-running the warp prefix sum.
        constexpr uint32_t kNumScanReps = kSchedScanMode == 2u ? 2u : 1u;
        constexpr bool kScanEarlyExit = kSchedScanMode == 1u;
        constexpr bool kScanCachedOffset = kSchedScanMode >= 3u;
        #pragma unroll
        for (uint32_t rep = 0; rep < kNumScanReps; ++ rep) {
        uint32_t block_offset = 0;
        bool scan_found = false;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            // Reduce whether task falls in this (optionally LPT-sorted) expert slot
            const uint32_t slot_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            uint32_t inclusive_num_m_blocks = 0;
            if constexpr (not kScanCachedOffset)
                inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_pool_block_offset = kScanCachedOffset ?
                (kSchedScanMode == 3u ? stored_pool_offset_incl[i] : sched_pool_offsets[i * 32 + lane_idx]) - num_m_blocks :
                block_offset + inclusive_num_m_blocks - num_m_blocks;
            const bool is_owner = slot_idx < kNumExpertsPerRank and
                linear_m_block >= lane_pool_block_offset and linear_m_block < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            // Exchange expert info (with locality-domain-preserving N-outer swizzle across up to `kSwizzleGroupM` M-blocks)
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                uint32_t owner_m_block_idx = linear_m_block - lane_pool_block_offset;
                uint32_t owner_n_cluster_idx = base_n_cluster;
                uint32_t owner_pool_block_idx = linear_m_block;
                uint32_t owner_chunk_end = linear_m_block + 1u;
                if constexpr (kSwizzleGroupM > 1u) {
                    constexpr uint32_t kGroupM = kSwizzleGroupM;
                    const uint32_t chunk_m_start = (owner_m_block_idx / kGroupM) * kGroupM;
                    const uint32_t chunk_m_size = is_owner ? cute::min(kGroupM, num_m_blocks - chunk_m_start) : 1u;
                    const uint32_t m_in_chunk = owner_m_block_idx - chunk_m_start;
                    const uint32_t task_in_chunk = m_in_chunk * kNumLocalClusters + local_n_cluster_idx;
                    owner_n_cluster_idx = domain_idx * kNumLocalClusters + (task_in_chunk / chunk_m_size);
                    owner_m_block_idx = chunk_m_start + (task_in_chunk % chunk_m_size);
                    owner_pool_block_idx = lane_pool_block_offset + owner_m_block_idx;
                    owner_chunk_end = lane_pool_block_offset + chunk_m_start + chunk_m_size;
                }
                const uint32_t block_m = slot_block_m(i, num_tokens);
                const uint32_t owner_valid_m = is_owner ? cute::min(num_tokens - owner_m_block_idx * block_m, block_m) : 0u;
                uint32_t phys_expert = slot_idx;
                if constexpr (kEnableLPT)
                    phys_expert = stored_expert_id[i];
                result.local_expert_idx = ptx::exchange(phys_expert, owner_lane_idx);
                result.m_block_idx = static_cast<uint16_t>(ptx::exchange(owner_m_block_idx, owner_lane_idx));
                result.num_m_blocks = static_cast<uint16_t>(ptx::exchange(num_m_blocks, owner_lane_idx));
                result.n_cluster_idx = ptx::exchange(owner_n_cluster_idx, owner_lane_idx);
                result.pool_block_idx = ptx::exchange(owner_pool_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
                chunk_end_block = ptx::exchange(owner_chunk_end, owner_lane_idx);
                if constexpr (kScanEarlyExit)
                    scan_found = true;
            }
            if constexpr (kScanEarlyExit) {
                if (scan_found) break;
            }
            if constexpr (not kScanCachedOffset)
                block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
        if constexpr (kScanEarlyExit) {
            if (scan_found) break;
        }
        }
        if (out_chunk_end_block != nullptr)
            *out_chunk_end_block = chunk_end_block;
        return result;
    }

    static CUTLASS_DEVICE uint32_t get_next_local_task_idx(const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx) {
        uint32_t result = 0;
        const auto [is_leader, leader_lane_idx] = cute::elect_one_leader_sync();
        if (is_leader)
            result = ptx::atomic_add(task_count_ptr + locality_domain_idx, 1u);
        return ptx::exchange(result, leader_lane_idx);
    }

    template <uint32_t kNumClusters>
    static CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx, const uint32_t& num_m_blocks,
                                                 uint32_t& m_block_idx, uint32_t& local_n_cluster_idx, uint32_t& domain_idx) {
        constexpr uint32_t kNumLocalClusters = kNumClusters / kNumLocalityDomains;
        const uint32_t task_idx = get_next_local_task_idx(task_count_ptr, locality_domain_idx);
        if (task_idx >= num_m_blocks * kNumLocalClusters)
            return false;
        m_block_idx = task_idx / kNumLocalClusters;
        local_n_cluster_idx = task_idx % kNumLocalClusters;
        domain_idx = locality_domain_idx;
        return true;
    }

    template <uint32_t kNumClusters>
    CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* task_count_ptr, const uint32_t& num_m_blocks,
                                          uint32_t& m_block_idx, uint32_t& local_n_cluster_idx, uint32_t& domain_idx) const {
        if (get_next_task_idx<kNumClusters>(task_count_ptr, sm_locality_domain_idx, num_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))
            return true;
        return kNumLocalityDomains > 1 and num_m_blocks * kNumClusters >= kNumMinStealWaves * (kNumSMs / 2) and
               get_next_task_idx<kNumClusters>(task_count_ptr, sm_locality_domain_idx ^ 1, num_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx);
    }

    CUTLASS_DEVICE task_info_t get_next_task() {
        uint32_t m_block_idx, local_n_cluster_idx, domain_idx;
        while (true) {
            if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                // One local L1 task per scheduler; globally this is one CTA-pair wave.
                -- num_sched_l1_waves;

                // No more L1 tasks
                if (not get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), num_total_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx)) {
                    num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }

                // Create task
                return create_task<kNumL1Clusters>(BlockPhase::Linear1, m_block_idx, local_n_cluster_idx, domain_idx, L1_SHAPE_N, L1_SHAPE_K);
            } else {
                if (not get_next_task_idx<kNumL2Clusters>(workspace.get_l2_task_count_ptr(), num_total_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))
                    break;

                // The next task should be L1
                if (num_sched_l1_waves != kNumSchedL1WavesDone)
                    num_sched_l1_waves = 1;

                // Create task
                uint32_t chunk_end_block = 0;
                auto task_info = create_task<kNumL2Clusters>(
                    BlockPhase::Linear2, m_block_idx, local_n_cluster_idx, domain_idx, L2_SHAPE_N, L2_SHAPE_K, &chunk_end_block);

                // Wait until all required L1 tasks are fetched from all scheduling queues
                const auto num_required_l1_tasks = chunk_end_block * (kNumL1Clusters / kNumLocalityDomains);
                #pragma unroll
                for (uint32_t i = 0; i < kNumLocalityDomains; ++ i)
                    while (ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i) < num_required_l1_tasks)
                        spin_backoff();
                return task_info;
            }
        }
        return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
    }

    CUTLASS_DEVICE void publish_task(const task_info_t& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            task_info_full_barriers[sched_stage_idx].arrive_and_expect_tx(sizeof(task_info_t), lane_idx);
            ptx::st_async_cluster(
                task_infos + sched_stage_idx, task_info,
                lane_idx, task_info_full_barriers[sched_stage_idx]
            );
        }
        __syncwarp();
        advance_sched_pipeline();
    }

    template <BlockPhase kBlockPhase, uint32_t kShapeN, uint32_t kShapeK>
    CUTLASS_DEVICE void shared_mainloop(const uint32_t& num_tokens, const uint32_t& lane_idx, const uint32_t* task_count_ptr) {
        constexpr uint32_t kNumNClusters = kShapeN / BLOCK_N / 2;
        constexpr uint32_t kNumLocalNClusters = kNumNClusters / kNumLocalityDomains;
        DG_STATIC_ASSERT(kNumNClusters % kNumLocalityDomains == 0, "Each domain must take whole clusters");
        const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
        uint32_t m_block_idx, local_n_cluster_idx, domain_idx;
        while (true) {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);

            // Use dynamic scheduling to reduce tailing across shared L1/L2 tile shapes.
            if (not get_next_task_idx<kNumNClusters>(task_count_ptr, num_m_blocks, m_block_idx, local_n_cluster_idx, domain_idx))
                break;
            const uint32_t n_cluster_idx = domain_idx * kNumLocalNClusters + local_n_cluster_idx;
            const uint32_t valid_m = cute::min(num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
            publish_task(task_info_t(kBlockPhase, 0, m_block_idx, n_cluster_idx, m_block_idx, valid_m, kShapeN, kShapeK, num_m_blocks), lane_idx);
        }
    }

    CUTLASS_DEVICE void mainloop(const uint32_t& num_tokens, const uint8_t* sm_locality_domains) {
        const auto lane_idx = ptx::get_lane_idx();
        sm_locality_domain_idx = kNumLocalityDomains == 1 ? 0u : sm_locality_domains[ptx::get_sm_idx()];

        // Shared L2 tasks go before the routed tasks if one wave fits the dispatch gap and `BLOCK_M < 192`.
        // With 192- and 240-row tiles they go at the tail (sgl-project/DeepGEMM #157, commit ba39c5f).
        constexpr uint32_t kNumSharedL2Clusters = SHARED_L2_SHAPE_N / BLOCK_N / 2;
        constexpr bool kIsSharedL2EarlyTile = BLOCK_M < 192;
        const bool is_shared_l2_early = kIsSharedL2EarlyTile and
            math::ceil_div(num_tokens, BLOCK_M) * kNumSharedL2Clusters <= kNumSMs / 2;
        if constexpr (kHasShared) {
            // Shared expert L1 tasks do not depend on dispatch.
            shared_mainloop<BlockPhase::SharedLinear1, SHARED_L1_SHAPE_N, SHARED_L1_SHAPE_K>(
                num_tokens, lane_idx, workspace.get_shared_l1_task_count_ptr());
            if (is_shared_l2_early)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Wait dispatch's results
        fetch_expert_recv_count();

        // Generate routed tasks. Keep the original wait -> claim -> publish ordering:
        // `get_next_task()` advances global task counters and must not run before the
        // schedule slot is released by consumers.
        task_info_t task_info;
        do {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            task_info = get_next_task();
            if (task_info.is_valid()) publish_task(task_info, lane_idx);
        } while (task_info.is_valid());

        if constexpr (kHasShared) {
            if (not is_shared_l2_early)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Sentinel.
        publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
        task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
    }
};

#endif

} // namespace deep_gemm::mega_moe::inference
