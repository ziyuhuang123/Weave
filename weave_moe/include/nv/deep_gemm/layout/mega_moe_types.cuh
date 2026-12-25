#pragma once

#include <cute/numeric/math.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/scheduler/weave_policy_runtime.cuh>

namespace deep_gemm::layout {

static constexpr int kNumCandidateBlockMs = 10;
// BM=80/96 unlock 8-stage asymmetric SM103 pipelines; BM=240 fits 24/8 @ 6 stages;
// BM=256 is legal with the fractional 1.75-stage or single-stage TMEM pipeline.
static constexpr int kCandidateBlockM[kNumCandidateBlockMs] = {8, 16, 32, 64, 80, 96, 128, 192, 240, 256};
static constexpr int kMaxCandidateBlockM = 256;
static constexpr int kMinCandidateBlockM = 8;
// Upstream ring alignment: lcm(8,16,32,64,80,96,128,192,240) = 1920.  Keeping the
// symmetric ring at the reference size matters: the alignment multiplies into
// kNumMaxTokensPerRank and therefore into the ring (38400 rows at EP4/S=256
// instead of 122880), and a 3.2x larger ring loses the reference producer's L2
// reuse.  BLOCK_M=256 is the only candidate that does not divide 1920, so a
// forced 256 bumps the alignment to lcm(1920, 256) = 3840 at buffer creation.
static constexpr int kLCMCandidateBlockM = 1920;
static constexpr int kWeaveMinCombineSyncChunk = 16;

// Pool capacity for shared expert token pool: worst-case total tokens + per-expert BLOCK_M alignment padding, among all possible BLOCK_M
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_num_max_pool_tokens(T num_ranks, T num_max_tokens_per_rank, T num_topk,
                                                        T num_experts_per_rank) {
    const auto num_max_recv_tokens = num_ranks * num_max_tokens_per_rank;
    const auto num_max_experts_per_token = math::constexpr_min(num_topk, num_experts_per_rank);
    return math::constexpr_align(
        num_max_recv_tokens * num_max_experts_per_token + num_experts_per_rank * (static_cast<T>(kMaxCandidateBlockM) - 1),
        static_cast<T>(kLCMCandidateBlockM));
}

// SF pool capacity: all experts share a contiguous SF region, sized by pool blocks x SF_BLOCK_M
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_num_sf_ring_tokens(T num_ring_tokens, T block_m) {
    return (num_ring_tokens / block_m) * math::constexpr_align(block_m, static_cast<T>(128));
}

// Shared L2 input SF capacity: worst-case aligned SF pages over all candidate BLOCK_M.
template <typename T>
CUTLASS_HOST_DEVICE constexpr T get_num_max_shared_sf_tokens(const T& num_max_tokens_per_rank) {
    return math::constexpr_ceil_div<T>(num_max_tokens_per_rank, kMinCandidateBlockM) * 128;
}

// Per-token source metadata for combine write-back
struct TokenSrcMetadata {
    uint32_t rank_idx;
    uint32_t token_idx;
    uint32_t topk_idx;
};

struct Workspace {
    void* base;
    uint32_t num_ranks, num_experts;
    uint32_t num_experts_per_rank;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_max_recv_tokens_per_expert;

    // Ring-buffer capacity used by reusable token/data buffers
    uint32_t num_ring_tokens;
    uint32_t num_ring_blocks;
    uint32_t num_shared_l2_pool_blocks;

    // Full-pool span used by non-ring token metadata
    uint32_t num_max_pool_tokens;

    // Isolated D1 fine-grained group metadata capacities (unconditional layout)
    uint32_t num_max_d1_m_blocks;
    uint32_t num_max_d1_groups_per_expert;
    uint32_t num_d1_bitmap_words_per_expert;

    // Keep grid/NVLink/schedule counters separated from expert counters.
    // NVIDIA L2 cache lines are 128B, and these counters are hot atomics.
    static constexpr uint64_t kNumBarrierSignalBytes = 128;
    static constexpr uint64_t kNumD1SignalBytes = 256;
    // Upstream per-peer combine readiness, on its own lines right after the
    // barrier line: [0, R) `combine_ready_grid_idx[peer]` (== own grid index + 1
    // once `peer` finished its L2 rows into this rank) and [R, 2R)
    // `peer_grid_idx[peer]` (the peer's grid index + 1, pushed in dispatch).
    // Grid indices are unique per launch, so neither array is ever reset.
    static constexpr uint32_t kNumMaxCombineReadyRanks = 16;
    static constexpr uint64_t kNumCombineReadyBytes = 2ull * kNumMaxCombineReadyRanks * sizeof(uint64_t);

    Workspace() = default;

    CUTLASS_HOST_DEVICE
    Workspace(void* base,
              const uint32_t& num_ranks,
              const uint32_t& num_experts,
              const uint32_t& num_max_tokens_per_rank,
              const uint32_t& num_topk,
              const uint32_t& num_ring_tokens):
        base(base),
        num_ranks(num_ranks), num_experts(num_experts),
        num_max_tokens_per_rank(num_max_tokens_per_rank),
        num_ring_tokens(num_ring_tokens) {
        num_experts_per_rank = num_experts / num_ranks;
        // These capacities stay 32-bit fields; refuse a scale that would wrap
        // them instead of silently allocating a too-small workspace.
        DG_UNIFIED_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank <= 0xffffffffull);
        DG_UNIFIED_ASSERT(get_num_max_pool_tokens<uint64_t>(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank) <= 0xffffffffull);
        num_max_recv_tokens_per_expert = num_ranks * num_max_tokens_per_rank;
        num_max_pool_tokens = get_num_max_pool_tokens(num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
        num_ring_blocks = num_ring_tokens / kMinCandidateBlockM;
        num_shared_l2_pool_blocks = math::ceil_div<uint32_t>(num_max_tokens_per_rank, kMinCandidateBlockM);
        num_max_d1_m_blocks = num_max_pool_tokens / kMinCandidateBlockM;
        num_max_d1_groups_per_expert = math::ceil_div<uint32_t>(num_max_recv_tokens_per_expert, kMinCandidateBlockM);
        num_d1_bitmap_words_per_expert = math::ceil_div<uint32_t>(num_max_d1_groups_per_expert, 64u);
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_d1_base_offset() const {
        uint64_t num_bytes = 0;

        // Barrier and in-kernel task scheduling counters
        num_bytes += kNumBarrierSignalBytes;

        // Per-peer combine readiness / peer grid indices
        num_bytes += kNumCombineReadyBytes;

        // Expert send/recv count
        num_bytes += static_cast<uint64_t>(num_experts) * sizeof(uint64_t) * 2;

        // Expert recv count sum
        num_bytes += static_cast<uint64_t>(num_experts_per_rank) * sizeof(uint64_t);

        // L1/L2 full/empty ring counts
        num_bytes += static_cast<uint64_t>(num_ring_blocks) * sizeof(uint32_t) * 4;

        // Shared L2 full block count
        num_bytes += static_cast<uint64_t>(num_shared_l2_pool_blocks) * sizeof(uint32_t);

        // Dispatch pulling source token-topk
        num_bytes += static_cast<uint64_t>(num_experts_per_rank) * num_ranks * num_max_recv_tokens_per_expert * sizeof(int);

        // Combine push source indices (full)
        num_bytes += static_cast<uint64_t>(num_max_pool_tokens) * sizeof(TokenSrcMetadata);

        // Align D1 control region to a dedicated 128B L2 cache line
        return math::align<uint64_t>(num_bytes, 128);
    }

    CUTLASS_HOST_DEVICE
    uint64_t get_num_bytes() const {
        uint64_t num_bytes = get_d1_base_offset();

        // Dedicated D1 signal cache lines (2 x 128B)
        num_bytes += kNumD1SignalBytes;

        // Per-local-expert flat slot allocator + per-group metadata/pull counts (8B aligned)
        const uint64_t aligned_experts = math::align<uint64_t>(num_experts_per_rank, 2);
        const uint64_t aligned_group_counts = math::align<uint64_t>(
            static_cast<uint64_t>(num_experts_per_rank) * num_max_d1_groups_per_expert, 2);
        num_bytes += aligned_experts * sizeof(uint32_t);
        num_bytes += aligned_group_counts * sizeof(uint32_t) * 2;

        // Per-local-expert group ready bitmap
        num_bytes += static_cast<uint64_t>(num_experts_per_rank) * num_d1_bitmap_words_per_expert * sizeof(uint64_t);

        // Metadata-ready group queue (+32 zero-padded sentinel tail for warp-wide coalesced scan)
        num_bytes += (static_cast<uint64_t>(num_max_d1_m_blocks) + 32ull) * sizeof(uint64_t);

        // Data-ready (expert, m_block) schedule table
        num_bytes += static_cast<uint64_t>(num_max_d1_m_blocks) * sizeof(uint64_t);
        // Keep DeepGEMM offsets unchanged and append the Weave CTA-0 header.
        num_bytes = math::align<uint64_t>(num_bytes, 128);
        num_bytes += kWeaveControlBytes;
        return num_bytes;
    }

    CUTLASS_HOST_DEVICE
    void* get_end_ptr() const {
        return math::advance_ptr(base, get_num_bytes());
    }

    static constexpr uint64_t kWeaveControlBytes =
        (static_cast<uint64_t>(sizeof(weave::PolicyControl)) + 127ull) & ~127ull;

    CUTLASS_DEVICE
    weave::PolicyControl* get_weave_policy_control_ptr() const {
        return reinterpret_cast<weave::PolicyControl*>(
            math::advance_ptr<uint8_t>(base, get_num_bytes() - kWeaveControlBytes));
    }

    // Grid sync counters: `kNumBarrierSignalBytes` layout
    // [ 0..15]: 4 x `uint32_t` grid sync counters
    // [16..20]: `uint32_t` NVLink barrier counter
    // [20..27]: 2 x `int` NVLink barrier signals (phase 0 and 1)
    // [28..31]: `uint32_t` L1 schedule task counter
    // [32..35]: `uint32_t` L2 schedule task counter
    // [36..39]: `uint32_t` shared L1 schedule task counter
    // [40..43]: `uint32_t` shared L2 schedule task counter
    // [44..127]: padding to isolate hot expert counters from barrier/schedule counters
    static constexpr uint32_t kNumMaxGridSyncCounters = 4;

    template <uint32_t kIndex = 0>
    CUTLASS_DEVICE
    uint32_t* get_grid_sync_count_ptr() const {
        DG_STATIC_ASSERT(kIndex < kNumMaxGridSyncCounters, "Grid sync index out of bounds");
        return static_cast<uint32_t*>(base) + kIndex;
    }

    CUTLASS_DEVICE
    uint32_t* get_nvl_barrier_counter_ptr() const {
        return static_cast<uint32_t*>(base) + kNumMaxGridSyncCounters;
    }

    CUTLASS_DEVICE
    int* get_nvl_barrier_signal_ptr(const uint32_t& phase) const {
        // NOTES: the signal is signed, as we may minus
        return math::advance_ptr<int>(base, (kNumMaxGridSyncCounters + 1) * sizeof(uint32_t) + phase * sizeof(int));
    }

    // Domain 0 keeps the historical offsets. Domain 1 lives in otherwise
    // unused padding of the 128B barrier line, so the two per-die queues stay
    // adjacent but never alias the D2/D4 control words at [44..51].
    CUTLASS_DEVICE
    uint32_t* get_l1_task_count_ptr(const uint32_t& locality_domain_idx = 0) const {
        DG_STATIC_ASSERT(sizeof(uint32_t) == 4, "Invalid word size");
        return math::advance_ptr<uint32_t>(base, 28u + 24u * locality_domain_idx);
    }

    CUTLASS_DEVICE
    uint32_t* get_l2_task_count_ptr(const uint32_t& locality_domain_idx = 0) const {
        return math::advance_ptr<uint32_t>(base, 32u + 24u * locality_domain_idx);
    }

    CUTLASS_DEVICE
    uint32_t* get_shared_l1_task_count_ptr(const uint32_t& locality_domain_idx = 0) const {
        return math::advance_ptr<uint32_t>(base, 36u + 24u * locality_domain_idx);
    }

    CUTLASS_DEVICE
    uint32_t* get_shared_l2_task_count_ptr(const uint32_t& locality_domain_idx = 0) const {
        return math::advance_ptr<uint32_t>(base, 40u + 24u * locality_domain_idx);
    }

    // Axis 2 (D2): active dispatch pull warp counter at [44..47]
    CUTLASS_DEVICE
    uint32_t* get_d2_pull_warp_count_ptr() const {
        return math::advance_ptr<uint32_t>(base, 44u);
    }

    // Axis 4 (D4): ready-queue write counter at [48..51] & upper half of l1_full_count
    CUTLASS_DEVICE
    uint32_t* get_d4_ready_write_count_ptr() const {
        return math::advance_ptr<uint32_t>(base, 48u);
    }

    CUTLASS_DEVICE
    uint32_t* get_d4_ready_queue_ptr(const uint32_t& slot_idx = 0) const {
        return get_l1_full_count_ptr((num_ring_blocks / 2u) + slot_idx);
    }

    CUTLASS_DEVICE
    uint64_t* get_combine_ready_grid_idx_ptr(const uint32_t& peer_rank_idx = 0) const {
        return math::advance_ptr<uint64_t>(base, kNumBarrierSignalBytes) + peer_rank_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_peer_grid_idx_ptr(const uint32_t& peer_rank_idx = 0) const {
        return math::advance_ptr<uint64_t>(base, kNumBarrierSignalBytes) + kNumMaxCombineReadyRanks + peer_rank_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_expert_send_count_ptr(const uint32_t& expert_idx = 0) const {
        return math::advance_ptr<uint64_t>(base, kNumBarrierSignalBytes + kNumCombineReadyBytes) + expert_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_expert_recv_count_ptr(
        const uint32_t& rank_idx = 0, const uint32_t& expert_idx = 0) const {
        return get_expert_send_count_ptr(num_experts) +
            static_cast<uint64_t>(rank_idx) * num_experts_per_rank + expert_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_expert_recv_count_sum_ptr(const uint32_t& expert_idx = 0) const {
        return get_expert_send_count_ptr(num_experts * 2) + expert_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_l1_full_count_ptr(const uint32_t& ring_block_idx = 0) const {
        const auto base = get_expert_recv_count_sum_ptr(num_experts_per_rank);
        return reinterpret_cast<uint32_t*>(base) + ring_block_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_l1_empty_count_ptr(const uint32_t& ring_block_idx = 0) const {
        const auto base = get_l1_full_count_ptr(num_ring_blocks);
        return reinterpret_cast<uint32_t*>(base) + ring_block_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_l2_full_count_ptr(const uint32_t& ring_block_idx = 0) const {
        const auto base = get_l1_empty_count_ptr(num_ring_blocks);
        return reinterpret_cast<uint32_t*>(base) + ring_block_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_l2_empty_count_ptr(const uint32_t& ring_block_idx = 0) const {
        const auto base = get_l2_full_count_ptr(num_ring_blocks);
        return reinterpret_cast<uint32_t*>(base) + ring_block_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_shared_l2_full_count_ptr(const uint32_t& block_idx = 0) const {
        const auto base = get_l2_empty_count_ptr(num_ring_blocks);
        return reinterpret_cast<uint32_t*>(base) + block_idx;
    }

    // For dispatch pulling
    // NOTES: the (expert, src_rank) slice is `num_ranks * num_max_tokens_per_rank`
    // wide on purpose: D5 (`WEAVE_DEDUP_MODE=1`) and the SM90 dedup scatter reuse
    // the tail `[num_max_tokens_per_rank, num_ranks * num_max_tokens_per_rank)`
    // as their dedup workspace, so the factor cannot be dropped.  The element
    // index reaches `E_local * R^2 * S_max` and must be computed in 64 bits.
    CUTLASS_DEVICE
    uint32_t* get_src_token_topk_idx_ptr(
        const uint32_t& expert_idx = 0, const uint32_t& rank_idx = 0, const uint32_t& token_idx = 0) const {
        const auto base = get_shared_l2_full_count_ptr(num_shared_l2_pool_blocks);
        return reinterpret_cast<uint32_t*>(base) +
            static_cast<uint64_t>(expert_idx) * num_ranks * num_max_recv_tokens_per_expert +
            static_cast<uint64_t>(rank_idx) * num_max_recv_tokens_per_expert + token_idx;
    }

    // For combine usages (full)
    CUTLASS_DEVICE
    TokenSrcMetadata* get_token_src_metadata_ptr(const uint32_t& pool_token_idx = 0) const {
        const auto base = reinterpret_cast<TokenSrcMetadata*>(get_src_token_topk_idx_ptr(num_experts_per_rank));
        return base + pool_token_idx;
    }

    // Isolated D1 fine-grained group metadata pointers
    CUTLASS_DEVICE
    uint8_t* get_d1_signal_base_ptr() const {
        return math::advance_ptr<uint8_t>(base, get_d1_base_offset());
    }

    CUTLASS_DEVICE
    uint32_t* get_d1_expert_write_cursor_ptr(const uint32_t& expert_idx = 0) const {
        return reinterpret_cast<uint32_t*>(get_d1_signal_base_ptr() + kNumD1SignalBytes) + expert_idx;
    }

    CUTLASS_DEVICE
    uint64_t get_d1_aligned_group_counts() const {
        return math::align<uint64_t>(
            static_cast<uint64_t>(num_experts_per_rank) * num_max_d1_groups_per_expert, 2ull);
    }

    CUTLASS_DEVICE
    uint32_t* get_d1_group_meta_count_ptr(const uint32_t& expert_idx = 0, const uint64_t& group_idx = 0) const {
        const uint32_t aligned_experts = math::align<uint32_t>(num_experts_per_rank, 2u);
        return get_d1_expert_write_cursor_ptr(aligned_experts) +
               static_cast<uint64_t>(expert_idx) * num_max_d1_groups_per_expert + group_idx;
    }

    CUTLASS_DEVICE
    uint32_t* get_d1_group_pull_count_ptr(const uint32_t& expert_idx = 0, const uint64_t& group_idx = 0) const {
        return get_d1_group_meta_count_ptr(0, get_d1_aligned_group_counts()) +
               static_cast<uint64_t>(expert_idx) * num_max_d1_groups_per_expert + group_idx;
    }

    CUTLASS_DEVICE
    uint64_t* get_d1_ready_bitmap_word_ptr(const uint32_t& expert_idx = 0, const uint32_t& word_idx = 0) const {
        auto* bm_base = reinterpret_cast<uint64_t*>(get_d1_group_pull_count_ptr(0, get_d1_aligned_group_counts()));
        return bm_base + static_cast<uint64_t>(expert_idx) * num_d1_bitmap_words_per_expert + word_idx;
    }

};

struct Data {
    uint32_t num_bytes;
    bool require_tma_alignment;
    void* base;

    Data() = default;

    CUTLASS_HOST_DEVICE
    constexpr explicit Data(
        const uint32_t& num_bytes,
        const bool& require_tma_alignment = true,
        void* base = nullptr) :
        num_bytes(num_bytes), require_tma_alignment(require_tma_alignment), base(base) {
        DG_UNIFIED_ASSERT(num_bytes % 16 == 0 or not require_tma_alignment);
    }

    template <typename dtype_t = uint32_t>
    CUTLASS_HOST_DEVICE constexpr dtype_t get_num_bytes() const {
        return static_cast<dtype_t>(num_bytes);
    }

    template <typename dtype_t = void>
    CUTLASS_HOST_DEVICE dtype_t* get_base_ptr() const {
        return static_cast<dtype_t*>(base);
    }

};

} // namespace deep_gemm::layout
