#pragma once

namespace deep_gemm::sched {

enum class BlockPhase : uint32_t {
    Linear1,
    Linear2,
    SharedLinear1,
    SharedLinear2,
    None,
};

template <bool kHasShared>
struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t local_expert_idx;
    uint32_t m_block_idx;
    uint32_t n_cluster_idx;
    uint32_t pool_block_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;

    TaskInfo() = default;

    CUTLASS_HOST_DEVICE
    TaskInfo(const BlockPhase& block_phase,
             const uint32_t& local_expert_idx,
             const uint32_t& m_block_idx,
             const uint32_t& n_cluster_idx,
             const uint32_t& pool_block_idx,
             const uint32_t& valid_m,
             const uint32_t& shape_n,
             const uint32_t& shape_k):
        block_phase(block_phase),
        local_expert_idx(local_expert_idx),
        m_block_idx(m_block_idx),
        n_cluster_idx(n_cluster_idx),
        pool_block_idx(pool_block_idx),
        valid_m(valid_m),
        shape_n(shape_n),
        shape_k(shape_k) {}

    CUTLASS_HOST_DEVICE bool is_valid() const {
        return block_phase != BlockPhase::None;
    }

    CUTLASS_HOST_DEVICE bool is_shared() const {
        return kHasShared and (block_phase == BlockPhase::SharedLinear1 or block_phase == BlockPhase::SharedLinear2);
    }

    CUTLASS_HOST_DEVICE uint32_t get_umma_aligned_valid_m() const {
        return cute::max(math::constexpr_align(valid_m, 16u), 16u);
    }

    // Sub-tiled builds (per-phase WEAVE_BLOCK_M_L1/L2 or per-expert WEAVE_ADAPT_BM)
    // let one GEMM task cover a 32-row aligned window of its pool block.  No
    // consumer warp reads the expert-relative block index, so those builds reuse
    // `m_block_idx` to carry the window:
    //   bits [0, 16)  : row offset of the task inside its BLOCK_M pool block
    //   bits [16, 24) : 32-row credits the task adds to the per-pool-block
    //                   readiness counters (l2_full, l1_empty, l2_empty)
    // Legacy builds never call these accessors.
    static CUTLASS_HOST_DEVICE uint32_t pack_sub_tile(const uint32_t& row_offset, const uint32_t& credits) {
        return row_offset | (credits << 16);
    }
    CUTLASS_HOST_DEVICE uint32_t get_m_row_offset() const {
        return m_block_idx & 0xffffu;
    }
    CUTLASS_HOST_DEVICE uint32_t get_m_credits() const {
        return (m_block_idx >> 16) & 0xffu;
    }
};

DG_STATIC_ASSERT(sizeof(sched::TaskInfo<true>) == sizeof(sched::TaskInfo<false>), "Invalid layout");

// Pool-block granularity of the data plane.  Dispatch, the token/SF rings and
// every readiness counter use compile-time BLOCK_M blocks, so the scheduler's
// pool-block arithmetic must use exactly BLOCK_M as well.  Per-expert tile
// heights (WEAVE_ADAPT_BM) are expressed by `select_expert_tile_bm` instead,
// as windows inside these pool blocks.
template <uint32_t BLOCK_M>
CUTLASS_HOST_DEVICE constexpr uint32_t select_expert_bm(const uint32_t& num_tokens) {
    (void)num_tokens;
    return BLOCK_M;
}

// WEAVE_ADAPT_BM lookup M_e -> tile height.  Candidates are the members of
// {32, 64, 128, 256} that divide BLOCK_M, plus BLOCK_M itself, so a tile never
// straddles a pool block and its row offset is a multiple of 32 (one SF TMEM
// column).  The largest candidate whose padded size does not exceed the 32-row
// padded size (plus DG_D3_BM_PAD_SLACK) wins.
// A 32-row tile is only legal as an expert's single tile (num_tokens <= 32,
// row offset 0): the block-scaled MMA reads the token SF at TMEM column
// base + row_offset / 32, and an odd column (2nd / 4th 32-row tile of a pool
// block) faults with `misaligned address` on SM103 (measured for L1 and L2
// alike, while 64-row tiles at offsets 0 / 64 are bit-exact).  Larger experts
// start the ladder at 64, so every offset is a multiple of 64.  The analytical
// 3-hardware cost model (weave::select_online_expert_bm and its Python twin)
// keeps the unconstrained ladder: it is an estimate shared with H20 / MI308X,
// while this SM103 kernel scheduler is the binding tile layout.
template <uint32_t BLOCK_M>
CUTLASS_HOST_DEVICE constexpr uint32_t select_expert_tile_bm(const uint32_t& num_tokens) {
    if (num_tokens == 0u or BLOCK_M % 32u != 0u)
        return BLOCK_M;
    constexpr uint32_t kSlack =
#ifdef DG_D3_BM_PAD_SLACK
        DG_D3_BM_PAD_SLACK;
#else
        0u;
#endif
    const uint32_t min_padded = math::constexpr_ceil_div(num_tokens, 32u) * 32u;
    uint32_t best_bm = 32u;
    if constexpr (BLOCK_M >= 64u and BLOCK_M % 64u == 0u) {
        if (num_tokens > 32u or math::constexpr_ceil_div(num_tokens, 64u) * 64u <= min_padded + kSlack) best_bm = 64u;
    }
    if constexpr (BLOCK_M >= 128u and BLOCK_M % 128u == 0u) {
        if (math::constexpr_ceil_div(num_tokens, 128u) * 128u <= min_padded + kSlack) best_bm = 128u;
    }
    if constexpr (BLOCK_M >= 256u and BLOCK_M % 256u == 0u) {
        if (math::constexpr_ceil_div(num_tokens, 256u) * 256u <= min_padded + kSlack) best_bm = 256u;
    }
    if constexpr (BLOCK_M > 32u and (BLOCK_M & (BLOCK_M - 1u)) != 0u) {
        // Non power-of-two envelope (e.g. 96, 192): BLOCK_M itself is a candidate.
        if (math::constexpr_ceil_div(num_tokens, BLOCK_M) * BLOCK_M <= min_padded + kSlack) best_bm = BLOCK_M;
    }
    return best_bm;
}

} // namespace deep_gemm::sched
