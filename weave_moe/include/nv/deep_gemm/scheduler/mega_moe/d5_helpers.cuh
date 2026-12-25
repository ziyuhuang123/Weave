#pragma once
#if DG_ISOLATED_D5_DEDUP && (defined(__CUDACC__) or defined(__CLION_IDE__))
namespace deep_gemm::d5 {

static constexpr uint32_t kMaxBitmapWordsPerTier = 256u;

CUTLASS_DEVICE void st_release_gpu(uint32_t* ptr, const uint32_t& val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

CUTLASS_DEVICE void red_or_rel_gpu_u32(uint32_t* ptr, const uint32_t& mask) {
    asm volatile("red.release.gpu.global.or.b32 [%0], %1;" :: "l"(ptr), "r"(mask) : "memory");
}

CUTLASS_DEVICE uint32_t atomic_add_acq_rel_gpu(uint32_t* ptr, const uint32_t& val) {
    uint32_t ret;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(val) : "memory");
    return ret;
}

CUTLASS_DEVICE uint32_t atomic_and_acq_rel_gpu_u32(uint32_t* ptr, const uint32_t& mask) {
    uint32_t ret;
    asm volatile("atom.acq_rel.gpu.global.and.b32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(mask) : "memory");
    return ret;
}

CUTLASS_DEVICE uint32_t* key_count_ptr(const layout::Workspace& ws, const uint32_t& r, const uint32_t& t) {
    return ws.get_src_token_topk_idx_ptr(0u, r, ws.num_max_tokens_per_rank + t);
}

CUTLASS_DEVICE uint32_t* key_member_ptr(const layout::Workspace& ws, const uint32_t& r, const uint32_t& t, const uint32_t& m) {
    return ws.get_src_token_topk_idx_ptr(1u + m, r, ws.num_max_tokens_per_rank + t);
}

CUTLASS_DEVICE uint32_t* local_key_ptr(const layout::Workspace& ws, const uint32_t& idx) {
    return ws.get_src_token_topk_idx_ptr(11u, 0u, ws.num_max_tokens_per_rank + idx);
}

CUTLASS_DEVICE uint32_t* remote_key_ptr(const layout::Workspace& ws, const uint32_t& idx) {
    return ws.get_src_token_topk_idx_ptr(12u, 0u, ws.num_max_tokens_per_rank + idx);
}

CUTLASS_DEVICE uint32_t* ctrl_base_ptr(const layout::Workspace& ws) {
    return ws.get_src_token_topk_idx_ptr(13u, 0u, ws.num_max_tokens_per_rank);
}

CUTLASS_DEVICE uint32_t* num_local_keys_ptr(const layout::Workspace& ws)  { return ctrl_base_ptr(ws) + 0u; }
CUTLASS_DEVICE uint32_t* num_remote_keys_ptr(const layout::Workspace& ws) { return ctrl_base_ptr(ws) + 32u; }
CUTLASS_DEVICE uint32_t* remote_cursor_ptr(const layout::Workspace& ws)   { return ctrl_base_ptr(ws) + 64u; }
CUTLASS_DEVICE uint32_t* plan_ready_ptr(const layout::Workspace& ws)      { return ctrl_base_ptr(ws) + 96u; }
CUTLASS_DEVICE uint32_t* tier0_count_ptr(const layout::Workspace& ws)       { return ctrl_base_ptr(ws) + 128u; }
CUTLASS_DEVICE uint32_t* tier1_count_ptr(const layout::Workspace& ws)       { return ctrl_base_ptr(ws) + 129u; }
CUTLASS_DEVICE uint32_t* tier2_count_ptr(const layout::Workspace& ws)       { return ctrl_base_ptr(ws) + 130u; }
CUTLASS_DEVICE uint32_t* total_loc_keys_ptr(const layout::Workspace& ws)    { return ctrl_base_ptr(ws) + 131u; }
CUTLASS_DEVICE uint32_t* total_rem_keys_ptr(const layout::Workspace& ws)    { return ctrl_base_ptr(ws) + 132u; }
CUTLASS_DEVICE uint32_t* total_members_ptr(const layout::Workspace& ws)     { return ctrl_base_ptr(ws) + 133u; }
CUTLASS_DEVICE uint32_t* fanout_sum_ptr(const layout::Workspace& ws)        { return ctrl_base_ptr(ws) + 160u; }

template <uint32_t kNumSMs, uint32_t kNumDispatchThreads, uint32_t kDispatchBarrierIdx, uint32_t kGridSyncIndex = 2>
CUTLASS_DEVICE void fast_grid_sync(const layout::Workspace& ws, const uint32_t& sm_idx, const uint32_t& thread_idx) {
    static constexpr uint32_t kFinishSumTag = 0x80000000u;
    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
    if (thread_idx == 0u) {
        uint32_t* count_ptr = ws.get_grid_sync_count_ptr<kGridSyncIndex>();
        const uint32_t old_val = ptx::atomic_add_rel(
            count_ptr, sm_idx == 0u ? (kFinishSumTag - (kNumSMs - 1u)) : 1u);
        while (((ptx::ld_acq(count_ptr) ^ old_val) & kFinishSumTag) == 0u) {}
    }
    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
}

CUTLASS_DEVICE uint32_t* tier_bitmap_word_ptr(const layout::Workspace& ws, const uint32_t& tier, const uint32_t& word_idx) {
    return ctrl_base_ptr(ws) + 192u + tier * kMaxBitmapWordsPerTier + word_idx;
}

template <uint32_t kArrIdx>
CUTLASS_DEVICE uint32_t* tile_arr_ptr(const layout::Workspace& ws, const uint32_t& idx) {
    return ws.get_src_token_topk_idx_ptr(14u + kArrIdx, 0u, ws.num_max_tokens_per_rank + idx);
}

CUTLASS_DEVICE uint32_t* tile_expected_ptr(const layout::Workspace& ws, const uint32_t& tile_id) { return tile_arr_ptr<0u>(ws, tile_id); }
CUTLASS_DEVICE uint32_t* tile_ready_ptr(const layout::Workspace& ws, const uint32_t& tile_id)    { return tile_arr_ptr<1u>(ws, tile_id); }
CUTLASS_DEVICE uint32_t* tile_flags_ptr(const layout::Workspace& ws, const uint32_t& tile_id)    { return tile_arr_ptr<2u>(ws, tile_id); }
CUTLASS_DEVICE uint32_t* sched_m_block_ptr(const layout::Workspace& ws, const uint32_t& seq_idx) { return tile_arr_ptr<3u>(ws, seq_idx); }

CUTLASS_DEVICE uint32_t* telemetry_ptr(const layout::Workspace& ws) {
    return math::advance_ptr<uint32_t>(ws.base, 64u);
}

} // namespace deep_gemm::d5
#endif
