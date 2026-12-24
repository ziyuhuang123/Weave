#pragma once

namespace deep_gemm::sched {

#if defined(__CUDACC__) or defined(__CLION_IDE__)
namespace d1_ptx {
CUTLASS_DEVICE uint32_t atomic_add_sys_u32(uint32_t* ptr, const uint32_t& val) {
    uint32_t ret;
    asm volatile("atom.sys.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(val));
    return ret;
}
CUTLASS_DEVICE uint32_t atomic_add_rel_sys_u32(uint32_t* ptr, const uint32_t& val) {
    uint32_t ret;
    asm volatile("atom.release.sys.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(val) : "memory");
    return ret;
}
CUTLASS_DEVICE uint32_t atomic_add_acq_rel_sys_u32(uint32_t* ptr, const uint32_t& val) {
    uint32_t ret;
    asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(val) : "memory");
    return ret;
}
CUTLASS_DEVICE uint32_t atomic_add_acq_rel_gpu_u32(uint32_t* ptr, const uint32_t& val) {
    uint32_t ret;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(ret) : "l"(ptr), "r"(val) : "memory");
    return ret;
}
CUTLASS_DEVICE void st_relaxed_sys_u32(uint32_t* ptr, const uint32_t& val) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val));
}
CUTLASS_DEVICE void st_rel_sys_u32(uint32_t* ptr, const uint32_t& val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
CUTLASS_DEVICE void st_rel_sys_u64(uint64_t* ptr, const uint64_t& val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}
CUTLASS_DEVICE void st_rel_gpu_u64(uint64_t* ptr, const uint64_t& val) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}
CUTLASS_DEVICE void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}
} // namespace d1_ptx
#endif

CUTLASS_HOST_DEVICE constexpr int get_min_l1_warmup_waves(
    const int& num_total_m_blocks,
    const int& num_clusters,
    const int& num_l1_n_clusters,
    const int& num_l2_n_clusters) {
    const int num_first_l2_wave_m_blocks = math::constexpr_ceil_div(num_clusters, num_l2_n_clusters);
    const int num_l1_warmup_clusters_for_first_l2_wave = math::constexpr_ceil_div(
        num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);

    const int num_interleave_cluster_diff_per_m_block =
        num_l1_n_clusters > num_l2_n_clusters ? num_l1_n_clusters - num_l2_n_clusters : 0;
    const int num_warmup_waves_for_interleave_schedule = math::constexpr_ceil_div(
        num_l1_n_clusters + (num_total_m_blocks - 1) * num_interleave_cluster_diff_per_m_block,
        num_clusters) + 1;

    return cute::max(num_l1_warmup_clusters_for_first_l2_wave, num_warmup_waves_for_interleave_schedule);
}

CUTLASS_HOST_DEVICE constexpr int get_num_max_live_pool_blocks(
    const int& num_total_m_blocks,
    const int& num_sms,
    const int& hidden,
    const int& intermediate_hidden,
    const int& block_n = 128) {
    if (num_total_m_blocks <= 0) return 0;

    const int num_clusters = num_sms / 2;
    const int num_l1_n_clusters = (intermediate_hidden * 2 / block_n) / 2;
    const int num_l2_n_clusters = (hidden / block_n) / 2;

    const int num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
    const int num_total_l1_waves = math::constexpr_ceil_div(num_l1_clusters, num_clusters);
    const int num_l1_warmup_waves = cute::min(
        get_min_l1_warmup_waves(num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters),
        num_total_l1_waves);

    const int num_l1_warmup_clusters = cute::min(num_l1_warmup_waves * num_clusters, num_l1_clusters);
    const int num_live_blocks_after_warmup = math::constexpr_ceil_div(num_l1_warmup_clusters, num_l1_n_clusters);

    const int frontier_growth = num_l2_n_clusters > num_l1_n_clusters ?
        math::constexpr_ceil_div(
            num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters) : 0;
    const int wave_margin = math::constexpr_ceil_div(num_clusters, num_l1_n_clusters) +
        math::constexpr_ceil_div(num_clusters, num_l2_n_clusters) + 1;

    return cute::min(
        num_total_m_blocks,
        num_live_blocks_after_warmup + frontier_growth + wave_margin);
}

} // namespace deep_gemm::sched
