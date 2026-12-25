#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "../../utils/format.hpp"
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda.h>
#include <torch/python.h>

#include <deep_jit/backend/cuda/driver.hpp>
#include <deep_jit/utils/env.hpp>

#include "../../utils/exception.hpp"
#include "../../utils/host_fast_path.hpp"
#include "../../utils/math.hpp"
#include "../../utils/weave_launch_config.hpp"
#include "../../jit/compile_only.hpp"
#include "../../runtime/runtime.hpp"
#include "../locality_domain.hpp"

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

#include "../sm100_fp8_fp4_mega_moe.hpp"

#include "plan_types.hpp"

namespace deep_gemm::sm100_fp8_fp4 {
namespace {

// Adapted from deepseek-ai/DeepGEMM 09e7d8e csrc/jit_kernels/heuristics/mega_moe_inference.hpp (MIT)
// with WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG overrides.
inline std::tuple<int, int, int, int, int, int> get_block_config_v2(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens,
    const MmaKind& mma_kind,
    const WeaveLaunchConfig& cfg = WeaveLaunchConfig::startup_env()) {
    (void) num_max_tokens_per_rank;
    const float num_expected_tokens = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const float num_covered_tokens = num_expected_tokens + (num_expected_tokens >= 240.0f ? 3.0f : 1.0f) * std::sqrt(num_expected_tokens);

    int block_m = num_expected_tokens <= 10 ? 16 : 32;
    if (num_expected_tokens > 24) {
        int num_blocks = static_cast<int>(std::ceil(num_covered_tokens / 240));
        if (num_blocks == 1 and num_covered_tokens > 192 and num_experts / num_ranks < 14)
            num_blocks = 2;
        for (const int& candidate : {64, 128, 192, 240}) {
            block_m = candidate;
            if (num_blocks * candidate >= num_covered_tokens)
                break;
        }
    }

    const auto g1 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM1_CONFIG"), "WEAVE_GEMM1_CONFIG");
    const auto g2 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM2_CONFIG"), "WEAVE_GEMM2_CONFIG");
    if (g1.bm > 0)
        block_m = g1.bm;
    else if (g2.bm > 0)
        block_m = g2.bm;
    if (g1.bm > 0 and g2.bm > 0)
        DG_HOST_ASSERT(g1.bm == g2.bm and
                       "WEAVE_GEMM1_CONFIG/GEMM2_CONFIG: heterogeneous BLOCK_M is not supported by the v2 "
                       "fp8xfp4 base. L1 and L2 share one pool-block ring and one l2_full_mask per ring "
                       "block, so both phases must tile M identically; only STORE_BM and EPI may differ.");
    if (g1.bk > 0 and g2.bk > 0)
        DG_HOST_ASSERT(g1.bk == g2.bk and
                       "WEAVE_GEMM1_CONFIG/GEMM2_CONFIG: heterogeneous BLOCK_K is not supported by the v2 "
                       "fp8xfp4 base. Both phases share one SMEM stage ring (smem_a/smem_b/smem_sfa/smem_sfb "
                       "are sized by a single BLOCK_K) and one UMMA instruction descriptor.");

    const int store_block_m_l1 = g1.store_bm > 0 ? g1.store_bm : default_store_block_m_v2(block_m, false);
    const int store_block_m_l2 = g2.store_bm > 0 ? g2.store_bm :
        (g1.store_bm > 0 ? g1.store_bm : default_store_block_m_v2(block_m, true));
    int block_k = 128 / get_num_mma_elem_bytes_v2(mma_kind);
    if (g1.bk > 0)
        block_k = g1.bk;
    else if (g2.bk > 0)
        block_k = g2.bk;
    DG_HOST_ASSERT(block_k == 128 or block_k == 256);

    DG_HOST_ASSERT(std::any_of(
        layout::inference::kCandidateBlockM,
        layout::inference::kCandidateBlockM + layout::inference::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; }));
    const int wg_block_m = block_m / 2;
    DG_HOST_ASSERT(store_block_m_l1 > 0 and store_block_m_l1 % 8 == 0 and wg_block_m % store_block_m_l1 == 0);
    DG_HOST_ASSERT(store_block_m_l2 > 0 and store_block_m_l2 % 8 == 0 and wg_block_m % store_block_m_l2 == 0);

    return {2, block_m, store_block_m_l1, store_block_m_l2, block_k, 2 * 128};
}

inline std::pair<int, int> get_pipeline_config_v2(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& num_pull_tokens,
    const int& store_block_m_l1, const int& store_block_m_l2,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const MmaKind& mma_kind,
    const int& reg_pull_bytes = 0,
    const int& stages_override = 0,
    const int& pull_chain = 0,
    const int& sched_offset_bytes = 0,
    const int& num_epilogue_stages = 2) {
    (void) hidden;
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumTMAStoreStages = 2;
    const int num_mma_elem_bytes = get_num_mma_elem_bytes_v2(mma_kind);

    const int load_block_m = block_m / 2;

    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    // Single-token pulls keep every chunk of the token in flight when the chunk chain is enabled
    // (one SMEM slot per chunk); otherwise one slot per token. Must match kNumPullSlots in the kernel.
    const int num_pull_slots = (num_pull_tokens == 1 and pull_chain == 1)
        ? std::max(hidden * get_num_mma_elem_bytes_v2(mma_kind) / num_bytes_per_pull, 1) : num_pull_tokens;
    const int smem_send_buffers_size = reg_pull_bytes > 0
        ? 0
        : align(num_dispatch_warps * (num_bytes_per_pull * num_pull_slots), kSmemAlignment);
    const int smem_dispatch_size = std::max(smem_expert_count_size, smem_send_buffers_size);

    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m_l1 * (block_n / 2) * kNumTMAStoreStages * num_mma_elem_bytes
        + (is_mma_with_sf_v2(mma_kind) ? num_epilogue_warpgroups * store_block_m_l1 * static_cast<int>(sizeof(uint16_t)) : 0);
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m_l2 * block_n * static_cast<int>(sizeof(uint16_t));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    constexpr int kNumScheduleStages = 2;
    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(mega_moe::inference::TaskInfo<true>));
    const int smem_barriers = (num_dispatch_warps + num_epilogue_stages * 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;
    const int smem_amax_reduction = is_mma_with_sf_v2(mma_kind) ?
        store_block_m_l1 * num_epilogue_warps * static_cast<int>(sizeof(float)) : 0;
    const int smem_tmem_ptr = 4;

    const int smem_sfa_per_stage = is_mma_with_sf_v2(mma_kind) ? sf_block_m * (block_k / gran_k) : 0;
    const int smem_sfb_per_stage = is_mma_with_sf_v2(mma_kind) ? sf_block_n * (block_k / gran_k) : 0;
    const int smem_a_size_per_stage = load_block_m * block_k * num_mma_elem_bytes;
    const int smem_b_size_per_stage = block_n * block_k * num_mma_elem_bytes;
    DG_HOST_ASSERT(smem_a_size_per_stage % kSmemAlignment == 0);
    DG_HOST_ASSERT(smem_b_size_per_stage % kSmemAlignment == 0);
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage +
        smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    const int smem_fixed = smem_dispatch_size + smem_cd + smem_amax_reduction +
        smem_barriers + smem_task_info + smem_tmem_ptr + sched_offset_bytes;
    const int max_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(max_stages >= 2);
    int num_stages = max_stages;
    if (stages_override > 0) {
        DG_HOST_ASSERT(stages_override >= 2 and stages_override <= max_stages);
        num_stages = stages_override;
    }
    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

} // namespace
} // namespace deep_gemm::sm100_fp8_fp4
