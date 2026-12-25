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

#include "plan_build.hpp"

namespace deep_gemm::sm100_fp8_fp4 {

void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l1_weights_sf,
    const torch::Tensor& shared_l2_weights, const torch::Tensor& shared_l2_weights_sf,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const torch::Tensor& sm_locality_domains,
    int rank_idx, int num_max_tokens_per_rank,
    int num_experts, int num_experts_per_rank,
    int num_shared_experts,
    int num_tokens, int num_topk,
    int hidden, int intermediate_hidden,
    float activation_clamp, bool fast_math,
    const std::optional<int>& num_ring_tokens_opt,
    const std::optional<int>& num_sf_ring_tokens_opt,
    const WeaveLaunchConfig& cfg) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_experts == num_experts_per_rank * num_ranks);

    if (compile_only_enabled()) {
        // Compile-only mode never loads or launches; keep the original path.
        (void) build_v2_plan(
            y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
            shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
            cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, sm_locality_domains,
            rank_idx, num_max_tokens_per_rank, num_experts, num_experts_per_rank,
            num_shared_experts, num_tokens, num_topk, hidden, intermediate_hidden,
            activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt,
            cfg, /*compile_only=*/true);
        host_fast::prof_entry();
        return;
    }

    if (host_fast::enabled()) {
        host_fast::Key key;
        std::shared_ptr<V2Plan> plan;
        {
            HOST_PROF_SCOPE(V2_KEY);
            key = build_v2_key(
                y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
                shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
                sym_buffer, sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank,
                num_experts, num_experts_per_rank, num_shared_experts,
                num_tokens, num_topk, hidden, intermediate_hidden,
                activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt, cfg);
            plan = g_v2_plans.find(key);
        }
        // The stored config must equal the caller's entry-for-entry, not just
        // in its 64-bit key hash.
        if (plan != nullptr and plan->cfg == cfg) {
            DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(plan->required_bytes));
            HOST_PROF_SCOPE(V2_LAUNCH);
            launch_v2_plan(*plan, y, cumulative_local_expert_recv_stats, num_tokens,
                           sm_locality_domains, /*set_smem_attr=*/false);
            host_fast::prof_entry();
            return;
        }
        plan = build_v2_plan(
            y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
            shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
            cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, sm_locality_domains,
            rank_idx, num_max_tokens_per_rank, num_experts, num_experts_per_rank,
            num_shared_experts, num_tokens, num_topk, hidden, intermediate_hidden,
            activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt,
            cfg, /*compile_only=*/false);
        g_v2_plans.insert(key, plan);
        HOST_PROF_SCOPE(V2_LAUNCH);
        launch_v2_plan(*plan, y, cumulative_local_expert_recv_stats, num_tokens,
                       sm_locality_domains, /*set_smem_attr=*/true);
        host_fast::prof_entry();
        return;
    }

    // WEAVE_HOST_FAST_PATH=0: original per-call path (rebuild everything).
    const auto plan = build_v2_plan(
        y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
        shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, sm_locality_domains,
        rank_idx, num_max_tokens_per_rank, num_experts, num_experts_per_rank,
        num_shared_experts, num_tokens, num_topk, hidden, intermediate_hidden,
        activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt,
        cfg, /*compile_only=*/false);
    HOST_PROF_SCOPE(V2_LAUNCH);
    launch_v2_plan(*plan, y, cumulative_local_expert_recv_stats, num_tokens,
                   sm_locality_domains, /*set_smem_attr=*/true);
    host_fast::prof_entry();
}

} // namespace deep_gemm::sm100_fp8_fp4
