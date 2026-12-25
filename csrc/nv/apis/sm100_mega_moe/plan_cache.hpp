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

namespace deep_gemm::sm100_fp8_fp4 {

// ---------------------------------------------------------------------------
// Host launch-plan cache (see utils/host_fast_path.hpp). A plan memoizes every
// host-side product of the launch inputs: symmetric-buffer layout / required
// bytes, heuristic config, all TMA descriptors, the partial-row map table, the
// SymBuffer argument and the compiled kernel. The key contains the exact
// inputs (data pointers, dtypes, sizes, strides, shape integers, launch
// config), so a hit replays bit-identical kernel arguments. Device code and
// kernel source text are untouched.
// ---------------------------------------------------------------------------
struct V2Plan {
    std::shared_ptr<deep_jit::cuda::Kernel> kernel;
    int64_t required_bytes = 0;
    int smem_size = 0, num_threads = 0, num_sms = 0;
    layout::SymBuffer<> sym{};
    // Launch-argument order: l1_acts, l1_acts_sf, l1_weights, l1_weights_sf,
    // l1_output, l2_acts, l2_acts_sf, l2_weights, l2_weights_sf, then the nine
    // shared-expert maps in the same order as the launch below.
    CUtensorMap maps[18]{};
    layout::inference::MegaMoEPartialActMaps partial{};
    WeaveLaunchConfig cfg;
};

static host_fast::PlanCache<V2Plan> g_v2_plans;

static host_fast::Key build_v2_key(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l1_weights_sf,
    const torch::Tensor& shared_l2_weights, const torch::Tensor& shared_l2_weights_sf,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    int rank_idx, int num_max_tokens_per_rank,
    int num_experts, int num_experts_per_rank,
    int num_shared_experts,
    int num_tokens, int num_topk,
    int hidden, int intermediate_hidden,
    float activation_clamp, bool fast_math,
    const std::optional<int>& num_ring_tokens_opt,
    const std::optional<int>& num_sf_ring_tokens_opt,
    const WeaveLaunchConfig& cfg) {
    host_fast::Key key;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    key.push_i(num_ranks);
    key.push_i(rank_idx);
    key.push_ptr(sym_buffer.data_ptr());
    key.push_i(static_cast<int64_t>(sym_buffer.nbytes()));
    for (int i = 0; i < num_ranks; ++ i) key.push_i(sym_buffer_ptrs[i]);
    key.push_i(num_max_tokens_per_rank);
    key.push_i(num_experts);
    key.push_i(num_experts_per_rank);
    key.push_i(num_shared_experts);
    key.push_i(num_tokens);
    key.push_i(num_topk);
    key.push_i(hidden);
    key.push_i(intermediate_hidden);
    key.push_i(num_ring_tokens_opt.has_value() ? 1 : 0);
    key.push_i(num_ring_tokens_opt.value_or(0));
    key.push_i(num_sf_ring_tokens_opt.has_value() ? 1 : 0);
    key.push_i(num_sf_ring_tokens_opt.value_or(0));
    key.push_i(static_cast<int>(l1_weights.scalar_type()));
    key.push_i(static_cast<int>(y.scalar_type()));
    key.push_f(activation_clamp);
    key.push_i(fast_math ? 1 : 0);
    key.push_i(runtime->get_num_sms());
    key.push_i(static_cast<int>(c10::cuda::current_device()));
    key.push_i(static_cast<int64_t>(cfg.key_hash()));
    key.push_tensor(l1_weights);
    key.push_tensor(l2_weights);
    key.push_tensor(l1_weights_sf);
    key.push_tensor(l2_weights_sf);
    key.push_tensor(shared_l1_weights);
    key.push_tensor(shared_l2_weights);
    key.push_tensor(shared_l1_weights_sf);
    key.push_tensor(shared_l2_weights_sf);
    return key;
}

static void launch_v2_plan(
    const V2Plan& plan,
    const torch::Tensor& y,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const int num_tokens,
    const torch::Tensor& sm_locality_domains,
    const bool set_smem_attr) {
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
    const auto opts = jit->default_launch_options.override_with({
        .num_smem_bytes = plan.smem_size,
        .grid_dim = dim3(plan.num_sms, 1, 1),
        .block_dim = dim3(plan.num_threads, 1, 1),
        .cluster_dim = dim3(2, 1, 1),
    });
    host_fast::fast_launch(*plan.kernel, opts, set_smem_attr,
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        static_cast<uint32_t>(num_tokens),
        plan.sym,
        plan.maps[0],
        plan.maps[1],
        plan.maps[2],
        plan.maps[3],
        plan.maps[4],
        plan.maps[5],
        plan.maps[6],
        plan.maps[7],
        plan.maps[8],
        plan.maps[9],
        plan.maps[10],
        plan.maps[11],
        plan.maps[12],
        plan.maps[13],
        plan.maps[14],
        plan.maps[15],
        plan.maps[16],
        plan.maps[17],
        plan.partial,
        sm_locality_domains.data_ptr<uint8_t>(),
        static_cast<void*>(nullptr),
        0.0f);
}

} // namespace deep_gemm::sm100_fp8_fp4
