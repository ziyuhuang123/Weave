#pragma once
// Host dispatcher interface for the upstream DeepGEMM 09e7d8e MegaMoE v2 base.
// Kept free of <deep_gemm/...> includes so it can be included from
// csrc/apis/mega_moe.hpp without colliding with v1 device headers; all v2 layout,
// scheduler, heuristic and JIT launch logic lives in csrc/apis/sm100_fp8_fp4_mega_moe.cpp.

#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <torch/python.h>

#include "../utils/exception.hpp"
#include "../utils/weave_launch_config.hpp"

namespace deep_gemm::sm100_fp8_fp4 {

using SlicerFn = std::function<std::tuple<
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>(const torch::Tensor&)>;

// Validate WEAVE_KERNEL_BASE for SM100 fp8xfp4/fp8xfp8. Unset / "v2" / "2" are
// accepted; "v1" is rejected because the legacy fp8xfp4 kernel was removed after
// v2 beat it on all 30 B200 EP4 ShareGPT cells. fp4xfp4 and bf16 still accept v1
// and do not route through here.
// Checks explicit per-launch config first, then process startup env.
inline bool is_v2_kernel_base(const WeaveLaunchConfig& cfg) {
    const char* raw = cfg.raw("WEAVE_KERNEL_BASE");
    if (raw == nullptr or *raw == '\0')
        raw = WeaveLaunchConfig::startup_env().raw("WEAVE_KERNEL_BASE");
    if (raw == nullptr or *raw == '\0')
        return true;
    if (std::strcmp(raw, "v2") == 0 or std::strcmp(raw, "2") == 0)
        return true;
    DG_HOST_ASSERT(false and "Invalid WEAVE_KERNEL_BASE for fp8xfp4/fp8xfp8 "
                             "(only 'v2' is supported; the legacy fp8xfp4 v1 kernel was removed)");
    return true;
}

int get_token_alignment(const WeaveLaunchConfig& cfg);

int get_block_m(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_tokens, int num_topk,
    const std::string& mma_type,
    const WeaveLaunchConfig& cfg);

// Host-only physical schedule for the cost model and cold-path explanation.
// Returns BM, STORE_BM_L1/L2, BK, STAGES, SMEM bytes, reg-pull bytes,
// active dispatch SMs, pull chain, scheduler mode and epilogue stages.
std::vector<int64_t> get_schedule_config(
    int num_ranks, int num_experts, int num_max_tokens_per_rank, int num_tokens,
    int num_topk, int hidden, int intermediate_hidden, int num_sms,
    const WeaveLaunchConfig& cfg);

std::tuple<int64_t, SlicerFn> build_buffer_and_slicer(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    int num_shared_experts,
    int num_ring_tokens, int num_sf_ring_tokens);

std::tuple<int64_t, SlicerFn> get_symm_buffer_size(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    int num_shared_experts,
    const WeaveLaunchConfig& cfg);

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
    const WeaveLaunchConfig& cfg);

} // namespace deep_gemm::sm100_fp8_fp4
