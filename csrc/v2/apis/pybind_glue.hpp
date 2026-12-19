#pragma once

// ---------------------------------------------------------------------------
// weave-side pybind adaptation of the upstream v2 MegaMoE API.
// Bodies mirror sgl-project/DeepGEMM dev (6b10678),
// csrc/torch_library_api.cpp (MIT License).  Upstream registers these
// through TORCH_LIBRARY; weave's `_C` is a pybind11 module, so the same flat-argument
// wrappers are exposed as `weave_moe._C.v2.*` instead.  The kernel-facing logic stays
// in the verbatim snapshot (`apis/mega_moe_inference.hpp`).
// ---------------------------------------------------------------------------

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include "mega_moe_inference.hpp"
#include "weave_v2_knobs.hpp"

namespace deep_gemm::v2::mega {

static int64_t token_alignment() {
    return get_token_alignment_for_mega_moe();
}

static int64_t block_m(int64_t num_ranks, int64_t num_experts,
                       int64_t num_max_tokens_per_rank, int64_t num_tokens,
                       int64_t num_topk, const std::string& mma_type,
                       const std::optional<int64_t>& global_num_tokens) {
    const WeaveV2Knobs knobs{mma_type};
    return get_block_m_for_mega_moe(
        static_cast<int>(num_ranks), static_cast<int>(num_experts),
        static_cast<int>(num_max_tokens_per_rank), static_cast<int>(num_tokens),
        static_cast<int>(num_topk), mma_type, global_num_tokens);
}

// Schemas cannot return closures, so sizing and slicing are separate calls; slicing
// recomputes the (host-only) layout from the same arguments.
static auto symm_buffer_layout(int64_t num_ranks, int64_t num_experts,
                               int64_t num_max_tokens_per_rank, int64_t num_topk,
                               int64_t hidden, int64_t intermediate_hidden,
                               const std::string& mma_type, const std::string& activation,
                               int64_t num_shared_experts,
                               const std::optional<std::tuple<int, int, int>>& recipe,
                               const std::optional<std::tuple<int, int>>& recipe_a,
                               const std::optional<std::tuple<int, int>>& recipe_b) {
    // An opt-in FP8 combine shrinks the combine region, so sizing and slicing must see the
    // same hook the launch will see.
    const WeaveV2Knobs knobs{mma_type};
    return get_symm_buffer_size_for_mega_moe(
        static_cast<int>(num_ranks), static_cast<int>(num_experts),
        static_cast<int>(num_max_tokens_per_rank), static_cast<int>(num_topk),
        static_cast<int>(hidden), static_cast<int>(intermediate_hidden),
        mma_type, activation, static_cast<int>(num_shared_experts),
        recipe, recipe_a, recipe_b);
}

static int64_t symm_buffer_size(int64_t num_ranks, int64_t num_experts,
                                int64_t num_max_tokens_per_rank, int64_t num_topk,
                                int64_t hidden, int64_t intermediate_hidden,
                                const std::string& mma_type, const std::string& activation,
                                int64_t num_shared_experts,
                                const std::optional<std::tuple<int, int, int>>& recipe,
                                const std::optional<std::tuple<int, int>>& recipe_a,
                                const std::optional<std::tuple<int, int>>& recipe_b) {
    return std::get<0>(symm_buffer_layout(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts,
        recipe, recipe_a, recipe_b));
}

static std::vector<torch::Tensor> slice_symm_buffer(
    const torch::Tensor& buffer,
    int64_t num_ranks, int64_t num_experts,
    int64_t num_max_tokens_per_rank, int64_t num_topk,
    int64_t hidden, int64_t intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    int64_t num_shared_experts,
    const std::optional<std::tuple<int, int, int>>& recipe,
    const std::optional<std::tuple<int, int>>& recipe_a,
    const std::optional<std::tuple<int, int>>& recipe_b) {
    const auto [num_bytes, slice] = symm_buffer_layout(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts,
        recipe, recipe_a, recipe_b);
    DG_HOST_ASSERT(buffer.nbytes() >= static_cast<size_t>(num_bytes));
    const auto views = slice(buffer);
    // Absent views (no SFs, no shared experts) are returned as empty byte tensors.
    const auto or_empty = [&](const torch::Tensor& t) {
        return t.defined() ? t : torch::empty({0}, torch::TensorOptions().dtype(torch::kChar).device(buffer.device()));
    };
    return std::apply([&](const auto&... t) { return std::vector<torch::Tensor>{or_empty(t)...}; }, views);
}

static void fp8_fp4_mega_moe_flat(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, int64_t rank_idx,
    int64_t num_max_tokens_per_rank, int64_t num_experts, int64_t num_topk,
    const std::optional<std::tuple<int, int, int>>& recipe,
    const std::optional<std::tuple<int, int>>& recipe_a,
    const std::optional<std::tuple<int, int>>& recipe_b,
    const std::string& mma_type, const std::string& activation,
    const std::optional<torch::Tensor>& shared_l1_weights,
    const std::optional<torch::Tensor>& shared_l1_weights_sf,
    const std::optional<torch::Tensor>& shared_l2_weights,
    const std::optional<torch::Tensor>& shared_l2_weights_sf,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const std::optional<double>& activation_clamp, bool fast_math, bool use_x_scales,
    const std::optional<torch::Tensor>& l1_alphas,
    const std::optional<torch::Tensor>& l2_alphas,
    const std::optional<torch::Tensor>& l2_act_scales,
    bool post_expert_norm, const std::optional<torch::Tensor>& post_expert_norm_weight,
    double post_expert_norm_eps, bool post_expert_norm_weight_first,
    const std::string& weight_layout,
    const std::optional<int64_t>& global_num_tokens, bool broadcast_y,
    const std::optional<torch::Tensor>& rms_weights,
    const std::optional<double>& rms_eps) {
    DG_HOST_ASSERT(shared_l1_weights.has_value() == shared_l1_weights_sf.has_value());
    DG_HOST_ASSERT(shared_l2_weights.has_value() == shared_l2_weights_sf.has_value());
    const auto shared_l1 = shared_l1_weights.has_value()
        ? std::make_optional(std::make_tuple(shared_l1_weights.value(), shared_l1_weights_sf.value())) : std::nullopt;
    const auto shared_l2 = shared_l2_weights.has_value()
        ? std::make_optional(std::make_tuple(shared_l2_weights.value(), shared_l2_weights_sf.value())) : std::nullopt;
    // Same per-rank token count the snapshot derives, so the SIMT-pull size gate sees exactly
    // what sizing saw.
    const int num_ranks_y = broadcast_y ? static_cast<int>(sym_buffer_ptrs.size()) : 1;
    const WeaveV2Knobs knobs{mma_type, static_cast<int>(y.size(0)) / num_ranks_y};
    fp8_fp4_mega_moe(
        y, std::make_tuple(l1_weights, l1_weights_sf), std::make_tuple(l2_weights, l2_weights_sf),
        shared_l1, shared_l2, cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs,
        static_cast<int>(rank_idx), static_cast<int>(num_max_tokens_per_rank),
        static_cast<int>(num_experts), static_cast<int>(num_topk), recipe, recipe_a, recipe_b,
        mma_type, activation,
        activation_clamp.has_value() ? std::make_optional(static_cast<float>(*activation_clamp)) : std::nullopt,
        fast_math, use_x_scales, l1_alphas, l2_alphas, l2_act_scales,
        post_expert_norm, post_expert_norm_weight, static_cast<float>(post_expert_norm_eps),
        post_expert_norm_weight_first, weight_layout, global_num_tokens, broadcast_y,
        rms_weights,
        rms_eps.has_value() ? std::make_optional(static_cast<float>(*rms_eps)) : std::nullopt);
}

static void register_pybind_apis(pybind11::module_& m) {
    auto sub = m.def_submodule("v2", "Upstream MegaMoE base (WEAVE_KERNEL_BASE=v2)");
    sub.def("get_token_alignment_for_mega_moe", &token_alignment);
    sub.def("get_block_m_for_mega_moe", &block_m,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_tokens"),
          pybind11::arg("num_topk"), pybind11::arg("mma_type") = "fp8xfp4",
          pybind11::arg("global_num_tokens") = std::nullopt);
    sub.def("get_symm_buffer_size_for_mega_moe", &symm_buffer_size,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("mma_type"), pybind11::arg("activation"),
          pybind11::arg("num_shared_experts") = 0,
          pybind11::arg("recipe") = std::nullopt,
          pybind11::arg("recipe_a") = std::nullopt,
          pybind11::arg("recipe_b") = std::nullopt);
    sub.def("slice_symm_buffer_for_mega_moe", &slice_symm_buffer,
          pybind11::arg("buffer"),
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("mma_type"), pybind11::arg("activation"),
          pybind11::arg("num_shared_experts") = 0,
          pybind11::arg("recipe") = std::nullopt,
          pybind11::arg("recipe_a") = std::nullopt,
          pybind11::arg("recipe_b") = std::nullopt);
    sub.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe_flat,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l1_weights_sf"),
          pybind11::arg("l2_weights"), pybind11::arg("l2_weights_sf"),
          pybind11::arg("sym_buffer"), pybind11::arg("sym_buffer_ptrs"), pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("recipe") = std::nullopt,
          pybind11::arg("recipe_a") = std::nullopt,
          pybind11::arg("recipe_b") = std::nullopt,
          pybind11::arg("mma_type"), pybind11::arg("activation"),
          pybind11::arg("shared_l1_weights") = std::nullopt,
          pybind11::arg("shared_l1_weights_sf") = std::nullopt,
          pybind11::arg("shared_l2_weights") = std::nullopt,
          pybind11::arg("shared_l2_weights_sf") = std::nullopt,
          pybind11::arg("cumulative_local_expert_recv_stats") = std::nullopt,
          pybind11::arg("activation_clamp") = std::nullopt,
          pybind11::arg("fast_math") = true, pybind11::arg("use_x_scales") = false,
          pybind11::arg("l1_alphas") = std::nullopt, pybind11::arg("l2_alphas") = std::nullopt,
          pybind11::arg("l2_act_scales") = std::nullopt,
          pybind11::arg("post_expert_norm") = false,
          pybind11::arg("post_expert_norm_weight") = std::nullopt,
          pybind11::arg("post_expert_norm_eps") = 1e-6,
          pybind11::arg("post_expert_norm_weight_first") = false,
          pybind11::arg("weight_layout") = "gate_up_block8",
          pybind11::arg("global_num_tokens") = std::nullopt,
          pybind11::arg("broadcast_y") = false,
          pybind11::arg("rms_weights") = std::nullopt,
          pybind11::arg("rms_eps") = std::nullopt);
}

}  // namespace deep_gemm::v2::mega
