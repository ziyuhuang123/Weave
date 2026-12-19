#pragma once

#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include <pybind11/functional.h>
#include <c10/cuda/CUDAFunctions.h>

#include <deep_jit/utils/env.hpp>
#include "../runtime/runtime.hpp"
#include "../jit_kernels/impls/sm90_fp8_mega_moe.hpp"
#include "../utils/layout.hpp"
#include "mega_moe_buffer_view.hpp"
#include "mega_moe_validation.hpp"

namespace deep_gemm::mega {

static constexpr int kSM90MegaMoETokenAlignment = 128;

static int get_token_alignment_for_sm90_mega_moe() {
    return kSM90MegaMoETokenAlignment;
}

static std::tuple<int64_t, std::function<std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>(const torch::Tensor&)>>
get_symm_buffer_size_for_sm90_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const bool& use_fp8_dispatch, const std::string& activation) {
    DG_HOST_ASSERT(num_ranks > 0);
    DG_HOST_ASSERT(num_experts % num_ranks == 0);
    if (not use_fp8_dispatch)
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE currently supports FP8 dispatch only");
    if (activation != "swiglu")
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE currently supports the swiglu activation only");
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and
                   num_max_tokens_per_rank % kSM90MegaMoETokenAlignment == 0);
    if (hidden <= 0 or hidden % 256 != 0)
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE requires hidden to be a positive multiple of 256 for combine vectorization");
    if (intermediate_hidden <= 0 or intermediate_hidden % 128 != 0)
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE requires intermediate_hidden to be a positive multiple of 128");

    // Workspace bytes
    const auto num_max_pool_tokens = layout::nv_moe::get_num_max_pool_tokens(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts / num_ranks);
    const auto workspace = layout::nv_moe::Workspace(
        nullptr, num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        num_max_pool_tokens, hidden);

    // Layouts
    const auto fp8_token_layout = layout::Data(hidden);
    const auto bf16_token_layout = layout::Data(hidden * 2);
    const auto fp8_intermediate_token_layout = layout::Data(intermediate_hidden);
    // Pool SFs are MN-major; their 128-token outer stride remains TMA-aligned
    // even when one logical token's SF byte count is not.
    const auto fp8_sf_layout = layout::Data(hidden / 32, false);
    const auto fp8_intermediate_sf_layout = layout::Data(intermediate_hidden / 16, false);
    const auto input_topk_idx_layout = layout::Data(num_topk * sizeof(int64_t), false);
    const auto input_topk_weights_layout = layout::Data(num_topk * sizeof(float), false);
    const auto l1_topk_weights_layout = layout::Data(sizeof(float), false);

    // Input buffers
    const auto input_token_buffer = layout::Buffer(
        fp8_token_layout, 1, num_max_tokens_per_rank,
        workspace.get_end_ptr());
    const auto input_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, num_max_tokens_per_rank,
        input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer = layout::Buffer(
        input_topk_idx_layout, 1, num_max_tokens_per_rank,
        input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(
        input_topk_weights_layout, 1, num_max_tokens_per_rank,
        input_topk_idx_buffer.get_end_ptr());

    // BLOCK_M=64 is the worst case for the allocated SF pool capacity.
    const auto num_max_padded_sf_pool_tokens =
        layout::nv_moe::get_num_sf_ring_tokens(num_max_pool_tokens, 64);

    // L1 input buffer
    const auto l1_token_buffer = layout::Buffer(
        fp8_token_layout, 1, num_max_pool_tokens,
        input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer = layout::Buffer(
        fp8_sf_layout, 1, num_max_padded_sf_pool_tokens,
        l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(
        l1_topk_weights_layout, 1, num_max_pool_tokens,
        l1_sf_buffer.get_end_ptr());

    // L2 input buffer
    const auto l2_token_buffer = layout::Buffer(
        fp8_intermediate_token_layout, 1, num_max_pool_tokens,
        l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer = layout::Buffer(
        fp8_intermediate_sf_layout, 1, num_max_padded_sf_pool_tokens,
        l2_token_buffer.get_end_ptr());

    // Combine input buffer: BF16 tokens for cross-rank combine
    const auto combine_token_buffer = layout::Buffer(
        bf16_token_layout, num_topk, num_max_tokens_per_rank,
        l2_sf_buffer.get_end_ptr());

    // `x_sf` is K-major; pool scale factors are M-major.
    const auto total_bytes = reinterpret_cast<int64_t>(combine_token_buffer.get_end_ptr());
    auto slice_input_buffers = [=](const torch::Tensor& buffer) {
        DG_HOST_ASSERT(buffer.is_contiguous());
        DG_HOST_ASSERT(buffer.nbytes() >= static_cast<size_t>(total_bytes));
        auto x = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(input_token_buffer.base),
            {num_max_tokens_per_rank, hidden},
            torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(buffer.device()));
        auto x_sf = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(input_sf_buffer.base),
            {num_max_tokens_per_rank, hidden / 128},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));
        auto topk_idx = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(input_topk_idx_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kInt64).device(buffer.device()));
        auto topk_weights = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(input_topk_weights_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));
        auto l1_acts = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(l1_token_buffer.base),
            {num_max_pool_tokens, hidden},
            torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(buffer.device()));
        auto l1_acts_sf = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(l1_sf_buffer.base),
            {num_max_padded_sf_pool_tokens, hidden / 128},
            {1, num_max_padded_sf_pool_tokens},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));
        auto l2_acts = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(l2_token_buffer.base),
            {num_max_pool_tokens, intermediate_hidden},
            torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(buffer.device()));
        auto l2_acts_sf = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(l2_sf_buffer.base),
            {num_max_padded_sf_pool_tokens, intermediate_hidden / 64},
            {1, num_max_padded_sf_pool_tokens},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));
        return std::make_tuple(x, x_sf, topk_idx, topk_weights, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf);
    };
    return {total_bytes, slice_input_buffers};
}

// SM90 (Hopper) FP8 MegaMoE entry point.
//
// Mirrors `fp8_fp4_mega_moe` but expects FP8 (e4m3) weights with per-128 channel
// float scale factors. Top-level routing (which entry to call) is the caller's
// responsibility (see `weave_moe/mega/__init__.py`).
static void fp8_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<WeaveLaunchConfig>& launch_config = std::nullopt,
    const int& num_global_tokens = -1,
    const std::string& phase_only = std::string()
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;

    // Architecture check
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major != 9)
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE requires a compute capability 9.x GPU");

    // Config checks: SM90 uses block (128, 128) float SF for weights,
    // per-token per-128-K float SF for activations.
    DG_HOST_ASSERT(y.dim() == 2);
    const auto num_tokens = static_cast<int>(y.size(0));
    const auto [rm, rn, rk] = recipe;
    if (rm != 128 or rn != 128 or rk != 128)
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE requires recipe=(128, 128, 128)");
    if (activation != "swiglu")
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE currently supports the swiglu activation only");

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);

    // Tensor checks: SM90 weights must be FP8 e4m3, K-major
    DG_HOST_ASSERT(l1_weights.dim() == 3 and l2_weights.dim() == 3);
    DG_HOST_ASSERT(get_major_type_ab(l1_weights) == cute::UMMA::Major::K);
    DG_HOST_ASSERT(get_major_type_ab(l2_weights) == cute::UMMA::Major::K);
    DG_HOST_ASSERT(l1_weights.scalar_type() == torch::kFloat8_e4m3fn);
    DG_HOST_ASSERT(l2_weights.scalar_type() == torch::kFloat8_e4m3fn);
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = get_shape<3>(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = get_shape<3>(l2_weights);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);

    // Shared common NVIDIA MegaMoE argument validation
    validate_mega_moe_common_args(MegaMoECommonArgsView{
        .y = y,
        .l1_weights = l1_weights,
        .l2_weights = l2_weights,
        .l1_weights_sf = l1_weights_sf,
        .l2_weights_sf = l2_weights_sf,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats,
        .sym_buffer = sym_buffer,
        .sym_buffer_ptrs = sym_buffer_ptrs,
        .rank_idx = rank_idx,
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .num_experts = num_experts,
        .num_experts_per_rank = num_experts_per_rank,
        .num_topk = num_topk,
        .hidden = hidden,
        .intermediate_hidden = intermediate_hidden,
        .exact_stats_numel = true,
    });

    // The combine warp consumes eight values per lane, so hidden must satisfy
    // at least its base 256-element vector width. The selected launch config is
    // checked against the exact one/two/four-chunk layout before JIT compilation.
    if (hidden <= 0 or hidden % 256 != 0)
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE requires hidden to be a positive multiple of 256 for combine vectorization");
    if (intermediate_hidden <= 0 or intermediate_hidden % 128 != 0)
        DG_HOST_UNREACHABLE("SM90 FP8 MegaMoE requires intermediate_hidden to be a positive multiple of 128");

    // Weight SFs are raw global-memory loads in natural MN-major order.
    constexpr int kGranMN = 128, kGranK = 128;
    check_sf_layout(l1_weights_sf, intermediate_hidden * 2, hidden, kGranMN, kGranK,
                    num_experts_per_rank, false, true, torch::kFloat);
    check_sf_layout(l2_weights_sf, hidden, intermediate_hidden, kGranMN, kGranK,
                    num_experts_per_rank, false, true, torch::kFloat);
    if (not l1_weights_sf.is_contiguous() or not l2_weights_sf.is_contiguous())
        DG_HOST_UNREACHABLE(
            "SM90 FP8 MegaMoE weight scale factors must use contiguous natural layouts");

    // Check buffer bytes
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto [num_required_bytes, slice] = get_symm_buffer_size_for_sm90_mega_moe(
        num_ranks, num_experts,
        num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden,
        true, activation);
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    const int sm90_weave_prof_mode = sm90_weave_prof::get_mode();
    uint64_t* const sm90_weave_prof_dev_ptr = (sm90_weave_prof_mode > 0 and y.is_cuda())
        ? sm90_weave_prof::begin_invocation(y.get_device(), sm90_weave_prof_mode)
        : nullptr;

    static const bool kCommDebug = deep_jit::get_env<int>("WEAVE_COMM_KERNEL_DEBUG", 0) != 0;
    const auto fast_num_max_pool_tokens = layout::nv_moe::get_num_max_pool_tokens(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const auto fast_padded_sf_tokens =
        layout::nv_moe::get_num_sf_ring_tokens(fast_num_max_pool_tokens, 64);
    const Sm90MoeHeuristicInput fast_heur_input {
        runtime->get_num_sms(),
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        fast_padded_sf_tokens,
        num_global_tokens
    };
    const WeaveLaunchConfig& cfg = launch_config.has_value()
        ? *launch_config : WeaveLaunchConfig::startup_env();
    const auto weave_spec = get_weave_sm90_spec(&fast_heur_input, &cfg);
    if (phase_only.empty() and weave_spec.enabled and weave_spec.get_int("fast_host", 0) > 0) {
        if (try_launch_weave_sm90_sm90_fast_plan(
                weave_spec, y, l1_weights, l2_weights,
                l1_weights_sf, l2_weights_sf,
                cumulative_local_expert_recv_stats,
                sym_buffer, sym_buffer_ptrs,
                rank_idx, num_max_tokens_per_rank,
                num_experts_per_rank, num_tokens, num_topk,
                hidden, intermediate_hidden,
                activation_clamp, fast_math,
                sm90_weave_prof_mode, sm90_weave_prof_dev_ptr, cfg.key_hash())) {
            if (kCommDebug)
                sym_buffer.zero_();
            if (sm90_weave_prof_mode > 0)
                sm90_weave_prof::maybe_auto_dump(y.get_device(), sm90_weave_prof_mode);
            return;
        }
    }

    // Slice views only on fast-plan miss (avoids 8 shared_ptr view allocations per fast launch).
    const auto [x, x_sf, topk_idx, topk_weights, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] = slice(sym_buffer);

    sm90_fp8_mega_moe(y,
                     l1_acts, l1_acts_sf,
                     l2_acts, l2_acts_sf,
                     l1_weights, l2_weights,
                     l1_weights_sf, l2_weights_sf,
                     cumulative_local_expert_recv_stats,
                     sym_buffer_ptrs,
                     rank_idx, num_max_tokens_per_rank,
                     num_experts_per_rank,
                     num_tokens, num_topk,
                     hidden, intermediate_hidden,
                     activation_clamp, fast_math,
                     &sym_buffer,
                     sm90_weave_prof_mode,
                     sm90_weave_prof_dev_ptr,
                     cfg,
                     num_global_tokens,
                     phase_only);

    if (kCommDebug)
        sym_buffer.zero_();
    if (sm90_weave_prof_mode > 0)
        sm90_weave_prof::maybe_auto_dump(y.get_device(), sm90_weave_prof_mode);
}


static void fp8_mega_moe_compile_only(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_tokens, const float& activation_clamp, const bool& fast_math,
    const std::optional<WeaveLaunchConfig>& launch_config_opt = std::nullopt,
    const int& num_global_tokens = -1
) {
    DG_HOST_ASSERT(num_ranks > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and
                   num_max_tokens_per_rank % kSM90MegaMoETokenAlignment == 0);
    DG_HOST_ASSERT(hidden > 0 and hidden % 256 == 0);
    DG_HOST_ASSERT(intermediate_hidden > 0 and intermediate_hidden % 128 == 0);
    const WeaveLaunchConfig& cfg = launch_config_opt.has_value()
        ? *launch_config_opt : WeaveLaunchConfig::startup_env();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_max_pool_tokens = layout::nv_moe::get_num_max_pool_tokens(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const auto num_padded_sf_pool_tokens =
        layout::nv_moe::get_num_sf_ring_tokens(num_max_pool_tokens, 64);
    const Sm90MoeHeuristicInput heuristic_input {
        runtime->get_num_sms(),
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        num_padded_sf_pool_tokens,
        num_global_tokens
    };
    const auto launch_config = select_mega_moe_sm90(heuristic_input, &cfg);
    const auto make_args = [&](const SM90FP8MegaMoERuntime::KernelPhase phase) {
        SM90FP8MegaMoERuntime::Args args{};
        args.num_max_tokens_per_rank = num_max_tokens_per_rank;
        args.hidden = hidden;
        args.intermediate_hidden = intermediate_hidden;
        args.num_experts = num_experts;
        args.num_topk = num_topk;
        args.num_ranks = num_ranks;
        args.activation_clamp = activation_clamp;
        args.fast_math = fast_math;
        args.bf16_scaled_accum = launch_config.numerical.bf16_scaled_accum;
        args.l1_nmajor_for_fused = launch_config.l1.nmajor_schedule;
        args.kernel_phase = phase;
        args.config = phase == SM90FP8MegaMoERuntime::KernelPhase::Linear1 ? launch_config.l1 : launch_config.l2;
        args.num_tokens = num_tokens;
        args.num_global_tokens = num_global_tokens;
        args.sm90_weave_prof_mode = sm90_weave_prof::get_env_mode();
        args.launch_config = cfg;
        return args;
    };
    if (launch_config.fused_single_kernel) {
        SM90FP8MegaMoERuntime::compile_only(
            "sm90_fp8_mega_moe_fused_impl", make_args(SM90FP8MegaMoERuntime::KernelPhase::Fused));
    } else {
        SM90FP8MegaMoERuntime::compile_only(
            "sm90_fp8_mega_moe_l1_impl", make_args(SM90FP8MegaMoERuntime::KernelPhase::Linear1));
        SM90FP8MegaMoERuntime::compile_only(
            "sm90_fp8_mega_moe_l2_impl", make_args(SM90FP8MegaMoERuntime::KernelPhase::Linear2));
    }
}

// Resolve-only view of the SM90 launch decision: returns whether the resolved
// config is legal plus a canonical identity string, WITHOUT asserting or
// launching. Used by the Python entry to check the jointly agreed launch before
// any rank starts a collective kernel (see weave_moe/mega/agreement.py).
// num_global_tokens is the rank-consistent token count the launch will use, so
// every rank resolves the same geometry here; -1 selects the uniform-share
// fallback estimate.
static pybind11::dict sm90_mega_moe_resolve_config(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_tokens,
    const std::optional<WeaveLaunchConfig>& launch_config_opt = std::nullopt,
    const int& num_global_tokens = -1) {
    DG_HOST_ASSERT(num_ranks > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and
                   num_max_tokens_per_rank % kSM90MegaMoETokenAlignment == 0);
    DG_HOST_ASSERT(hidden > 0 and hidden % 256 == 0);
    DG_HOST_ASSERT(intermediate_hidden > 0 and intermediate_hidden % 128 == 0);
    const WeaveLaunchConfig& cfg = launch_config_opt.has_value()
        ? *launch_config_opt : WeaveLaunchConfig::startup_env();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_max_pool_tokens = layout::nv_moe::get_num_max_pool_tokens(
        num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
    const auto num_padded_sf_pool_tokens =
        layout::nv_moe::get_num_sf_ring_tokens(num_max_pool_tokens, 64);
    const Sm90MoeHeuristicInput input {
        runtime->get_num_sms(),
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        num_padded_sf_pool_tokens,
        num_global_tokens
    };
    const auto weave = get_weave_sm90_spec(&input, &cfg);
    const auto result = select_mega_moe_sm90(input, &cfg, /*assert_legal=*/false);
    const bool l1_legal = is_sm90_moe_phase_config_legal(
        input, result.l1, 2 * intermediate_hidden, true, false, &weave);
    const bool l2_legal = is_sm90_moe_phase_config_legal(
        input, result.l2, hidden, true, true, &weave);
    const bool legal = is_sm90_moe_launch_config_legal(input, result, true, &weave);
    std::ostringstream key;
    key << result.l1 << "|" << result.l2
        << "|bf16=" << result.numerical.bf16_scaled_accum
        << "|fused=" << result.fused_single_kernel;
    pybind11::dict out;
    out["legal"] = legal;
    out["l1_legal"] = l1_legal;
    out["l2_legal"] = l2_legal;
    out["fused"] = result.fused_single_kernel;
    out["key"] = key.str();
    out["weave"] = weave.enabled ? weave.raw : std::string("__OFFICIAL__");
    out["l1_bm"] = result.l1.block_m;
    out["l1_bn"] = result.l1.block_n;
    out["l1_bk"] = result.l1.block_k;
    out["l1_stages"] = result.l1.num_stages;
    out["l1_swap_ab"] = result.l1.swap_ab;
    out["l2_bm"] = result.l2.block_m;
    out["l2_bn"] = result.l2.block_n;
    out["l2_bk"] = result.l2.block_k;
    out["l2_stages"] = result.l2.num_stages;
    out["l2_swap_ab"] = result.l2.swap_ab;
    out["num_sms"] = result.l1.num_sms;
    return out;
}

static void register_sm90_apis(pybind11::module_& m) {
    m.def("sm90_mega_moe_resolve_config", &sm90_mega_moe_resolve_config,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("num_tokens"), pybind11::arg("config") = std::nullopt,
          pybind11::arg("num_global_tokens") = -1);
    m.def("get_token_alignment_for_sm90_mega_moe", &get_token_alignment_for_sm90_mega_moe);
    m.def("get_symm_buffer_size_for_sm90_mega_moe", &get_symm_buffer_size_for_sm90_mega_moe);
    m.def("fp8_mega_moe", &fp8_mega_moe,
          pybind11::arg("y"), pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("cumulative_local_expert_recv_stats"),
          pybind11::arg("sym_buffer"), pybind11::arg("sym_buffer_ptrs"), pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("recipe"), pybind11::arg("activation"), pybind11::arg("activation_clamp"),
          pybind11::arg("fast_math"),
          pybind11::arg("config") = std::nullopt,
          pybind11::arg("num_global_tokens") = -1,
          pybind11::arg("phase_only") = std::string());
    m.def("fp8_mega_moe_compile_only", &fp8_mega_moe_compile_only,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("num_tokens"), pybind11::arg("activation_clamp"), pybind11::arg("fast_math"),
          pybind11::arg("config") = std::nullopt,
          pybind11::arg("num_global_tokens") = -1);
    m.def("sm90_weave_prof_set_mode", &sm90_weave_prof::set_mode_override);
    m.def("sm90_weave_prof_get_mode", &sm90_weave_prof::get_mode);
    m.def("sm90_weave_prof_reset", &sm90_weave_prof::reset_current_device);
    m.def("sm90_weave_prof_snapshot_bytes", &sm90_weave_prof::snapshot_bytes);
    m.def("sm90_weave_prof_last_host_meta_json", &sm90_weave_prof::last_host_meta_json);
}


} // namespace deep_gemm::mega
