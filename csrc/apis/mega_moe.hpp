#pragma once

#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <pybind11/functional.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>

#include "../runtime/runtime.hpp"
#include "../jit_kernels/impls/sm100_bf16_mega_moe.hpp"
#include "../jit_kernels/impls/sm100_mega_moe_pre_dispatch.hpp"
#include "locality_domain.hpp"
#include "mega_moe_buffer_view.hpp"
#include "mega_moe_v2.hpp"
#include "mega_moe_validation.hpp"
#include "nvfp4_mega_moe.hpp"
#include "../jit_kernels/heuristics/weave_knob_config.hpp"

namespace deep_gemm::mega {

static int get_token_alignment_for_mega_moe(
    const std::string& mma_type = "fp8xfp4",
    const std::optional<WeaveLaunchConfig>& launch_config = std::nullopt) {
    if (mma_type == "fp4xfp4")
        return nvfp4::get_token_alignment_for_mega_moe();
    const WeaveLaunchConfig& cfg = launch_config.has_value()
        ? *launch_config : WeaveLaunchConfig::startup_env();
    if (mma_type == "fp8xfp4" or mma_type == "fp8xfp8") {
        DG_HOST_ASSERT(mega_v2::is_v2_kernel_base(cfg));
        return mega_v2::get_token_alignment(cfg);
    }
    int alignment = layout::kLCMCandidateBlockM;
    const auto knobs = weave_knobs::from_config(
        weave::HardwareArch::B300_SM100,
        mma_type == "bf16xbf16" ? weave::PrecisionMode::BF16 : weave::PrecisionMode::FP8xFP4,
        cfg);
    const int forced_block_m = cfg.get<int>("WEAVE_BLOCK_M", "DG_TUNE_D3_BM", "DG_D3_BM", 0);
    for (const int bm : {forced_block_m, static_cast<int>(knobs.block_m_l1), static_cast<int>(knobs.block_m_l2)}) {
        if (bm > 0 and alignment % bm != 0)
            alignment = static_cast<int>(std::lcm(static_cast<long long>(alignment),
                                                  static_cast<long long>(bm)));
    }
    return alignment;
}

static int get_block_m_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const std::string& mma_type,
    const std::optional<WeaveLaunchConfig>& launch_config = std::nullopt) {
    if (mma_type == "fp4xfp4")
        return nvfp4::get_block_m_for_mega_moe(
            num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type, launch_config);
    DG_HOST_ASSERT(num_tokens >= 0);
    const WeaveLaunchConfig& cfg = launch_config.has_value()
        ? *launch_config : WeaveLaunchConfig::startup_env();
    if (mma_type == "fp8xfp4" or mma_type == "fp8xfp8") {
        DG_HOST_ASSERT(mega_v2::is_v2_kernel_base(cfg));
        return mega_v2::get_block_m(num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type, cfg);
    }
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto [cluster_size, block_m, store_block_m_l1, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, 0, 0, cfg);
    return block_m;
}

static std::vector<int64_t> get_schedule_config_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden, const int& num_sms,
    const std::string& mma_type,
    const std::optional<WeaveLaunchConfig>& launch_config = std::nullopt) {
    DG_HOST_ASSERT(mma_type == "fp8xfp4");
    const WeaveLaunchConfig& cfg = launch_config.has_value()
        ? *launch_config : WeaveLaunchConfig::startup_env();
    return mega_v2::get_schedule_config(num_ranks, num_experts, num_max_tokens_per_rank,
                                        num_tokens, num_topk, hidden, intermediate_hidden,
                                        num_sms, cfg);
}

static std::tuple<int64_t, std::function<std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>(const torch::Tensor&)>>
build_mega_moe_buffer_and_slicer(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts,
    const int& num_ring_tokens, const int& num_sf_ring_tokens) {
    DG_HOST_ASSERT(num_ranks > 0 and static_cast<size_t>(num_ranks) <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_topk > 0 and num_topk <= 32);
    DG_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0);
    DG_HOST_ASSERT(activation == "swiglu" and
                   "Only 'swiglu' activation is implemented; 'situ' is not supported in SM100 kernels");
    DG_HOST_ASSERT(num_shared_experts >= 0);
    DG_HOST_ASSERT(num_ring_tokens > 0);
    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    // Parse MMA type
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto with_sf = is_mma_with_sf(mma_kind);

    // All buffers
    const auto mega_buffer = layout::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, with_sf ? num_sf_ring_tokens : 0, with_sf,
        num_shared_experts
    );

    // Check SF buffer requirements
    if (with_sf) {
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(shared_intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(num_sf_ring_tokens > 0 and num_sf_ring_tokens % 4 == 0);
    }

    // Slice function: creates tensor views from the raw buffer.
    // NOTES: `x_sf` is K-major, while `l1_acts_sf` and `l2_acts_sf` are M-major
    auto slice_input_buffers = [=](const torch::Tensor& buffer) {
        DG_HOST_ASSERT(buffer.is_contiguous());
        DG_HOST_ASSERT(buffer.nbytes() >= static_cast<size_t>(mega_buffer.get_num_bytes()));
        auto x = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base),
            {num_max_tokens_per_rank, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto x_sf = with_sf ? make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base),
            {num_max_tokens_per_rank, hidden / 128},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto topk_idx = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kInt64).device(buffer.device()));
        auto topk_weights = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));

        auto shared_l1_acts = x;
        auto shared_l1_acts_sf = (with_sf and num_shared_experts > 0) ? make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l1_sf_buffer.base),
            {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), hidden / 128},
            {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts = num_shared_experts > 0 ? make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l2_token_buffer.base),
            {num_max_tokens_per_rank, shared_intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts_sf = (with_sf and num_shared_experts > 0) ? make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l2_sf_buffer.base),
            {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), shared_intermediate_hidden / 128},
            {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();

        auto l1_acts = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base),
            {num_ring_tokens, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l1_acts_sf = with_sf ? make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base),
            {num_sf_ring_tokens, hidden / 128},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto l2_acts = make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base),
            {num_ring_tokens, intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l2_acts_sf = with_sf ? make_buffer_view(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l2_sf_buffer.base),
            {num_sf_ring_tokens, intermediate_hidden / 128},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf);
    };
    return {mega_buffer.get_num_bytes(), slice_input_buffers};
}

static std::tuple<int64_t, std::function<std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                                                    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>(const torch::Tensor&)>>
get_symm_buffer_size_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const std::optional<WeaveLaunchConfig>& launch_config = std::nullopt) {
    if (mma_type == "fp4xfp4")
        return nvfp4::get_symm_buffer_size_for_mega_moe(
            num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts, launch_config);
    {
        const WeaveLaunchConfig& cfg_base = launch_config.has_value()
            ? *launch_config : WeaveLaunchConfig::startup_env();
        if (mma_type == "fp8xfp4" or mma_type == "fp8xfp8") {
            DG_HOST_ASSERT(mega_v2::is_v2_kernel_base(cfg_base));
            return mega_v2::get_symm_buffer_size(
                num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                hidden, intermediate_hidden, mma_type, activation, num_shared_experts, cfg_base);
        }
    }
    DG_HOST_ASSERT(num_ranks > 0 and static_cast<size_t>(num_ranks) <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_topk > 0 and num_topk <= 32);
    DG_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0);
    DG_HOST_ASSERT(activation == "swiglu" and
                   "Only 'swiglu' activation is implemented; 'situ' is not supported in SM100 kernels");
    DG_HOST_ASSERT(num_shared_experts >= 0);

    // Ring capacity: worst-case live pool blocks over all candidate BLOCK_M; mirrors the kernel assert.
    // TODO: we temporarily assume the SM count is consistent with the runtime value
    const auto num_sms = runtime->get_num_sms();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    // `S_max * R * topk` overflows a signed 32-bit int well before the symmetric
    // buffer itself becomes unallocatable; derive it in 64 bits and refuse the
    // scale instead of wrapping into a too-small ring.
    const auto num_max_routed_tokens =
        static_cast<int64_t>(num_max_tokens_per_rank) * num_ranks * num_active_topk;
    DG_HOST_ASSERT(num_max_routed_tokens <= std::numeric_limits<int>::max());

    // Verified ring-reuse knob: 0 keeps the auto live-pool derivation, N caps
    // the live pool of the heuristic block-M candidate at N blocks.
    const WeaveLaunchConfig& cfg = launch_config.has_value()
        ? *launch_config : WeaveLaunchConfig::startup_env();
    const auto knobs = weave_knobs::from_config(
        weave::HardwareArch::B300_SM100,
        mma_type == "bf16xbf16" ? weave::PrecisionMode::BF16 : weave::PrecisionMode::FP8xFP4,
        cfg);
    // Iterate all block candidates to get the maximum ring size.  A forced
    // WEAVE_RING_BLOCKS value caps every candidate so the actual selected
    // BLOCK_M is always covered.
    int num_ring_tokens = 0;
    for (const auto& block_m: layout::kCandidateBlockM) {
        const auto num_pool_blocks =
            ceil_div(num_max_routed_tokens, static_cast<int64_t>(block_m)) + num_experts_per_rank;
        DG_HOST_ASSERT(num_pool_blocks <= std::numeric_limits<int>::max());
        auto num_live_pool_blocks = sched::get_num_max_live_pool_blocks(
            static_cast<int>(num_pool_blocks), num_sms, hidden, intermediate_hidden);
        if (knobs.ring_blocks != 0u)
            num_live_pool_blocks = std::min(num_live_pool_blocks,
                                            static_cast<int>(knobs.ring_blocks));
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    // A forced BLOCK_M outside the 1920 envelope (only 256) must divide the ring.
    int ring_alignment = layout::kLCMCandidateBlockM;
    const int forced_block_m = cfg.get<int>("WEAVE_BLOCK_M", "DG_TUNE_D3_BM", "DG_D3_BM", 0);
    for (const int bm : {forced_block_m, static_cast<int>(knobs.block_m_l1), static_cast<int>(knobs.block_m_l2)}) {
        if (bm > 0 and ring_alignment % bm != 0)
            ring_alignment = static_cast<int>(std::lcm(static_cast<long long>(ring_alignment),
                                                       static_cast<long long>(bm)));
    }
    num_ring_tokens = math::align(num_ring_tokens, ring_alignment);

    // Parse MMA type
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto with_sf = is_mma_with_sf(mma_kind);

    // Compute num_sf_ring_tokens (max across all candidate block sizes)
    int num_sf_ring_tokens = 0;
    if (with_sf) {
        for (auto block_m: layout::kCandidateBlockM) {
            num_sf_ring_tokens = std::max(
                num_sf_ring_tokens,
                layout::get_num_sf_ring_tokens(num_ring_tokens, block_m));
        }
    }

    return build_mega_moe_buffer_and_slicer(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts,
        num_ring_tokens, num_sf_ring_tokens);
}

static void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<float>& situ_beta_opt,
    const std::optional<float>& situ_linear_beta_opt,
    const std::optional<int>& num_ring_tokens_opt = std::nullopt,
    const std::optional<int>& num_sf_ring_tokens_opt = std::nullopt,
    const std::optional<torch::Tensor>& profiler_buf = std::nullopt,
    const int64_t& profiler_max_records = 0,
    const std::optional<WeaveLaunchConfig>& launch_config = std::nullopt
) {
    HOST_PROF_SCOPE(API_TOTAL);
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;

    // Config checks
    DG_HOST_ASSERT(y.dim() == 2);
    const auto num_tokens = static_cast<int>(y.size(0));
    const auto [rm, rn, rk] = recipe;
    DG_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    DG_HOST_ASSERT(activation == "swiglu" and
                   "Only 'swiglu' activation is implemented; 'situ' is not supported in SM100 kernels");
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());

    // Activation checks
    const bool use_situ = false;
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);
    const float situ_beta = 0.0f;
    const float situ_linear_beta = 0.0f;
    DG_HOST_ASSERT(not situ_beta_opt.has_value() and not situ_linear_beta_opt.has_value());

    // Tensor checks
    DG_HOST_ASSERT(l1_weights.dim() == 3 and l2_weights.dim() == 3);
    DG_HOST_ASSERT(get_major_type_ab(l1_weights) == cute::UMMA::Major::K);
    DG_HOST_ASSERT(get_major_type_ab(l2_weights) == cute::UMMA::Major::K);
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] =
        check_grouped_ab_fp8_fp4(l1_weights, cute::UMMA::Major::K, arch_major);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] =
        check_grouped_ab_fp8_fp4(l2_weights, cute::UMMA::Major::K, arch_major);
    const auto weight_dtype = l1_weights.scalar_type();
    DG_HOST_ASSERT(weight_dtype == torch::kFloat8_e4m3fn or weight_dtype == kPackedFP4);
    DG_HOST_ASSERT(l2_weights.scalar_type() == weight_dtype);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);

    // Shared common NVIDIA MegaMoE argument validation (device, dtype, dims, contiguity, non-zero, ranks)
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
        .exact_stats_numel = false,
    });

    // Check weight SF layout for UE8M0 packing, MN-major, and TMA alignment
    constexpr int kGranMN = 1, kGranK = 32;
    check_sf_layout(l1_weights_sf, intermediate_hidden * 2, hidden, kGranMN, kGranK,
                    num_experts_per_rank, true, false, torch::kInt);
    check_sf_layout(l2_weights_sf, hidden, intermediate_hidden, kGranMN, kGranK,
                    num_experts_per_rank, true, false, torch::kInt);

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::Tensor shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf;
    if (shared_l1_weights_tuple_opt.has_value()) {
        std::tie(shared_l1_weights, shared_l1_weights_sf) = shared_l1_weights_tuple_opt.value();
        std::tie(shared_l2_weights, shared_l2_weights_sf) = shared_l2_weights_tuple_opt.value();
        DG_HOST_ASSERT(shared_l1_weights.dim() == 2 and shared_l2_weights.dim() == 2);
        shared_intermediate_hidden = static_cast<int>(shared_l2_weights.size(1));
        DG_HOST_ASSERT(shared_intermediate_hidden > 0 and shared_intermediate_hidden % intermediate_hidden == 0);
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_l1_weights.is_cuda() and shared_l1_weights.device() == y.device());
        DG_HOST_ASSERT(shared_l2_weights.is_cuda() and shared_l2_weights.device() == y.device());
        DG_HOST_ASSERT(shared_l1_weights_sf.is_cuda() and shared_l1_weights_sf.device() == y.device());
        DG_HOST_ASSERT(shared_l2_weights_sf.is_cuda() and shared_l2_weights_sf.device() == y.device());
        DG_HOST_ASSERT(shared_l1_weights.size(0) == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_weights.size(1) == hidden);
        DG_HOST_ASSERT(shared_l2_weights.size(0) == hidden);
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kFloat8_e4m3fn);
        DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::kFloat8_e4m3fn);
        DG_HOST_ASSERT(shared_l1_weights.is_contiguous() and shared_l2_weights.is_contiguous());
        DG_HOST_ASSERT(get_major_type_ab(shared_l1_weights) == cute::UMMA::Major::K);
        DG_HOST_ASSERT(get_major_type_ab(shared_l2_weights) == cute::UMMA::Major::K);
        check_sf_layout(shared_l1_weights_sf, shared_intermediate_hidden * 2, hidden, kGranMN, kGranK,
                        std::nullopt, true, false, torch::kInt);
        check_sf_layout(shared_l2_weights_sf, hidden, shared_intermediate_hidden, kGranMN, kGranK,
                        std::nullopt, true, false, torch::kInt);
    }

    // The v2 inference base owns the symmetric-buffer layout, so it slices the
    // buffer itself rather than going through the host-side slicer here.
    (void) use_situ; (void) situ_beta; (void) situ_linear_beta;
    (void) profiler_buf; (void) profiler_max_records;
    const WeaveLaunchConfig& cfg = launch_config.has_value()
        ? *launch_config : WeaveLaunchConfig::startup_env();
    DG_HOST_ASSERT(mega_v2::is_v2_kernel_base(cfg));
    const auto sm_locality_domains = locality_domain::get_balanced_sm_locality_domains();
    if (arch_major == 10) {
        mega_v2::fp8_fp4_mega_moe(
            y,
            l1_weights, l1_weights_sf,
            l2_weights, l2_weights_sf,
            shared_l1_weights, shared_l1_weights_sf,
            shared_l2_weights, shared_l2_weights_sf,
            cumulative_local_expert_recv_stats,
            sym_buffer,
            sym_buffer_ptrs,
            sm_locality_domains,
            rank_idx, num_max_tokens_per_rank,
            num_experts, num_experts_per_rank,
            num_shared_experts,
            num_tokens, num_topk,
            hidden, intermediate_hidden,
            activation_clamp, fast_math,
            num_ring_tokens_opt, num_sf_ring_tokens_opt,
            cfg);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    static const bool kCommDebug = deep_jit::get_env<int>("WEAVE_COMM_KERNEL_DEBUG", 0) != 0;
    if (kCommDebug)
        sym_buffer.zero_();
}

static void bf16_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const std::optional<torch::Tensor>& shared_l1_weights_opt,
    const std::optional<torch::Tensor>& shared_l2_weights_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<int>& num_ring_tokens_opt = std::nullopt,
    const std::optional<WeaveLaunchConfig>& launch_config = std::nullopt
) {
    // Config checks
    DG_HOST_ASSERT(y.dim() == 2);
    const auto num_tokens = static_cast<int>(y.size(0));
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(shared_l1_weights_opt.has_value() == shared_l2_weights_opt.has_value());

    // Activation checks
    const auto activation_clamp =
        activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);

    // Tensor checks
    DG_HOST_ASSERT(l1_weights.dim() == 3 and l2_weights.dim() == 3);
    DG_HOST_ASSERT(get_major_type_ab(l1_weights) == cute::UMMA::Major::K);
    DG_HOST_ASSERT(get_major_type_ab(l2_weights) == cute::UMMA::Major::K);
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_experts_per_rank, intermediate_hidden_2, hidden] = get_shape<3>(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = get_shape<3>(l2_weights);
    DG_HOST_ASSERT(l1_weights.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(l2_weights.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(intermediate_hidden_2 == 2 * intermediate_hidden);

    // Shared common NVIDIA MegaMoE argument validation (device, dtype, dims, contiguity, non-zero, ranks)
    validate_mega_moe_common_args(MegaMoECommonArgsView{
        .y = y,
        .l1_weights = l1_weights,
        .l2_weights = l2_weights,
        .l1_weights_sf = std::nullopt,
        .l2_weights_sf = std::nullopt,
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
        .exact_stats_numel = false,
    });

    int num_shared_experts = 0, shared_intermediate_hidden = 0;
    torch::Tensor shared_l1_weights, shared_l2_weights;
    if (shared_l1_weights_opt.has_value()) {
        shared_l1_weights = shared_l1_weights_opt.value();
        shared_l2_weights = shared_l2_weights_opt.value();
        DG_HOST_ASSERT(shared_l1_weights.dim() == 2 and shared_l2_weights.dim() == 2);
        shared_intermediate_hidden = static_cast<int>(shared_l2_weights.size(1));
        DG_HOST_ASSERT(shared_intermediate_hidden > 0 and shared_intermediate_hidden % intermediate_hidden == 0);
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;

        DG_HOST_ASSERT(shared_l1_weights.is_cuda() and shared_l1_weights.device() == y.device());
        DG_HOST_ASSERT(shared_l2_weights.is_cuda() and shared_l2_weights.device() == y.device());
        DG_HOST_ASSERT(shared_l1_weights.size(0) == shared_intermediate_hidden * 2);
        DG_HOST_ASSERT(shared_l1_weights.size(1) == hidden);
        DG_HOST_ASSERT(shared_l2_weights.size(0) == hidden);
        DG_HOST_ASSERT(shared_l1_weights.scalar_type() == torch::kBFloat16);
        DG_HOST_ASSERT(shared_l2_weights.scalar_type() == torch::kBFloat16);
        DG_HOST_ASSERT(shared_l1_weights.is_contiguous() and shared_l2_weights.is_contiguous());
        DG_HOST_ASSERT(get_major_type_ab(shared_l1_weights) == cute::UMMA::Major::K);
        DG_HOST_ASSERT(get_major_type_ab(shared_l2_weights) == cute::UMMA::Major::K);
    }

    // Check buffer bytes (prefer allocation-time saved ring layout over env re-derivation)
    const WeaveLaunchConfig& cfg = launch_config.has_value()
        ? *launch_config : WeaveLaunchConfig::startup_env();
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts_ = num_experts_per_rank * num_ranks;
    const auto [num_required_bytes, slice] = num_ring_tokens_opt.has_value()
        ? build_mega_moe_buffer_and_slicer(
              num_ranks, num_experts,
              num_max_tokens_per_rank, num_topk,
              hidden, intermediate_hidden,
              "bf16xbf16", activation, num_shared_experts,
              num_ring_tokens_opt.value(), 0)
        : get_symm_buffer_size_for_mega_moe(
              num_ranks, num_experts,
              num_max_tokens_per_rank, num_topk,
              hidden, intermediate_hidden,
              "bf16xbf16", activation, num_shared_experts, cfg);
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));
    DG_HOST_ASSERT(num_experts == num_experts_);

    // Already registered tensors
    const auto [x, _x_sf, topk_idx, topk_weights,
                shared_l1_acts, _shared_l1_acts_sf, shared_l2_acts, _shared_l2_acts_sf,
                l1_acts, _l1_acts_sf, l2_acts, _l2_acts_sf] = slice(sym_buffer);

    // Dispatch into different architectures
    if (arch_major == 10) {
        sm100_bf16_mega_moe(y,
                            l1_acts, l2_acts,
                            shared_l1_acts, shared_l2_acts,
                            l1_weights, l2_weights,
                            shared_l1_weights, shared_l2_weights,
                            cumulative_local_expert_recv_stats,
                            sym_buffer_ptrs,
                            rank_idx, num_max_tokens_per_rank,
                            num_experts_per_rank,
                            num_shared_experts,
                            num_tokens, num_topk,
                            hidden, intermediate_hidden,
                            activation_clamp, fast_math, cfg);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }

    // Zero the entire symmetric buffer for debug mode
    // NOTES: caller must re-copy inputs into the buffer before each kernel call
    static const bool kCommDebug = deep_jit::get_env<int>("WEAVE_COMM_KERNEL_DEBUG", 0) != 0;
    if (kCommDebug)
        sym_buffer.zero_();
}

static void register_apis(pybind11::module_& m) {
    m.def("get_token_alignment_for_mega_moe", &get_token_alignment_for_mega_moe,
          pybind11::arg("mma_type") = "fp8xfp4",
          pybind11::arg("config") = std::nullopt);
    m.def("get_block_m_for_mega_moe", &get_block_m_for_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_tokens"),
          pybind11::arg("num_topk"), pybind11::arg("mma_type"),
          pybind11::arg("config") = std::nullopt);
    m.def("get_schedule_config_for_mega_moe", &get_schedule_config_for_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_tokens"),
          pybind11::arg("num_topk"), pybind11::arg("hidden"),
          pybind11::arg("intermediate_hidden"), pybind11::arg("num_sms"),
          pybind11::arg("mma_type"), pybind11::arg("config") = std::nullopt);
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("mma_type"), pybind11::arg("activation"),
          pybind11::arg("num_shared_experts") = 0,
          pybind11::arg("config") = std::nullopt);
    m.def("fp4_fp4_mega_moe", &nvfp4::fp4_fp4_mega_moe,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("shared_l1_weights"), pybind11::arg("shared_l2_weights"),
          pybind11::arg("x_bf16"),
          pybind11::arg("cumulative_local_expert_recv_stats"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("recipe"),
          pybind11::arg("activation"), pybind11::arg("activation_clamp"),
          pybind11::arg("fast_math"),
          pybind11::arg("l1_alphas"), pybind11::arg("l2_alphas"),
          pybind11::arg("a2_scales"), pybind11::arg("routed_scaling_factor"),
          pybind11::arg("num_ring_tokens") = std::nullopt,
          pybind11::arg("num_sf_ring_tokens") = std::nullopt,
          pybind11::arg("config") = std::nullopt);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("shared_l1_weights"), pybind11::arg("shared_l2_weights"),
          pybind11::arg("cumulative_local_expert_recv_stats"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("recipe"),
          pybind11::arg("activation"), pybind11::arg("activation_clamp"),
          pybind11::arg("fast_math"),
          pybind11::arg("situ_beta"), pybind11::arg("situ_linear_beta"),
          pybind11::arg("num_ring_tokens") = std::nullopt,
          pybind11::arg("num_sf_ring_tokens") = std::nullopt,
          pybind11::arg("profiler_buf") = std::nullopt,
          pybind11::arg("profiler_max_records") = 0,
          pybind11::arg("config") = std::nullopt);
    m.def("bf16_mega_moe", &bf16_mega_moe,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("shared_l1_weights"), pybind11::arg("shared_l2_weights"),
          pybind11::arg("cumulative_local_expert_recv_stats"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("activation"), pybind11::arg("activation_clamp"),
          pybind11::arg("fast_math"),
          pybind11::arg("num_ring_tokens") = std::nullopt,
          pybind11::arg("config") = std::nullopt);
    m.def("mega_moe_pre_dispatch", &sm100_mega_moe_pre_dispatch,
          pybind11::arg("x"), pybind11::arg("topk_idx"), pybind11::arg("topk_weights"),
          pybind11::arg("buf_x"), pybind11::arg("buf_x_sf"),
          pybind11::arg("buf_topk_idx"), pybind11::arg("buf_topk_weights"),
          pybind11::arg("mma_type") = "fp4xfp4", pybind11::arg("weight_scale") = 1.0,
          pybind11::arg("inv_global_scale") = 1.0,
          pybind11::arg("buf_x_scales") = std::nullopt);
}

} // namespace deep_gemm::mega
