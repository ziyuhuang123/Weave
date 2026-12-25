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
#include "sm100_fp8_fp4_mega_moe.hpp"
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
        DG_HOST_ASSERT(sm100_fp8_fp4::is_v2_kernel_base(cfg));
        return sm100_fp8_fp4::get_token_alignment(cfg);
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
        DG_HOST_ASSERT(sm100_fp8_fp4::is_v2_kernel_base(cfg));
        return sm100_fp8_fp4::get_block_m(num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk, mma_type, cfg);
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
    return sm100_fp8_fp4::get_schedule_config(num_ranks, num_experts, num_max_tokens_per_rank,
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
            DG_HOST_ASSERT(sm100_fp8_fp4::is_v2_kernel_base(cfg_base));
            return sm100_fp8_fp4::get_symm_buffer_size(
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

} // namespace deep_gemm::mega
