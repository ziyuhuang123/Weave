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

#include "plan_cache.hpp"

namespace deep_gemm::sm100_fp8_fp4 {

// Original per-call body, factored so it can either run every call
// (WEAVE_HOST_FAST_PATH=0) or fill a plan on a cache miss. Statement order and
// every DG_HOST_ASSERT are preserved; only the final launch moved out.
static std::shared_ptr<V2Plan> build_v2_plan(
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
    const WeaveLaunchConfig& cfg,
    const bool compile_only) {
    auto plan = std::make_shared<V2Plan>();
    plan->cfg = cfg;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_experts == num_experts_per_rank * num_ranks);
    const std::string mma_type = l1_weights.scalar_type() == torch::kFloat8_e4m3fn ? "fp8xfp8" : "fp8xfp4";

    // Adopted from B3V2_glm 590a363: the two public knobs with no SM10x v2 structure must be refused
    // explicitly before launch, never silently dropped.
    const auto lower_ascii = [](std::string s) {
        for (char& c: s)
            if (c >= 'A' and c <= 'Z')
                c = static_cast<char>(c - 'A' + 'a');
        return s;
    };
    if (const char* precision_raw = cfg.raw("WEAVE_PRECISION_MODE")) {
        const std::string precision = lower_ascii(precision_raw);
        const bool is_auto = precision == "auto" or precision == "-1";
        if (not is_auto) {
            const bool wants_fp4 = precision == "fp8xfp4" or precision == "0";
            const bool wants_fp8 = precision == "fp8xfp8" or precision == "2";
            DG_HOST_ASSERT((wants_fp4 or wants_fp8) and
                           "WEAVE_PRECISION_MODE: the v2 fp8_fp4 base supports fp8xfp4 (weights float_e2m1) and "
                           "fp8xfp8 (weights float_e4m3); fp4xfp4 and bf16 have no v2 kernel");
            DG_HOST_ASSERT(((wants_fp4 and mma_type == "fp8xfp4") or (wants_fp8 and mma_type == "fp8xfp8")) and
                           "WEAVE_PRECISION_MODE contradicts the weight dtype: pass auto or the mode matching "
                           "l1_weights.scalar_type()");
        }
    }
    if (const char* cu_wave_raw = cfg.raw("WEAVE_CU_WAVE_SPLIT")) {
        const std::string cu_wave = lower_ascii(cu_wave_raw);
        DG_HOST_ASSERT((cu_wave == "0" or cu_wave == "auto" or cu_wave == "off") and
                       "WEAVE_CU_WAVE_SPLIT has no v2 fp8xfp4 meaning: SM10x has no CU wavefronts "
                       "(the knob only exists for MI308X/H20 EP8)");
    }

    HOST_PROF_SCOPE(V2_LAYOUT);
    const auto [num_required_bytes, slice] = num_ring_tokens_opt.has_value()
        ? build_buffer_and_slicer(
              num_ranks, num_experts,
              num_max_tokens_per_rank, num_topk,
              hidden, intermediate_hidden,
              mma_type, "swiglu", num_shared_experts,
              num_ring_tokens_opt.value(),
              num_sf_ring_tokens_opt.value_or(0))
        : get_symm_buffer_size(
              num_ranks, num_experts,
              num_max_tokens_per_rank, num_topk,
              hidden, intermediate_hidden,
              mma_type, "swiglu", num_shared_experts, cfg);
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));

    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf] = slice(sym_buffer);
    (void) x; (void) x_sf; (void) topk_idx; (void) topk_weights;

    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    HOST_PROF_STOP(V2_LAYOUT);

    const auto num_sms = runtime->get_num_sms();

    HOST_PROF_SCOPE(V2_CONFIG);
    const auto config = get_config_v2(
        num_ranks, num_experts, num_experts_per_rank,
        num_shared_experts,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        MmaKind::MXFP8FP4,
        num_sms,
        cfg);

    constexpr int kGranK = 32;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);
    HOST_PROF_STOP(V2_CONFIG);
    HOST_PROF_SCOPE(V2_TMA);
    const auto tensor_map_l1_acts = make_tma_2d_desc_v2(
        l1_acts,
        hidden, config.num_ring_tokens,
        config.block_k, config.load_block_m,
        static_cast<int>(l1_acts.stride(-2)),
        config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc_v2(
        l1_acts_sf,
        config.num_sf_ring_tokens, hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(l1_acts_sf.stride(-1)));
    const auto tensor_map_l1_weights = make_tma_weights_3d_desc_v2(
        l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc_v2(
        l1_weights_sf,
        intermediate_hidden * 2, hidden,
        config.block_n, kGranK,
        num_experts_per_rank, sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1)));
    const auto tensor_map_l1_output = make_tma_2d_desc_v2(
        l2_acts,
        intermediate_hidden, config.num_ring_tokens,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(l2_acts.stride(-2)),
        config.swizzle_acts_mode / 2);
    const auto tensor_map_l2_acts = make_tma_2d_desc_v2(
        l2_acts,
        intermediate_hidden, config.num_ring_tokens,
        config.block_k, config.load_block_m,
        static_cast<int>(l2_acts.stride(-2)),
        config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc_v2(
        l2_acts_sf,
        config.num_sf_ring_tokens, intermediate_hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(l2_acts_sf.stride(-1)));
    const auto tensor_map_l2_weights = make_tma_weights_3d_desc_v2(
        l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc_v2(
        l2_weights_sf,
        hidden, intermediate_hidden,
        config.block_n, kGranK,
        num_experts_per_rank, sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1)));

    const auto tensor_map_shared_l1_acts = num_shared_experts > 0 ? make_tma_2d_desc_v2(
        shared_l1_acts,
        hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l1_acts_sf,
        static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l1_acts_sf.stride(-1))) : tensor_map_l1_acts_sf;
    const auto tensor_map_shared_l1_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc_v2(shared_l1_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode)
        : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l1_weights_sf,
        shared_intermediate_hidden * 2, hidden,
        config.block_n, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l1_weights_sf.stride(-1))) : tensor_map_l1_weights_sf;
    const auto tensor_map_shared_l1_output = num_shared_experts > 0 ? make_tma_2d_desc_v2(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode / 2) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = num_shared_experts > 0 ? make_tma_2d_desc_v2(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_acts_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l2_acts_sf,
        static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
        config.sf_block_m, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l2_acts_sf.stride(-1))) : tensor_map_l2_acts_sf;
    const auto tensor_map_shared_l2_weights = num_shared_experts > 0 ?
        make_tma_weights_2d_desc_v2(shared_l2_weights, config.block_k, config.load_block_n, config.swizzle_weights_mode)
        : tensor_map_l2_weights;
    const auto tensor_map_shared_l2_weights_sf = num_shared_experts > 0 ? make_tma_sf_desc_v2(
        shared_l2_weights_sf,
        hidden, shared_intermediate_hidden,
        config.block_n, kGranK,
        1, sf_smem_outer_dim, static_cast<int>(shared_l2_weights_sf.stride(-1))) : tensor_map_l2_weights_sf;

    const torch::Tensor* act_tensors[] = {&l1_acts, &l2_acts, &shared_l1_acts, &shared_l2_acts};
    auto& partial_act_maps = plan->partial;
    constexpr auto kRowStep = layout::inference::MegaMoEPartialActMaps::kRowStep;
    for (int phase_idx = 0; phase_idx < (num_shared_experts > 0 ? 4 : 2); ++ phase_idx) {
        const auto& tensor = *act_tensors[phase_idx];
        for (int row_idx = 1; row_idx * static_cast<int>(kRowStep) < config.load_block_m; ++ row_idx) {
            partial_act_maps.maps[phase_idx][row_idx - 1] = make_tma_2d_desc_v2(
                tensor, static_cast<int>(tensor.size(1)), static_cast<int>(tensor.size(0)),
                config.block_k, row_idx * kRowStep,
                static_cast<int>(tensor.stride(0)), config.swizzle_acts_mode);
        }
    }

    HOST_PROF_STOP(V2_TMA);
    HOST_PROF_SCOPE(V2_FORMAT);
    const auto kernel_source = std::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_inference_impl<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {}, {},
        {}, {}, {},
        {}, {},
        {},
        {}, {},
        {}, {},
        {}, {}, {},
        {}, {}, {}, {},
        {}, {}, {}, {}, {}, {}, {}, {}, {}
    >);
}};
)",
        num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        config.block_m, config.block_n, config.block_k,
        config.store_block_m,
        config.sf_block_m, config.sf_block_n,
        config.num_ring_tokens,
        config.num_sf_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull, config.num_pull_tokens,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string_float_v2(activation_clamp),
        fast_math ? "true" : "false",
        "false",
        to_string_dtype_v2(l1_weights.scalar_type()),
        y.scalar_type() == torch::kFloat ? "float" : "nv_bfloat16",
        config.reg_pull_bytes,
        config.dispatch_active_sms,
        config.store_block_m_l2,
        config.pull_locate,
        config.pull_chain,
        config.weight_l2_hint,
        config.sched_scan_mode,
        config.v_head,
        config.ready_group_size,
        config.dedup_mode,
        config.scatter_owner,
        config.scatter_staging,
        config.scatter_active_sms,
        config.scatter_warps,
        config.num_epilogue_stages,
        config.spin_backoff_ns);
    HOST_PROF_STOP(V2_FORMAT);

    HOST_PROF_SCOPE(V2_COMPILE);
    if (compile_only) {
        jit->compile_without_load("sm100_fp8_fp4_mega_moe_v2", kernel_source);
        return plan;
    }
    plan->kernel = jit->compile("sm100_fp8_fp4_mega_moe_v2", kernel_source);
    HOST_PROF_STOP(V2_COMPILE);

    plan->required_bytes = num_required_bytes;
    plan->smem_size = config.smem_size;
    plan->num_threads = config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads;
    plan->num_sms = num_sms;
    plan->sym = layout::SymBuffer<>(sym_buffer_ptrs, rank_idx);
    plan->maps[0] = tensor_map_l1_acts;
    plan->maps[1] = tensor_map_l1_acts_sf;
    plan->maps[2] = tensor_map_l1_weights;
    plan->maps[3] = tensor_map_l1_weights_sf;
    plan->maps[4] = tensor_map_l1_output;
    plan->maps[5] = tensor_map_l2_acts;
    plan->maps[6] = tensor_map_l2_acts_sf;
    plan->maps[7] = tensor_map_l2_weights;
    plan->maps[8] = tensor_map_l2_weights_sf;
    plan->maps[9] = tensor_map_shared_l1_acts;
    plan->maps[10] = tensor_map_shared_l1_acts_sf;
    plan->maps[11] = tensor_map_shared_l1_weights;
    plan->maps[12] = tensor_map_shared_l1_weights_sf;
    plan->maps[13] = tensor_map_shared_l1_output;
    plan->maps[14] = tensor_map_shared_l2_acts;
    plan->maps[15] = tensor_map_shared_l2_acts_sf;
    plan->maps[16] = tensor_map_shared_l2_weights;
    plan->maps[17] = tensor_map_shared_l2_weights_sf;
    return plan;
}

} // namespace deep_gemm::sm100_fp8_fp4
