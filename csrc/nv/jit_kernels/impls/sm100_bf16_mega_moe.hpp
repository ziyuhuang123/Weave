#pragma once

#include <format>
#include <sstream>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/python.h>

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../jit/compile_only.hpp"
#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/host_fast_path.hpp"
#include "../heuristics/mega_moe.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

// Host launch-plan cache for SM100 BF16 MegaMoE (mirrors NVFP4Plan in
// sm100_fp4_fp4_mega_moe.hpp). Caches the compiled kernel, all 10 TMA
// descriptors, launch dimensions and exact WeaveLaunchConfig without touching
// device code or kernel source text.
struct BF16Plan {
    std::shared_ptr<deep_jit::cuda::Kernel> kernel;
    int64_t required_bytes = 0;
    int smem_size = 0, num_threads = 0, num_sms = 0;
    layout::SymBuffer<> sym{};
    // Launch-argument order: l1_acts, l1_weights, l1_output, l2_acts,
    // l2_weights, shared_l1_acts, shared_l1_weights, shared_l1_output,
    // shared_l2_acts, shared_l2_weights.
    CUtensorMap maps[10]{};
    WeaveLaunchConfig cfg;
};

static host_fast::PlanCache<BF16Plan> g_bf16_plans;

static host_fast::Key build_bf16_key(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int rank_idx, const int num_max_tokens_per_rank,
    const int num_experts_per_rank, const int num_shared_experts,
    const int num_tokens, const int num_topk,
    const int hidden, const int intermediate_hidden,
    const float activation_clamp, const bool fast_math,
    const std::optional<int>& num_ring_tokens_opt,
    const WeaveLaunchConfig& cfg) {
    host_fast::Key key;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    key.push_i(num_ranks);
    key.push_i(rank_idx);
    key.push_ptr(sym_buffer.data_ptr());
    key.push_i(static_cast<int64_t>(sym_buffer.nbytes()));
    for (int i = 0; i < num_ranks; ++ i) key.push_i(sym_buffer_ptrs[i]);
    key.push_i(num_max_tokens_per_rank);
    key.push_i(num_experts_per_rank * num_ranks);
    key.push_i(num_experts_per_rank);
    key.push_i(num_shared_experts);
    key.push_i(num_tokens);
    key.push_i(num_topk);
    key.push_i(hidden);
    key.push_i(intermediate_hidden);
    key.push_i(num_ring_tokens_opt.has_value() ? 1 : 0);
    key.push_i(num_ring_tokens_opt.value_or(0));
    key.push_i(static_cast<int>(l1_weights.scalar_type()));
    key.push_i(static_cast<int>(y.scalar_type()));
    key.push_f(activation_clamp);
    key.push_i(fast_math ? 1 : 0);
    key.push_i(runtime->get_num_sms());
    key.push_i(static_cast<int>(c10::cuda::current_device()));
    key.push_i(static_cast<int64_t>(cfg.key_hash()));
    key.push_tensor(l1_weights);
    key.push_tensor(l2_weights);
    key.push_tensor(shared_l1_weights);
    key.push_tensor(shared_l2_weights);
    return key;
}

static void launch_bf16_plan(
    const BF16Plan& plan,
    const torch::Tensor& y,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const int num_tokens,
    const bool set_smem_attr) {
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
    // Re-resolve default launch options on every hit (inheriting JIT PDL and
    // current stream defaults, matching the uncached BF16 jit->launch path).
    const auto opts = jit->default_launch_options.override_with({
        .num_smem_bytes = plan.smem_size,
        .grid_dim = dim3(plan.num_sms, 1, 1),
        .block_dim = dim3(plan.num_threads, 1, 1),
        .cluster_dim = dim3(2, 1, 1),
    });
    host_fast::fast_launch(*plan.kernel, opts, set_smem_attr,
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        num_tokens,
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
        plan.maps[9]);
}

static std::shared_ptr<BF16Plan> build_bf16_plan(
    const torch::Tensor& l1_acts, const torch::Tensor& l2_acts,
    const torch::Tensor& shared_l1_acts, const torch::Tensor& shared_l2_acts,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const bool& fast_math,
    const WeaveLaunchConfig& launch_config,
    const bool compile_only,
    const int64_t required_bytes
) {
    auto plan = std::make_shared<BF16Plan>();
    plan->cfg = launch_config;
    plan->required_bytes = required_bytes;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Heuristics
    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, 0, MmaKind::BF16, num_shared_experts, launch_config);

    // Make tensormap
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden, config.num_ring_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l1_weights = make_tma_2d_desc(l1_weights,
                                                        hidden, num_experts_per_rank * intermediate_hidden * 2,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l1_weights.stride(-2)),
                                                        config.swizzle_weights_mode);
    const auto tensor_map_l1_output = make_tma_2d_desc(l2_acts,
                                                       intermediate_hidden, config.num_ring_tokens,
                                                       config.block_n / 2, config.store_block_m_l1,
                                                       static_cast<int>(l2_acts.stride(-2)),
                                                       config.swizzle_acts_mode);
    const auto tensor_map_l2_acts = make_tma_2d_desc(l2_acts,
                                                     intermediate_hidden, config.num_ring_tokens,
                                                     config.block_k, config.load_block_m,
                                                     static_cast<int>(l2_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l2_weights = make_tma_2d_desc(l2_weights,
                                                        intermediate_hidden, num_experts_per_rank * hidden,
                                                        config.block_k, config.load_block_n,
                                                        static_cast<int>(l2_weights.stride(-2)),
                                                        config.swizzle_weights_mode);

    const auto tensor_map_shared_l1_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_acts,
        hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_weights = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l1_weights,
        hidden, shared_intermediate_hidden * 2,
        config.block_k, config.load_block_n,
        static_cast<int>(shared_l1_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_output = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_n / 2, config.store_block_m_l1,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_weights = num_shared_experts > 0 ? make_tma_2d_desc(
        shared_l2_weights,
        shared_intermediate_hidden, hidden,
        config.block_k, config.load_block_n,
        static_cast<int>(shared_l2_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l2_weights;

    const auto num_sms = runtime->get_num_sms();

    // Unified knob mirror.  The host resolver already validated these; the
    // defines below are what the kernel translation unit consumes (CTA-0
    // cost model via weave::default_weave_knobs, the scheduler's L2-kblock /
    // L2-ratio knobs, the dispatch pull throttle and the ring / thread-layout
    // static asserts).
    const auto& knobs = config.knobs;
    // One shared store height: asymmetric L1/L2 store requests cannot be
    // honored by the single STORE_BLOCK_M template and are rejected.
    DG_HOST_ASSERT(config.store_block_m_l2 == config.store_block_m_l1);
    std::ostringstream knob_macros;
    knob_macros << "// WeaveLaunchConfig: " << launch_config.cache_key() << "\n";
    // Single locality domain: this backend has no SM-domain routing.
    knob_macros << "#define WEAVE_LOCALITY_DOMAINS 1\n";
    knob_macros << "#define WEAVE_PRECISION_MODE " << knobs.precision_mode << "u\n";
    if (knobs.override_v_head != weave::kAutoU32)
        knob_macros << "#define WEAVE_V_HEAD " << knobs.override_v_head << "u\n";
    knob_macros << "#define WEAVE_DISPATCH_WARPS " << (config.num_dispatch_threads / 32) << "\n";
    knob_macros << "#define WEAVE_REDUCE_WARPS " << knobs.reduce_warps << "\n";
    knob_macros << "#define WEAVE_SM0_STREAM_SCHED " << knobs.sm0_stream_sched << "\n";
    knob_macros << "#define WEAVE_RUNTIME_POLICY " << (weave_knobs::runtime_policy_enabled(knobs, launch_config) ? 1 : 0) << "\n";
    weave_knobs::emit_cta0_profile_macros(knob_macros, launch_config);
    knob_macros << "#define WEAVE_L2_KBLOCK_DEP " << knobs.l2_kblock_dep << "\n";
    knob_macros << "#define WEAVE_RING_BLOCKS " << knobs.ring_blocks << "\n";
    knob_macros << "#define WEAVE_EARLY_STREAM_REDUCE " << knobs.early_stream_reduce << "\n";
    knob_macros << "#define WEAVE_TMEM_PIPELINE_MODE " << config.tmem_pipeline_mode << "\n";
    knob_macros << "#define WEAVE_HEAD_PULL_CHUNK " << knobs.head_pull_chunk << "\n";
    knob_macros << "#define WEAVE_LOCAL_SCATTER_DEDUP " << knobs.local_scatter_dedup << "\n";
    knob_macros << "#define WEAVE_ADAPT_BM " << knobs.adapt_bm << "\n";
    knob_macros << "#define WEAVE_BLOCK_M_L1 " << knobs.block_m_l1 << "\n";
    knob_macros << "#define WEAVE_BLOCK_M_L2 " << knobs.block_m_l2 << "\n";
    knob_macros << "#define WEAVE_STORE_BLOCK_M_L1 " << config.store_block_m_l1 << "\n";
    knob_macros << "#define WEAVE_DISPATCH_ACTIVE_SMS " << knobs.dispatch_active_sms << "\n";
    knob_macros << "#define WEAVE_SCATTER_OWNER " << knobs.scatter_owner << "\n";
    knob_macros << "#define WEAVE_SCATTER_STAGING " << knobs.scatter_staging << "\n";
    knob_macros << "#define WEAVE_COMBINE_SYNC_CHUNK " << knobs.combine_sync_chunk << "\n";
    knob_macros << "#define WEAVE_EPI_REG_STAGES " << weave::resolve_epi_reg_stages(
        knobs, static_cast<uint32_t>(config.block_m), config.tmem_pipeline_mode) << "\n";
    knob_macros << "#define WEAVE_SCHED_L2_RATIO " << knobs.sched_l2_ratio << "\n";
    knob_macros << "#define WEAVE_REG_BALANCE " << knobs.reg_balance << "\n";

    // Compile
    const auto kernel_source = std::format(R"(
{}
#include <deep_gemm/impls/sm100_bf16_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {}, {}, {},
        {},
        {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {},
        {},
        {}
    >);
}};
)", knob_macros.str(),
        num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        config.block_m, config.block_n, config.block_k,
        config.store_block_m_l1,
        config.num_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string(activation_clamp),
        fast_math ? "true" : "false");

    // Compile-only mode (`WEAVE_JIT_COMPILE_ONLY=1`): build the cubin without
    // loading or launching it (startup variant precompile; mirrors NVFP4).
    if (compile_only) {
        jit->compile_without_load("sm100_bf16_mega_moe", kernel_source);
        return plan;
    }
    plan->kernel = jit->compile("sm100_bf16_mega_moe", kernel_source);
    plan->smem_size = config.smem_size;
    plan->num_threads = config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads;
    plan->num_sms = num_sms;
    plan->sym = layout::SymBuffer<>(sym_buffer_ptrs, rank_idx);
    plan->maps[0] = tensor_map_l1_acts;
    plan->maps[1] = tensor_map_l1_weights;
    plan->maps[2] = tensor_map_l1_output;
    plan->maps[3] = tensor_map_l2_acts;
    plan->maps[4] = tensor_map_l2_weights;
    plan->maps[5] = tensor_map_shared_l1_acts;
    plan->maps[6] = tensor_map_shared_l1_weights;
    plan->maps[7] = tensor_map_shared_l1_output;
    plan->maps[8] = tensor_map_shared_l2_acts;
    plan->maps[9] = tensor_map_shared_l2_weights;
    return plan;
}

static void sm100_bf16_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l2_acts,
    const torch::Tensor& shared_l1_acts, const torch::Tensor& shared_l2_acts,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const bool& fast_math,
    const WeaveLaunchConfig& launch_config = WeaveLaunchConfig::startup_env()
) {
    const auto plan = build_bf16_plan(
        l1_acts, l2_acts, shared_l1_acts, shared_l2_acts,
        l1_weights, l2_weights, shared_l1_weights, shared_l2_weights,
        sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank,
        num_experts_per_rank, num_shared_experts, num_tokens, num_topk,
        hidden, intermediate_hidden, activation_clamp, fast_math,
        launch_config, compile_only_enabled(), 0);
    if (not compile_only_enabled()) {
        launch_bf16_plan(*plan, y, cumulative_local_expert_recv_stats,
                         num_tokens, /*set_smem_attr=*/true);
    }
}

} // namespace deep_gemm
