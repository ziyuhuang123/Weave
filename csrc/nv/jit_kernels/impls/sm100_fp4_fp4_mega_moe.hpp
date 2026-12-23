#pragma once

#include <format>
#include <sstream>
#include <torch/python.h>

#include "../../jit/compile_only.hpp"
#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/host_fast_path.hpp"
#include "runtime_utils.hpp"

#include <deep_gemm/layout/nvfp4_mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../heuristics/nvfp4_mega_moe.hpp"

namespace deep_gemm::nvfp4 {

// ---------------------------------------------------------------------------
// Host launch-plan cache (see utils/host_fast_path.hpp). The plan memoizes the
// heuristic config products, knob macros, kernel source, compiled kernel and
// all TMA descriptors. The key is built from the exact launch inputs (data
// pointers, dtypes, sizes, strides, shape integers, launch config), so a hit
// replays bit-identical kernel arguments. Device code is untouched.
// ---------------------------------------------------------------------------
struct NVFP4Plan {
    std::shared_ptr<deep_jit::cuda::Kernel> kernel;
    int64_t required_bytes = 0;
    int smem_size = 0, num_threads = 0, num_sms = 0;
    layout::SymBuffer<> sym{};
    // Launch-argument order: l1_acts, l1_acts_sf, l1_weights, l1_weights_sf,
    // l1_output, l2_acts, l2_acts_sf, l2_weights, l2_weights_sf,
    // shared_l1_acts, shared_l1_weights, shared_l1_output, shared_l2_acts,
    // shared_l2_weights.
    CUtensorMap maps[14]{};
    WeaveLaunchConfig cfg;
};

static host_fast::PlanCache<NVFP4Plan> g_nvfp4_plans;

static host_fast::Key build_nvfp4_key(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& x_bf16,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int rank_idx, const int num_max_tokens_per_rank,
    const int num_experts_per_rank, const int num_shared_experts,
    const int num_tokens, const int num_topk,
    const int hidden, const int intermediate_hidden,
    const float activation_clamp, const bool fast_math,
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
    key.push_i(num_experts_per_rank * num_ranks);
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
    key.push_tensor(x_bf16);
    return key;
}

static void launch_nvfp4_plan(
    const NVFP4Plan& plan,
    const torch::Tensor& y,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const int num_tokens,
    const float routed_scaling_factor,
    const void* l1_alphas, const void* l2_alphas, const void* a2_scales,
    const bool set_smem_attr) {
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
    const auto opts = jit->default_launch_options.override_with({
        .num_smem_bytes = plan.smem_size,
        .grid_dim = dim3(plan.num_sms, 1, 1),
        .block_dim = dim3(plan.num_threads, 1, 1),
        .cluster_dim = dim3(2, 1, 1),
        .enable_pdl = false,
    });
    host_fast::fast_launch(*plan.kernel, opts, set_smem_attr,
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        num_tokens,
        routed_scaling_factor,
        l1_alphas, l2_alphas, a2_scales,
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
        plan.maps[13]);
}

// Original per-call body, factored so it can either run every call
// (WEAVE_HOST_FAST_PATH=0) or fill a plan on a cache miss. Statement order and
// every DG_HOST_ASSERT are preserved; only the final launch moved out.
static std::shared_ptr<NVFP4Plan> build_nvfp4_plan(
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    // BF16 shared expert tensors: `shared_l1_acts` is the caller-provided BF16 `x`,
    // `shared_l2_acts` is the BF16 intermediate view sliced from the symmetric buffer
    const torch::Tensor& shared_l1_acts, const torch::Tensor& shared_l2_acts,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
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
    const int64_t required_bytes) {
    auto plan = std::make_shared<NVFP4Plan>();
    plan->cfg = launch_config;
    plan->required_bytes = required_bytes;
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    // Heuristics
    HOST_PROF_SCOPE(NV_CONFIG);
    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens, launch_config);
    HOST_PROF_STOP(NV_CONFIG);

    // View all packed-FP4 tensors as raw bytes: TMA moves plain byte rows, so the
    // K dimensions below are all `elements / 2`
    HOST_PROF_SCOPE(NV_TMA);
    constexpr int kGranK = 16;
    const auto l1_weights_bytes = l1_weights.view(torch::kUInt8);
    const auto l2_weights_bytes = l2_weights.view(torch::kUInt8);
    const int block_k_bytes = config.block_k / 2;
    const int sf_smem_outer_dim = config.block_k / (kGranK * 4);

    // Make tensormap
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden / 2, config.num_ring_tokens,
                                                     block_k_bytes, config.load_block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        config.num_sf_ring_tokens, hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l1_weights = make_tma_2d_desc(l1_weights_bytes,
                                                        hidden / 2, num_experts_per_rank * intermediate_hidden * 2,
                                                        block_k_bytes, config.load_block_n,
                                                        static_cast<int>(l1_weights_bytes.stride(-2)),
                                                        config.swizzle_weights_mode);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_weights_sf,
                                                           intermediate_hidden * 2, hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim);
    // NOTES: L1 output and L2 activations are essentially the same tensor.
    // Post-SwiGLU output has half the N width (`BLOCK_N / 2` elements = `BLOCK_N / 4`
    // bytes per input tile); the store box is small, so no swizzling is applied
    const auto tensor_map_l1_output = make_tma_2d_desc(l2_acts,
                                                       intermediate_hidden / 2, config.num_ring_tokens,
                                                       config.block_n / 4, config.store_block_m,
                                                       static_cast<int>(l2_acts.stride(-2)),
                                                       0);
    const auto tensor_map_l2_acts = make_tma_2d_desc(l2_acts,
                                                     intermediate_hidden / 2, config.num_ring_tokens,
                                                     block_k_bytes, config.load_block_m,
                                                     static_cast<int>(l2_acts.stride(-2)),
                                                     config.swizzle_acts_mode);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        config.num_sf_ring_tokens, intermediate_hidden,
                                                        config.sf_block_m, kGranK,
                                                        1, 0, 0, false,
                                                        sf_smem_outer_dim);
    const auto tensor_map_l2_weights = make_tma_2d_desc(l2_weights_bytes,
                                                        intermediate_hidden / 2, num_experts_per_rank * hidden,
                                                        block_k_bytes, config.load_block_n,
                                                        static_cast<int>(l2_weights_bytes.stride(-2)),
                                                        config.swizzle_weights_mode);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_weights_sf,
                                                           hidden, intermediate_hidden,
                                                           config.block_n, kGranK,
                                                           num_experts_per_rank, 0, 0, false,
                                                           sf_smem_outer_dim);

    // BF16 shared expert descriptors: same 128B tiles hold `block_k / 4` BF16 elements.
    // With no shared work they fall back to routed maps so an empty local-token tensor
    // never passes a null base pointer to cuTensorMapEncodeTiled.
    const int shared_block_k = config.block_k / 4;
    const bool has_shared_work = num_shared_experts > 0 and num_tokens > 0;
    const auto tensor_map_shared_l1_acts = has_shared_work ? make_tma_2d_desc(
        shared_l1_acts,
        // `shared_l1_acts` is the caller's current-token tensor, not a
        // capacity-sized symmetric buffer.  Describe its real row extent so
        // TMA zero-fills the partial M tile instead of reading past storage.
        hidden, num_tokens,
        shared_block_k, config.load_block_m,
        static_cast<int>(shared_l1_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_acts;
    const auto tensor_map_shared_l1_weights = has_shared_work ? make_tma_2d_desc(
        shared_l1_weights,
        hidden, shared_intermediate_hidden * 2,
        shared_block_k, config.load_block_n,
        static_cast<int>(shared_l1_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l1_weights;
    const auto tensor_map_shared_l1_output = has_shared_work ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        config.block_n / 2, config.store_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l1_output;
    const auto tensor_map_shared_l2_acts = has_shared_work ? make_tma_2d_desc(
        shared_l2_acts,
        shared_intermediate_hidden, num_max_tokens_per_rank,
        shared_block_k, config.load_block_m,
        static_cast<int>(shared_l2_acts.stride(-2)),
        config.swizzle_acts_mode) : tensor_map_l2_acts;
    const auto tensor_map_shared_l2_weights = has_shared_work ? make_tma_2d_desc(
        shared_l2_weights,
        shared_intermediate_hidden, hidden,
        shared_block_k, config.load_block_n,
        static_cast<int>(shared_l2_weights.stride(-2)),
        config.swizzle_weights_mode) : tensor_map_l2_weights;
    HOST_PROF_STOP(NV_TMA);

    const auto num_sms = runtime->get_num_sms();

    // Unified knob mirror.  The host resolver already validated these; the
    // defines below are what the kernel translation unit consumes (CTA-0
    // cost model via weave::default_weave_knobs, plus the dispatch pull
    // throttle and the ring / thread-layout static asserts).
    HOST_PROF_SCOPE(NV_MACROS);
    const auto& knobs = config.knobs;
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
    knob_macros << "#define WEAVE_TMEM_PIPELINE_MODE " << weave_knobs::resolve_tmem_pipeline_mode(
        knobs, static_cast<uint32_t>(config.block_m)) << "\n";
    knob_macros << "#define WEAVE_HEAD_PULL_CHUNK " << knobs.head_pull_chunk << "\n";
    knob_macros << "#define WEAVE_LOCAL_SCATTER_DEDUP " << knobs.local_scatter_dedup << "\n";
    knob_macros << "#define WEAVE_ADAPT_BM " << knobs.adapt_bm << "\n";
    knob_macros << "#define WEAVE_BLOCK_M_L1 " << knobs.block_m_l1 << "\n";
    knob_macros << "#define WEAVE_BLOCK_M_L2 " << knobs.block_m_l2 << "\n";
    knob_macros << "#define WEAVE_STORE_BLOCK_M_L1 " << config.store_block_m << "\n";
    knob_macros << "#define WEAVE_DISPATCH_ACTIVE_SMS " << knobs.dispatch_active_sms << "\n";
    knob_macros << "#define WEAVE_SCATTER_OWNER " << knobs.scatter_owner << "\n";
    knob_macros << "#define WEAVE_SCATTER_STAGING " << knobs.scatter_staging << "\n";
    knob_macros << "#define WEAVE_COMBINE_SYNC_CHUNK " << knobs.combine_sync_chunk << "\n";
    knob_macros << "#define WEAVE_EPI_REG_STAGES " << weave::resolve_epi_reg_stages(
        knobs, static_cast<uint32_t>(config.block_m),
        weave_knobs::resolve_tmem_pipeline_mode(knobs, static_cast<uint32_t>(config.block_m))) << "\n";
    knob_macros << "#define WEAVE_SCHED_L2_RATIO " << knobs.sched_l2_ratio << "\n";
    knob_macros << "#define WEAVE_REG_BALANCE " << knobs.reg_balance << "\n";
    // Overlap the routing-weight peer read with the data/SF pull round trip (default ON;
    // verified bit-identical and faster on small/medium H with zero cross-model regressions).
    knob_macros << "#define WEAVE_PULL_EARLY_WEIGHT " << launch_config.get_single<int>("WEAVE_PULL_EARLY_WEIGHT", 1) << "\n";
    HOST_PROF_STOP(NV_MACROS);

    HOST_PROF_SCOPE(NV_FORMAT);
    const std::string kernel_source = std::format(R"(
{}
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe.cuh>

using namespace deep_gemm::nvfp4;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp4_fp4_mega_moe_impl<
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
        config.store_block_m,
        config.sf_block_m, config.sf_block_n,
        config.num_ring_tokens,
        config.num_sf_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string(activation_clamp),
        fast_math ? "true" : "false");
    HOST_PROF_STOP(NV_FORMAT);

    // Compile-only mode (`WEAVE_JIT_COMPILE_ONLY=1`): build the cubin but never load or launch it,
    // so any target arch / SM count can be compiled on any device.
    HOST_PROF_SCOPE(NV_COMPILE);
    if (compile_only) {
        jit->compile_without_load("sm100_fp4_fp4_mega_moe", kernel_source);
        return plan;
    }
    plan->kernel = jit->compile("sm100_fp4_fp4_mega_moe", kernel_source);
    HOST_PROF_STOP(NV_COMPILE);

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
    plan->maps[10] = tensor_map_shared_l1_weights;
    plan->maps[11] = tensor_map_shared_l1_output;
    plan->maps[12] = tensor_map_shared_l2_acts;
    plan->maps[13] = tensor_map_shared_l2_weights;
    return plan;
}

} // namespace deep_gemm::nvfp4