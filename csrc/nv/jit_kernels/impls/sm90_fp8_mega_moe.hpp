#pragma once

#include "sm90_fp8_mega_moe_args.hpp"

namespace deep_gemm {

static inline WeaveSm90FastPlanKey make_weave_sm90_fast_plan_key(
    const int device_idx,
    const int rank_idx,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const void* sym_buf_ptr,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const int num_max_tokens_per_rank,
    const int num_experts_per_rank,
    const int num_tokens,
    const int num_global_tokens,
    const int num_sms,
    const int num_topk,
    const int hidden,
    const int intermediate_hidden,
    const float activation_clamp,
    const bool fast_math,
    const int prof_mode = 0,
    const uint64_t weave_cfg_hash = 0
) {
    WeaveSm90FastPlanKey k{};
    k.device_idx = device_idx;
    k.rank_idx = rank_idx;
    k.num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    k.num_experts = num_experts_per_rank * k.num_ranks;
    k.num_max_tokens_per_rank = num_max_tokens_per_rank;
    k.num_tokens = num_tokens;
    k.num_global_tokens = num_global_tokens;
    k.num_sms = num_sms;
    k.num_topk = num_topk;
    k.hidden = hidden;
    k.intermediate_hidden = intermediate_hidden;
    std::memcpy(&k.clamp_bits, &activation_clamp, sizeof(uint32_t));
    k.fast_math = fast_math;
    k.sym_buf_ptr = sym_buf_ptr;
    k.l1_w_ptr = l1_weights.data_ptr();
    k.l2_w_ptr = l2_weights.data_ptr();
    k.l1_w_stride0 = l1_weights.stride(0);
    k.l1_w_stride1 = l1_weights.stride(1);
    k.l2_w_stride0 = l2_weights.stride(0);
    k.l2_w_stride1 = l2_weights.stride(1);
    for (size_t i = 0; i < sym_buffer_ptrs.size() and i < k.sym_ptrs.size(); ++ i)
        k.sym_ptrs[i] = sym_buffer_ptrs[i];
    k.weave_cfg_hash = weave_cfg_hash;
    k.prof_mode = prof_mode;
    return k;
}

static void sm90_fp8_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const std::optional<torch::Tensor> cumulative_local_expert_recv_stats,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const float& activation_clamp,
    const bool& fast_math,
    const torch::Tensor* sym_buffer_opt = nullptr,
    const int sm90_weave_prof_mode = 0,
    uint64_t* const sm90_weave_prof_dev_ptr = nullptr,
    const WeaveLaunchConfig& weave_cfg = WeaveLaunchConfig::startup_env(),
    const int& num_global_tokens = -1,
    const std::string& phase_only = std::string(),
    const int64_t num_required_bytes = 0
) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_padded_sf_pool_tokens = static_cast<int>(l1_acts_sf.size(0));

    // Resolve hardware, generic fallback, phase schedules, and numerical modes
    // once. The runtime only consumes the resulting complete launch config.
    const int num_sms = runtime->get_num_sms();
    const Sm90MoeHeuristicInput heuristic_input {
        num_sms,
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk,
        hidden, intermediate_hidden,
        num_padded_sf_pool_tokens,
        num_global_tokens
    };
    const auto launch_config = select_mega_moe_sm90(heuristic_input, &weave_cfg);
    const auto& l1_config = launch_config.l1;
    const auto& l2_config = launch_config.l2;
    // The SM90 symmetric pool reserves `kMaxCandidateBlockM - 1` padding rows per
    // expert and aligns to `kLCMCandidateBlockM`; a BLOCK_M outside that envelope
    // (e.g. 240/256) under-sizes the pool or leaves a non-divisible ring.
    for (const int bm: {l1_config.block_m, l2_config.block_m}) {
        DG_HOST_ASSERT(bm > 0 and bm <= layout::nv_moe::kMaxCandidateBlockM and
                       layout::nv_moe::kLCMCandidateBlockM % bm == 0);
    }
    // Resolve the Weave SM90 knob spec once and thread it through both
    // combine-smem validation and tensormap construction (zero ambient env reads).
    const auto weave_spec = get_weave_sm90_spec(&heuristic_input, &weave_cfg);
    const auto combine_smem_before_barriers =
        get_sm90_moe_pre_barrier_smem_size_for_combine(
            heuristic_input, l2_config, &weave_spec);
    if (not layout::is_sm90_moe_combine_vectorization_legal(
            static_cast<uint32_t>(hidden),
            static_cast<uint32_t>(l2_config.num_epilogue_threads / 32),
            combine_smem_before_barriers,
            static_cast<uint32_t>(sizeof(nv_bfloat16)),
            static_cast<uint32_t>(sizeof(nv_bfloat16))))
        DG_HOST_UNREACHABLE(
            "SM90 FP8 MegaMoE hidden size is incompatible with the selected combine vectorization");

    // Tensormap construction
    // Acts/weights: standard 2D TMA descriptors (FP8 K-major).
    // Activation SF: per-128 channel float for L1, per-64 for L2 (MN-major, no swizzle).
    // Weight SF: block (128, 128) raw float pointer (no TMA descriptor).
    constexpr int kGranK = 128;
    constexpr int kL2ActsSFGranK = 64;
    constexpr int kTMATileK = 128;
    constexpr int kMaxTMABoxN = 256;
    const int num_epilogue_warpgroups_h = l1_config.num_epilogue_threads / 128;
    const auto wg_layout = layout::get_sm90_moe_warpgroup_layout(
        l1_config.block_m, l1_config.block_n, num_epilogue_warpgroups_h);
    const int wg_block_m = static_cast<int>(wg_layout.block_m);
    const int wg_block_n = static_cast<int>(wg_layout.block_n);
    const int wg_l1_out_block_n = wg_block_n / 2;
    const bool use_adapt_bm_l1 = weave_spec.enabled and weave_spec.get_int("adapt_bm_dev", 0) > 0 and
                                 l1_config.swap_ab and l1_config.block_m == 64 and
                                 layout::get_sm90_moe_warpgroup_layout(
                                     l1_config.block_m, l1_config.block_n,
                                     l1_config.num_epilogue_threads / 128).split_n;
    const bool use_adapt_bm_l2 = weave_spec.enabled and weave_spec.get_int("adapt_bm_dev", 0) > 0 and
                                 l2_config.swap_ab and l2_config.block_m == 64 and
                                 layout::get_sm90_moe_warpgroup_layout(
                                     l2_config.block_m, l2_config.block_n,
                                     l2_config.num_epilogue_threads / 128).split_n;
    // A BK256 pipeline stage is represented in shared memory as two adjacent
    // independently-swizzled BK128 TMA tiles. Keep the tensor-map box at 128
    // and issue two copies; the kernel config/scheduler still advances by 256.
    const int l1_tma_block_k = std::min(l1_config.block_k, kTMATileK);
    const int l2_tma_block_k = std::min(l2_config.block_k, kTMATileK);
    const int l1_tma_block_n = std::min(l1_config.block_n, kMaxTMABoxN);
    const int l2_tma_block_n = std::min(l2_config.block_n, kMaxTMABoxN);
    DG_HOST_ASSERT(l1_config.block_k % l1_tma_block_k == 0 and
                   l2_config.block_k % l2_tma_block_k == 0);
    DG_HOST_ASSERT(l1_config.block_n <= 2 * kMaxTMABoxN and
                   l2_config.block_n <= 2 * kMaxTMABoxN and
                   l1_config.block_n % l1_tma_block_n == 0 and
                   l2_config.block_n % l2_tma_block_n == 0);
    const auto tensor_map_l1_acts = make_tma_2d_desc(l1_acts,
                                                     hidden, l1_config.num_max_pool_tokens,
                                                     l1_tma_block_k, use_adapt_bm_l1 ? 16 : l1_config.block_m,
                                                     static_cast<int>(l1_acts.stride(-2)),
                                                     128);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf,
                                                        l1_config.sf_pool_stride_tokens, hidden,
                                                        l1_config.block_m, kGranK,
                                                        1, 0);
    const auto tensor_map_l1_weights = make_tma_2d_desc(l1_weights,
                                                        hidden, num_experts_per_rank * intermediate_hidden * 2,
                                                        l1_tma_block_k, l1_tma_block_n,
                                                        static_cast<int>(l1_weights.stride(-2)),
                                                        128);
    // L1 output (post-SwiGLU FP8): N is halved. The SM90 epilogue writes this
    // staging tile to SMEM as plain row-major bytes, so the TMA store descriptor
    // must use no shared-memory swizzle. Later L2 TMA loads may still swizzle
    // from this row-major global buffer into their own SMEM tile.
    // The default TMA store is issued per warpgroup, each writing a WG_BLOCK_M
    // row tile. In split-N mode, two WGs produce different N halves of the same
    // M rows, then one TMA store writes the full 64x128 post-SwiGLU tile.
    const int l1_output_box_n = wg_layout.split_n ? l1_config.block_n / 2 : wg_l1_out_block_n;
    const int l1_output_box_m = wg_layout.split_n ? l1_config.block_m : wg_block_m;
    const auto tensor_map_l1_output = make_tma_2d_desc(l2_acts,
                                                       intermediate_hidden, l1_config.num_max_pool_tokens,
                                                       l1_output_box_n, use_adapt_bm_l1 ? 16 : l1_output_box_m,
                                                       static_cast<int>(l2_acts.stride(-2)),
                                                       0);
    const auto tensor_map_l2_acts = make_tma_2d_desc(l2_acts,
                                                     intermediate_hidden, l2_config.num_max_pool_tokens,
                                                     l2_tma_block_k, use_adapt_bm_l2 ? 16 : l2_config.block_m,
                                                     static_cast<int>(l2_acts.stride(-2)),
                                                     128);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf,
                                                        l2_config.sf_pool_stride_tokens, intermediate_hidden,
                                                        l2_config.block_m, kL2ActsSFGranK,
                                                        1, 0);
    const auto tensor_map_l2_weights = make_tma_2d_desc(l2_weights,
                                                        intermediate_hidden, num_experts_per_rank * hidden,
                                                        l2_tma_block_k, l2_tma_block_n,
                                                        static_cast<int>(l2_weights.stride(-2)),
                                                        128);

    // Stats can be optional
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();

    // Launch
    const bool bf16_scaled_accum = launch_config.numerical.bf16_scaled_accum;
    const SM90FP8MegaMoERuntime::Args args = {
        .num_max_tokens_per_rank = num_max_tokens_per_rank,
        .hidden = hidden, .intermediate_hidden = intermediate_hidden,
        .num_experts = num_experts, .num_topk = num_topk,
        .num_ranks = num_ranks,
        .activation_clamp = activation_clamp,
        .fast_math = fast_math,
        .bf16_scaled_accum = bf16_scaled_accum,
        .kernel_phase = SM90FP8MegaMoERuntime::KernelPhase::Linear1,
        .config = l1_config,
        .y = y.data_ptr(),
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats_ptr,
        .num_tokens = num_tokens,
        .num_global_tokens = num_global_tokens,
        .sym_buffer_ptrs = layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        .tensor_map_l1_acts = tensor_map_l1_acts,
        .tensor_map_l1_acts_sf = tensor_map_l1_acts_sf,
        .tensor_map_l1_weights = tensor_map_l1_weights,
        .l1_weights_sf = l1_weights_sf.data_ptr<float>(),
        .tensor_map_l1_output = tensor_map_l1_output,
        .tensor_map_l2_acts = tensor_map_l2_acts,
        .tensor_map_l2_acts_sf = tensor_map_l2_acts_sf,
        .tensor_map_l2_weights = tensor_map_l2_weights,
        .l2_weights_sf = l2_weights_sf.data_ptr<float>(),
        .options = {},
        .sm90_weave_prof_mode = sm90_weave_prof_mode,
        .sm90_weave_prof_ptr = sm90_weave_prof_dev_ptr,
        .launch_config = weave_cfg
    };
    const auto make_phase_args = [&](const SM90FP8MegaMoERuntime::KernelPhase kernel_phase) {
        auto split_args = args;
        split_args.kernel_phase = kernel_phase;
        split_args.l1_nmajor_for_fused = l1_config.nmajor_schedule;
        const bool use_l2_cfg =
            kernel_phase == SM90FP8MegaMoERuntime::KernelPhase::Linear2 or
            kernel_phase == SM90FP8MegaMoERuntime::KernelPhase::Fused;
        split_args.config = use_l2_cfg ? l2_config : l1_config;
        const bool use_mcast2 =
            kernel_phase == SM90FP8MegaMoERuntime::KernelPhase::Fused and
            weave_spec.enabled and weave_spec.get_int("mcast", 1) == 2 and
            (split_args.config.num_sms % 2 == 0);
        split_args.options = {
            .num_smem_bytes = split_args.config.smem_size,
            .grid_dim = dim3(split_args.config.num_sms, 1, 1),
            .block_dim = dim3(split_args.config.num_dispatch_threads +
                              split_args.config.num_non_epilogue_threads +
                              split_args.config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(use_mcast2 ? 2 : 1, 1, 1),
            .enable_pdl = false,
        };
        return split_args;
    };

    const bool record_fast_plan =
        sym_buffer_opt != nullptr and phase_only.empty() and
        sm90_weave_prof_mode == 0 and sm90_fast_host_enabled(weave_spec);

    if (launch_config.fused_single_kernel) {
        DG_HOST_ASSERT(phase_only.empty() and
                       "phase_only requires the split L1/L2 launch (do not force fused)");
        const auto fused_args = make_phase_args(SM90FP8MegaMoERuntime::KernelPhase::Fused);
        const auto k_fused = SM90FP8MegaMoERuntime::compile_only("sm90_fp8_mega_moe_fused_impl", fused_args);
        const uint64_t t_before_launch = sm90_weave_prof_mode > 0 ? sm90_weave_prof::steady_now_ns() : 0ull;
        SM90FP8MegaMoERuntime::launch_compiled(k_fused, fused_args);
        if (record_fast_plan) {
            // Publish only after the first launch succeeds (and sets dynamic smem
            // attributes) so an exception never exposes a partial cache entry.
            WeaveSm90FastPlanEntry next{};
            next.key = make_weave_sm90_fast_plan_key(
                y.get_device(), rank_idx, sym_buffer_ptrs,
                sym_buffer_opt->data_ptr(), l1_weights, l2_weights,
                num_max_tokens_per_rank, num_experts_per_rank, num_tokens, num_global_tokens,
                runtime->get_num_sms(), num_topk,
                hidden, intermediate_hidden, activation_clamp, fast_math, 0, weave_cfg.key_hash());
            next.cfg = weave_cfg;
            next.required_bytes = num_required_bytes;
            next.is_fused = true;
            next.sym_buffer_arg = fused_args.sym_buffer_ptrs;
            next.tensor_map_l1_acts = tensor_map_l1_acts;
            next.tensor_map_l1_acts_sf = tensor_map_l1_acts_sf;
            next.tensor_map_l1_weights = tensor_map_l1_weights;
            next.tensor_map_l1_output = tensor_map_l1_output;
            next.tensor_map_l2_acts = tensor_map_l2_acts;
            next.tensor_map_l2_acts_sf = tensor_map_l2_acts_sf;
            next.tensor_map_l2_weights = tensor_map_l2_weights;
            next.kernel_0 = k_fused;
            next.options_0 = fused_args.options;
            next.kernel_1.reset();
            next.l1_bm = l1_config.block_m; next.l1_bn = l1_config.block_n; next.l1_bk = l1_config.block_k; next.l1_stages = l1_config.num_stages;
            next.l2_bm = l2_config.block_m; next.l2_bn = l2_config.block_n; next.l2_bk = l2_config.block_k; next.l2_stages = l2_config.num_stages;
            next.valid = true;
            auto [cache, cursor] = get_weave_sm90_fast_plan_tl_cache();
            cache[cursor & 31u] = std::move(next);
            cursor = (cursor + 1u) & 31u;
        }
        if (sm90_weave_prof_mode > 0) {
            const uint64_t t_after_launch = sm90_weave_prof::steady_now_ns();
            sm90_weave_prof::record_launch_timing(
                y.get_device(), t_before_launch, t_after_launch,
                rank_idx, num_ranks, num_experts, num_tokens, num_topk,
                hidden, intermediate_hidden, true, false, sm90_weave_prof_mode,
                l1_config.block_m, l1_config.block_n, l1_config.block_k, l1_config.num_stages,
                l2_config.block_m, l2_config.block_n, l2_config.block_k, l2_config.num_stages,
                weave_spec.enabled ? weave_spec.raw : "__OFFICIAL__");
        }
    } else {
        const auto l1_args = make_phase_args(SM90FP8MegaMoERuntime::KernelPhase::Linear1);
        const auto l2_args = make_phase_args(SM90FP8MegaMoERuntime::KernelPhase::Linear2);
        const auto k_l1 = SM90FP8MegaMoERuntime::compile_only("sm90_fp8_mega_moe_l1_impl", l1_args);
        const auto k_l2 = SM90FP8MegaMoERuntime::compile_only("sm90_fp8_mega_moe_l2_impl", l2_args);
        const uint64_t t_before_launch = sm90_weave_prof_mode > 0 ? sm90_weave_prof::steady_now_ns() : 0ull;
        // phase_only is a measurement hook (tools/gemm_probe.py): it launches exactly one
        // of the two split kernels so a pure per-phase GEMM time can be timed.  The
        // production path always leaves it empty and launches both.
        if (phase_only.empty() or phase_only == "l1")
            SM90FP8MegaMoERuntime::launch_compiled(k_l1, l1_args);
        if (phase_only.empty() or phase_only == "l2")
            SM90FP8MegaMoERuntime::launch_compiled(k_l2, l2_args);
        if (record_fast_plan) {
            WeaveSm90FastPlanEntry next{};
            next.key = make_weave_sm90_fast_plan_key(
                y.get_device(), rank_idx, sym_buffer_ptrs,
                sym_buffer_opt->data_ptr(), l1_weights, l2_weights,
                num_max_tokens_per_rank, num_experts_per_rank, num_tokens, num_global_tokens,
                runtime->get_num_sms(), num_topk,
                hidden, intermediate_hidden, activation_clamp, fast_math, 0, weave_cfg.key_hash());
            next.cfg = weave_cfg;
            next.required_bytes = num_required_bytes;
            next.is_fused = false;
            next.sym_buffer_arg = l1_args.sym_buffer_ptrs;
            next.tensor_map_l1_acts = tensor_map_l1_acts;
            next.tensor_map_l1_acts_sf = tensor_map_l1_acts_sf;
            next.tensor_map_l1_weights = tensor_map_l1_weights;
            next.tensor_map_l1_output = tensor_map_l1_output;
            next.tensor_map_l2_acts = tensor_map_l2_acts;
            next.tensor_map_l2_acts_sf = tensor_map_l2_acts_sf;
            next.tensor_map_l2_weights = tensor_map_l2_weights;
            next.kernel_0 = k_l1;
            next.options_0 = l1_args.options;
            next.kernel_1 = k_l2;
            next.options_1 = l2_args.options;
            next.l1_bm = l1_config.block_m; next.l1_bn = l1_config.block_n; next.l1_bk = l1_config.block_k; next.l1_stages = l1_config.num_stages;
            next.l2_bm = l2_config.block_m; next.l2_bn = l2_config.block_n; next.l2_bk = l2_config.block_k; next.l2_stages = l2_config.num_stages;
            next.valid = true;
            auto [cache, cursor] = get_weave_sm90_fast_plan_tl_cache();
            cache[cursor & 31u] = std::move(next);
            cursor = (cursor + 1u) & 31u;
        }
        if (sm90_weave_prof_mode > 0) {
            const uint64_t t_after_launch = sm90_weave_prof::steady_now_ns();
            sm90_weave_prof::record_launch_timing(
                y.get_device(), t_before_launch, t_after_launch,
                rank_idx, num_ranks, num_experts, num_tokens, num_topk,
                hidden, intermediate_hidden, false, false, sm90_weave_prof_mode,
                l1_config.block_m, l1_config.block_n, l1_config.block_k, l1_config.num_stages,
                l2_config.block_m, l2_config.block_n, l2_config.block_k, l2_config.num_stages,
                weave_spec.enabled ? weave_spec.raw : "__OFFICIAL__");
        }
    }
}

} // namespace deep_gemm
