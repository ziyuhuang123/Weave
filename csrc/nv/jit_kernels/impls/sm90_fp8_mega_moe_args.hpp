#pragma once

#include <format>
#include <torch/python.h>
#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/host_fast_path.hpp"
#include "runtime_utils.hpp"

#include <deep_gemm/layout/nv_moe_workspace.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../heuristics/sm90_mega_moe.hpp"
#include "sm90_weave_profiler_host.hpp"

namespace deep_gemm {

static inline std::atomic<uint64_t>& sm90_jit_launch_epoch() {
    static std::atomic<uint64_t> epoch{0};
    return epoch;
}

static inline std::pair<std::mutex&, std::unordered_map<CUfunction, int>&>
sm90_global_smem_attr_state() {
    static std::mutex mu;
    static std::unordered_map<CUfunction, int> cur_smem;
    return {mu, cur_smem};
}

static inline std::unordered_map<CUfunction, std::pair<uint64_t, int>>&
sm90_tl_smem_high_water() {
    thread_local std::unordered_map<CUfunction, std::pair<uint64_t, int>> hw;
    return hw;
}

// SM90 uses FP8 operands, float scale factors, register-resident WGMMA
// accumulators, and one CTA per scheduled work item.

class SM90FP8MegaMoERuntime final {
public:
    enum class KernelPhase {
        Linear1,
        Linear2,
        Fused
    };

    struct Args {
        int num_max_tokens_per_rank;
        int hidden, intermediate_hidden;
        int num_experts, num_topk;
        int num_ranks;
        float activation_clamp;
        bool fast_math;
        bool bf16_scaled_accum;
        bool l1_nmajor_for_fused = false;
        KernelPhase kernel_phase;
        MegaMoESM90Config config;

        void* y;
        int* cumulative_local_expert_recv_stats;
        int num_tokens;
        int num_global_tokens = -1;
        layout::SymBuffer<> sym_buffer_ptrs;

        CUtensorMap tensor_map_l1_acts;
        CUtensorMap tensor_map_l1_acts_sf;
        CUtensorMap tensor_map_l1_weights;
        const float* l1_weights_sf;
        CUtensorMap tensor_map_l1_output;
        CUtensorMap tensor_map_l2_acts;
        CUtensorMap tensor_map_l2_acts_sf;
        CUtensorMap tensor_map_l2_weights;
        const float* l2_weights_sf;

        deep_jit::cuda::LaunchOptions options;
        int sm90_weave_prof_mode = 0;
        uint64_t* sm90_weave_prof_ptr = nullptr;
        WeaveLaunchConfig launch_config;
    };

    using KernelHandleT = std::decay_t<decltype(jit->compile(std::string{}, std::string{}))>;

    static KernelHandleT compile_only(const std::string& tag, const Args& args) {
        const char* kernel_symbol =
            args.kernel_phase == KernelPhase::Linear1 ? "sm90_fp8_mega_moe_l1_impl" :
            (args.kernel_phase == KernelPhase::Linear2 ? "sm90_fp8_mega_moe_l2_impl" :
             "sm90_fp8_mega_moe_fused_impl");
        const auto phase_template_args =
            args.kernel_phase == KernelPhase::Linear1 ?
                std::format(",\n        {}", args.config.nmajor_schedule ? "true" : "false") :
            (args.kernel_phase == KernelPhase::Linear2 ?
                std::format(",\n        {}, {}, {}",
                            args.config.direct_l2_scatter ? "true" : "false",
                            args.config.nmajor_schedule ? "true" : "false",
                            args.config.one_warp_cleanup ? "true" : "false") :
                std::format(",\n        {}, {}, {}, {}",
                            args.config.direct_l2_scatter ? "true" : "false",
                            args.config.nmajor_schedule ? "true" : "false",
                            args.config.one_warp_cleanup ? "true" : "false",
                            args.l1_nmajor_for_fused ? "true" : "false"));
        const Sm90MoeHeuristicInput compile_heur_input {
            args.config.num_sms,
            args.num_ranks, args.num_experts, args.num_experts / std::max(1, args.num_ranks),
            args.num_max_tokens_per_rank, args.num_tokens, args.num_topk,
            args.hidden, args.intermediate_hidden,
            args.config.num_padded_sf_pool_tokens,
            args.num_global_tokens
        };
        const auto weave_spec = get_weave_sm90_spec(&compile_heur_input, &args.launch_config);
        const auto weave_defs = get_weave_sm90_jit_defines(weave_spec, &args.launch_config);
        const std::string prof_tag = args.sm90_weave_prof_mode > 0 ? std::format("_weaveprof{}", args.sm90_weave_prof_mode) : "";
        const std::string prof_defs = args.sm90_weave_prof_mode > 0 ? std::format("#define SM90_MOE_PROF {}\n", args.sm90_weave_prof_mode) : "";
        const std::string cfg_hdr = std::format("// WeaveLaunchConfig: {}\n", args.launch_config.cache_key());
        return jit->compile(
            tag + get_weave_sm90_tag_suffix(weave_spec, &args.launch_config) + prof_tag,
            cfg_hdr + prof_defs + weave_defs + std::format(R"(
#include <deep_gemm/impls/sm90_fp8_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{}<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {}, {}, {},
        {}, {},
        {},
        {},
        {},
        {}{}
    >);
}};
)",
    kernel_symbol,
    args.num_max_tokens_per_rank,
    args.hidden, args.intermediate_hidden,
    args.num_experts, args.num_topk,
    args.config.num_experts_per_wave,
    args.config.block_m, args.config.block_n, args.config.block_k,
    args.config.num_max_pool_tokens,
    args.config.num_padded_sf_pool_tokens,
    args.config.sf_pool_stride_tokens,
    args.config.num_stages,
    args.config.num_dispatch_threads, args.config.num_non_epilogue_threads, args.config.num_epilogue_threads,
    args.config.num_sms, args.num_ranks,
    to_string(args.activation_clamp),
    args.fast_math ? "true" : "false",
    args.config.swap_ab ? "true" : "false",
    args.bf16_scaled_accum ? "true" : "false",
    phase_template_args));

    }

    static void launch_compiled(const KernelHandleT& kernel, const Args& args) {
        if (args.sm90_weave_prof_mode > 0) {
            jit->launch(kernel, args.options,
                args.y,
                args.cumulative_local_expert_recv_stats,
                args.num_tokens,
                args.sym_buffer_ptrs,
                args.tensor_map_l1_acts,
                args.tensor_map_l1_acts_sf,
                args.tensor_map_l1_weights,
                args.l1_weights_sf,
                args.tensor_map_l1_output,
                args.tensor_map_l2_acts,
                args.tensor_map_l2_acts_sf,
                args.tensor_map_l2_weights,
                args.l2_weights_sf,
                args.sm90_weave_prof_ptr
            );
        } else {
            jit->launch(kernel, args.options,
                args.y,
                args.cumulative_local_expert_recv_stats,
                args.num_tokens,
                args.sym_buffer_ptrs,
                args.tensor_map_l1_acts,
                args.tensor_map_l1_acts_sf,
                args.tensor_map_l1_weights,
                args.l1_weights_sf,
                args.tensor_map_l1_output,
                args.tensor_map_l2_acts,
                args.tensor_map_l2_acts_sf,
                args.tensor_map_l2_weights,
                args.l2_weights_sf
            );
        }
        // `jit->launch` writes CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES to
        // the exact launch smem, which can lower it on a CUfunction shared across
        // schedules (e.g. l1_impl across direct_l2_scatter regimes). Record the
        // applied ceiling and bump the epoch so fast_launch re-raises it once if needed.
        if (kernel != nullptr and kernel->kernel_handle != nullptr) {
            auto [mu, cur_smem] = sm90_global_smem_attr_state();
            std::lock_guard<std::mutex> lock(mu);
            cur_smem[kernel->kernel_handle] = args.options.num_smem_bytes.value_or(0);
            sm90_jit_launch_epoch().fetch_add(1, std::memory_order_release);
        }
    }

    static void compile_and_launch(const std::string& tag, const Args& args) {
        const auto kernel = compile_only(tag, args);
        launch_compiled(kernel, args);
    }
};

struct WeaveSm90FastPlanKey {
    int device_idx = -1;
    int rank_idx = -1;
    int num_ranks = 0;
    int num_experts = 0;
    int num_max_tokens_per_rank = 0;
    int num_tokens = 0;
    int num_global_tokens = -1;
    int num_sms = 0;
    int num_topk = 0;
    int hidden = 0;
    int intermediate_hidden = 0;
    uint32_t clamp_bits = 0;
    bool fast_math = false;
    const void* sym_buf_ptr = nullptr;
    const void* l1_w_ptr = nullptr;
    const void* l2_w_ptr = nullptr;
    int64_t l1_w_stride0 = 0;
    int64_t l1_w_stride1 = 0;
    int64_t l2_w_stride0 = 0;
    int64_t l2_w_stride1 = 0;
    std::array<int64_t, layout::kNumMaxRanks> sym_ptrs{};
    uint64_t weave_cfg_hash = 0;
    int prof_mode = 0;

    bool operator==(const WeaveSm90FastPlanKey&) const = default;
};

// Enable SM90 steady-state fast-plan caching by default when the global host
// fast-path switch is on, compile-only mode is off, and fast_host=0 is not set.
static inline bool sm90_fast_host_enabled(const WeaveSm90KnobSpec& spec) {
    if (not host_fast::enabled() or compile_only_enabled())
        return false;
    if (spec.enabled and spec.get_int("fast_host", 1) <= 0)
        return false;
    return true;
}

struct WeaveSm90FastPlanEntry {
    bool valid = false;
    WeaveSm90FastPlanKey key{};
    WeaveLaunchConfig cfg{};
    int64_t required_bytes = 0;
    bool is_fused = false;
    layout::SymBuffer<> sym_buffer_arg{};
    CUtensorMap tensor_map_l1_acts{};
    CUtensorMap tensor_map_l1_acts_sf{};
    CUtensorMap tensor_map_l1_weights{};
    CUtensorMap tensor_map_l1_output{};
    CUtensorMap tensor_map_l2_acts{};
    CUtensorMap tensor_map_l2_acts_sf{};
    CUtensorMap tensor_map_l2_weights{};
    std::optional<SM90FP8MegaMoERuntime::KernelHandleT> kernel_0;
    deep_jit::cuda::LaunchOptions options_0{};
    uint64_t smem_ok_epoch_0 = std::numeric_limits<uint64_t>::max();
    std::optional<SM90FP8MegaMoERuntime::KernelHandleT> kernel_1;
    deep_jit::cuda::LaunchOptions options_1{};
    uint64_t smem_ok_epoch_1 = std::numeric_limits<uint64_t>::max();
    int l1_bm = 0, l1_bn = 0, l1_bk = 0, l1_stages = 0;
    int l2_bm = 0, l2_bn = 0, l2_bk = 0, l2_stages = 0;
};

static inline std::pair<std::array<WeaveSm90FastPlanEntry, 32>&, size_t&> get_weave_sm90_fast_plan_tl_cache() {
    thread_local std::array<WeaveSm90FastPlanEntry, 32> cache{};
    thread_local size_t write_cursor = 0;
    return {cache, write_cursor};
}

static inline WeaveSm90FastPlanKey make_weave_sm90_fast_plan_key(
    const int device_idx, const int rank_idx,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const void* sym_buf_ptr,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const int num_max_tokens_per_rank, const int num_experts_per_rank,
    const int num_tokens, const int num_global_tokens,
    const int num_sms, const int num_topk,
    const int hidden, const int intermediate_hidden,
    const float activation_clamp, const bool fast_math,
    const int prof_mode, const uint64_t weave_cfg_hash);

static inline bool try_launch_weave_sm90_sm90_fast_plan(
    const WeaveLaunchConfig& cfg,
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights_sf,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int rank_idx,
    const int num_max_tokens_per_rank,
    const int num_experts_per_rank,
    const int num_tokens,
    const int num_global_tokens,
    const int num_sms,
    const int num_topk,
    const int hidden,
    const int intermediate_hidden,
    const float activation_clamp,
    const bool fast_math
) {
    auto [cache, cursor] = get_weave_sm90_fast_plan_tl_cache();
    (void)cursor;
    const auto key = make_weave_sm90_fast_plan_key(
        y.get_device(), rank_idx, sym_buffer_ptrs,
        sym_buffer.data_ptr(), l1_weights, l2_weights,
        num_max_tokens_per_rank, num_experts_per_rank, num_tokens, num_global_tokens,
        num_sms, num_topk,
        hidden, intermediate_hidden, activation_clamp, fast_math, 0, cfg.key_hash());

    for (auto& entry : cache) {
        if (entry.valid and entry.key.weave_cfg_hash == key.weave_cfg_hash
            and entry.key == key and entry.cfg == cfg) {
            DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(entry.required_bytes));
            void* y_ptr = y.data_ptr();
            int* stats_ptr = cumulative_local_expert_recv_stats.has_value()
                ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr;
            const float* l1_wsf = l1_weights_sf.data_ptr<float>();
            const float* l2_wsf = l2_weights_sf.data_ptr<float>();
            const uint64_t cur_epoch = sm90_jit_launch_epoch().load(std::memory_order_acquire);
            auto launch_guarded = [&](const deep_jit::cuda::Kernel& kernel,
                                      const deep_jit::cuda::LaunchOptions& opts,
                                      uint64_t& ok_epoch) {
                const int smem = opts.num_smem_bytes.value_or(0);
                // Steady-state single-integer check avoids per-launch unordered_map
                // lookups while still re-validating whenever jit->launch bumps cur_epoch.
                if (smem <= 0 or ok_epoch == cur_epoch) {
                    host_fast::fast_launch(kernel, opts, /*set_smem_attr=*/false,
                        y_ptr, stats_ptr, num_tokens, entry.sym_buffer_arg,
                        entry.tensor_map_l1_acts, entry.tensor_map_l1_acts_sf,
                        entry.tensor_map_l1_weights, l1_wsf,
                        entry.tensor_map_l1_output,
                        entry.tensor_map_l2_acts, entry.tensor_map_l2_acts_sf,
                        entry.tensor_map_l2_weights, l2_wsf);
                    return;
                }
                auto& tl_hw = sm90_tl_smem_high_water();
                const CUfunction fn = kernel.kernel_handle;
                auto it = tl_hw.find(fn);
                if (it != tl_hw.end() and it->second.first == cur_epoch
                    and it->second.second >= smem) {
                    ok_epoch = cur_epoch;
                    host_fast::fast_launch(kernel, opts, /*set_smem_attr=*/false,
                        y_ptr, stats_ptr, num_tokens, entry.sym_buffer_arg,
                        entry.tensor_map_l1_acts, entry.tensor_map_l1_acts_sf,
                        entry.tensor_map_l1_weights, l1_wsf,
                        entry.tensor_map_l1_output,
                        entry.tensor_map_l2_acts, entry.tensor_map_l2_acts_sf,
                        entry.tensor_map_l2_weights, l2_wsf);
                    return;
                }
                int known = 0;
                {
                    auto [mu, cur_smem] = sm90_global_smem_attr_state();
                    std::lock_guard<std::mutex> lock(mu);
                    auto git = cur_smem.find(fn);
                    known = git != cur_smem.end() ? git->second : 0;
                }
                const bool need_raise = smem > known;
                host_fast::fast_launch(kernel, opts, /*set_smem_attr=*/need_raise,
                    y_ptr, stats_ptr, num_tokens, entry.sym_buffer_arg,
                    entry.tensor_map_l1_acts, entry.tensor_map_l1_acts_sf,
                    entry.tensor_map_l1_weights, l1_wsf,
                    entry.tensor_map_l1_output,
                    entry.tensor_map_l2_acts, entry.tensor_map_l2_acts_sf,
                    entry.tensor_map_l2_weights, l2_wsf);
                const int new_ceil = need_raise ? smem : known;
                if (need_raise) {
                    auto [mu, cur_smem] = sm90_global_smem_attr_state();
                    std::lock_guard<std::mutex> lock(mu);
                    int& slot = cur_smem[fn];
                    if (new_ceil > slot) slot = new_ceil;
                }
                tl_hw[fn] = {cur_epoch, new_ceil};
                ok_epoch = cur_epoch;
            };
            const auto opts0 = jit->default_launch_options.override_with(entry.options_0);
            DG_HOST_ASSERT(entry.kernel_0.has_value() and *entry.kernel_0 != nullptr);
            launch_guarded(**entry.kernel_0, opts0, entry.smem_ok_epoch_0);
            if (not entry.is_fused) {
                const auto opts1 = jit->default_launch_options.override_with(entry.options_1);
                DG_HOST_ASSERT(entry.kernel_1.has_value() and *entry.kernel_1 != nullptr);
                launch_guarded(**entry.kernel_1, opts1, entry.smem_ok_epoch_1);
            }
            return true;
        }
    }
    return false;
}

} // namespace deep_gemm
