// Host heuristics, symmetric-buffer layout/slicer, TMA descriptor builder, and
// JIT launcher for the v2 MegaMoE fp8xfp4 inference path.
//
// Adapted from deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
// MIT License:
//   - csrc/jit_kernels/heuristics/mega_moe.hpp
//   - csrc/jit_kernels/heuristics/mega_moe_inference.hpp
//   - csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp
//   - csrc/jit_kernels/impls/runtime_utils.hpp
// With additions absorbed from sgl-project/DeepGEMM (MIT License): #179 (6697ec1), #174 (81651f7), #135 (5a5cbd9), #162 (ca17027).
// Compiled in its own TU so <deep_gemm/...> stays isolated from Weave v1 headers.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "../utils/format.hpp"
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

#include "../utils/exception.hpp"
#include "../utils/host_fast_path.hpp"
#include "../utils/math.hpp"
#include "../utils/weave_launch_config.hpp"
#include "../jit/compile_only.hpp"
#include "../runtime/runtime.hpp"
#include "locality_domain.hpp"

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe_inference.cuh>
#include <deep_gemm/scheduler/mega_moe/inference.cuh>

#include "sm100_fp8_fp4_mega_moe.hpp"

#include "sm100_mega_moe/plan_types.hpp"
#include "sm100_mega_moe/plan_v2.hpp"
#include "sm100_mega_moe/launch_helpers.hpp"

namespace deep_gemm::sm100_fp8_fp4 {
namespace {

inline MegaMoEInferenceConfigV2 get_config_v2(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens, const int& num_sf_ring_tokens,
    const MmaKind& mma_kind,
    const int& num_sms,
    const WeaveLaunchConfig& cfg) {
    const auto [cluster_size, block_m, store_block_m, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_v2(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, cfg);
    (void) cluster_size;
    DG_HOST_ASSERT(num_ring_tokens % block_m == 0);
    DG_HOST_ASSERT(hidden % block_k == 0 and intermediate_hidden % block_k == 0);
    const auto g1 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM1_CONFIG"), "WEAVE_GEMM1_CONFIG");
    const auto g2 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM2_CONFIG"), "WEAVE_GEMM2_CONFIG");
    const int stages_override = g1.stages > 0 ? g1.stages : g2.stages;
    if (g1.stages > 0 and g2.stages > 0)
        DG_HOST_ASSERT(g1.stages == g2.stages and
                       "WEAVE_GEMM1_CONFIG/GEMM2_CONFIG: heterogeneous STAGES is not supported by the v2 "
                       "fp8xfp4 base. L1 and L2 tasks alternate through one shared SMEM pipeline ring, so "
                       "its depth is a single launch-wide value.");
    const int block_n = 128;
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const int sf_block_m = is_mma_with_sf_v2(mma_kind) ? align(block_m, 128) : 0;
    const int sf_block_n = is_mma_with_sf_v2(mma_kind) ? align(block_n, 128) : 0;
    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;
    const int gran_k = 32;

    int raw_dispatch_warps = cfg.get<int>("WEAVE_DISPATCH_WARPS", nullptr, nullptr, 0);
    const auto warp_split = parse_warp_split_alias(cfg);
    if (warp_split.communication_warps > 0) {
        DG_HOST_ASSERT((raw_dispatch_warps == 0 or
                        raw_dispatch_warps == warp_split.communication_warps) and
                       "WEAVE_WARP_SPLIT contradicts WEAVE_DISPATCH_WARPS");
        raw_dispatch_warps = warp_split.communication_warps;
    }
    DG_HOST_ASSERT(raw_dispatch_warps == 0 or raw_dispatch_warps == 4 or raw_dispatch_warps == 8);
    const int num_dispatch_warps = raw_dispatch_warps == 0 ? 4 : raw_dispatch_warps;
    const int num_dispatch_threads = num_dispatch_warps * 32;
    const int num_non_epilogue_threads = 128;
    const int num_hidden_bytes = hidden * get_num_mma_elem_bytes_v2(mma_kind);
    int reg_pull_bytes = cfg.get<int>(
        "WEAVE_REG_PULL_BYTES", "DG_TUNE_D2_REG_PULL_BYTES", "DG_ISOLATED_D2_REG_PULL_BYTES", 0);
    DG_HOST_ASSERT(reg_pull_bytes == 0 or (reg_pull_bytes >= 512 and reg_pull_bytes <= 4096 and reg_pull_bytes % 512 == 0));
    // 20-warp CTA caps register pull wave at 2048B to stay within the 60416-register pool with 0 spills (#174 / #135)
    if (const int cap = num_dispatch_warps == 8 ? 2048 : 4096; reg_pull_bytes > cap)
        for (reg_pull_bytes = cap; reg_pull_bytes >= 512 and num_hidden_bytes % reg_pull_bytes != 0; reg_pull_bytes -= 512) {}
    if (reg_pull_bytes > 0)
        DG_HOST_ASSERT(num_hidden_bytes % reg_pull_bytes == 0);

    const int raw_dispatch_active_sms = cfg.get<int>("WEAVE_DISPATCH_ACTIVE_SMS", nullptr, nullptr, 0);
    DG_HOST_ASSERT(raw_dispatch_active_sms >= 0);
    const int dispatch_active_sms =
        (raw_dispatch_active_sms == 0 or raw_dispatch_active_sms >= num_sms) ? 0 : raw_dispatch_active_sms;

    auto [num_bytes_per_pull, num_pull_tokens] = get_pull_config_v2(num_hidden_bytes);
    if (reg_pull_bytes > 0) {
        num_bytes_per_pull = reg_pull_bytes;
        num_pull_tokens = 1;
    }

    // Named decode / scheduler configuration items (weave_moe/mega/knobs.py). Each is validated here
    // and forwarded as a kernel template argument, so an out-of-range value fails before launch.
    const int pull_locate = cfg.get<int>("WEAVE_PULL_LOCATE", nullptr, nullptr, 2);
    DG_HOST_ASSERT(pull_locate >= 0 and pull_locate <= 2);
    const int pull_chain_req = cfg.get<int>("WEAVE_PULL_CHAIN", nullptr, nullptr, 2);
    DG_HOST_ASSERT(pull_chain_req >= 0 and pull_chain_req <= 2);
    const int weight_l2_hint = cfg.get<int>("WEAVE_WEIGHT_L2_HINT", nullptr, nullptr, 1);
    DG_HOST_ASSERT(weight_l2_hint == 0 or weight_l2_hint == 1);
    // 0 = full expert scan per task (upstream), 1 = stop at the unique owner, 2 = full scan twice
    // (diagnostic: prices scheduler work on the critical path), 3 = cache the per-slot pool offsets
    // in scheduler registers, 4 = cache them in shared memory. Unset uses registers for narrow tables
    // (<=8 experts/lane) and SMEM for wide tables, avoiding both an SMEM load and register spills.
    const int sched_scan_mode = cfg.get<int>(
        "WEAVE_SCHED_SCAN_MODE", nullptr, nullptr, num_experts_per_rank <= 256 ? 3 : 4);
    DG_HOST_ASSERT((sched_scan_mode >= 0 and sched_scan_mode <= 4) and "WEAVE_SCHED_SCAN_MODE must be 0..4");
    // WEAVE_SPIN_BACKOFF_NS: __nanosleep inserted into the global-arrival polling loops (token
    // arrival, ring empty, expert counts, L1 task counters, L2 K-block mask). Those loops have no
    // hardware suspend, unlike mbarrier.try_wait.parity, so a tight spin burns power on every
    // waiting warp and pushes the card into the power wall. 0 keeps the upstream tight spin.
    const int spin_backoff_ns = cfg.get<int>("WEAVE_SPIN_BACKOFF_NS", nullptr, nullptr, 0);
    DG_HOST_ASSERT((spin_backoff_ns >= 0 and spin_backoff_ns <= 1000000) and
                   "WEAVE_SPIN_BACKOFF_NS must be 0..1000000");
    // Mode 4 keeps the per-slot pool offsets in shared memory instead of scheduler registers.
    // The impl always carries the trailing array (1 slot below mode 4), so fund it in every mode.
    const int sched_offset_slots = sched_scan_mode >= 4 ? ((num_experts_per_rank + 31) / 32) * 32 : 1;
    const int sched_offset_bytes = sched_offset_slots * static_cast<int>(sizeof(uint32_t));

    // ---- Public temporal / implementation knobs that v2 used to drop silently ----
    // WEAVE_V_HEAD: bounded head pull quota lent by the dispatch warps of SMs that do not already
    // pull (the non-dispatch SMs enter GEMM1 immediately). Those helper warps only exist when an
    // explicit WEAVE_DISPATCH_ACTIVE_SMS leaves some SMs out of the pull set.
    const int v_head = cfg.get<int>("WEAVE_V_HEAD", "DG_V_HEAD", nullptr, 0);
    DG_HOST_ASSERT(v_head >= 0 and v_head <= 65536);
    if (v_head > 0)
        DG_HOST_ASSERT(dispatch_active_sms > 0 and
                       "WEAVE_V_HEAD>0 needs helper SMs: set WEAVE_DISPATCH_ACTIVE_SMS to 1..num_sms-1 "
                       "(with 0/auto every SM already pulls, so there is no idle dispatch warp to lend)");

    // WEAVE_READY_GROUP_SIZE: unset keeps the native per-tile readiness. Explicit 0 means the
    // public full-expert gear; N>1 waits for an N-tile group inside the expert. Grouped gears are
    // only defined without shared experts (their L1/L2 tasks use a separate publication path).
    const int ready_group_size = cfg.get<int>("WEAVE_READY_GROUP_SIZE", nullptr, nullptr, 1);
    DG_HOST_ASSERT((ready_group_size == 0 or ready_group_size == 1 or ready_group_size == 2 or
                    ready_group_size == 4 or ready_group_size == 8 or ready_group_size == 16) and
                   "WEAVE_READY_GROUP_SIZE must be 0, 1, 2, 4, 8 or 16");
    if (ready_group_size != 1)
        DG_HOST_ASSERT(num_shared_experts == 0 and
                       "WEAVE_READY_GROUP_SIZE grouped/full-expert readiness requires the routed-only "
                       "v2 schedule (num_shared_experts must be 0)");

    // WEAVE_DEDUP_MODE: per-warp cross-GPU pull deduplication. Default off (measured slower).
    const int dedup_mode = cfg.get<int>("WEAVE_DEDUP_MODE", nullptr, nullptr, 0);
    DG_HOST_ASSERT(dedup_mode == 0 or dedup_mode == 1);
    if (dedup_mode == 1)
        DG_HOST_ASSERT(reg_pull_bytes == 0 and num_pull_tokens == 1 and
                       "WEAVE_DEDUP_MODE=1 is implemented for single-token SMEM-staged TMA pulls only: "
                       "set WEAVE_REG_PULL_BYTES=0 and use a hidden size whose pull batch is one token "
                       "(num_hidden_bytes > 4096)");

    // Scatter family. The v2 fp8xfp4 L2 epilogue stages BF16 through shared memory (STSM transpose
    // from the TMEM load layout) and the epilogue warps themselves issue the NVLink stores; there is
    // no separate scatter queue and no freed communication-warp scatter role. The native gears are
    // accepted, every other gear is refused here with the structural reason instead of being dropped.
    const int scatter_owner = parse_gear_v2(cfg.raw("WEAVE_SCATTER_OWNER"), "WEAVE_SCATTER_OWNER", 0,
                                            {{"0", 0}, {"epilogue_only", 0}});
    if (cfg.is_set("WEAVE_SCATTER_OWNER") and scatter_owner != 0)
        DG_HOST_UNREACHABLE("WEAVE_SCATTER_OWNER=comm_only is not supported by the v2 fp8xfp4 base: "
                            "the L2 epilogue owns the NVLink stores and the dispatch warps are committed "
                            "to workspace cleanup plus the closing NVLink barrier (no scatter queue exists)");
    const int scatter_staging = parse_gear_v2(cfg.raw("WEAVE_SCATTER_STAGING"), "WEAVE_SCATTER_STAGING", 1,
                                              {{"1", 1}, {"smem", 1}});
    if (cfg.is_set("WEAVE_SCATTER_STAGING") and scatter_staging != 1)
        DG_HOST_UNREACHABLE("WEAVE_SCATTER_STAGING=reg/hbm is not supported by the v2 fp8xfp4 base: "
                            "the tcgen05 TMEM load layout is column-major per lane, so the STSM shared-memory "
                            "transpose is mandatory before a row-contiguous NVLink store (reg), and HBM "
                            "pre-accumulation of duplicate return rows is a measured regression");
    const int scatter_active_sms = cfg.get<int>("WEAVE_SCATTER_ACTIVE_SMS", nullptr, nullptr, 0);
    DG_HOST_ASSERT(scatter_active_sms >= 0);
    if (scatter_active_sms > 0)
        DG_HOST_UNREACHABLE("WEAVE_SCATTER_ACTIVE_SMS>0 needs a comm_only scatter owner, which the v2 "
                            "fp8xfp4 base does not have; every SM's epilogue owns its own rows");
    const int scatter_warps = cfg.get<int>("WEAVE_SCATTER_WARPS", nullptr, nullptr, 0);
    DG_HOST_ASSERT(scatter_warps == 0 or scatter_warps == 4 or scatter_warps == 8);
    if (scatter_warps > 0)
        DG_HOST_UNREACHABLE("WEAVE_SCATTER_WARPS>0 needs a comm_only scatter owner, which the v2 "
                            "fp8xfp4 base does not have; scatter warps are the epilogue warps");

    // EPI: number of TMEM accumulator stages the epilogue pipelines over. 0 = auto (2). The UMMA
    // accumulator owns BLOCK_M TMEM columns per stage (A/B are swapped), plus the SFA/SFB columns;
    // the whole allocation must fit the 512-column TMEM budget, so large BLOCK_M caps EPI.
    const int epi_req = g1.epi > 0 ? g1.epi : g2.epi;
    DG_HOST_ASSERT((epi_req >= 0 and epi_req <= 4) and "GEMM EPI must be 0..4");
    if (g1.epi > 0 and g2.epi > 0)
        DG_HOST_ASSERT(g1.epi == g2.epi and
                       "WEAVE_GEMM1_CONFIG/GEMM2_CONFIG: heterogeneous EPI is not supported because "
                       "L1/L2 share the TMEM accumulator stage sequence and full/empty barrier arrays");
    const int num_epilogue_stages = epi_req == 0 ? (block_m == 256 ? 1 : 2) : epi_req;
    {
        const int accum_cols = block_m * num_epilogue_stages;
        const int sf_cols = (is_mma_with_sf_v2(mma_kind) ? align(block_m, 128) / 32 + align(block_n, 128) / 32 : 0);
        int aligned_cols = 32;
        while (aligned_cols < accum_cols + sf_cols)
            aligned_cols *= 2;
        DG_HOST_ASSERT(aligned_cols <= 512 and
                       "WEAVE_GEMM1_CONFIG/GEMM2_CONFIG EPI: TMEM budget exceeded "
                       "(BLOCK_M * EPI + SF columns must align to <= 512)");
    }

    const auto pipeline_args = [&](const int& chain) {
        return get_pipeline_config_v2(
            kSM100SmemCapacity,
            num_experts, hidden,
            block_m, block_n, block_k,
            num_bytes_per_pull, num_pull_tokens, store_block_m, store_block_m_l2,
            sf_block_m, sf_block_n, gran_k,
            num_dispatch_threads / 32, num_epilogue_threads / 32,
            mma_kind,
            reg_pull_bytes,
            stages_override,
            chain,
            sched_offset_bytes,
            num_epilogue_stages);
    };

    // The chunk chain costs one SMEM slot per payload chunk; keep it only when it does not cost a
    // TMA stage (decode is in-flight-bytes bound, e.g. Kimi-K3 would drop 11 -> 10 stages).
    // The chain is only defined for single-token SMEM pulls (num_pull_tokens == 1 and
    // reg_pull_bytes == 0), so auto mode (2) disables it whenever reg_pull_bytes > 0 or
    // num_pull_tokens > 1 (e.g. H <= 2304 where multiple tokens are pulled per batch).
    int pull_chain = 0;
    if (pull_chain_req == 2) {
        if (reg_pull_bytes == 0 and num_pull_tokens == 1) {
            const auto [stages_single, smem_single] = pipeline_args(0);
            const auto [stages_chain, smem_chain] = pipeline_args(1);
            pull_chain = (stages_single > stages_chain) ? 0 : 1;
        }
    } else if (pull_chain_req == 1) {
        // An explicit request must fit: the chain is only defined for single-token SMEM pulls.
        DG_HOST_ASSERT(num_pull_tokens == 1 and reg_pull_bytes == 0);
        pull_chain = 1;
    } else {
        pull_chain = pull_chain_req;
    }

    const auto [num_stages, smem_size] = pipeline_args(pull_chain);

    return MegaMoEInferenceConfigV2{
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m, store_block_m_l2,
        sf_block_m, sf_block_n,
        num_ring_tokens, is_mma_with_sf_v2(mma_kind) ? num_sf_ring_tokens : 0,
        swizzle_acts_mode, swizzle_weights_mode,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_bytes_per_pull, num_pull_tokens,
        reg_pull_bytes, dispatch_active_sms,
        pull_locate, pull_chain, weight_l2_hint, sched_scan_mode,
        v_head, ready_group_size, dedup_mode,
        scatter_owner, scatter_staging, scatter_active_sms, scatter_warps,
        num_epilogue_stages, spin_backoff_ns
    };
}

} // namespace

int get_token_alignment(const WeaveLaunchConfig& cfg) {
    (void) cfg;
    return layout::inference::kLCMCandidateBlockM;
}

std::vector<int64_t> get_schedule_config(
    const int num_ranks, const int num_experts, const int num_max_tokens_per_rank,
    const int num_tokens, const int num_topk, const int hidden,
    const int intermediate_hidden, const int num_sms, const WeaveLaunchConfig& cfg) {
    const auto mma_kind = parse_mma_kind_v2("fp8xfp4");
    const int ring_tokens = layout::inference::kLCMCandidateBlockM;
    const auto config = get_config_v2(
        num_ranks, num_experts, num_experts / num_ranks, 0,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden,
        ring_tokens, ring_tokens, mma_kind, num_sms, cfg);
    return {config.block_m, config.store_block_m, config.store_block_m_l2,
            config.block_k, config.num_stages, config.smem_size,
            config.reg_pull_bytes, config.dispatch_active_sms, config.pull_chain,
            config.sched_scan_mode, config.num_epilogue_stages};
}

std::tuple<int64_t, SlicerFn> get_symm_buffer_size(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    int num_shared_experts,
    const WeaveLaunchConfig& cfg) {
    (void) cfg;
    DG_HOST_ASSERT(num_ranks > 0 and static_cast<uint32_t>(num_ranks) <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_topk > 0 and num_topk <= 32);
    DG_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0);
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(num_shared_experts >= 0);

    const auto num_sms = runtime->get_num_sms();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens =
        static_cast<int64_t>(num_max_tokens_per_rank) * num_ranks * num_active_topk;
    DG_HOST_ASSERT(num_max_routed_tokens <= std::numeric_limits<int>::max());

    int num_ring_tokens = 0;
    for (const auto& block_m : layout::inference::kCandidateBlockM) {
        const auto num_pool_blocks =
            ceil_div(num_max_routed_tokens, static_cast<int64_t>(block_m)) + num_experts_per_rank;
        DG_HOST_ASSERT(num_pool_blocks <= std::numeric_limits<int>::max());
        const auto num_live_pool_blocks = mega_moe::inference::get_num_max_live_pool_blocks(
            static_cast<int>(num_pool_blocks), num_sms, hidden, intermediate_hidden);
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    num_ring_tokens = align(num_ring_tokens, layout::inference::kLCMCandidateBlockM);

    const auto mma_kind = parse_mma_kind_v2(mma_type);
    const auto with_sf = is_mma_with_sf_v2(mma_kind);
    int num_sf_ring_tokens = 0;
    if (with_sf) {
        for (const auto& block_m : layout::inference::kCandidateBlockM) {
            num_sf_ring_tokens = std::max(
                num_sf_ring_tokens,
                layout::inference::get_num_sf_ring_tokens(num_ring_tokens, block_m));
        }
    }

    return build_buffer_and_slicer(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts,
        num_ring_tokens, num_sf_ring_tokens);
}

} // namespace deep_gemm::sm100_fp8_fp4

#include "sm100_mega_moe/plan_cache.hpp"
#include "sm100_mega_moe/plan_build.hpp"
#include "sm100_mega_moe/api_entry.hpp"
