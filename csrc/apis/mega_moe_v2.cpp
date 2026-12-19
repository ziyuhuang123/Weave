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
// Compiled in its own TU so <deep_gemm/v2_inference/...> stays isolated from Weave v1 headers.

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

#include <deep_gemm/v2_inference/common/types.cuh>
#include <deep_gemm/v2_inference/layout/sym_buffer.cuh>
#include <deep_gemm/v2_inference/layout/mega_moe_inference.cuh>
#include <deep_gemm/v2_inference/scheduler/mega_moe/inference.cuh>

#include "mega_moe_v2.hpp"

namespace deep_gemm::mega_v2 {
namespace {

constexpr int kSM100SmemCapacity = 232448;

inline torch::Tensor make_buffer_view_v2(
    const torch::Tensor& buffer,
    const int64_t offset_bytes,
    const torch::IntArrayRef sizes,
    const torch::TensorOptions& options) {
    return torch::from_blob(
        static_cast<uint8_t*>(buffer.data_ptr()) + offset_bytes,
        sizes,
        [keep = buffer](void*) {},
        options);
}

inline torch::Tensor make_buffer_view_v2(
    const torch::Tensor& buffer,
    const int64_t offset_bytes,
    const torch::IntArrayRef sizes,
    const torch::IntArrayRef strides,
    const torch::TensorOptions& options) {
    return torch::from_blob(
        static_cast<uint8_t*>(buffer.data_ptr()) + offset_bytes,
        sizes,
        strides,
        [keep = buffer](void*) {},
        options);
}

inline MmaKind parse_mma_kind_v2(const std::string& mma_type_str) {
    if (mma_type_str == "bf16xbf16")
        return MmaKind::BF16;
    DG_HOST_ASSERT(mma_type_str == "fp8xfp4" or mma_type_str == "fp8xfp8");
    return MmaKind::MXFP8FP4;
}

inline int get_num_mma_elem_bytes_v2(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::BF16 ? 2 : 1;
}

inline bool is_mma_with_sf_v2(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::MXFP8FP4;
}

// Adapted verbatim from deepseek-ai/DeepGEMM 09e7d8e csrc/jit_kernels/heuristics/mega_moe.hpp (MIT)
inline std::tuple<int, int> get_pull_config_v2(const int& num_hidden_bytes) {
    DG_HOST_ASSERT(num_hidden_bytes > 0 and num_hidden_bytes <= 16384 and num_hidden_bytes % 128 == 0);
    if (num_hidden_bytes == 512) return std::make_tuple(512, 8);
    if (num_hidden_bytes == 768) return std::make_tuple(768, 5);
    if (num_hidden_bytes == 1024) return std::make_tuple(1024, 4);
    if (num_hidden_bytes == 1536) return std::make_tuple(1536, 3);
    if (num_hidden_bytes == 2048) return std::make_tuple(2048, 2);
    if (num_hidden_bytes == 2304) return std::make_tuple(2304, 2);
    if (num_hidden_bytes == 3072) return std::make_tuple(3072, 1);
    if (num_hidden_bytes == 3584) return std::make_tuple(3584, 1);
    if (num_hidden_bytes == 4096) return std::make_tuple(4096, 1);
    if (num_hidden_bytes == 4608) return std::make_tuple(4608, 1);
    if (num_hidden_bytes == 5120) return std::make_tuple(5120, 1);
    if (num_hidden_bytes == 6144) return std::make_tuple(3072, 1);
    if (num_hidden_bytes == 7168) return std::make_tuple(3584, 1);
    if (num_hidden_bytes == 8192) return std::make_tuple(4096, 1);
    if (num_hidden_bytes == 10240) return std::make_tuple(2560, 1);
    if (num_hidden_bytes == 14336) return std::make_tuple(3584, 1);

    if (num_hidden_bytes <= 4096)
        return std::make_tuple(num_hidden_bytes, 4096 / num_hidden_bytes);
    int num_bytes_per_pull = num_hidden_bytes;
    while (num_bytes_per_pull > 4096 and num_bytes_per_pull % 32 == 0)
        num_bytes_per_pull /= 2;
    return std::make_tuple(num_bytes_per_pull, 1);
}

struct GemmTupleV2 {
    int bm = 0;
    int store_bm = 0;
    int bk = 0;
    int stages = 0;
    int epi = 0;
};

inline GemmTupleV2 parse_gemm_tuple_v2(const char* raw_c, const char* knob_name) {
    GemmTupleV2 out;
    if (raw_c == nullptr)
        return out;
    const std::string raw(raw_c);
    if (raw.empty() or raw == "0" or raw == "auto")
        return out;
    int* fields[5] = {&out.bm, &out.store_bm, &out.bk, &out.stages, &out.epi};
    size_t start = 0;
    int idx = 0;
    while (start <= raw.size() and idx < 5) {
        size_t pos = raw.find(':', start);
        const std::string tok = (pos == std::string::npos) ? raw.substr(start) : raw.substr(start, pos - start);
        if (not tok.empty()) {
            int value = 0;
            const auto [ptr, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), value);
            if (ec != std::errc() or ptr != tok.data() + tok.size())
                DG_HOST_UNREACHABLE(std::string(knob_name) + ": field " + std::to_string(idx) +
                                    " must be an integer in bm:store_bm:bk:stages:epi, got '" + tok + "'");
            *fields[idx] = value;
        }
        if (pos == std::string::npos)
            break;
        start = pos + 1;
        ++ idx;
    }
    return out;
}

// Parse a knob that accepts both a numeric gear and its public name. An unknown spelling fails
// before launch rather than being silently dropped.
inline int parse_gear_v2(const char* raw, const char* knob_name, const int default_value,
                         const std::vector<std::pair<std::string, int>>& accepted) {
    if (raw == nullptr)
        return default_value;
    const std::string s(raw);
    if (s.empty())
        return default_value;
    for (const auto& [name, value] : accepted)
        if (s == name)
            return value;
    std::string legal;
    for (const auto& [name, value] : accepted)
        legal += (legal.empty() ? "" : ", ") + name;
    DG_HOST_UNREACHABLE(std::string(knob_name) + ": unsupported value '" + s + "'; legal values: " + legal);
}

inline int default_store_block_m_v2(const int& block_m, const bool is_l2 = false) {
    if (block_m <= 16) return 8;
    if (block_m <= 64) return 16;
    if (block_m == 80) return 8;
    if (block_m == 96 or block_m == 160) return 16;
    if (block_m <= 128) return 32;
    if (block_m <= 192) return 48;
    if (block_m == 256) return is_l2 ? 8 : 32;
    return is_l2 ? 8 : 24;
}

struct MegaMoEInferenceConfigV2 {
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m;
    int store_block_m_l2;
    int sf_block_m, sf_block_n;
    int num_ring_tokens;
    int num_sf_ring_tokens;
    int swizzle_acts_mode, swizzle_weights_mode;
    int num_stages, smem_size;
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;
    int num_bytes_per_pull;
    int num_pull_tokens;
    int reg_pull_bytes;
    int dispatch_active_sms;
    int pull_locate;
    int pull_chain;
    int weight_l2_hint;
    int sched_scan_mode;
    int v_head;
    int ready_group_size;
    int dedup_mode;
    int scatter_owner;
    int scatter_staging;
    int scatter_active_sms;
    int scatter_warps;
    int num_epilogue_stages;
    int spin_backoff_ns;
};

// Adapted from deepseek-ai/DeepGEMM 09e7d8e csrc/jit_kernels/heuristics/mega_moe_inference.hpp (MIT)
// with WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG overrides.
inline std::tuple<int, int, int, int, int, int> get_block_config_v2(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens,
    const MmaKind& mma_kind,
    const WeaveLaunchConfig& cfg = WeaveLaunchConfig::startup_env()) {
    (void) num_max_tokens_per_rank;
    const float num_expected_tokens = static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const float num_covered_tokens = num_expected_tokens + (num_expected_tokens >= 240.0f ? 3.0f : 1.0f) * std::sqrt(num_expected_tokens);

    int block_m = num_expected_tokens <= 10 ? 16 : 32;
    if (num_expected_tokens > 24) {
        int num_blocks = static_cast<int>(std::ceil(num_covered_tokens / 240));
        if (num_blocks == 1 and num_covered_tokens > 192 and num_experts / num_ranks < 14)
            num_blocks = 2;
        for (const int& candidate : {64, 128, 192, 240}) {
            block_m = candidate;
            if (num_blocks * candidate >= num_covered_tokens)
                break;
        }
    }

    const auto g1 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM1_CONFIG"), "WEAVE_GEMM1_CONFIG");
    const auto g2 = parse_gemm_tuple_v2(cfg.raw("WEAVE_GEMM2_CONFIG"), "WEAVE_GEMM2_CONFIG");
    if (g1.bm > 0)
        block_m = g1.bm;
    else if (g2.bm > 0)
        block_m = g2.bm;
    if (g1.bm > 0 and g2.bm > 0)
        DG_HOST_ASSERT(g1.bm == g2.bm and
                       "WEAVE_GEMM1_CONFIG/GEMM2_CONFIG: heterogeneous BLOCK_M is not supported by the v2 "
                       "fp8xfp4 base. L1 and L2 share one pool-block ring and one l2_full_mask per ring "
                       "block, so both phases must tile M identically; only STORE_BM and EPI may differ.");
    if (g1.bk > 0 and g2.bk > 0)
        DG_HOST_ASSERT(g1.bk == g2.bk and
                       "WEAVE_GEMM1_CONFIG/GEMM2_CONFIG: heterogeneous BLOCK_K is not supported by the v2 "
                       "fp8xfp4 base. Both phases share one SMEM stage ring (smem_a/smem_b/smem_sfa/smem_sfb "
                       "are sized by a single BLOCK_K) and one UMMA instruction descriptor.");

    const int store_block_m_l1 = g1.store_bm > 0 ? g1.store_bm : default_store_block_m_v2(block_m, false);
    const int store_block_m_l2 = g2.store_bm > 0 ? g2.store_bm :
        (g1.store_bm > 0 ? g1.store_bm : default_store_block_m_v2(block_m, true));
    int block_k = 128 / get_num_mma_elem_bytes_v2(mma_kind);
    if (g1.bk > 0)
        block_k = g1.bk;
    else if (g2.bk > 0)
        block_k = g2.bk;
    DG_HOST_ASSERT(block_k == 128 or block_k == 256);

    DG_HOST_ASSERT(std::any_of(
        layout::inference::kCandidateBlockM,
        layout::inference::kCandidateBlockM + layout::inference::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; }));
    const int wg_block_m = block_m / 2;
    DG_HOST_ASSERT(store_block_m_l1 > 0 and store_block_m_l1 % 8 == 0 and wg_block_m % store_block_m_l1 == 0);
    DG_HOST_ASSERT(store_block_m_l2 > 0 and store_block_m_l2 % 8 == 0 and wg_block_m % store_block_m_l2 == 0);

    return {2, block_m, store_block_m_l1, store_block_m_l2, block_k, 2 * 128};
}

inline std::pair<int, int> get_pipeline_config_v2(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& num_pull_tokens,
    const int& store_block_m_l1, const int& store_block_m_l2,
    const int& sf_block_m, const int& sf_block_n, const int& gran_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const MmaKind& mma_kind,
    const int& reg_pull_bytes = 0,
    const int& stages_override = 0,
    const int& pull_chain = 0,
    const int& sched_offset_bytes = 0,
    const int& num_epilogue_stages = 2) {
    (void) hidden;
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumTMAStoreStages = 2;
    const int num_mma_elem_bytes = get_num_mma_elem_bytes_v2(mma_kind);

    const int load_block_m = block_m / 2;

    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    // Single-token pulls keep every chunk of the token in flight when the chunk chain is enabled
    // (one SMEM slot per chunk); otherwise one slot per token. Must match kNumPullSlots in the kernel.
    const int num_pull_slots = (num_pull_tokens == 1 and pull_chain == 1)
        ? std::max(hidden * get_num_mma_elem_bytes_v2(mma_kind) / num_bytes_per_pull, 1) : num_pull_tokens;
    const int smem_send_buffers_size = reg_pull_bytes > 0
        ? 0
        : align(num_dispatch_warps * (num_bytes_per_pull * num_pull_slots), kSmemAlignment);
    const int smem_dispatch_size = std::max(smem_expert_count_size, smem_send_buffers_size);

    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int smem_cd_l1 = num_epilogue_warpgroups * store_block_m_l1 * (block_n / 2) * kNumTMAStoreStages * num_mma_elem_bytes
        + (is_mma_with_sf_v2(mma_kind) ? num_epilogue_warpgroups * store_block_m_l1 * static_cast<int>(sizeof(uint16_t)) : 0);
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m_l2 * block_n * static_cast<int>(sizeof(uint16_t));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    constexpr int kNumScheduleStages = 2;
    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(mega_moe::inference::TaskInfo<true>));
    const int smem_barriers = (num_dispatch_warps + num_epilogue_stages * 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;
    const int smem_amax_reduction = is_mma_with_sf_v2(mma_kind) ?
        store_block_m_l1 * num_epilogue_warps * static_cast<int>(sizeof(float)) : 0;
    const int smem_tmem_ptr = 4;

    const int smem_sfa_per_stage = is_mma_with_sf_v2(mma_kind) ? sf_block_m * (block_k / gran_k) : 0;
    const int smem_sfb_per_stage = is_mma_with_sf_v2(mma_kind) ? sf_block_n * (block_k / gran_k) : 0;
    const int smem_a_size_per_stage = load_block_m * block_k * num_mma_elem_bytes;
    const int smem_b_size_per_stage = block_n * block_k * num_mma_elem_bytes;
    DG_HOST_ASSERT(smem_a_size_per_stage % kSmemAlignment == 0);
    DG_HOST_ASSERT(smem_b_size_per_stage % kSmemAlignment == 0);
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_size_per_stage + smem_b_size_per_stage +
        smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    const int smem_fixed = smem_dispatch_size + smem_cd + smem_amax_reduction +
        smem_barriers + smem_task_info + smem_tmem_ptr + sched_offset_bytes;
    const int max_stages = (smem_capacity - smem_fixed) / smem_size_per_stage;
    DG_HOST_ASSERT(max_stages >= 2);
    int num_stages = max_stages;
    if (stages_override > 0) {
        DG_HOST_ASSERT(stages_override >= 2 and stages_override <= max_stages);
        num_stages = stages_override;
    }
    return {num_stages, smem_fixed + num_stages * smem_size_per_stage};
}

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

    // Named decode / scheduler configuration items (docs/mega_v2_knobs.md). Each is validated here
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

inline std::string to_string_dtype_v2(const at::ScalarType& dtype, const bool& fp4_unpacked_smem = true) {
    switch (dtype) {
        case torch::kInt:           return "int";
        case torch::kFloat:         return "float";
        case torch::kBFloat16:      return "cutlass::bfloat16_t";
        case torch::kFloat8_e4m3fn: return "cutlass::float_e4m3_t";
        case kPackedFP4:            return fp4_unpacked_smem ? "cutlass::detail::float_e2m1_unpacksmem_t"
                                                             : "cutlass::float_e2m1_t";
        default: DG_HOST_UNREACHABLE("Unsupported dtype");
    }
}

inline std::string to_string_float_v2(const float& v) {
    if (std::isfinite(v))
        return std::format("{}0x{:a}f", std::signbit(v) ? "-" : "", std::abs(v));
    if (std::isinf(v))
        return v > 0 ? "cute::numeric_limits<float>::infinity()"
                     : "-cute::numeric_limits<float>::infinity()";
    DG_HOST_UNREACHABLE("NaN input is not supported");
}

inline CUtensorMapDataType aten_dtype_to_tma_dtype_v2(
    const at::ScalarType& dtype, const bool& fp4_unpacked_smem = true) {
    switch (dtype) {
        case torch::kInt:           return CU_TENSOR_MAP_DATA_TYPE_INT32;
        case torch::kFloat:         return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
        case torch::kBFloat16:      return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        case torch::kFloat8_e4m3fn: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
        case kPackedFP4:            return fp4_unpacked_smem ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
                                                             : CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
        default: DG_HOST_UNREACHABLE("Unsupported dtype");
    }
}

inline CUtensorMapSwizzle mode_to_tma_swizzle_v2(const int& mode) {
    switch (mode) {
        case   0:
        case  16: return CU_TENSOR_MAP_SWIZZLE_NONE;
        case  32: return CU_TENSOR_MAP_SWIZZLE_32B;
        case  64: return CU_TENSOR_MAP_SWIZZLE_64B;
        case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
        default: DG_HOST_UNREACHABLE("Unsupported swizzling mode");
    }
}

inline CUtensorMap make_tma_2d_desc_v2(
    const torch::Tensor& t,
    int gmem_inner_dim, int gmem_outer_dim,
    int smem_inner_dim, int smem_outer_dim,
    const int& gmem_outer_stride,
    const int& swizzle_mode) {
    const auto elem_size = static_cast<int>(t.element_size());
    const auto num_stride_bytes = static_cast<uint32_t>(gmem_outer_stride) * static_cast<uint32_t>(elem_size);
    DG_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16u == 0u);
    DG_HOST_ASSERT(num_stride_bytes % 16u == 0u);
    if (swizzle_mode != 0)
        smem_inner_dim = swizzle_mode / elem_size;
    if (t.scalar_type() == kPackedFP4)
        DG_HOST_ASSERT(gmem_inner_dim % 128 == 0);

    CUtensorMap tensor_map;
    const cuuint64_t gmem_dims[2] = {static_cast<cuuint64_t>(gmem_inner_dim), static_cast<cuuint64_t>(gmem_outer_dim)};
    const cuuint32_t smem_dims[2] = {static_cast<cuuint32_t>(smem_inner_dim), static_cast<cuuint32_t>(smem_outer_dim)};
    const cuuint64_t gmem_strides[1] = {static_cast<cuuint64_t>(gmem_outer_stride) * static_cast<cuuint64_t>(elem_size)};
    const cuuint32_t elem_strides[2] = {1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &tensor_map, aten_dtype_to_tma_dtype_v2(t.scalar_type()),
        2, t.data_ptr(), gmem_dims, gmem_strides, smem_dims, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, mode_to_tma_swizzle_v2(swizzle_mode),
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tensor_map;
}

inline CUtensorMap make_tma_4d_desc_v2(
    const torch::Tensor& t,
    int gmem_dim_0, int gmem_dim_1, int gmem_dim_2, int gmem_dim_3,
    int smem_dim_0, int smem_dim_1, int smem_dim_2, int smem_dim_3,
    const int64_t& gmem_stride_0, const int64_t& gmem_stride_1, const int64_t& gmem_stride_2,
    const int& swizzle_mode) {
    const auto elem_size = static_cast<int>(t.element_size());
    const auto s0 = static_cast<cuuint64_t>(gmem_stride_0) * elem_size;
    const auto s1 = static_cast<cuuint64_t>(gmem_stride_1) * elem_size;
    const auto s2 = static_cast<cuuint64_t>(gmem_stride_2) * elem_size;
    DG_HOST_ASSERT(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16u == 0u);
    DG_HOST_ASSERT(s0 % 16u == 0u and s1 % 16u == 0u and s2 % 16u == 0u);
    if (swizzle_mode != 0)
        smem_dim_0 = swizzle_mode / elem_size;
    if (t.scalar_type() == kPackedFP4)
        DG_HOST_ASSERT(gmem_dim_0 % 128 == 0);

    CUtensorMap tensor_map;
    const cuuint64_t gmem_dims[4] = {
        static_cast<cuuint64_t>(gmem_dim_0), static_cast<cuuint64_t>(gmem_dim_1),
        static_cast<cuuint64_t>(gmem_dim_2), static_cast<cuuint64_t>(gmem_dim_3)};
    const cuuint32_t smem_dims[4] = {
        static_cast<cuuint32_t>(smem_dim_0), static_cast<cuuint32_t>(smem_dim_1),
        static_cast<cuuint32_t>(smem_dim_2), static_cast<cuuint32_t>(smem_dim_3)};
    const cuuint64_t gmem_strides[3] = {s0, s1, s2};
    const cuuint32_t elem_strides[4] = {1, 1, 1, 1};
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuTensorMapEncodeTiled(
        &tensor_map, aten_dtype_to_tma_dtype_v2(t.scalar_type()),
        4, t.data_ptr(), gmem_dims, gmem_strides, smem_dims, elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE, mode_to_tma_swizzle_v2(swizzle_mode),
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tensor_map;
}

inline CUtensorMap make_tma_weights_2d_desc_v2(
    const torch::Tensor& t, const int& block_k, const int& load_block_n, const int& swizzle_mode) {
    const auto num_domains = locality_domain::get_num_locality_domains();
    const bool localized = t.dim() == 3;
    const auto n_per_domain = static_cast<int>(localized ? t.size(1) : t.size(0) / num_domains);
    const auto k = static_cast<int>(t.size(-1)) * (t.scalar_type() == kPackedFP4 ? 2 : 1);
    const int64_t slice_stride = localized ? t.stride(0) : n_per_domain * t.stride(-2);
    return make_tma_4d_desc_v2(
        t,
        k, n_per_domain, num_domains, 1,
        block_k, load_block_n, 1, 1,
        t.stride(-2), slice_stride, slice_stride * num_domains,
        swizzle_mode);
}

inline CUtensorMap make_tma_weights_3d_desc_v2(
    const torch::Tensor& t, const int& block_k, const int& load_block_n, const int& swizzle_mode) {
    const auto num_domains = locality_domain::get_num_locality_domains();
    const bool localized = t.dim() == 4;
    const auto num_batches = static_cast<int>(t.size(localized ? 1 : 0));
    const auto n_per_domain = static_cast<int>(localized ? t.size(2) : t.size(1) / num_domains);
    const auto k = static_cast<int>(t.size(-1)) * (t.scalar_type() == kPackedFP4 ? 2 : 1);
    const int64_t slice_stride = localized ? t.stride(0) : n_per_domain * t.stride(-2);
    return make_tma_4d_desc_v2(
        t,
        k, n_per_domain, num_domains, num_batches,
        block_k, load_block_n, 1, 1,
        t.stride(-2), slice_stride, t.stride(localized ? 1 : 0),
        swizzle_mode);
}

inline CUtensorMap make_tma_sf_desc_v2(
    const torch::Tensor& t,
    int shape_mn, int shape_k,
    const int& block_mn, const int& gran_k,
    const int& num_groups,
    const int& smem_outer_dim,
    const int& sf_k_stride) {
    shape_mn = get_tma_aligned_size(shape_mn, static_cast<int>(t.element_size()));
    const auto gmem_outer_stride = sf_k_stride == 0 ? shape_mn : sf_k_stride;
    DG_HOST_ASSERT(gmem_outer_stride >= shape_mn);
    return make_tma_2d_desc_v2(
        t,
        shape_mn, ceil_div(shape_k, gran_k * (t.scalar_type() == torch::kFloat ? 1 : 4)) * num_groups,
        block_mn, smem_outer_dim,
        gmem_outer_stride,
        0);
}

} // namespace

int get_token_alignment(const WeaveLaunchConfig& cfg) {
    (void) cfg;
    return layout::inference::kLCMCandidateBlockM;
}

int get_block_m(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_tokens, int num_topk,
    const std::string& mma_type,
    const WeaveLaunchConfig& cfg) {
    DG_HOST_ASSERT(num_tokens >= 0);
    const auto mma_kind = parse_mma_kind_v2(mma_type);
    const auto [cluster_size, block_m, store_block_m, store_block_m_l2, block_k, num_epilogue_threads] =
        get_block_config_v2(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, cfg);
    (void) cluster_size; (void) store_block_m; (void) store_block_m_l2; (void) block_k; (void) num_epilogue_threads;
    return block_m;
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

std::tuple<int64_t, SlicerFn> build_buffer_and_slicer(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    int num_shared_experts,
    int num_ring_tokens, int num_sf_ring_tokens) {
    DG_HOST_ASSERT(num_ranks > 0 and static_cast<uint32_t>(num_ranks) <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DG_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_topk > 0 and num_topk <= 32);
    DG_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0);
    DG_HOST_ASSERT(activation == "swiglu");
    DG_HOST_ASSERT(num_shared_experts >= 0);
    DG_HOST_ASSERT(num_ring_tokens > 0);

    const int shared_intermediate_hidden = intermediate_hidden * num_shared_experts;
    const auto mma_kind = parse_mma_kind_v2(mma_type);
    const auto with_sf = is_mma_with_sf_v2(mma_kind);

    const auto mega_buffer = layout::inference::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, with_sf ? num_sf_ring_tokens : 0, with_sf,
        num_shared_experts);

    if (with_sf) {
        DG_HOST_ASSERT(hidden % 128 == 0 and intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(shared_intermediate_hidden % 128 == 0);
        DG_HOST_ASSERT(num_sf_ring_tokens > 0 and num_sf_ring_tokens % 4 == 0);
    }

    auto slice_input_buffers = [=](const torch::Tensor& buffer) {
        DG_HOST_ASSERT(buffer.is_contiguous());
        DG_HOST_ASSERT(buffer.nbytes() >= static_cast<size_t>(mega_buffer.get_num_bytes()));
        auto x = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base),
            {num_max_tokens_per_rank, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto x_sf = with_sf ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base),
            {num_max_tokens_per_rank, hidden / 128},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto topk_idx = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kInt64).device(buffer.device()));
        auto topk_weights = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base),
            {num_max_tokens_per_rank, num_topk},
            torch::TensorOptions().dtype(torch::kFloat32).device(buffer.device()));

        const auto shared_sf_rows = layout::inference::get_num_max_shared_sf_tokens(num_max_tokens_per_rank);
        auto shared_l1_acts = x;
        auto shared_l1_acts_sf = (with_sf and num_shared_experts > 0) ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l1_sf_buffer.base),
            {shared_sf_rows, hidden / 128},
            {1, shared_sf_rows},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts = num_shared_experts > 0 ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l2_token_buffer.base),
            {num_max_tokens_per_rank, shared_intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device())) : torch::Tensor();
        auto shared_l2_acts_sf = (with_sf and num_shared_experts > 0) ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.shared_l2_sf_buffer.base),
            {shared_sf_rows, shared_intermediate_hidden / 128},
            {1, shared_sf_rows},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();

        auto l1_acts = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base),
            {num_ring_tokens, hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l1_acts_sf = with_sf ? make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base),
            {num_sf_ring_tokens, hidden / 128},
            {1, num_sf_ring_tokens},
            torch::TensorOptions().dtype(torch::kInt).device(buffer.device())) : torch::Tensor();
        auto l2_acts = make_buffer_view_v2(
            buffer, reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base),
            {num_ring_tokens, intermediate_hidden},
            torch::TensorOptions().dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16).device(buffer.device()));
        auto l2_acts_sf = with_sf ? make_buffer_view_v2(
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

// ---------------------------------------------------------------------------
// Host launch-plan cache (see utils/host_fast_path.hpp). A plan memoizes every
// host-side product of the launch inputs: symmetric-buffer layout / required
// bytes, heuristic config, all TMA descriptors, the partial-row map table, the
// SymBuffer argument and the compiled kernel. The key contains the exact
// inputs (data pointers, dtypes, sizes, strides, shape integers, launch
// config), so a hit replays bit-identical kernel arguments. Device code and
// kernel source text are untouched.
// ---------------------------------------------------------------------------
struct V2Plan {
    std::shared_ptr<deep_jit::cuda::Kernel> kernel;
    int64_t required_bytes = 0;
    int smem_size = 0, num_threads = 0, num_sms = 0;
    layout::SymBuffer<> sym{};
    // Launch-argument order: l1_acts, l1_acts_sf, l1_weights, l1_weights_sf,
    // l1_output, l2_acts, l2_acts_sf, l2_weights, l2_weights_sf, then the nine
    // shared-expert maps in the same order as the launch below.
    CUtensorMap maps[18]{};
    layout::inference::MegaMoEPartialActMaps partial{};
    WeaveLaunchConfig cfg;
};

static host_fast::PlanCache<V2Plan> g_v2_plans;

static host_fast::Key build_v2_key(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights, const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l1_weights_sf,
    const torch::Tensor& shared_l2_weights, const torch::Tensor& shared_l2_weights_sf,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    int rank_idx, int num_max_tokens_per_rank,
    int num_experts, int num_experts_per_rank,
    int num_shared_experts,
    int num_tokens, int num_topk,
    int hidden, int intermediate_hidden,
    float activation_clamp, bool fast_math,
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
    key.push_i(num_experts);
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
    key.push_tensor(shared_l1_weights_sf);
    key.push_tensor(shared_l2_weights_sf);
    return key;
}

static void launch_v2_plan(
    const V2Plan& plan,
    const torch::Tensor& y,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const int num_tokens,
    const torch::Tensor& sm_locality_domains,
    const bool set_smem_attr) {
    int* cumulative_local_expert_recv_stats_ptr = nullptr;
    if (cumulative_local_expert_recv_stats.has_value())
        cumulative_local_expert_recv_stats_ptr = cumulative_local_expert_recv_stats->data_ptr<int>();
    const auto opts = jit->default_launch_options.override_with({
        .num_smem_bytes = plan.smem_size,
        .grid_dim = dim3(plan.num_sms, 1, 1),
        .block_dim = dim3(plan.num_threads, 1, 1),
        .cluster_dim = dim3(2, 1, 1),
    });
    host_fast::fast_launch(*plan.kernel, opts, set_smem_attr,
        y.data_ptr(),
        cumulative_local_expert_recv_stats_ptr,
        static_cast<uint32_t>(num_tokens),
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
        plan.maps[13],
        plan.maps[14],
        plan.maps[15],
        plan.maps[16],
        plan.maps[17],
        plan.partial,
        sm_locality_domains.data_ptr<uint8_t>(),
        static_cast<void*>(nullptr),
        0.0f);
}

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
#include <deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh>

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

void fp8_fp4_mega_moe(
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
    const WeaveLaunchConfig& cfg) {
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_experts == num_experts_per_rank * num_ranks);

    if (compile_only_enabled()) {
        // Compile-only mode never loads or launches; keep the original path.
        (void) build_v2_plan(
            y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
            shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
            cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, sm_locality_domains,
            rank_idx, num_max_tokens_per_rank, num_experts, num_experts_per_rank,
            num_shared_experts, num_tokens, num_topk, hidden, intermediate_hidden,
            activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt,
            cfg, /*compile_only=*/true);
        host_fast::prof_entry();
        return;
    }

    if (host_fast::enabled()) {
        host_fast::Key key;
        std::shared_ptr<V2Plan> plan;
        {
            HOST_PROF_SCOPE(V2_KEY);
            key = build_v2_key(
                y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
                shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
                sym_buffer, sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank,
                num_experts, num_experts_per_rank, num_shared_experts,
                num_tokens, num_topk, hidden, intermediate_hidden,
                activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt, cfg);
            plan = g_v2_plans.find(key);
        }
        // The stored config must equal the caller's entry-for-entry, not just
        // in its 64-bit key hash.
        if (plan != nullptr and plan->cfg == cfg) {
            DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(plan->required_bytes));
            HOST_PROF_SCOPE(V2_LAUNCH);
            launch_v2_plan(*plan, y, cumulative_local_expert_recv_stats, num_tokens,
                           sm_locality_domains, /*set_smem_attr=*/false);
            host_fast::prof_entry();
            return;
        }
        plan = build_v2_plan(
            y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
            shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
            cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, sm_locality_domains,
            rank_idx, num_max_tokens_per_rank, num_experts, num_experts_per_rank,
            num_shared_experts, num_tokens, num_topk, hidden, intermediate_hidden,
            activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt,
            cfg, /*compile_only=*/false);
        g_v2_plans.insert(key, plan);
        HOST_PROF_SCOPE(V2_LAUNCH);
        launch_v2_plan(*plan, y, cumulative_local_expert_recv_stats, num_tokens,
                       sm_locality_domains, /*set_smem_attr=*/true);
        host_fast::prof_entry();
        return;
    }

    // WEAVE_HOST_FAST_PATH=0: original per-call path (rebuild everything).
    const auto plan = build_v2_plan(
        y, l1_weights, l1_weights_sf, l2_weights, l2_weights_sf,
        shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf,
        cumulative_local_expert_recv_stats, sym_buffer, sym_buffer_ptrs, sm_locality_domains,
        rank_idx, num_max_tokens_per_rank, num_experts, num_experts_per_rank,
        num_shared_experts, num_tokens, num_topk, hidden, intermediate_hidden,
        activation_clamp, fast_math, num_ring_tokens_opt, num_sf_ring_tokens_opt,
        cfg, /*compile_only=*/false);
    HOST_PROF_SCOPE(V2_LAUNCH);
    launch_v2_plan(*plan, y, cumulative_local_expert_recv_stats, num_tokens,
                   sm_locality_domains, /*set_smem_attr=*/true);
    host_fast::prof_entry();
}

} // namespace deep_gemm::mega_v2
