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

namespace deep_gemm::sm100_fp8_fp4 {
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

} // namespace
} // namespace deep_gemm::sm100_fp8_fp4
