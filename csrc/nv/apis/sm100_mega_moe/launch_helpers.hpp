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

#include "plan_types.hpp"
#include "plan_v2.hpp"

namespace deep_gemm::sm100_fp8_fp4 {
namespace {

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

} // namespace deep_gemm::sm100_fp8_fp4
