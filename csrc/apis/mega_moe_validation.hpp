#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <c10/cuda/CUDAFunctions.h>
#include <torch/python.h>

#include <deep_gemm/layout/sym_buffer.cuh>
#include "../utils/exception.hpp"

namespace deep_gemm::mega {

struct MegaMoECommonArgsView {
    const torch::Tensor& y;
    const torch::Tensor& l1_weights;
    const torch::Tensor& l2_weights;
    const std::optional<torch::Tensor> l1_weights_sf;
    const std::optional<torch::Tensor> l2_weights_sf;
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats;
    const torch::Tensor& sym_buffer;
    const std::vector<int64_t>& sym_buffer_ptrs;
    int rank_idx;
    int num_max_tokens_per_rank;
    int num_experts;
    int num_experts_per_rank;
    int num_topk;
    int hidden;
    int intermediate_hidden;
    bool exact_stats_numel = false;
};

inline void validate_mega_moe_common_args(const MegaMoECommonArgsView& a) {
    // Output tensor `y`
    DG_HOST_ASSERT(a.y.dim() == 2);
    DG_HOST_ASSERT(a.y.is_cuda() and a.y.scalar_type() == torch::kBFloat16 and a.y.is_contiguous());
    DG_HOST_ASSERT(a.y.get_device() == c10::cuda::current_device());

    // Non-zero dimensions and token bounds (blocks division-by-zero and negative counts)
    DG_HOST_ASSERT(a.hidden > 0 and a.intermediate_hidden > 0);
    DG_HOST_ASSERT(a.num_max_tokens_per_rank > 0);
    DG_HOST_ASSERT(a.num_topk > 0 and a.num_topk <= 32);
    DG_HOST_ASSERT(a.y.size(0) >= 0 and a.y.size(0) <= a.num_max_tokens_per_rank);
    DG_HOST_ASSERT(a.y.size(1) == a.hidden);

    // Rank and symmetric buffer pointer validation
    const auto num_ranks = static_cast<int>(a.sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_ranks > 0 and static_cast<size_t>(num_ranks) <= layout::kNumMaxRanks);
    DG_HOST_ASSERT(a.rank_idx >= 0 and a.rank_idx < num_ranks);
    DG_HOST_ASSERT(a.num_experts > 0 and a.num_experts % num_ranks == 0);
    DG_HOST_ASSERT(a.num_experts_per_rank > 0 and a.num_experts == a.num_experts_per_rank * num_ranks);

    // Same-device and contiguity checks across all core tensors
    const auto output_device = a.y.device();
    const auto is_local_cuda_tensor = [&output_device](const torch::Tensor& tensor) {
        return tensor.is_cuda() and tensor.device() == output_device;
    };
    DG_HOST_ASSERT(is_local_cuda_tensor(a.sym_buffer) and a.sym_buffer.is_contiguous());
    DG_HOST_ASSERT(a.sym_buffer_ptrs[a.rank_idx] == reinterpret_cast<int64_t>(a.sym_buffer.data_ptr()));

    DG_HOST_ASSERT(a.l1_weights.dim() == 3 and a.l2_weights.dim() == 3);
    DG_HOST_ASSERT(is_local_cuda_tensor(a.l1_weights) and is_local_cuda_tensor(a.l2_weights));
    DG_HOST_ASSERT(a.l1_weights.is_contiguous() and a.l2_weights.is_contiguous());
    if (a.l1_weights_sf.has_value())
        DG_HOST_ASSERT(is_local_cuda_tensor(a.l1_weights_sf.value()));
    if (a.l2_weights_sf.has_value())
        DG_HOST_ASSERT(is_local_cuda_tensor(a.l2_weights_sf.value()));

    if (a.cumulative_local_expert_recv_stats.has_value()) {
        const auto& stats = a.cumulative_local_expert_recv_stats.value();
        DG_HOST_ASSERT(is_local_cuda_tensor(stats));
        DG_HOST_ASSERT(stats.scalar_type() == torch::kInt);
        DG_HOST_ASSERT(stats.is_contiguous());
        if (a.exact_stats_numel) {
            DG_HOST_ASSERT(stats.numel() == a.num_experts_per_rank);
        } else {
            DG_HOST_ASSERT(stats.numel() >= a.num_experts_per_rank);
        }
    }
}

} // namespace deep_gemm::mega
