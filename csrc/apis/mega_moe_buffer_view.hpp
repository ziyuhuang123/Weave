#pragma once

#include <torch/python.h>

#include <deep_gemm/common/math.cuh>

namespace deep_gemm::mega {

// Create a tensor view into `buffer` at byte offset `offset_bytes` while
// retaining a strong reference to `buffer` in the DataPtr deleter so views
// cannot dangle (GPU UAF) after `SymmBuffer.destroy()`.
inline torch::Tensor make_buffer_view(
    const torch::Tensor& buffer,
    const int64_t offset_bytes,
    const torch::IntArrayRef sizes,
    const torch::TensorOptions& options) {
    return torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), offset_bytes),
        sizes,
        [keep = buffer](void*) {},
        options);
}

inline torch::Tensor make_buffer_view(
    const torch::Tensor& buffer,
    const int64_t offset_bytes,
    const torch::IntArrayRef sizes,
    const torch::IntArrayRef strides,
    const torch::TensorOptions& options) {
    return torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), offset_bytes),
        sizes,
        strides,
        [keep = buffer](void*) {},
        options);
}

} // namespace deep_gemm::mega
