// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
//         deep_gemm/include/deep_gemm/common/packing.cuh, MIT License.
// Copied by tools/import_upstream_v2.py --profile fp8; the only change is the
// include root (<deep_gemm/...> -> <deep_gemm/v2_inference/...>) so this kernel
// compiles against verbatim upstream 09e7d8e infrastructure without colliding
// with weave v1 or sgl_deep_gemm v2 headers.
// ---------------------------------------------------------------------------
#pragma once

#include <cute/util/type_traits.hpp>
#include <cutlass/float_subbyte.h>

namespace deep_gemm {

template <typename dtype_t>
constexpr CUTLASS_HOST_DEVICE uint32_t get_smem_pack_factor() {
    // Packed FP4 stores two logical elements per byte in shared memory.
    return cute::is_same_v<dtype_t, cutlass::float_e2m1_t> ? 2 : 1;
}

} // namespace deep_gemm
