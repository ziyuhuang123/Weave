// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: sgl-project/DeepGEMM dev, include/deep_gemm/common/packing.cuh
// Upstream commit 6b106787ad0fb9463a1e524083ccbf65169ea929, MIT License.
// Copied by tools/import_upstream_v2.py; the only change is the include root
// (<deep_gemm/...> -> <deep_gemm/v2/...>) so this kernel compiles against its own
// verbatim infrastructure instead of weave's modified headers.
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
