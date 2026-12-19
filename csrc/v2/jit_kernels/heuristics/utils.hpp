// ---------------------------------------------------------------------------
// Verbatim upstream host snapshot -- DO NOT EDIT THE BODY.
// Source: sgl-project/DeepGEMM dev, csrc/jit_kernels/heuristics/utils.hpp
// Upstream commit 6b106787ad0fb9463a1e524083ccbf65169ea929, MIT License.
// Copied by tools/import_upstream_v2_host.py; the only changes are the include root
// (<deep_gemm/...> -> <deep_gemm/v2/...>), the enclosing namespace
// (deep_gemm -> deep_gemm::v2) and the `_v2` JIT kernel name, so this host code drives
// the verbatim v2 device snapshot instead of weave's forked headers.
// ---------------------------------------------------------------------------
#pragma once

#include <cute/arch/mma_sm100_desc.hpp>
// Reuse some types in the JIT modules
#include <deep_gemm/v2/common/types.cuh>

#include "common.hpp"
#include "../../utils/exception.hpp"

namespace deep_gemm::v2 {

static int get_num_element_bits(const MmaKind& mma_kind) {
    switch (mma_kind) {
        case MmaKind::BF16:     return 16;
        case MmaKind::MXFP8FP4: return 8;
        case MmaKind::MXF4:     return 4;
        default: DG_HOST_UNREACHABLE("Unknown MMA kind");
    }
}

template <typename size_type_t>
static int get_swizzle_mode(const int& block_size, const size_type_t& elem_size) {
    // `> 0` means interleaving
    // 16B actually means non-swizzling (but interleaving)
    for (const int& mode: {128, 64, 32, 16}) {
        if ((block_size * static_cast<int>(elem_size)) % mode == 0)
            return mode;
    }
    DG_HOST_UNREACHABLE("Unreachable");
}

} // namespace deep_gemm::v2
