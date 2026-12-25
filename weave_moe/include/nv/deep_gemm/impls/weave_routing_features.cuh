#pragma once

#include <cstdint>

namespace deep_gemm {

template <typename idx_t>
__global__ void weave_extract_routing_vec_kernel(
        const idx_t* __restrict__ topk_idx,
        int32_t* __restrict__ out_vec,
        int32_t num_tokens,
        int32_t num_topk,
        int32_t num_experts,
        int32_t world,
        int32_t rank,
        int64_t row_stride,
        int32_t use_smem) {
    extern __shared__ int32_t smem[];
    const int32_t vec_len = num_experts + 2 * world;
    const int32_t epr = num_experts / world;
    int32_t* dst_buf = use_smem ? smem : out_vec;

    if (use_smem) {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_len;
             i += static_cast<int32_t>(blockDim.x))
            smem[i] = 0;
        __syncthreads();
    }

    const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                        static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * static_cast<int32_t>(blockDim.x);

    for (int32_t t = tid; t < num_tokens; t += stride) {
        const idx_t* row = topk_idx + static_cast<int64_t>(t) * row_stride;
        if (world <= 64) {
            uint64_t seen_mask = 0;
            for (int32_t k = 0; k < num_topk; ++k) {
                const int64_t e = static_cast<int64_t>(row[k]);
                if (e >= 0 and e < num_experts) {
                    atomicAdd(&dst_buf[e], 1);
                    const int32_t dst = static_cast<int32_t>(e) / epr;
                    if (dst != rank) {
                        atomicAdd(&dst_buf[num_experts + dst], 1);
                        seen_mask |= (uint64_t(1) << dst);
                    }
                }
            }
            while (seen_mask != 0) {
                const int32_t dst = __ffsll(static_cast<long long>(seen_mask)) - 1;
                seen_mask &= (seen_mask - 1);
                atomicAdd(&dst_buf[num_experts + world + dst], 1);
            }
        } else {
            for (int32_t k = 0; k < num_topk; ++k) {
                const int64_t e = static_cast<int64_t>(row[k]);
                if (e >= 0 and e < num_experts) {
                    atomicAdd(&dst_buf[e], 1);
                    const int32_t dst = static_cast<int32_t>(e) / epr;
                    if (dst != rank) {
                        atomicAdd(&dst_buf[num_experts + dst], 1);
                        bool dup = false;
                        for (int32_t prev = 0; prev < k; ++prev) {
                            const int64_t pe = static_cast<int64_t>(row[prev]);
                            if (pe >= 0 and pe < num_experts and
                                static_cast<int32_t>(pe) / epr == dst) {
                                dup = true;
                                break;
                            }
                        }
                        if (not dup)
                            atomicAdd(&dst_buf[num_experts + world + dst], 1);
                    }
                }
            }
        }
    }

    if (use_smem) {
        __syncthreads();
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_len;
             i += static_cast<int32_t>(blockDim.x)) {
            const int32_t v = smem[i];
            if (v != 0)
                atomicAdd(&out_vec[i], v);
        }
    }
}

}  // namespace deep_gemm
