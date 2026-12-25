#pragma once

// Fused BF16 -> quantized activations + routing metadata staging for the Weave
// MegaMoE symmetric buffer.
//
// Provenance: the kernel structure (one CTA per token, 16-byte BF16 vector
// loads, byte-addressed SF slot, fused top-k copy) and the E2M1 / UE8M0
// encoders are derived from the MIT-licensed DeepGEMM
// `impls/sm100_mega_moe_pre_dispatch.cuh` as shipped in SGLang's `sgl_deep_gemm`
// build (upstream DeepGEMM release 09e7d8e, "Public release 26/11/26").
//
// The quantization *recipes* are Weave's own, so the staged bytes are
// bit-identical to `weave_moe.ops.quantize_nvfp4` and
// `weave_moe.utils.per_token_cast_to_fp8(use_ue8m0=True, gran_k=32)`:
//   NVFP4  per-16 E4M3 SF, sf = e4m3(clamp(amax/6*inv_g, 2^-9, 448)), codes use
//          inv_g/sf_dec (inv_g = ModelOpt input outer scale, 1.0 when absent)
//   MXFP8  per-32 UE8M0 SF, sf = ceil_to_ue8m0(max(amax, 1e-4) / 448)
// With kPerTokenScale the NVFP4 outer scale is upstream's per-token one instead
// of a global constant: pts = max(row_absmax, 1e-4) / (448*6), inv_g = 1/pts,
// and pts is stored in `buf_x_scales` for the kernel to apply. That is the v2
// (verbatim upstream) NVFP4 dequantization contract, x ~= e2m1 * sf * pts.
//
// Each thread owns whole scale groups, so the group absmax needs no
// cross-thread reduction. Only the per-token row absmax does, and it is exact
// (bf16 -> f32 is exact, max is order-independent), so the staged bytes match
// the elementwise reference bit-for-bit.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace deep_gemm {

// E2M1 bucketize encode; boundaries are midpoints between adjacent
// representable magnitudes and a tie selects the even code, matching
// `cvt.rn.satfinite.e2m1x2.f32` and `ops._quantize_to_fp4_e2m1_rne`.
__forceinline__ __device__ uint32_t pre_dispatch_e2m1_encode(float v) {
    float ax = fabsf(v);
    if (ax > 6.0f) ax = 6.0f;
    uint32_t code = (ax > 0.25f) + (ax >= 0.75f) + (ax > 1.25f) +
                    (ax >= 1.75f) + (ax > 2.5f) + (ax >= 3.5f) + (ax > 5.0f);
    if ((v < 0.0f) && (code != 0u))
        code |= 0x8u;
    return code;
}

// Smallest power of two >= raw_scale, as a UE8M0 exponent byte in [1, 254].
__forceinline__ __device__ uint32_t pre_dispatch_cast_to_ue8m0(float raw_scale) {
    uint32_t bits = __float_as_uint(raw_scale);
    uint32_t exp = (bits >> 23u) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) exp += 1u;
    if (exp < 1u)   exp = 1u;
    if (exp > 254u) exp = 254u;
    return exp;
}

template <uint32_t kGroupSize, bool kNvfp4, bool kPerTokenScale, uint32_t kNumThreads,
          typename TopkIdxT, typename TopkWeightT>
__global__ __launch_bounds__(kNumThreads) void mega_moe_pre_dispatch_kernel(
    const __nv_bfloat16* __restrict__ x,
    const TopkIdxT*      __restrict__ topk_idx,
    const TopkWeightT*   __restrict__ topk_weights,
    void*                __restrict__ buf_x,
    uint8_t*             __restrict__ buf_x_sf,
    int64_t*             __restrict__ buf_topk_idx,
    float*               __restrict__ buf_topk_weights,
    float*               __restrict__ buf_x_scales,
    const uint32_t hidden,
    const uint32_t num_groups,
    const uint32_t top_k,
    const float weight_scale,
    float inv_g) {
    static_assert(kGroupSize == 16 or kGroupSize == 32, "scale groups are 16 (NVFP4) or 32 (MXFP8)");
    static_assert(kNvfp4 == (kGroupSize == 16), "NVFP4 acts use 16-element E4M3 blocks");
    static_assert(not kPerTokenScale or kNvfp4, "the per-token outer scale is NVFP4 only");
    constexpr uint32_t kVecs = kGroupSize / 8;  // 16-byte BF16 loads per group
    constexpr uint32_t kNumWarps = kNumThreads / 32;

    const uint32_t token = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const auto* row_in = x + static_cast<uint64_t>(token) * hidden;

    if constexpr (kPerTokenScale) {
        // Pass 1: row absmax. The row is re-read in pass 2, which hits L1/L2.
        float local_max = 0.0f;
        for (uint32_t g = tid; g < num_groups; g += kNumThreads) {
            const auto* group_in = reinterpret_cast<const uint4*>(row_in + g * kGroupSize);
            #pragma unroll
            for (uint32_t v = 0; v < kVecs; ++v) {
                uint4 bits = group_in[v];
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&bits);
                #pragma unroll
                for (uint32_t i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(pairs[i]);
                    local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
        }
        #pragma unroll
        for (uint32_t off = 16; off > 0; off >>= 1)
            local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
        __shared__ float warp_max[kNumWarps];
        __shared__ float row_pts;
        if ((tid & 31u) == 0u) warp_max[tid >> 5] = local_max;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < kNumWarps) ? warp_max[tid] : 0.0f;
            #pragma unroll
            for (uint32_t off = 16; off > 0; off >>= 1)
                v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
            if (tid == 0) {
                // Verbatim upstream per-token recipe, in f32 and in this order.
                const float pts = __fdiv_rn(fmaxf(v, 1e-4f), 448.0f * 6.0f);
                row_pts = pts;
                buf_x_scales[token] = pts;
            }
        }
        __syncthreads();
        inv_g = __fdiv_rn(1.0f, row_pts);
    }

    for (uint32_t g = tid; g < num_groups; g += kNumThreads) {
        const auto* group_in = reinterpret_cast<const uint4*>(row_in + g * kGroupSize);
        float vals[kGroupSize];
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t v = 0; v < kVecs; ++v) {
            uint4 bits = group_in[v];
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&bits);
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(pairs[i]);
                vals[v * 8 + 2 * i + 0] = f.x;
                vals[v * 8 + 2 * i + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }

        float inv_scale;
        uint32_t sf_byte;
        if constexpr (kNvfp4) {
            // Match ops.quantize_nvfp4(inv_global_scale=inv_g) bit-for-bit: the
            // per-16 E4M3 scale carries the outer scale, codes use inv_g/sf_dec.
            // __f*_rn force IEEE round-to-nearest without FMA contraction, so the
            // scale matches torch's separate float32 ops at rounding boundaries.
            const float sf = fminf(fmaxf(__fmul_rn(__fdiv_rn(amax, 6.0f), inv_g), 0x1p-9f), 448.0f);
            const __nv_fp8_storage_t sf8 = __nv_cvt_float_to_fp8(sf, __NV_SATFINITE, __NV_E4M3);
            const __half_raw hr = __nv_cvt_fp8_to_halfraw(sf8, __NV_E4M3);
            const float sf_dec = __half2float(*reinterpret_cast<const __half*>(&hr));
            inv_scale = sf_dec > 0.0f ? __fdiv_rn(inv_g, sf_dec) : 0.0f;
            sf_byte = static_cast<uint32_t>(sf8);
        } else {
            sf_byte = pre_dispatch_cast_to_ue8m0(fmaxf(amax, 1e-4f) / 448.0f);
            // 1 / 2^(exp-127) has fp32 bits (254 - exp) << 23.
            inv_scale = __uint_as_float((254u - sf_byte) << 23u);
        }

        if constexpr (kNvfp4) {
            // 16 E2M1 codes -> 8 bytes; byte b holds column 2b (low nibble)
            // and column 2b+1 (high nibble).
            uint64_t packed = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kGroupSize / 2; ++i) {
                const uint32_t lo = pre_dispatch_e2m1_encode(__fmul_rn(vals[2 * i + 0], inv_scale));
                const uint32_t hi = pre_dispatch_e2m1_encode(__fmul_rn(vals[2 * i + 1], inv_scale));
                packed |= static_cast<uint64_t>((lo & 0xFu) | ((hi & 0xFu) << 4u)) << (8u * i);
            }
            auto* row_out = reinterpret_cast<uint64_t*>(
                static_cast<uint8_t*>(buf_x) + static_cast<uint64_t>(token) * (hidden / 2));
            row_out[g] = packed;
        } else {
            // 32 E4M3 bytes -> two 16-byte stores.
            uint32_t words[kGroupSize / 4];
            #pragma unroll
            for (uint32_t i = 0; i < kGroupSize / 2; ++i) {
                const __nv_fp8x2_storage_t fp8x2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale),
                    __NV_SATFINITE, __NV_E4M3);
                words[i / 2] = (i % 2 == 0) ? static_cast<uint32_t>(fp8x2)
                                            : (words[i / 2] | (static_cast<uint32_t>(fp8x2) << 16u));
            }
            auto* row_out = reinterpret_cast<uint4*>(
                static_cast<uint8_t*>(buf_x) + static_cast<uint64_t>(token) * hidden);
            row_out[2 * g + 0] = make_uint4(words[0], words[1], words[2], words[3]);
            row_out[2 * g + 1] = make_uint4(words[4], words[5], words[6], words[7]);
        }

        // SF slot is row-major bytes: byte_off = token * num_groups + group.
        buf_x_sf[static_cast<uint64_t>(token) * num_groups + g] = static_cast<uint8_t>(sf_byte);
    }

    if (tid < top_k) {
        const uint64_t off = static_cast<uint64_t>(token) * top_k + tid;
        buf_topk_idx[off] = static_cast<int64_t>(topk_idx[off]);
        buf_topk_weights[off] = static_cast<float>(topk_weights[off]) * weight_scale;
    }
}

}  // namespace deep_gemm
