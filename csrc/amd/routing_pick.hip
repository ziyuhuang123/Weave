// EP8 only. Build explicitly with hipcc --offload-arch=gfx942 -ffp-contract=off.
// Trusted packed inputs only. vec[E+16] has nonnegative int32 counts, bms[n_bm]
// has positive int32 heights. Other arrays follow pack_hw_table's tiered5 ABI.
// Allocate int64 rows[8][18+n_bm], int32 out_idx[1], double out_time[2].
// All pointers except stream refer to prevalidated, contiguous device arrays.
// The producer and consumer must share stream order. No synchronization here.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "../common/routing_cost_core.hpp"
#include "../common/routing_plan.hpp"

namespace deep_gemm::routing_features {

static __device__ __forceinline__ int64_t rf_warp_sum64(int64_t v) {
    for (int d = 32; d != 0; d >>= 1) v += __shfl_down(v, d, 64);
    return v;
}

static __device__ __forceinline__ int64_t rf_warp_max64(int64_t v) {
    for (int d = 32; d != 0; d >>= 1) {
        const int64_t other = __shfl_down(v, d, 64);
        v = other > v ? other : v;
    }
    return v;
}

static __device__ __forceinline__ void rf_reduce_plan64(PlanAccum& p) {
    p.wsum = rf_warp_sum64(p.wsum);
    p.full_tiles = rf_warp_sum64(p.full_tiles);
    p.full_pad = rf_warp_sum64(p.full_pad);
    p.cap_tiles = rf_warp_sum64(p.cap_tiles);
    p.cap_pad = rf_warp_sum64(p.cap_pad);
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        p.full_tiers[t] = rf_warp_sum64(p.full_tiers[t]);
        p.full_firsts[t] = rf_warp_sum64(p.full_firsts[t]);
        p.cap_tiers[t] = rf_warp_sum64(p.cap_tiers[t]);
        p.cap_firsts[t] = rf_warp_sum64(p.cap_firsts[t]);
    }
}

static __device__ __forceinline__ int64_t rf_flat_rows(int64_t n, int64_t denom) {
    // n and denom are below 2^37 (64 experts times INT32_MAX). Split one
    // factor before squaring a large n so every product fits signed int64.
    if (n <= INT32_MAX) return n * n / denom;
    constexpr int64_t base = 1 << 20;
    const int64_t high = n * (n / base);
    return (high / denom) * base + ((high % denom) * base + n * (n % base)) / denom;
}

static __device__ __forceinline__ void rf_reduce_rank_ep8(
        const int32_t* vec, int64_t* rows,
        const int32_t* bms, int E, int n_bm) {
    const int rank = static_cast<int>(threadIdx.x) >> 6;
    const int lane = static_cast<int>(threadIdx.x) & 63;
    const int epr = E >> 3, base = rank * epr;
    int64_t experts = 0, total_rows = 0, hot_rows = 0;
    PlanAccum plan{};
    // E <= 512, so every wave lane owns at most one expert.
    const int64_t m = lane < epr ? vec[base + lane] : 0;
    if (m > 0) {
        experts = 1;
        hot_rows = total_rows = m;
        plan.add(m);
    }
    experts = rf_warp_sum64(experts);
    total_rows = rf_warp_sum64(total_rows);
    hot_rows = rf_warp_max64(hot_rows);
    rf_reduce_plan64(plan);
    int64_t* out = rows + rank * (18 + n_bm);
    for (int b = 0; b < n_bm; ++b) {
        const auto bm = static_cast<uint32_t>(bms[b]);
        int64_t tiles = m > 0 ? (static_cast<uint32_t>(m) + bm - 1) / bm : 0;
        tiles = rf_warp_sum64(tiles);
        if (lane == 0) out[2 + b] = tiles;
    }
    if (lane == 0) {
        const int64_t denom = experts * hot_rows > 1 ? experts * hot_rows : 1;
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = vec[E + rank];
        out[3 + n_bm] = vec[E + 8 + rank];
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = rf_flat_rows(total_rows, denom);
        out[6 + n_bm] = plan.pad();
        out[7 + n_bm] = plan.tiles();
        const int64_t* tiers = plan.tiers();
        const int64_t* firsts = plan.firsts();
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            out[8 + n_bm + t] = tiers[t];
            out[13 + n_bm + t] = firsts[t];
        }
    }
}

static __global__ void __launch_bounds__(512) device_pick_tiered_ep8(
        const int32_t* vec, int64_t* rows,
        const double* params, const int32_t* meta, const double* adtab,
        const int32_t* bms, int E, int n_bm, int variants, int ref,
        int ref_bm, double guard, int32_t* out_idx, double* out_time) {
    rf_reduce_rank_ep8(vec, rows, bms, E, n_bm);
    __syncthreads();
    __shared__ double scores[128];
    const int lane = static_cast<int>(threadIdx.x), rank = lane & 7;
    const int stride = 18 + n_bm;
    // Eight adjacent lanes score the ranks of each variant.
    for (int base = 0; base < variants; base += 64) {
        const int v = base + (lane >> 3);
        double us = 0.0;
        if (v < variants) {
            const double* p = params + v * kSbCoeffStride;
            const int32_t* m = meta + kHwMetaHeader + v * kSbMetaStride;
            const auto terms = weave_eval_sb_packed(p, m, adtab, rows + stride * rank, n_bm);
            if (terms.T_rank > 0.0) us = terms.T_rank;
        }
        for (int d = 4; d != 0; d >>= 1) {
            const double peer = __shfl_down(us, d, 8);
            if (peer > us) us = peer;
        }
        if (rank == 0 && v < variants) scores[v] = us;
    }
    __syncthreads();
    if (lane == 0) {
        WeaveHwSelectionReducer state;
        for (int v = 0; v < variants; ++v) {
            const int bm = meta[kHwMetaHeader + v * kSbMetaStride + 4];
            state.add_variant<false>(v, bm, scores[v], {}, ref, ref_bm);
        }
        // finish() preserves raw min1/min2, hence negative margin after ref guard.
        const auto result = state.finish<false>(variants, guard);
        *out_idx = result.index;
        out_time[0] = result.us;
        out_time[1] = result.margin;
    }
}

}  // namespace deep_gemm::routing_features

extern "C" hipError_t weave_launch_pick_tiered_ep8_gfx942(
        const int32_t* vec, int64_t* rows, const double* params,
        const int32_t* meta, const double* adtab, const int32_t* bms,
        int E, int world, int n_bm, int variants, int ref, int ref_bm,
        double guard, double scale, int32_t* out_idx, double* out_time,
        hipStream_t stream) {
    if (world != 8 || E < 8 || E > 512 || E % 8 != 0 ||
        variants < 1 || variants > 128 || n_bm < 1 || n_bm > 8 ||
        ref < -1 || ref >= variants || scale != 1.0 ||
        !std::isfinite(guard) || guard < 0.0 || guard > 1.0 || !vec || !rows ||
        !params || !meta || !adtab || !bms || !out_idx || !out_time)
        return hipErrorInvalidValue;
    hipLaunchKernelGGL((deep_gemm::routing_features::device_pick_tiered_ep8),
        dim3(1), dim3(512), 0, stream, vec, rows, params, meta, adtab,
        bms, E, n_bm, variants, ref, ref_bm, guard, out_idx, out_time);
    return hipGetLastError();
}
