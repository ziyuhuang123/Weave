#pragma once

#include <cuda_runtime.h>

#include "../common/routing_cost_core.hpp"
#include "../common/routing_plan.hpp"

namespace deep_gemm::routing_features {

static __device__ __forceinline__ int64_t rf_scale(int32_t v, double scale) {
    return scale == 1.0 ? v : static_cast<int64_t>(static_cast<double>(v) * scale + 0.5);
}

static __device__ __forceinline__ int64_t rf_warp_sum(int64_t v) {
    for (int d = 16; d != 0; d >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

static __device__ __forceinline__ int64_t rf_warp_max(int64_t v) {
    for (int d = 16; d != 0; d >>= 1) {
        const int64_t other = __shfl_down_sync(0xffffffffu, v, d);
        v = other > v ? other : v;
    }
    return v;
}

static __device__ __forceinline__ void rf_reduce_plan(PlanAccum& p) {
    p.wsum = rf_warp_sum(p.wsum);
    p.full_tiles = rf_warp_sum(p.full_tiles);
    p.full_pad = rf_warp_sum(p.full_pad);
    p.cap_tiles = rf_warp_sum(p.cap_tiles);
    p.cap_pad = rf_warp_sum(p.cap_pad);
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        p.full_tiers[t] = rf_warp_sum(p.full_tiers[t]);
        p.full_firsts[t] = rf_warp_sum(p.full_firsts[t]);
        p.cap_tiers[t] = rf_warp_sum(p.cap_tiers[t]);
        p.cap_firsts[t] = rf_warp_sum(p.cap_firsts[t]);
    }
}

static __device__ __forceinline__ void rf_reduce_rank(
        const int32_t* vec, int64_t* rows, int64_t* hist, const int32_t* bms,
        int E, int world, int n_bm, double scale) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (warp >= world)
        return;

    const int epr = E / world;
    const int base = warp * epr;
    int64_t experts = 0, total_rows = 0, hot_rows = 0;
    PlanAccum plan;

    for (int e = lane; e < epr; e += 32) {
        const int64_t m = rf_scale(vec[base + e], scale);
        hist[base + e] = m;
        if (m > 0) {
            ++experts;
            total_rows += m;
            hot_rows = m > hot_rows ? m : hot_rows;
            plan.add(m);
        }
    }

    experts = rf_warp_sum(experts);
    total_rows = rf_warp_sum(total_rows);
    hot_rows = rf_warp_max(hot_rows);
    rf_reduce_plan(plan);
    int64_t* out = rows + warp * (18 + n_bm);

    for (int b = 0; b < n_bm; ++b) {
        const int bm = bms[b];
        const uint32_t bm32 = static_cast<uint32_t>(bm);
        int64_t tiles = 0;
        for (int e = lane; e < epr; e += 32) {
            const int64_t m = hist[base + e];
            if (m > 0) {
                if (m + bm - 1 <= 0xFFFFFFFFLL)
                    tiles += (static_cast<uint32_t>(m) + bm32 - 1) / bm32;
                else
                    tiles += (m + bm - 1) / bm;
            }
        }
        tiles = rf_warp_sum(tiles);
        if (lane == 0)
            out[2 + b] = tiles;
    }

    if (lane == 0) {
        const int64_t denom = experts * hot_rows > 1 ? experts * hot_rows : 1;
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = rf_scale(vec[E + warp], scale);
        out[3 + n_bm] = rf_scale(vec[E + world + warp], scale);
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = (total_rows * total_rows) / denom;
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

// Single-CTA scoring, one lane per rank and candidate. The input comes from
// the just-completed routing all-reduce on the caller's stream.
static __global__ void __launch_bounds__(256) device_pick_fixed(
        const int32_t* vec, int64_t* rows, int64_t* hist,
        const double* params, const int32_t* meta, const double* adtab,
        const int32_t* bms, int E, int world, int n_bm, int variants, int ref,
        int ref_bm, double guard, double scale, int32_t* out_idx, double* out_time) {
    const int lane = static_cast<int>(threadIdx.x);
    const int stride = 18 + n_bm, epr = E / world;
    // One warp per rank. Every lane participates in the reductions even if
    // the expert count is smaller than a warp or the histogram is sparse.
    rf_reduce_rank(vec, rows, hist, bms, E, world, n_bm, scale);
    __syncthreads();

    __shared__ double scores[128];
    const int rank = lane % world;
    const int per_pass = blockDim.x / world;
    for (int base = 0; base < variants; base += per_pass) {
        const int v = base + lane / world;
        double us = 0.0;
        if (v < variants) {
            const auto* p = params + v * kHwCoeffStride;
            const auto* m = meta + kHwMetaHeader + v * kHwMetaStride;
            const auto terms = weave_eval_hw_row_terms(
                p, m, adtab, bms, n_bm, rows + stride * rank, hist + epr * rank, epr, nullptr, rank);
            if (terms.T_rank > 0.0) us = terms.T_rank;
        }
        for (int delta = world / 2; delta > 0; delta /= 2) {
            const double peer = __shfl_down_sync(0xffffffffu, us, delta, world);
            if (peer > us) us = peer;
        }
        if (rank == 0 && v < variants)
            scores[v] = us;
    }
    __syncthreads();

    // Strictly ordered reduction preserves the host tie break and guard.
    if (lane == 0) {
        WeaveHwSelectionReducer state;
        for (int v = 0; v < variants; ++v) {
            const int bm = meta[kHwMetaHeader + v * kHwMetaStride + 4];
            state.add_variant<false>(v, bm, scores[v], {}, ref, ref_bm);
        }
        const auto out = state.finish<false>(variants, guard);
        *out_idx = out.index;
        out_time[0] = out.us;
        out_time[1] = out.margin;
    }
}

// Internal entry for validated, packed fixed-layout tables. The owner keeps the
// non-aliasing buffers alive on stream. vec has E + 2 * world nonnegative counts,
// rows has world * (18 + n_bm) elements, hist has E. As in the host reducer,
// scaled counts and squared rank sums must fit in int64_t. Build with --fmad=false.
static inline cudaError_t launch_pick_fixed(
        const int32_t* vec, int64_t* rows, int64_t* hist, const double* params,
        const int32_t* meta, const double* adtab, const int32_t* bms,
        int E, int world, int n_bm, int variants, int ref, int ref_bm,
        double guard, double scale, int32_t* out_idx, double* out_time, cudaStream_t stream) {
    if ((world != 4 && world != 8) || E < world || E > 512 || E % world != 0 ||
        variants < 1 || variants > 128 || n_bm < 1 || n_bm > 256 ||
        ref < -1 || ref >= variants || !std::isfinite(scale) || scale <= 0.0 ||
        !std::isfinite(guard) || guard < 0.0 ||
        !vec || !rows || !hist || !params || !meta || !adtab || !bms || !out_idx || !out_time)
        return cudaErrorInvalidValue;
    device_pick_fixed<<<1, 256, 0, stream>>>(
        vec, rows, hist, params, meta, adtab, bms, E, world, n_bm, variants,
        ref, ref_bm, guard, scale, out_idx, out_time);
    return cudaGetLastError();
}

}  // namespace deep_gemm::routing_features
