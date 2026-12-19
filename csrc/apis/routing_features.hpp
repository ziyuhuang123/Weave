#pragma once
// =============================================================================
// Variable-token routing feature extraction for the Weave runtime cost model.
//
// Design invariants:
//   - Compiles at most 2 cubins total (int64_t and int32_t index types),
//     never parameterized on num_tokens, num_experts, world, or rank.
//   - Zero dynamic GPU/CPU allocations per step; writes into a pre-allocated
//     int32 buffer of length E + 2*world.
//   - Handles num_tokens == 0 cleanly (memsets out_vec to zero without
//     launching a kernel so the caller's all_reduce never hangs).
//   - reduce_routing_vec performs pure integer aggregation on CPU;
//     select_variant_from_rows / select_variant_from_vec evaluate the exact
//     canonical roofline formula over a compact flat coefficient table in C++
//     with zero per-step heap allocations.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include "../runtime/jit.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::routing_features {

namespace py = pybind11;

static auto get_extract_kernel(const bool is_i64) {
    using KernelPtr = decltype(jit->compile(std::string{}, std::string{}));
    struct CachedKernel {
        const void* runtime_ptr = nullptr;
        KernelPtr kernel;
    };
    thread_local CachedKernel cache[2];
    auto& slot = cache[is_i64 ? 0 : 1];
    const void* cur_runtime = static_cast<const void*>(jit.operator->());
    if (slot.runtime_ptr == cur_runtime and slot.kernel != nullptr)
        return slot.kernel;
    const char* idx_type = is_i64 ? "int64_t" : "int32_t";
    const char* kernel_name = is_i64 ? "weave_extract_routing_vec_i64" : "weave_extract_routing_vec_i32";
    slot.kernel = jit->compile(kernel_name, std::format(R"(
#include <deep_gemm/impls/weave_routing_features.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&weave_extract_routing_vec_kernel<{}>);
}}
)", idx_type));
    slot.runtime_ptr = cur_runtime;
    return slot.kernel;
}

static void extract_routing_vec(const torch::Tensor& topk_idx,
                                int num_tokens,
                                int num_experts,
                                int world,
                                int rank,
                                const torch::Tensor& out_vec) {
    DG_HOST_ASSERT(topk_idx.dim() == 2);
    DG_HOST_ASSERT(topk_idx.is_cuda());
    DG_HOST_ASSERT(topk_idx.stride(1) == 1);
    DG_HOST_ASSERT(num_tokens >= 0 and num_tokens <= topk_idx.size(0));
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    DG_HOST_ASSERT(rank >= 0 and rank < world);

    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(out_vec.dim() == 1 and out_vec.is_cuda() and out_vec.is_contiguous());
    DG_HOST_ASSERT(out_vec.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(out_vec.numel() >= vec_len);

    const auto stream = at::cuda::getCurrentCUDAStream();
    DG_CUDA_RUNTIME_CHECK(cudaMemsetAsync(
        out_vec.data_ptr(), 0, static_cast<size_t>(vec_len) * sizeof(int32_t), stream));

    const int num_topk = static_cast<int>(topk_idx.size(1));
    if (num_tokens == 0 or num_topk == 0)
        return;

    const bool is_i64 = topk_idx.scalar_type() == torch::kInt64;
    const bool is_i32 = topk_idx.scalar_type() == torch::kInt32;
    DG_HOST_ASSERT(is_i64 or is_i32);

    const auto kernel = get_extract_kernel(is_i64);

    constexpr int kThreads = 256;
    const int blocks = std::min((num_tokens + kThreads - 1) / kThreads, 64);
    const bool use_smem = vec_len <= 4096;
    const int smem_bytes = use_smem ? vec_len * static_cast<int>(sizeof(int32_t)) : 0;

    jit->launch(kernel, {
        .num_smem_bytes = smem_bytes,
        .grid_dim = dim3(static_cast<unsigned>(blocks), 1, 1),
        .block_dim = dim3(kThreads, 1, 1),
    }, topk_idx.data_ptr(), out_vec.data_ptr(),
       static_cast<int32_t>(num_tokens),
       static_cast<int32_t>(num_topk),
       static_cast<int32_t>(num_experts),
       static_cast<int32_t>(world),
       static_cast<int32_t>(rank),
       static_cast<int64_t>(topk_idx.stride(0)),
       static_cast<int32_t>(use_smem ? 1 : 0));
}

// ceil(m/bm) accumulated over every candidate tile height. This is the hot loop of the
// routing reduce: active_experts x n_bm integer divisions per rank, and a 64-bit divide
// costs about three times a 32-bit one. Rows per expert are bounded by S*K, so the
// numerator fits uint32 for any realistic batch; the wide path stays for the general case.
// Identical integer semantics either way, so the Python parity contract is unaffected.
struct BmLadder {
    uint32_t small[64];
    std::vector<uint32_t> large;
    uint32_t* p;
    int n;
    int64_t max_bm;
    explicit BmLadder(const std::vector<int>& bms)
        : n(static_cast<int>(bms.size())), max_bm(0) {
        p = small;
        if (n > 64) {
            large.resize(static_cast<size_t>(n));
            p = large.data();
        }
        for (int b = 0; b < n; ++b) {
            const int bm = bms[static_cast<size_t>(b)];
            p[b] = static_cast<uint32_t>(bm);
            if (bm > max_bm) max_bm = bm;
        }
    }
};

static inline void accum_k_tiles(int64_t* out, int64_t m, const BmLadder& ladder,
                                 const std::vector<int>& bms) {
    if (m + ladder.max_bm - 1 <= 0xFFFFFFFFLL) {
        const uint32_t m32 = static_cast<uint32_t>(m);
        for (int b = 0; b < ladder.n; ++b)
            out[b] += static_cast<int64_t>((m32 + ladder.p[b] - 1) / ladder.p[b]);
    } else {
        for (int b = 0; b < ladder.n; ++b) {
            const int64_t bm = static_cast<int64_t>(bms[static_cast<size_t>(b)]);
            out[b] += (m + bm - 1) / bm;
        }
    }
}

// Adaptive-plan tile totals for one rank, bit-for-bit mirroring the EP8 kernel
// planner (direct_gather_and_greedy_tiles.hpp, WEAVE_BM_TIER_MODE=2 /
// WEAVE_ROUNDUP_SINGLE_TILE=2): the full {256,128,64,32,16} greedy plan, and the
// cap64 {64,32,16} plan the kernel switches to when the rank's 16-rounded row
// total (wsum = sum of ceil(m_e/16)*16) is below 2560.
struct PlanAccum {
    int64_t wsum = 0;
    int64_t full_tiles = 0, full_pad = 0;
    int64_t cap_tiles = 0, cap_pad = 0;

    void add(int64_t m) {
        if (m <= 0)
            return;
        const int64_t q = (m + 15) / 16;
        wsum += q * 16;
        const int64_t qbase = q / 16;
        const int64_t rem = q % 16;
        const int64_t n256 = qbase + (rem >= 12 ? 1 : 0);
        const int64_t n128 = (rem >= 6 && rem <= 11) ? 1 : 0;
        const int64_t n64 = (rem == 3 || rem == 4 || rem == 5 || rem == 11) ? 1 : 0;
        const int64_t n32 = (rem == 2 || rem == 10) ? 1 : 0;
        const int64_t n16 = (rem == 1 || rem == 5 || rem == 9) ? 1 : 0;
        full_tiles += n256 + n128 + n64 + n32 + n16;
        full_pad += 256 * n256 + 128 * n128 + 64 * n64 + 32 * n32 + 16 * n16;
        const int64_t cbase = q / 4;
        const int64_t crem = q % 4;
        const int64_t c64 = cbase + (crem == 3 ? 1 : 0);
        const int64_t c32 = (crem == 2) ? 1 : 0;
        const int64_t c16 = (crem == 1) ? 1 : 0;
        cap_tiles += c64 + c32 + c16;
        cap_pad += 64 * c64 + 32 * c32 + 16 * c16;
    }

    int64_t tiles() const { return wsum < 2560 ? cap_tiles : full_tiles; }
    int64_t pad() const { return wsum < 2560 ? cap_pad : full_pad; }
};
// Pure integer aggregation of the all-reduced [hist(E), r_in(world), u_in(world)]
// CPU vector into `world` rows:
//   [experts, rows, k_tiles[bm_0], ..., k_tiles[bm_{B-1}], r_in, u_in, hot_rows,
//    flat_rows, plan_pad, plan_tiles]
static std::vector<std::vector<int64_t>> reduce_routing_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const std::vector<int>& bms) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    for (int bm : bms)
        DG_HOST_ASSERT(bm > 0);

    const int epr = num_experts / world;
    const size_t n_bm = bms.size();
    const size_t cols = 8 + n_bm;
    const BmLadder ladder(bms);
    std::vector<std::vector<int64_t>> rows(static_cast<size_t>(world),
                                           std::vector<int64_t>(cols, 0));

    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    auto at_idx = [p32, p64](int i) -> int64_t {
        return p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
    };

    for (int j = 0; j < world; ++j) {
        auto& out = rows[static_cast<size_t>(j)];
        int64_t experts = 0;
        int64_t total_rows = 0;
        int64_t hot_rows = 0;
        PlanAccum plan;
        const int base = j * epr;
        for (int e = 0; e < epr; ++e) {
            const int64_t m = at_idx(base + e);
            if (m > 0) {
                ++experts;
                total_rows += m;
                if (m > hot_rows)
                    hot_rows = m;
                accum_k_tiles(out.data() + 2, m, ladder, bms);
                plan.add(m);
            }
        }
        const int64_t denom = std::max<int64_t>(1, experts * hot_rows);
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = at_idx(num_experts + j);
        out[3 + n_bm] = at_idx(num_experts + world + j);
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = (total_rows * total_rows) / denom;
        out[6 + n_bm] = plan.pad();
        out[7 + n_bm] = plan.tiles();
    }
    return rows;
}

// The shared fragment owns the compact layout contract (kCoeffStride = 19;,
// kMetaStride = 5;) and the bit-exact selection arithmetic.
#include "routing_cost_core.hpp"

static std::tuple<int, double, double> select_variant_from_rows(
        const std::vector<std::vector<int64_t>>& rows,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        int num_variants,
        int n_bm,
        int default_idx,
        int default_block_m,
        double min_gain) {
    DG_HOST_ASSERT(not rows.empty());
    const int world = static_cast<int>(rows.size());
    const int row_stride = static_cast<int>(rows[0].size());
    DG_HOST_ASSERT(row_stride >= 5 + n_bm);

    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.strides[0] == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kCoeffStride);
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.strides[0] == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kMetaStride);

    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }
    for (int j = 0; j < world; ++j) {
        DG_HOST_ASSERT(static_cast<int>(rows[static_cast<size_t>(j)].size()) == row_stride);
        std::copy(rows[static_cast<size_t>(j)].begin(), rows[static_cast<size_t>(j)].end(),
                  flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride));
    }
    return select_variant_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        num_variants, default_idx, default_block_m, min_gain);
}

static std::tuple<int, double, double> select_variant_from_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const std::vector<int>& bms,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        int num_variants,
        int default_idx,
        int default_block_m,
        double min_gain,
        double scale = 1.0) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const int n_bm = static_cast<int>(bms.size());
    for (int bm : bms)
        DG_HOST_ASSERT(bm > 0);
    const BmLadder ladder(bms);

    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.strides[0] == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kCoeffStride);
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.strides[0] == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kMetaStride);

    const int epr = num_experts / world;
    const int row_stride = 8 + n_bm;
    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }

    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale)
            return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };

    for (int j = 0; j < world; ++j) {
        int64_t* out = flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
        for (int b = 0; b < n_bm; ++b)
            out[2 + b] = 0;
        int64_t experts = 0;
        int64_t total_rows = 0;
        int64_t hot_rows = 0;
        PlanAccum plan;
        const int base = j * epr;
        for (int e = 0; e < epr; ++e) {
            const int64_t m = at_idx(base + e);
            if (m > 0) {
                ++experts;
                total_rows += m;
                if (m > hot_rows)
                    hot_rows = m;
                accum_k_tiles(out + 2, m, ladder, bms);
                plan.add(m);
            }
        }
        const int64_t denom = std::max<int64_t>(1, experts * hot_rows);
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = at_idx(num_experts + j);
        out[3 + n_bm] = at_idx(num_experts + world + j);
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = (total_rows * total_rows) / denom;
        out[6 + n_bm] = plan.pad();
        out[7 + n_bm] = plan.tiles();
    }

    return select_variant_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        num_variants, default_idx, default_block_m, min_gain);
}

// =============================================================================
// Scheme B physical selector: three-stage GPU timeline (zero per-step heap allocations)
// =============================================================================
// Bit-for-bit identical to weave_moe/mega/hwmodel.py::pack_hw_table +
// _select_hw_rows_py (which reproduce predict_rank_us / eval_timeline).
// All per-(variant, model-dims) constants are precomputed once at profile load into a
// flat table; the per-step work is the routing-dependent tile count, the explicit
// SM/Cluster wave quantization and the head/body/tail timeline.  There is NO p-norm:
// the middle stage is max(comp,comm) + c_cont*min(comp,comm).
static constexpr int kHwCoeffStride = 24;
static constexpr int kHwMetaStride = 10;
static constexpr int kHwTileLutLen = 256;
static constexpr int kHwAdLutLo = 16;
static constexpr int kHwAdLutHi = 256;
static constexpr int kHwAdLutLen = kHwAdLutHi - kHwAdLutLo + 1;
static constexpr int32_t kHwFlagAdaptive       = 1 << 0;
static constexpr int32_t kHwFlagSplit          = 1 << 1;
static constexpr int32_t kHwFlagHostBm         = 1 << 2;
static constexpr int32_t kHwFlagPerExpert      = 1 << 3;
static constexpr int32_t kHwFlagAdditiveReload = 1 << 4;
static constexpr int32_t kHwFlagUnifiedTile    = 1 << 5;
static constexpr int32_t kHwFlagSymEpiOverlap  = 1 << 6;

// Port of the host's shape-adaptive BLOCK_M choice (csrc/apis/mega_moe_v2.cpp
// get_block_config_v2).  ``mean_rows`` is num_expected_tokens = S_global*K/E.  Kept in
// exact FP order with hwmodel.host_block_m; -ffp-contract=off makes the two agree bit-wise.
static inline int hw_host_block_m(double mean_rows, int epr) {
    const double exp = mean_rows;
    const double covered = exp + (exp >= 240.0 ? 3.0 : 1.0) * std::sqrt(exp);
    int block_m = exp <= 10.0 ? 16 : 32;
    if (exp > 24.0) {
        int num_blocks = static_cast<int>(std::ceil(covered / 240.0));
        if (num_blocks == 1 and covered > 192.0 and epr < 14)
            num_blocks = 2;
        for (const int candidate : {64, 128, 192, 240}) {
            block_m = candidate;
            if (num_blocks * candidate >= covered)
                break;
        }
    }
    return block_m;
}

// Feature column of the largest ladder BM <= bm (hwmodel._bm_column).
static inline int hw_bm_column(const int32_t* bms, int n_bm, int bm) {
    int best = 0;
    for (int i = 0; i < n_bm; ++i)
        if (bms[i] <= bm) best = i;
    return 2 + best;
}

static std::tuple<int, double, double> select_hwmodel_core(
        const int64_t* feat_rows,
        int world,
        int row_stride,
        int n_bm,
        const double* params,
        const int32_t* meta,
        const double* adtab,
        const int32_t* bms,
        int num_variants,
        int default_idx,
        int default_block_m,
        double guard_residual,
        const int64_t* hists = nullptr,
        int hist_epr = 0) {
    DG_HOST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    const int r_col = 2 + n_bm;
    const int u_col = 3 + n_bm;
    const int h_col = 4 + n_bm;
    const int pad_col = 6 + n_bm;
    const int tile_col = 7 + n_bm;
    DG_HOST_ASSERT(row_stride > tile_col);

    double totals_stack[64];
    std::vector<double> totals_heap;
    double* totals = totals_stack;
    if (num_variants > 64) {
        totals_heap.resize(static_cast<size_t>(num_variants));
        totals = totals_heap.data();
    }

    int best_idx = 0;
    double best_us = std::numeric_limits<double>::infinity();
    int ref_idx = -1;
    double ref_us = std::numeric_limits<double>::infinity();
    double min1 = std::numeric_limits<double>::infinity();
    double min2 = std::numeric_limits<double>::infinity();

    for (int v = 0; v < num_variants; ++v) {
        const double* p = params + static_cast<size_t>(v) * kHwCoeffStride;
        const int32_t* m = meta + static_cast<size_t>(v) * kHwMetaStride;
        const int c1 = 2 + static_cast<int>(m[0]);
        const int c2 = 2 + static_cast<int>(m[1]);
        const int32_t flags = m[2];
        const int ad_off = static_cast<int>(m[3]);
        const int bm1_val = static_cast<int>(m[4]);
        const int n1 = static_cast<int>(m[5]);
        const int n2 = static_cast<int>(m[6]);
        const int C = static_cast<int>(m[7]);
        const int bm2_val = m[9] > 0 ? static_cast<int>(m[9]) : bm1_val;
        const bool adaptive = (flags & kHwFlagAdaptive) != 0;
        const bool split = (flags & kHwFlagSplit) != 0;
        const bool hostbm = (flags & kHwFlagHostBm) != 0;
        const bool per_expert = (flags & kHwFlagPerExpert) != 0;
        const bool additive_reload = (flags & kHwFlagAdditiveReload) != 0;
        const bool unified_tile = (flags & kHwFlagUnifiedTile) != 0;
        const bool sym_epi = (flags & kHwFlagSymEpiOverlap) != 0;
        const bool use_pe = per_expert and hists != nullptr and hist_epr > 0 and not split;
        const bool use_pe_split = unified_tile and split and hists != nullptr and hist_epr > 0;

        const double tau = p[0], alpha_wave = p[1], wpass_us = p[2];
        const double rho0 = p[3], kappa_l2_bytes = p[4], act_per_row = p[5];
        const double phi = p[6], epi_per_row = p[7], scat_per_row = p[8];
        const double pull_per_row = p[9], head_per_row = p[10];
        const double t_head_fixed = p[11], hoff = p[12], c_cont = p[13];
        const double tail_per_row = p[14], tail_hot = p[15];
        const double m_first_cap = p[16], owner_comm = p[17], dedup = p[18];
        const double wbytes = p[19], epr = p[20];
        const double gamma_epi = p[21], rd_econc_cap = p[22], cold_exp_us = p[23];

        double worst = 0.0;
        for (int j = 0; j < world; ++j) {
            const int64_t* row = feat_rows + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
            const double n_act = static_cast<double>(row[0]);
            const double d_rows = static_cast<double>(row[1]);
            const double d_rin = static_cast<double>(row[r_col]);
            const double d_uin = static_cast<double>(row[u_col]);
            const double d_hot = static_cast<double>(row[h_col]);
            double K;
            int bm_eff, slot;
            if (adaptive) {
                const double tiles = static_cast<double>(row[tile_col]);
                const double pad = static_cast<double>(row[pad_col]);
                bm_eff = tiles > 0.0 ? static_cast<int>(std::nearbyint(pad / tiles)) : bm1_val;
                if (bm_eff < kHwAdLutLo) bm_eff = kHwAdLutLo;
                if (bm_eff > kHwAdLutHi) bm_eff = kHwAdLutHi;
                K = tiles;
                slot = bm_eff - kHwAdLutLo;
            } else if (hostbm) {
                bm_eff = hw_host_block_m(d_rows / epr, static_cast<int>(epr));
                if (bm_eff < kHwAdLutLo) bm_eff = kHwAdLutLo;
                if (bm_eff > kHwAdLutHi) bm_eff = kHwAdLutHi;
                K = static_cast<double>(row[hw_bm_column(bms, n_bm, bm_eff)]);
                slot = bm_eff - kHwAdLutLo;
            } else {
                bm_eff = bm1_val;
                K = static_cast<double>(row[c1]);
                slot = 0;
            }
            // Unified V5 / Scheme B per-expert exact tile accumulation (zero m>256 clamp when unified_tile).
            const double* lut_ptr = adtab + static_cast<size_t>(ad_off)
                                    + static_cast<size_t>(slot) * kHwTileLutLen;
            int m_eff = K > 0.0 ? static_cast<int>(std::nearbyint(d_rows / K)) : 1;
            if (m_eff < 1) m_eff = 1;
            if (m_eff > kHwTileLutLen) m_eff = kHwTileLutLen;
            const double tt = lut_ptr[m_eff - 1];
            // Stage 1: explicit SM/Cluster wave quantization of the scheduler task stream.
            const int64_t J = split
                ? row[c1] * n1 + row[c2] * n2
                : static_cast<int64_t>(K) * (n1 + n2);
            double f_wave = 1.0;
            double t_wave = 0.0;
            if (J > 0) {
                const int64_t waves = (J + C - 1) / C;
                const double q_wave = static_cast<double>(C * waves) / static_cast<double>(J);
                f_wave = 1.0 + alpha_wave * (q_wave - 1.0);
                if (use_pe_split) {
                    const int64_t* h = hists + static_cast<size_t>(j) * static_cast<size_t>(hist_epr);
                    const double* lut1 = adtab + static_cast<size_t>(ad_off);
                    const double* lut2 = lut1 + kHwTileLutLen;
                    double w_sum = 0.0;
                    for (int e = 0; e < hist_epr; ++e) {
                        const int64_t m_e = h[e];
                        if (m_e > 0) {
                            const int64_t q1 = m_e / bm1_val;
                            const int64_t r1 = m_e - q1 * bm1_val;
                            const int64_t q2 = m_e / bm2_val;
                            const int64_t r2 = m_e - q2 * bm2_val;
                            const double t1 = static_cast<double>(q1) * lut1[bm1_val - 1]
                                            + (r1 > 0 ? lut1[static_cast<int>(r1) - 1] : 0.0);
                            const double t2 = static_cast<double>(q2) * lut2[bm2_val - 1]
                                            + (r2 > 0 ? lut2[static_cast<int>(r2) - 1] : 0.0);
                            w_sum += t1 * static_cast<double>(n1) + t2 * static_cast<double>(n2);
                        }
                    }
                    t_wave = (w_sum / static_cast<double>(C)) * f_wave;
                } else if (use_pe) {
                    const int64_t* h = hists + static_cast<size_t>(j) * static_cast<size_t>(hist_epr);
                    double s_ktau = 0.0;
                    if (unified_tile) {
                        const double ih_bm = lut_ptr[bm_eff - 1];
                        for (int e = 0; e < hist_epr; ++e) {
                            const int64_t m_e = h[e];
                            if (m_e > 0) {
                                const int64_t q_e = m_e / bm_eff;
                                const int64_t r_e = m_e - q_e * bm_eff;
                                s_ktau += static_cast<double>(q_e) * ih_bm
                                        + (r_e > 0 ? lut_ptr[static_cast<int>(r_e) - 1] : 0.0);
                            }
                        }
                    } else {
                        for (int e = 0; e < hist_epr; ++e) {
                            const int64_t m_e = h[e];
                            if (m_e > 0) {
                                const int64_t ke = (m_e + bm_eff - 1) / bm_eff;
                                const int mm = m_e <= kHwTileLutLen ? static_cast<int>(m_e) : kHwTileLutLen;
                                s_ktau += static_cast<double>(ke) * lut_ptr[mm - 1];
                            }
                        }
                    }
                    t_wave = ((s_ktau * static_cast<double>(n1 + n2)) / static_cast<double>(C)) * f_wave;
                } else {
                    t_wave = (static_cast<double>(J) / static_cast<double>(C)) * tt * f_wave;
                }
            }
            // Real hardware L2 capacity weight reload on the extra tiles of each expert.
            const double n_rd = rd_econc_cap > 0.0
                ? (n_act < rd_econc_cap ? n_act : rd_econc_cap) : n_act;
            const double w_act = n_rd * wbytes;
            const double denom = w_act + kappa_l2_bytes;
            const double rho = denom > 0.0 ? rho0 * w_act / denom : 0.0;
            double ex;
            if (split) {
                double ex1 = static_cast<double>(row[c1]) - n_act;
                if (ex1 < 0.0) ex1 = 0.0;
                double ex2 = static_cast<double>(row[c2]) - n_act;
                if (ex2 < 0.0) ex2 = 0.0;
                ex = (2.0 * ex1 + ex2) / 3.0;
            } else {
                ex = K - n_act;
                if (ex < 0.0) ex = 0.0;
            }
            // First tile of every active expert reads its weights from HBM; extra tiles
            // re-read with probability rho_L2, the rest hit the real hardware L2.
            const double t_wpass = n_act * wpass_us;
            const double t_reload = ex * rho * wpass_us;
            const double t_act = d_rows * act_per_row;
            const double t_cold_exp = unified_tile ? (n_act * cold_exp_us * f_wave) : 0.0;
            double t_gemm;
            if (sym_epi) {
                const double t_gemm_comp = (t_wave + t_cold_exp + t_reload) * phi;
                const double t_gemm_mem = t_wpass + t_reload + t_act;
                t_gemm = t_gemm_comp > t_gemm_mem ? t_gemm_comp : t_gemm_mem;
            } else if (additive_reload) {
                const double t_w_add = t_wave + t_reload;
                const double t_base_mem = t_wpass + t_act;
                t_gemm = t_w_add > t_base_mem ? t_w_add : t_base_mem;
            } else {
                const double t_mem = t_wpass + t_reload + t_act;
                t_gemm = t_wave > t_mem ? t_wave : t_mem;
            }
            // Legacy hot-expert straggler lower bound (skipped in unified_tile).
            if (not unified_tile) {
                const int64_t j_hot = d_hot > 0.0
                    ? ((static_cast<int64_t>(d_hot) + bm_eff - 1) / bm_eff) * (n1 + n2) : 0;
                if (j_hot > 0) {
                    double tau_hot = tt;
                    if (use_pe) {
                        const int mh = static_cast<int64_t>(d_hot) <= kHwTileLutLen
                            ? static_cast<int>(d_hot) : kHwTileLutLen;
                        tau_hot = lut_ptr[mh - 1];
                    }
                    const double t_strag = static_cast<double>((j_hot + C - 1) / C) * tau_hot;
                    if (t_strag > t_gemm) t_gemm = t_strag;
                }
            }
            // Stage 2: head / body / tail.  DEDUP_MODE=1 pulls unique tokens (u_in) while
            // scatter emits all expert outputs (r_in under per_expert mode).
            const double d_in = dedup > 0.0 ? d_uin : d_rin;
            const double m_out = per_expert ? d_rin : d_in;
            const double m_first = d_in < m_first_cap ? d_in : m_first_cap;
            const double t_head = t_head_fixed + m_first * head_per_row;
            const double t_pull_rem = (d_in - m_first) * pull_per_row;
            const double t_scat = m_out * scat_per_row;
            const double g_tot = sym_epi
                ? (t_gemm + d_rows * epi_per_row)
                : (t_gemm * phi + d_rows * epi_per_row);
            double comp, comm;
            if (owner_comm > 0.0) {
                comp = g_tot + hoff;
                comm = t_pull_rem + t_scat;
            } else if (sym_epi) {
                const double gmx = g_tot >= t_scat ? g_tot : t_scat;
                const double gmn = g_tot < t_scat ? g_tot : t_scat;
                comp = gmx + gamma_epi * gmn;
                comm = t_pull_rem;
            } else {
                comp = g_tot + t_scat;
                comm = t_pull_rem;
            }
            const double mx = comp >= comm ? comp : comm;
            const double mn = comp < comm ? comp : comm;
            const double t_mid = mx + c_cont * mn;
            const double t_tail = d_rows * tail_per_row + tail_hot * d_hot;
            const double total_j = t_head + t_mid + t_tail;
            if (total_j > worst)
                worst = total_j;
        }
        totals[v] = worst;
        if (worst < best_us) {
            best_us = worst;
            best_idx = v;
        }
        // compiled-default reference: explicit empty-env variant, else the fastest
        // variant whose tile height matches the host heuristic's dynamic BLOCK_M.
        if (default_idx >= 0) {
            if (v == default_idx and worst < ref_us) { ref_us = worst; ref_idx = v; }
        } else if (default_block_m > 0 and bm1_val == default_block_m and worst < ref_us) {
            ref_us = worst; ref_idx = v;
        }
        if (worst < min1) { min2 = min1; min1 = worst; }
        else if (worst < min2) { min2 = worst; }
    }

    if (guard_residual > 0.0 and ref_idx >= 0 and best_idx != ref_idx and ref_us > 0.0) {
        if (best_us > ref_us * (1.0 - guard_residual)) {
            best_idx = ref_idx;
            best_us = ref_us;
        }
    }

    const double margin = (num_variants > 1)
        ? (best_us > 0.0 ? (min2 - best_us) / best_us : std::numeric_limits<double>::infinity())
        : std::numeric_limits<double>::infinity();
    return std::make_tuple(best_idx, best_us, margin);
}

static std::tuple<int, double, double> select_hwmodel_from_rows(
        const std::vector<std::vector<int64_t>>& rows,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        const py::buffer& adtab_buf,
        const std::vector<int>& bms,
        int num_variants,
        int n_bm,
        int default_idx,
        int default_block_m,
        double guard_residual,
        const std::optional<std::vector<int64_t>>& hists_opt = std::nullopt,
        int hist_epr = 0) {
    DG_HOST_ASSERT(not rows.empty());
    DG_HOST_ASSERT(static_cast<int>(bms.size()) == n_bm);
    const int world = static_cast<int>(rows.size());
    const int row_stride = static_cast<int>(rows[0].size());
    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    const py::buffer_info ainfo = adtab_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ainfo.ndim == 1 and ainfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kHwCoeffStride);
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kHwMetaStride);

    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }
    for (int j = 0; j < world; ++j) {
        DG_HOST_ASSERT(static_cast<int>(rows[static_cast<size_t>(j)].size()) == row_stride);
        std::copy(rows[static_cast<size_t>(j)].begin(), rows[static_cast<size_t>(j)].end(),
                  flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride));
    }
    const double* params = static_cast<const double*>(pinfo.ptr);
    const int32_t* meta = static_cast<const int32_t*>(minfo.ptr);
    bool needs_hist = false;
    for (int v = 0; v < num_variants; ++v) {
        const int32_t flags = meta[v * kHwMetaStride + 2];
        needs_hist = needs_hist or ((flags & kHwFlagPerExpert) != 0)
                     or (((flags & kHwFlagUnifiedTile) != 0) and ((flags & kHwFlagSplit) != 0));
    }
    const int expected_epr = num_variants > 0 ? static_cast<int>(params[20]) : 0;
    if (needs_hist) {
        DG_HOST_ASSERT(expected_epr > 0 and hists_opt.has_value() and hist_epr == expected_epr);
        DG_HOST_ASSERT(static_cast<int>(hists_opt->size()) == world * expected_epr);
    } else if (hists_opt.has_value() or hist_epr != 0) {
        DG_HOST_ASSERT(hists_opt.has_value() and hist_epr > 0);
        DG_HOST_ASSERT(expected_epr <= 0 or hist_epr == expected_epr);
        DG_HOST_ASSERT(static_cast<int>(hists_opt->size()) == world * hist_epr);
    }
    return select_hwmodel_core(
        flat, world, row_stride, n_bm,
        params,
        meta,
        static_cast<const double*>(ainfo.ptr),
        bms.data(),
        num_variants, default_idx, default_block_m, guard_residual,
        hists_opt.has_value() ? hists_opt->data() : nullptr, hist_epr);
}
static std::tuple<int, double, double> select_hwmodel_from_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const std::vector<int>& bms,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        const py::buffer& adtab_buf,
        int num_variants,
        int default_idx,
        int default_block_m,
        double guard_residual,
        double scale = 1.0) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const int n_bm = static_cast<int>(bms.size());
    for (int bm : bms)
        DG_HOST_ASSERT(bm > 0);
    const BmLadder ladder(bms);
    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    const py::buffer_info ainfo = adtab_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ainfo.ndim == 1 and ainfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kHwCoeffStride);
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kHwMetaStride);

    const int epr = num_experts / world;
    const int row_stride = 8 + n_bm;
    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }
    int64_t hist_stack[1024];
    std::vector<int64_t> hist_heap;
    int64_t* hists = hist_stack;
    if (num_experts > 1024) {
        hist_heap.resize(static_cast<size_t>(num_experts));
        hists = hist_heap.data();
    }
    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale) return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };
    for (int j = 0; j < world; ++j) {
        int64_t* out = flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
        for (int b = 0; b < n_bm; ++b) out[2 + b] = 0;
        int64_t experts = 0, total_rows = 0, hot_rows = 0;
        PlanAccum plan;
        const int base = j * epr;
        for (int e = 0; e < epr; ++e) {
            const int64_t m = at_idx(base + e);
            hists[base + e] = m;
            if (m > 0) {
                ++experts;
                total_rows += m;
                if (m > hot_rows) hot_rows = m;
                accum_k_tiles(out + 2, m, ladder, bms);
                plan.add(m);
            }
        }
        const int64_t denom = std::max<int64_t>(1, experts * hot_rows);
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = at_idx(num_experts + j);
        out[3 + n_bm] = at_idx(num_experts + world + j);
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = (total_rows * total_rows) / denom;
        out[6 + n_bm] = plan.pad();
        out[7 + n_bm] = plan.tiles();
    }
    return select_hwmodel_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        static_cast<const double*>(ainfo.ptr),
        bms.data(),
        num_variants, default_idx, default_block_m, guard_residual,
        hists, epr);
}


// ---------------------------------------------------------------------------
// Scheme B selector (per-expert dense curves + three-segment GPU timeline).
// Bit-identical to weave_moe/mega/sbtable.py::_select_sb_vec_py (zero std::pow).
// ---------------------------------------------------------------------------
struct SbScan {
    double tsum;
    double nblk;
    double kg;
};

static SbScan sb_scan_curve(const int64_t* hist, int epr, int cid, double rho,
                            int m_max, const double* curve_buf, const int32_t* curve_meta,
                            double num_sms) {
    SbScan out{0.0, 1.0, 0.0};
    if (cid < 0) return out;
    const int off = cid * 2 * (m_max + 1);
    const int bm = curve_meta[cid * 4];
    const int bn = curve_meta[cid * 4 + 1];
    const int n_cols = curve_meta[cid * 4 + 2];
    const int nblk = std::max(1, static_cast<int>(std::ceil(static_cast<double>(n_cols) / bn)));
    const double* base = curve_buf + off;
    const double* extra = curve_buf + off + (m_max + 1);
    double kg = 0.0;
    double tsum = 0.0;
    for (int e = 0; e < epr; ++e) {
        const int64_t m = hist[e];
        if (m <= 0) continue;
        const int mm = static_cast<int>(std::min<int64_t>(m, m_max));
        kg += static_cast<double>((m + bm - 1) / bm);
        tsum += base[mm] + rho * extra[mm];
    }
    if (kg <= 0.0) return out;
    const double j = kg * static_cast<double>(nblk);
    const double q = num_sms * std::ceil(j / num_sms) / j;
    out.tsum = tsum;
    out.nblk = q;
    out.kg = kg;
    return out;
}

static std::tuple<int, double, double> select_sbmodel_from_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        const py::buffer& curve_buf,
        const py::buffer& curve_meta,
        const py::buffer& gparams_buf,
        const py::buffer& gints_buf,
        int default_idx,
        double guard_residual,
        double knob_guard,
        double scale = 1.0) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    const py::buffer_info cinfo = curve_buf.request();
    const py::buffer_info cminfo = curve_meta.request();
    const py::buffer_info ginfo = gparams_buf.request();
    const py::buffer_info giinfo = gints_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(cinfo.ndim == 1 and cinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(cminfo.ndim == 1 and cminfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ginfo.ndim == 1 and ginfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(giinfo.ndim == 1 and giinfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    const double* p = static_cast<const double*>(pinfo.ptr);
    const int32_t* meta = static_cast<const int32_t*>(minfo.ptr);
    const double* cb = static_cast<const double*>(cinfo.ptr);
    const int32_t* cm = static_cast<const int32_t*>(cminfo.ptr);
    const double* gp = static_cast<const double*>(ginfo.ptr);
    const int32_t* gi = static_cast<const int32_t*>(giinfo.ptr);
    const int num_variants = gi[0];
    const int m_max = gi[2];
    const double c_cont = gp[0], alpha = gp[1], s_sm = gp[2], t0 = gp[3];
    const double gemm_scale = gp[4], hbm_mult = gp[5], taskq_gain = gp[6];
    const double rho0 = gp[9], kappa = gp[10], c_l2 = gp[11], w_act = gp[12], num_sms = gp[13];
    const double hb_a = gp[14], hb_o = gp[15], c_str = gp[16];

    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale) return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };
    const int epr = num_experts / world;
    const int SB_COEFF_STRIDE = 24;
    const int SB_META_STRIDE = 6;
    std::vector<double> preds(static_cast<size_t>(num_variants), 0.0);
    for (int v = 0; v < num_variants; ++v) {
        const double* pv = p + static_cast<size_t>(v) * SB_COEFF_STRIDE;
        const int32_t* mv = meta + static_cast<size_t>(v) * SB_META_STRIDE;
        const int c1 = static_cast<int>(pv[0]);
        const int c2 = static_cast<int>(pv[1]);
        const double bm2 = pv[3];
        const int flags = mv[2];
        const bool dedup = mv[4] != 0;
        const bool fused = (flags & 4) != 0;
        const bool owner_comm = (flags & 8) != 0;
        const bool hbm = (flags & 16) != 0;
        const bool taskq = (flags & 32) != 0;
        const double phi = std::max(0.2, std::min(1.0, 1.0 - s_sm * pv[14]));
        const double b_in = std::max(1.0, pv[10]);
        const double b_out = std::max(1.0, pv[11]);
        const double b_head = std::max(1.0, pv[12]);
        const double vhead = pv[13];
        const double cold2 = pv[15];
        double worst = 0.0;
        for (int j = 0; j < world; ++j) {
            std::vector<int64_t> hist(static_cast<size_t>(epr));
            int n_act = 0, hot = 0;
            for (int e = 0; e < epr; ++e) {
                const int64_t m = at_idx(j * epr + e);
                hist[static_cast<size_t>(e)] = m;
                if (m > 0) {
                    ++n_act;
                    if (m > hot) hot = static_cast<int>(m);
                }
            }
            const double rho = rho0 * (w_act * n_act) /
                               std::max(1e-9, w_act * n_act + kappa * c_l2);
            SbScan s1 = sb_scan_curve(hist.data(), epr, c1, rho, m_max, cb, cm, num_sms);
            double tg = s1.tsum * (1.0 + alpha * (s1.nblk - 1.0));
            if (c2 >= 0 and not fused) {
                SbScan s2 = sb_scan_curve(hist.data(), epr, c2, rho, m_max, cb, cm, num_sms);
                tg += s2.tsum * (1.0 + alpha * (s2.nblk - 1.0));
            }
            tg *= gemm_scale;
            if (taskq and taskq_gain != 0.0)
                tg = std::max(0.8 * tg, tg - taskq_gain * static_cast<double>(n_act));
            const double d_in = static_cast<double>(at_idx(num_experts + j));
            const double u_in = static_cast<double>(at_idx(num_experts + world + j));
            const double m_out = dedup ? u_in : d_in;
            const double m_first = vhead > 0.0 ? std::min(d_in, vhead) : 0.0;
            const double t_head = t0 + m_first * hb_a / b_head;
            const double t_pull = std::max(0.0, d_in - m_first) * hb_a / b_in;
            double t_scat = m_out * hb_o / b_out;
            if (hbm) t_scat *= hbm_mult;
            double comp, comm;
            if (owner_comm) {
                comp = tg * phi;
                comm = t_pull + t_scat;
            } else {
                comp = tg * phi + t_scat;
                comm = t_pull;
            }
            double mid = std::max(comp, comm) + c_cont * std::min(comp, comm);
            if (static_cast<double>(hot) > bm2) mid += c_str * cold2;
            const double total = t_head + mid;
            if (total > worst) worst = total;
        }
        preds[static_cast<size_t>(v)] = worst;
    }
    int best = -1, best_base = -1;
    double best_us = std::numeric_limits<double>::infinity();
    double best_base_us = std::numeric_limits<double>::infinity();
    for (int v = 0; v < num_variants; ++v) {
        const double u = preds[static_cast<size_t>(v)];
        if (u < best_us) { best = v; best_us = u; }
        if ((meta[static_cast<size_t>(v) * SB_META_STRIDE + 2] & 1) != 0 and u < best_base_us) {
            best_base = v;
            best_base_us = u;
        }
    }
    int idx = best;
    double us = best_us;
    if (best_base >= 0 and idx != best_base and best_base_us > 0.0 and
        (best_base_us - us) / best_base_us < knob_guard) {
        idx = best_base;
        us = best_base_us;
    }
    if (default_idx >= 0 and idx != default_idx and guard_residual > 0.0) {
        const double d_us = preds[static_cast<size_t>(default_idx)];
        if (us > d_us * (1.0 - guard_residual)) {
            idx = default_idx;
            us = d_us;
        }
    }
    return std::make_tuple(idx, us, 0.0);
}

// =============================================================================
// Measured-table selector: raw kernel timings, no fitted coefficient anywhere.
// Must stay bit-for-bit identical to weave_moe/mega/measured.py::select /
// ::no_sample, including the FP operation order (the Python parity contract
// checks it).  Missing timings are NaN in the packed table, None in Python.
// =============================================================================
static constexpr int kMtFeatLen = 7;
static constexpr int kMtPolicyLen = 10;
// policy slots, in measured.DEFAULT_POLICY insertion order
static constexpr int kMtK = 0, kMtDmax = 1, kMtSScale = 2, kMtHScale = 3,
                     kMtIScale = 4, kMtRScale = 5, kMtBw = 6, kMtSwitch = 7,
                     kMtRegret = 8, kMtSNear = 9;

// The 7-number routing summary of one (possibly scaled) all-reduced vector.
// ``scale`` rescales every lane with the same int(v*scale+0.5) rounding Python uses.
static inline void measured_summary(const int32_t* p32, const int64_t* p64,
                                    int num_experts, int world, double scale,
                                    double* f) {
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale) return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };
    const int epr = num_experts / world;
    int64_t rows = 0, hot = 0, nact = 0, rin = 0, uin = 0;
    int64_t recv[64];
    int64_t* recv_p = recv;
    std::vector<int64_t> recv_heap;
    if (world > 64) {
        recv_heap.resize(static_cast<size_t>(world), 0);
        recv_p = recv_heap.data();
    }
    for (int j = 0; j < world; ++j) recv_p[j] = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int64_t m = at_idx(e);
        rows += m;
        if (m > hot) hot = m;
        if (m > 0) ++nact;
        recv_p[e / epr] += m;
    }
    for (int j = 0; j < world; ++j) {
        rin += at_idx(num_experts + j);
        uin += at_idx(num_experts + world + j);
    }
    const double mean = static_cast<double>(rows) / static_cast<double>(world);
    int64_t rmax = recv_p[0], rmin = recv_p[0];
    for (int j = 1; j < world; ++j) {
        if (recv_p[j] > rmax) rmax = recv_p[j];
        if (recv_p[j] < rmin) rmin = recv_p[j];
    }
    f[0] = static_cast<double>(rows);
    f[1] = rows > 0 ? static_cast<double>(hot) / static_cast<double>(rows) : 0.0;
    f[2] = static_cast<double>(nact) / static_cast<double>(world * epr);
    f[3] = mean > 0 ? static_cast<double>(rmax) / mean : 1.0;
    f[4] = mean > 0 ? static_cast<double>(rmin) / mean : 1.0;
    f[5] = rows > 0 ? static_cast<double>(rin) / static_cast<double>(rows) : 0.0;
    f[6] = rin > 0 ? static_cast<double>(uin) / static_cast<double>(rin) : 0.0;
}

// CPython's sum() over floats is Neumaier-compensated, not a left-to-right add.  The
// no-sample means use sum(), so reproducing them bit-for-bit needs the same compensation
// (a naive add differs in the last bits on ~30% of random inputs).  The distance-weighted
// accumulator uses `+=` in Python and stays a plain add.
struct MtCompSum {
    double hi = 0.0, lo = 0.0;
    inline void add(double x) {
        const double t = hi + x;
        if (std::fabs(hi) >= std::fabs(x)) lo += (hi - t) + x;
        else lo += (x - t) + hi;
        hi = t;
    }
    inline double total() const { return hi + lo; }
};

static inline double mt_distance(const double* f, double s_q, const int32_t* s_buf,
                                 const double* pf, int i, const double* pol) {
    const double ds = std::log2(std::max(1.0, s_q) /
                                std::max(1.0, static_cast<double>(s_buf[i]))) / pol[kMtSScale];
    const double dh = (f[1] - pf[i * kMtFeatLen + 1]) / pol[kMtHScale];
    const double di = ((f[3] - f[4]) -
                       (pf[i * kMtFeatLen + 3] - pf[i * kMtFeatLen + 4])) / pol[kMtIScale];
    const double dr = (f[5] - pf[i * kMtFeatLen + 5]) / pol[kMtRScale];
    return std::sqrt(ds * ds + dh * dh + di * di + dr * dr);
}

// Distance-weighted pick (measured.select).  Returns (idx, us); idx -1 = DEFAULT.
static std::tuple<int, double> select_measured_core(
        const double* f, double tokens,
        const int32_t* s_buf, const double* pf, const double* us_buf,
        const double* pol, int num_points, int num_variants, int prev_idx) {
    if (f[0] <= 0.0) return {-1, 0.0};
    int order_stack[256];
    std::vector<int> order_heap;
    int* order = order_stack;
    if (num_points > 256) {
        order_heap.resize(static_cast<size_t>(num_points));
        order = order_heap.data();
    }
    double dist_stack[256];
    std::vector<double> dist_heap;
    double* dist = dist_stack;
    if (num_points > 256) {
        dist_heap.resize(static_cast<size_t>(num_points));
        dist = dist_heap.data();
    }
    for (int i = 0; i < num_points; ++i) {
        dist[i] = mt_distance(f, tokens, s_buf, pf, i, pol);
        order[i] = i;
    }
    std::stable_sort(order, order + num_points,
                     [dist](int a, int b) { return dist[a] < dist[b]; });
    if (dist[order[0]] > pol[kMtDmax]) return {-1, 0.0};

    const double* nearest = us_buf + static_cast<size_t>(order[0]) * num_variants;
    const int k = std::min(static_cast<int>(pol[kMtK]), num_points);
    const double bw = pol[kMtBw];
    double acc_stack[256 * 2];
    std::vector<double> acc_heap;
    double* acc = acc_stack;
    if (num_variants > 256) {
        acc_heap.resize(static_cast<size_t>(num_variants) * 2, 0.0);
        acc = acc_heap.data();
    }
    for (int v = 0; v < num_variants; ++v) { acc[2 * v] = 0.0; acc[2 * v + 1] = 0.0; }
    for (int n = 0; n < k; ++n) {
        const int i = order[n];
        const double d = dist[i];
        const double w = std::exp(-(d / bw) * (d / bw));
        const double* row = us_buf + static_cast<size_t>(i) * num_variants;
        for (int v = 0; v < num_variants; ++v) {
            const double u = row[v];
            if (not std::isnan(u) and not std::isnan(nearest[v])) {
                acc[2 * v] += w * u;
                acc[2 * v + 1] += w;
            }
        }
    }
    int best = -1;
    double best_us = 0.0;
    for (int v = 0; v < num_variants; ++v) {
        if (acc[2 * v + 1] <= 0.0) continue;
        const double s = acc[2 * v] / acc[2 * v + 1];
        if (best < 0 or s < best_us) { best = v; best_us = s; }
    }
    if (best < 0) return {-1, 0.0};
    if (prev_idx >= 0 and prev_idx != best and prev_idx < num_variants
            and acc[2 * prev_idx + 1] > 0.0) {
        const double pv = acc[2 * prev_idx] / acc[2 * prev_idx + 1];
        if (best_us >= pv * (1.0 - pol[kMtSwitch])) return {prev_idx, pv};
    }
    return {best, best_us};
}

// No-sample pick (measured.no_sample): nearest level, average-fastest with a
// minimax-relative-regret guard.  Returns (idx, us); idx -1 = DEFAULT.
static std::tuple<int, double> select_measured_no_sample_core(
        double tokens, const int32_t* s_buf, const double* us_buf,
        const int32_t* rt_buf, const double* pol,
        int num_points, int num_variants, int prev_idx) {
    // argmin over the distinct token levels of (|log2(tokens/S)|, S).  Scanning every point
    // rather than deduplicating adjacent ones: MeasuredTable keeps the document's point
    // order, which is not required to be sorted, and duplicates share the same key anyway.
    int lv = s_buf[0];
    double lv_key = std::fabs(std::log2(tokens / static_cast<double>(s_buf[0])));
    for (int i = 1; i < num_points; ++i) {
        const double key = std::fabs(std::log2(tokens / static_cast<double>(s_buf[i])));
        if (key < lv_key or (key == lv_key and s_buf[i] < lv)) { lv = s_buf[i]; lv_key = key; }
    }
    if (lv_key > pol[kMtSNear]) return {-1, 0.0};
    int idx_stack[256];
    std::vector<int> idx_heap;
    int* idxs = idx_stack;
    int npts = 0;
    for (int i = 0; i < num_points; ++i) if (s_buf[i] == lv) ++npts;
    if (npts > 256) {
        idx_heap.resize(static_cast<size_t>(npts));
        idxs = idx_heap.data();
    }
    npts = 0;
    for (int i = 0; i < num_points; ++i) if (s_buf[i] == lv) idxs[npts++] = i;
    if (npts == 0) return {-1, 0.0};

    double mean_stack[256];
    std::vector<double> mean_heap;
    double* mean = mean_stack;
    char have_stack[256];
    std::vector<char> have_heap;
    char* have = have_stack;
    if (num_variants > 256) {
        mean_heap.resize(static_cast<size_t>(num_variants), 0.0);
        mean = mean_heap.data();
        have_heap.resize(static_cast<size_t>(num_variants), 0);
        have = have_heap.data();
    }
    int n_mean = 0;
    for (int v = 0; v < num_variants; ++v) {
        MtCompSum s;
        int n = 0;
        for (int j = 0; j < npts; ++j) {
            const double u = us_buf[static_cast<size_t>(idxs[j]) * num_variants + v];
            if (not std::isnan(u)) { s.add(u); ++n; }
        }
        have[v] = (n > 0 and n * 2 >= npts);
        mean[v] = have[v] ? s.total() / static_cast<double>(n) : 0.0;
        if (have[v]) ++n_mean;
    }
    if (n_mean == 0) return {-1, 0.0};
    int avg_best = -1;
    for (int v = 0; v < num_variants; ++v) {
        if (not have[v]) continue;
        if (avg_best < 0 or mean[v] < mean[avg_best]) avg_best = v;
    }
    double regret_stack[256];
    std::vector<double> regret_heap;
    double* regret = regret_stack;
    if (num_variants > 256) {
        regret_heap.resize(static_cast<size_t>(num_variants), 0.0);
        regret = regret_heap.data();
    }
    for (int v = 0; v < num_variants; ++v) regret[v] = 0.0;
    // Routing classes in ascending id order; ids are assigned at pack time in the
    // sorted order of the Python rt strings, so this visits the same classes in the
    // same sequence as `for rt in sorted({p[1] for p in pts})`.
    int rt_seen[256];
    int n_rt = 0;
    for (int j = 0; j < npts; ++j) {
        const int r = rt_buf[idxs[j]];
        bool found = false;
        for (int t = 0; t < n_rt; ++t) if (rt_seen[t] == r) { found = true; break; }
        if (not found) {
            DG_HOST_ASSERT(n_rt < 256);
            rt_seen[n_rt++] = r;
        }
    }
    std::sort(rt_seen, rt_seen + n_rt);
    for (int t = 0; t < n_rt; ++t) {
        const int r = rt_seen[t];
        double b = 0.0;
        bool have_b = false;
        for (int v = 0; v < num_variants; ++v) {
            if (not have[v]) continue;
            MtCompSum s;
            int n = 0;
            for (int j = 0; j < npts; ++j) {
                if (rt_buf[idxs[j]] != r) continue;
                const double u = us_buf[static_cast<size_t>(idxs[j]) * num_variants + v];
                if (not std::isnan(u)) { s.add(u); ++n; }
            }
            if (n == 0) continue;
            const double a = s.total() / static_cast<double>(n);
            if (not have_b or a < b) { b = a; have_b = true; }
        }
        if (not have_b or b <= 0.0) continue;
        for (int v = 0; v < num_variants; ++v) {
            if (not have[v]) continue;
            MtCompSum s;
            int n = 0;
            for (int j = 0; j < npts; ++j) {
                if (rt_buf[idxs[j]] != r) continue;
                const double u = us_buf[static_cast<size_t>(idxs[j]) * num_variants + v];
                if (not std::isnan(u)) { s.add(u); ++n; }
            }
            if (n == 0) continue;
            const double a = s.total() / static_cast<double>(n);
            const double g = a / b - 1.0;
            if (g > regret[v]) regret[v] = g;
        }
    }
    int pick = avg_best;
    if (regret[avg_best] > pol[kMtRegret]) {
        pick = -1;
        for (int v = 0; v < num_variants; ++v) {
            if (not have[v]) continue;
            if (pick < 0 or regret[v] < regret[pick]
                    or (regret[v] == regret[pick] and mean[v] < mean[pick])) pick = v;
        }
    }
    if (prev_idx >= 0 and prev_idx != pick and prev_idx < num_variants and have[prev_idx]) {
        if (mean[pick] >= mean[prev_idx] * (1.0 - pol[kMtSwitch]))
            return {prev_idx, mean[prev_idx]};
    }
    return {pick, mean[pick]};
}

static std::tuple<int, double> select_measured_from_vec(
        const torch::Tensor& cpu_vec, int num_experts, int world, double tokens,
        const py::buffer& s_buf, const py::buffer& f_buf, const py::buffer& us_buf,
        const py::buffer& pol_buf, int num_points, int num_variants,
        int prev_idx, double scale) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    DG_HOST_ASSERT(cpu_vec.numel() >= num_experts + 2 * world);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const py::buffer_info si = s_buf.request();
    const py::buffer_info fi = f_buf.request();
    const py::buffer_info ui = us_buf.request();
    const py::buffer_info pi = pol_buf.request();
    DG_HOST_ASSERT(si.ndim == 1 and si.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(fi.ndim == 1 and fi.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(ui.ndim == 1 and ui.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pi.ndim == 1 and pi.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(si.size >= num_points);
    DG_HOST_ASSERT(fi.size >= static_cast<py::ssize_t>(num_points) * kMtFeatLen);
    DG_HOST_ASSERT(ui.size >= static_cast<py::ssize_t>(num_points) * num_variants);
    DG_HOST_ASSERT(pi.size >= kMtPolicyLen);
    double f[kMtFeatLen];
    measured_summary(is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr,
                     is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr,
                     num_experts, world, scale, f);
    return select_measured_core(f, tokens,
                                static_cast<const int32_t*>(si.ptr),
                                static_cast<const double*>(fi.ptr),
                                static_cast<const double*>(ui.ptr),
                                static_cast<const double*>(pi.ptr),
                                num_points, num_variants, prev_idx);
}

static std::tuple<int, double> select_measured_no_sample(
        double tokens, const py::buffer& s_buf, const py::buffer& us_buf,
        const py::buffer& rt_buf, const py::buffer& pol_buf,
        int num_points, int num_variants, int prev_idx) {
    const py::buffer_info si = s_buf.request();
    const py::buffer_info ui = us_buf.request();
    const py::buffer_info ri = rt_buf.request();
    const py::buffer_info pi = pol_buf.request();
    DG_HOST_ASSERT(si.ndim == 1 and si.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ui.ndim == 1 and ui.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(ri.ndim == 1 and ri.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(pi.ndim == 1 and pi.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(si.size >= num_points and ri.size >= num_points);
    DG_HOST_ASSERT(ui.size >= static_cast<py::ssize_t>(num_points) * num_variants);
    DG_HOST_ASSERT(pi.size >= kMtPolicyLen);
    return select_measured_no_sample_core(tokens,
                                          static_cast<const int32_t*>(si.ptr),
                                          static_cast<const double*>(ui.ptr),
                                          static_cast<const int32_t*>(ri.ptr),
                                          static_cast<const double*>(pi.ptr),
                                          num_points, num_variants, prev_idx);
}

static void register_apis(py::module_& m) {
    m.def("extract_routing_vec", &extract_routing_vec,
          py::arg("topk_idx"),
          py::arg("num_tokens"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("rank"),
          py::arg("out_vec"));
    m.def("reduce_routing_vec", &reduce_routing_vec,
          py::arg("cpu_vec"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("bms"));
    m.def("select_variant_from_rows", &select_variant_from_rows,
          py::arg("rows"),
          py::arg("params_buf"),
          py::arg("meta_buf"),
          py::arg("num_variants"),
          py::arg("n_bm"),
          py::arg("default_idx") = -1,
          py::arg("default_block_m") = -1,
          py::arg("min_gain") = -1.0);
    m.def("select_variant_from_vec", &select_variant_from_vec,
          py::arg("cpu_vec"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("bms"),
          py::arg("params_buf"),
          py::arg("meta_buf"),
          py::arg("num_variants"),
          py::arg("default_idx") = -1,
          py::arg("default_block_m") = -1,
          py::arg("min_gain") = -1.0,
          py::arg("scale") = 1.0);
    m.def("select_hwmodel_from_rows", &select_hwmodel_from_rows,
          py::arg("rows"),
          py::arg("params_buf"),
          py::arg("meta_buf"),
          py::arg("adtab_buf"),
          py::arg("bms"),
          py::arg("num_variants"),
          py::arg("n_bm"),
          py::arg("default_idx") = -1,
          py::arg("default_block_m") = -1,
          py::arg("guard_residual") = 0.0,
          py::arg("hists") = std::nullopt,
          py::arg("hist_epr") = 0);
    m.def("select_hwmodel_from_vec", &select_hwmodel_from_vec,
          py::arg("cpu_vec"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("bms"),
          py::arg("params_buf"),
          py::arg("meta_buf"),
          py::arg("adtab_buf"),
          py::arg("num_variants"),
          py::arg("default_idx") = -1,
          py::arg("default_block_m") = -1,
          py::arg("guard_residual") = 0.0,
          py::arg("scale") = 1.0);
    m.def("select_sbmodel_from_vec", &select_sbmodel_from_vec,
          py::arg("cpu_vec"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("params_buf"),
          py::arg("meta_buf"),
          py::arg("curve_buf"),
          py::arg("curve_meta"),
          py::arg("gparams"),
          py::arg("gints"),
          py::arg("default_idx") = -1,
          py::arg("guard_residual") = 0.0,
          py::arg("knob_guard") = 0.0,
          py::arg("scale") = 1.0);
    m.def("select_measured_from_vec", &select_measured_from_vec,
          py::arg("cpu_vec"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("tokens"),
          py::arg("s_buf"),
          py::arg("f_buf"),
          py::arg("us_buf"),
          py::arg("pol_buf"),
          py::arg("num_points"),
          py::arg("num_variants"),
          py::arg("prev_idx") = -1,
          py::arg("scale") = 1.0);
    m.def("select_measured_no_sample", &select_measured_no_sample,
          py::arg("tokens"),
          py::arg("s_buf"),
          py::arg("us_buf"),
          py::arg("rt_buf"),
          py::arg("pol_buf"),
          py::arg("num_points"),
          py::arg("num_variants"),
          py::arg("prev_idx") = -1);
}

}  // namespace deep_gemm::routing_features
