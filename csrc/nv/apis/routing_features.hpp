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

#include "../../common/routing_cost_core.hpp"
#include "../runtime/jit.hpp"
#include "../utils/exception.hpp"
#include "../utils/host_fast_path.hpp"

namespace deep_gemm::routing_features {

namespace py = pybind11;

static inline bool hwmodel_needs_per_expert_hist(const int32_t* meta, int num_variants) {
    bool needs_hist = false;
    for (int v = 0; v < num_variants; ++v)
        needs_hist = needs_hist or ((meta[kHwMetaHeader + v * kHwMetaStride + 2] & kHwFlagPerExpert) != 0);
    return needs_hist;
}

static inline void weave_assert_hw_adtab_rows(const int32_t* meta, int num_variants, int64_t size) {
    weave_assert_hw_adtab(meta, num_variants, size);
}

static inline void weave_assert_hw_adtab_vec(const py::buffer_info& minfo, int num_variants, int64_t size) {
    weave_assert_hw_adtab(static_cast<const int32_t*>(minfo.ptr), num_variants, size);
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
    // Per-tier tile totals and per-expert FIRST (largest) tile counts, ascending
    // {16,32,64,128,256}; the cap64 plan only ever uses tiers 0..2.  Mirrors
    // weave_moe/mega/features.py exactly (same thresholds, same cap64 switch).
    int64_t full_tiers[5] = {0, 0, 0, 0, 0};
    int64_t full_firsts[5] = {0, 0, 0, 0, 0};
    int64_t cap_tiers[5] = {0, 0, 0, 0, 0};
    int64_t cap_firsts[5] = {0, 0, 0, 0, 0};

    void add(int64_t m) {
        if (m <= 0)
            return;
        // Mirror the GPU tile-count rule exactly: 16-row quanta, full 5-tier greedy plan
        // for wsum >= 2560, cap64 (16/32/64 only) below it.  firsts[] records the largest
        // tier each expert touches (its first tile), used only for the cold-L2 penalty.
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
        full_tiers[0] += n16; full_tiers[1] += n32; full_tiers[2] += n64;
        full_tiers[3] += n128; full_tiers[4] += n256;
        if (n256 > 0) ++full_firsts[4];
        else if (n128 > 0) ++full_firsts[3];
        else if (n64 > 0) ++full_firsts[2];
        else if (n32 > 0) ++full_firsts[1];
        else if (n16 > 0) ++full_firsts[0];
        const int64_t cbase = q / 4;
        const int64_t crem = q % 4;
        const int64_t c64 = cbase + (crem == 3 ? 1 : 0);
        const int64_t c32 = (crem == 2) ? 1 : 0;
        const int64_t c16 = (crem == 1) ? 1 : 0;
        cap_tiles += c64 + c32 + c16;
        cap_pad += 64 * c64 + 32 * c32 + 16 * c16;
        cap_tiers[0] += c16; cap_tiers[1] += c32; cap_tiers[2] += c64;
        if (c64 > 0) ++cap_firsts[2];
        else if (c32 > 0) ++cap_firsts[1];
        else if (c16 > 0) ++cap_firsts[0];
    }

    bool capped() const { return wsum < 2560; }
    int64_t tiles() const { return capped() ? cap_tiles : full_tiles; }
    int64_t pad() const { return capped() ? cap_pad : full_pad; }
    const int64_t* tiers() const { return capped() ? cap_tiers : full_tiers; }
    const int64_t* firsts() const { return capped() ? cap_firsts : full_firsts; }
};

}  // namespace deep_gemm::routing_features

#include "routing_features_accum.hpp"

namespace deep_gemm::routing_features {

// Pure integer aggregation of the all-reduced [hist(E), r_in(world), u_in(world)]
// CPU vector into `world` rows:
//   [experts, rows, k_tiles[bm_0], ..., k_tiles[bm_{B-1}], r_in, u_in, hot_rows,
//    flat_rows, plan_pad, plan_tiles, tiers[5], firsts[5]]
// i.e. 18 + B columns -- the SAME published ABI weave_moe/mega/features.py emits.
// A shorter row silently shifted every column the physical cost model reads.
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
    const size_t cols = 18 + n_bm;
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
        const int64_t* tiers = plan.tiers();
        const int64_t* firsts = plan.firsts();
        for (int t = 0; t < 5; ++t) {
            out[8 + n_bm + static_cast<size_t>(t)] = tiers[t];
            out[13 + n_bm + static_cast<size_t>(t)] = firsts[t];
        }
    }
    return rows;
}

}  // namespace deep_gemm::routing_features

#include "routing_features_sb.hpp"

namespace deep_gemm::routing_features {

static auto& get_extract_kernel(const bool is_i64) {
    using KernelPtr = decltype(jit->compile(std::string{}, std::string{}));
    struct CachedKernel {
        const void* runtime_ptr = nullptr;
        KernelPtr kernel;
        int max_smem_set = 0;
    };
    thread_local CachedKernel cache[2];
    auto& slot = cache[is_i64 ? 0 : 1];
    const void* cur_runtime = static_cast<const void*>(jit.operator->());
    if (slot.runtime_ptr == cur_runtime and slot.kernel != nullptr)
        return slot;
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
    slot.max_smem_set = 0;
    return slot;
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

    // Always zero the output first: an empty-token step must still publish a valid
    // all-zero routing vector so the caller's all_reduce matches every other rank.
    const auto stream = at::cuda::getCurrentCUDAStream();
    DG_CUDA_RUNTIME_CHECK(cudaMemsetAsync(
        out_vec.data_ptr(), 0, static_cast<size_t>(vec_len) * sizeof(int32_t), stream));

    // No kernel launch for zero tokens/topk: the memset above is the entire work and
    // all ranks still enter the collective with identical counts.
    const int num_topk = static_cast<int>(topk_idx.size(1));
    if (num_tokens == 0 or num_topk == 0)
        return;

    const bool is_i64 = topk_idx.scalar_type() == torch::kInt64;
    const bool is_i32 = topk_idx.scalar_type() == torch::kInt32;
    DG_HOST_ASSERT(is_i64 or is_i32);

    auto& slot = get_extract_kernel(is_i64);

    constexpr int kThreads = 256;
    const int blocks = std::min((num_tokens + kThreads - 1) / kThreads, 64);
    const bool use_smem = vec_len <= 4096;
    const int smem_bytes = use_smem ? vec_len * static_cast<int>(sizeof(int32_t)) : 0;
    const auto opts = jit->default_launch_options.override_with({
        .num_smem_bytes = smem_bytes,
        .grid_dim = dim3(static_cast<unsigned>(blocks), 1, 1),
        .block_dim = dim3(kThreads, 1, 1),
    });
    const bool set_smem_attr = smem_bytes > slot.max_smem_set;
    host_fast::fast_launch(*slot.kernel, opts, set_smem_attr,
       topk_idx.data_ptr(), out_vec.data_ptr(),
       static_cast<int32_t>(num_tokens),
       static_cast<int32_t>(num_topk),
       static_cast<int32_t>(num_experts),
       static_cast<int32_t>(world),
       static_cast<int32_t>(rank),
       static_cast<int64_t>(topk_idx.stride(0)),
       static_cast<int32_t>(use_smem ? 1 : 0));
    if (set_smem_attr)
        slot.max_smem_set = smem_bytes;
}

}  // namespace deep_gemm::routing_features

#include "routing_features_dispatch.hpp"

namespace deep_gemm::routing_features {

static void register_apis(py::module_& m) {
    m.def("extract_routing_vec", &extract_routing_vec,
          py::arg("topk_idx"),
          py::arg("num_tokens"),
          py::arg("num_experts"),
          py::arg("world"),
          py::arg("rank"),
          py::arg("out_vec"));
    m.def("routing_prepare_side_flush", &routing_prepare_side_flush,
          py::arg("dst_gpu"),
          py::arg("src_gpu"),
          py::arg("side_stream_ptr"),
          py::arg("extract_event_ptr"));
    m.def("routing_finish_side_flush", &routing_finish_side_flush,
          py::arg("dst_cpu"),
          py::arg("src_gpu"),
          py::arg("side_stream_ptr"),
          py::arg("done_event_ptr"));
    m.def("routing_wait_side_event", &routing_wait_side_event,
          py::arg("event_ptr"));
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