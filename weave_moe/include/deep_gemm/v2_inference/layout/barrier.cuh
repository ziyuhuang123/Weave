// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
//         deep_gemm/include/deep_gemm/layout/barrier.cuh, MIT License.
// Copied by tools/import_upstream_v2.py --profile fp8; the only change is the
// include root (<deep_gemm/...> -> <deep_gemm/v2_inference/...>) so this kernel
// compiles against verbatim upstream 09e7d8e infrastructure without colliding
// with weave v1 or sgl_deep_gemm v2 headers.
// ---------------------------------------------------------------------------
#pragma once

#include <cstddef>
#include <cstdint>

#include <deep_gemm/v2_inference/common/exception.cuh>

namespace deep_gemm::layout {

struct BarrierSignals {
    static constexpr uint32_t kNumMaxGridSyncCounters = 4;

    uint32_t grid_sync_count[kNumMaxGridSyncCounters];
    uint32_t nvl_barrier_counter;
    int nvl_barrier_signals[2];  // The NVLink protocol alternates between +1 and -1.

    template <uint32_t kIndex = 0>
    CUTLASS_HOST_DEVICE uint32_t* get_grid_sync_count_ptr() {
        DG_STATIC_ASSERT(kIndex < kNumMaxGridSyncCounters, "Grid sync index out of bounds");
        return grid_sync_count + kIndex;
    }

    CUTLASS_HOST_DEVICE uint32_t* get_nvl_barrier_counter_ptr() {
        return &nvl_barrier_counter;
    }

    CUTLASS_HOST_DEVICE int* get_nvl_barrier_signal_ptr(const uint32_t& phase) {
        return nvl_barrier_signals + phase;
    }
};

DG_STATIC_ASSERT(sizeof(BarrierSignals) == 28, "Invalid barrier signal size");
DG_STATIC_ASSERT(offsetof(BarrierSignals, nvl_barrier_counter) == 16, "Invalid NVLink counter offset");
DG_STATIC_ASSERT(offsetof(BarrierSignals, nvl_barrier_signals) == 20, "Invalid NVLink signal offset");

} // namespace deep_gemm::layout
