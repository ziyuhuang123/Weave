#pragma once

// Host-side launch fast path shared by the MegaMoE launchers.
//
// The JIT launchers (pre-dispatch, v2 fp8xfp4, NVFP4) used to redo, on every
// call, work whose result only depends on a small set of integers, tensor
// metadata (pointer / dtype / sizes / strides) and the launch config:
//   - std::format of the kernel source,
//   - the JIT cache-key hash + lookup,
//   - cuTensorMapEncodeTiled for every TMA descriptor,
//   - symmetric-buffer re-slicing and heuristic re-derivation.
// This header provides:
//   1. `Key` + `PlanCache`: a bounded, mutex-guarded cache keyed by the exact
//      inputs of that work. A hit means every cached value was derived from
//      bit-identical inputs, so reusing it cannot change kernel arguments.
//      A miss runs the original full path (all checks included) and fills the
//      cache. Nothing here touches device code or kernel source text.
//   2. `fast_launch`: the same driver call sequence deep_jit's Kernel::launch
//      performs (GIL release, optional cuFuncSetAttribute, attribute list in
//      the same order, cuLaunchKernelEx on the current stream), minus the
//      per-call re-validation of launch options that the caller just built.
//      The dynamic-shared-memory attribute is set once when a plan is built
//      (it is a per-CUfunction constant: same kernel source => same smem).
//   3. An env-gated section profiler (WEAVE_HOST_PATH_PROFILE=1) used to
//      attribute host time. Off by default; when off the only cost is one
//      branch on a cached bool per section.
//
// CUDA graph safety: a cache hit performs no synchronization, no allocation
// of device memory and no device query; the only CUDA call is the capturable
// cuLaunchKernelEx on the current (possibly capturing) stream. Cache fill
// happens on the first call, exactly where the original code did its compile
// / descriptor work.
//
// WEAVE_HOST_FAST_PATH=0 restores the original per-call path (used to measure
// the before/after breakdown with the same binary).

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>

#include <deep_jit/backend/cuda/driver.hpp>
#include <deep_jit/backend/cuda/kernel.hpp>
#include <deep_jit/backend/cuda/options.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/gil.hpp>

namespace deep_gemm::host_fast {

inline bool enabled() {
    static const bool e = deep_jit::get_env<int>("WEAVE_HOST_FAST_PATH", 1) != 0;
    return e;
}

// ---------------------------------------------------------------------------
// Key: the exact inputs a cached plan was derived from.
// ---------------------------------------------------------------------------
struct Key {
    static constexpr uint32_t kCapacity = 256;
    std::array<uint64_t, kCapacity> w{};
    uint32_t len = 0;

    void push(const uint64_t v) {
        DJ_HOST_ASSERT(len < kCapacity, "host fast-path key overflow");
        w[len++] = v;
    }
    void push_i(const int64_t v) { push(static_cast<uint64_t>(v)); }
    void push_ptr(const void* p) { push(reinterpret_cast<uint64_t>(p)); }
    void push_f(const float v) { uint32_t b; std::memcpy(&b, &v, 4); push(b); }

    // Full metadata of a tensor: definedness, dim, dtype, data pointer, every
    // size and every stride. Two calls with equal keys have identical TMA
    // descriptor inputs and identical layout-derived offsets.
    template <typename Tensor>
    void push_tensor(const Tensor& t) {
        if (not t.defined()) { push(0); return; }
        push(1);
        push_i(t.dim());
        push_i(static_cast<int64_t>(t.scalar_type()));
        push_ptr(t.data_ptr());
        for (int i = 0; i < t.dim(); ++ i) push_i(t.size(i));
        for (int i = 0; i < t.dim(); ++ i) push_i(t.stride(i));
    }

    bool operator==(const Key& o) const {
        return len == o.len and std::memcmp(w.data(), o.w.data(), len * sizeof(uint64_t)) == 0;
    }

    uint64_t hash() const {
        uint64_t h = 0xcbf29ce484222325ull;
        const auto* bytes = reinterpret_cast<const uint8_t*>(w.data());
        const size_t n = len * sizeof(uint64_t);
        for (size_t i = 0; i < n; ++ i) { h ^= bytes[i]; h *= 0x100000001b3ull; }
        return h;
    }
};

// ---------------------------------------------------------------------------
// PlanCache: bounded FIFO cache. Plans hold host memory plus a shared_ptr to
// the loaded kernel (which the JIT runtime cache also holds); evicting a plan
// never unloads a library still referenced elsewhere and frees no device
// memory that the caller does not already own.
// ---------------------------------------------------------------------------
template <typename Plan>
class PlanCache {
    struct Entry { Key key; std::shared_ptr<Plan> plan; };
    std::mutex mutex_;
    std::unordered_map<uint64_t, std::vector<Entry>> map_;
    std::deque<uint64_t> order_;
    size_t size_ = 0;
    static constexpr size_t kMaxEntries = 32;

public:
    std::shared_ptr<Plan> find(const Key& key) {
        const auto h = key.hash();
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = map_.find(h);
        if (it == map_.end()) return nullptr;
        for (const auto& e: it->second)
            if (e.key == key) return e.plan;
        return nullptr;
    }

    void insert(const Key& key, const std::shared_ptr<Plan>& plan) {
        const auto h = key.hash();
        std::lock_guard<std::mutex> lock(mutex_);
        auto& bucket = map_[h];
        for (auto& e: bucket) {
            if (e.key == key) { e.plan = plan; return; }
        }
        bucket.push_back(Entry{key, plan});
        order_.push_back(h);
        if (++ size_ > kMaxEntries) {
            const auto oh = order_.front();
            order_.pop_front();
            const auto oit = map_.find(oh);
            if (oit != map_.end() and not oit->second.empty()) {
                oit->second.erase(oit->second.begin());
                if (oit->second.empty()) map_.erase(oit);
                -- size_;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// fast_launch: mirrors deep_jit::cuda::Kernel::launch's driver call sequence.
// `opts` must already be resolved (default_launch_options.override_with(...)).
// `set_smem_attr` is true only on the first launch of a freshly built plan.
// ---------------------------------------------------------------------------
template <typename... Args>
inline void fast_launch(const deep_jit::cuda::Kernel& kernel,
                        const deep_jit::cuda::LaunchOptions& opts,
                        const bool set_smem_attr,
                        const Args&... args) {
    deep_jit::GilScopedRelease gil_release;

    DJ_HOST_ASSERT(kernel.kernel_handle != nullptr, "kernel must be loaded before launch");
    DJ_HOST_ASSERT(opts.grid_dim.has_value() and opts.block_dim.has_value(),
                   "grid/block dimensions must be specified");
    DJ_HOST_ASSERT(opts.grid_dim->x > 0 and opts.grid_dim->y > 0 and opts.grid_dim->z > 0,
                   "CUDA grid dimensions must be positive");
    DJ_HOST_ASSERT(opts.block_dim->x > 0 and opts.block_dim->y > 0 and opts.block_dim->z > 0,
                   "CUDA block dimensions must be positive");
    const int smem = opts.num_smem_bytes.value_or(0);
    DJ_HOST_ASSERT(smem >= 0, "CUDA dynamic shared-memory size must not be negative");

    if (set_smem_attr and smem > 0) {
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuFuncSetAttribute(
            kernel.kernel_handle, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
    }
    if (opts.nonportable_cluster_size_allowed.value_or(false)) {
        DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuFuncSetAttribute(
            kernel.kernel_handle, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1));
    }

    // Same attribute order as deep_jit: cooperative, cluster, PDL.
    std::array<CUlaunchAttribute, 3> attributes{};
    unsigned int num_attributes = 0;
    if (opts.cooperative.value_or(false)) {
        auto& attribute = attributes[num_attributes ++];
        attribute.id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attribute.value.cooperative = 1;
    }
    if (opts.cluster_dim.has_value() and opts.cluster_dim->x > 1) {
        auto& attribute = attributes[num_attributes ++];
        attribute.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attribute.value.clusterDim.x = opts.cluster_dim->x;
        attribute.value.clusterDim.y = 1;
        attribute.value.clusterDim.z = 1;
    }
    if (opts.enable_pdl.value_or(false)) {
        auto& attribute = attributes[num_attributes ++];
        attribute.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attribute.value.programmaticStreamSerializationAllowed = 1;
    }

    void* kernel_arg_ptrs[sizeof...(Args) + 1] = {deep_jit::cuda::kernel_arg_pointer(args)..., nullptr};
    CUlaunchConfig config{};
    config.gridDimX = opts.grid_dim->x;
    config.gridDimY = opts.grid_dim->y;
    config.gridDimZ = opts.grid_dim->z;
    config.blockDimX = opts.block_dim->x;
    config.blockDimY = opts.block_dim->y;
    config.blockDimZ = opts.block_dim->z;
    config.sharedMemBytes = smem;
    config.hStream = opts.stream ? *opts.stream : at::cuda::getCurrentCUDAStream().stream();
    config.attrs = num_attributes == 0 ? nullptr : attributes.data();
    config.numAttrs = num_attributes;
    DJ_CUDA_DRIVER_CHECK(deep_jit::cuda::driver::lazy_cuLaunchKernelEx(
        &config, kernel.kernel_handle, sizeof...(Args) == 0 ? nullptr : kernel_arg_ptrs, nullptr));
}

// ---------------------------------------------------------------------------
// Section profiler (WEAVE_HOST_PATH_PROFILE=1). Mean microseconds per slot.
// ---------------------------------------------------------------------------
enum Slot : int {
    PRE_TOTAL = 0, PRE_KEY, PRE_FORMAT, PRE_COMPILE, PRE_LAUNCH,
    API_TOTAL, V2_KEY, V2_LAYOUT, V2_CONFIG, V2_TMA, V2_FORMAT, V2_COMPILE, V2_LAUNCH,
    NV_TOTAL, NV_KEY, NV_LAYOUT, NV_CONFIG, NV_TMA, NV_MACROS, NV_FORMAT, NV_COMPILE, NV_LAUNCH,
    kNumSlots
};

inline const char* slot_name(const int s) {
    static const char* names[kNumSlots] = {
        "pre_total", "pre_key", "pre_format", "pre_compile", "pre_launch",
        "api_total", "v2_key", "v2_layout", "v2_config", "v2_tma", "v2_format", "v2_compile", "v2_launch",
        "nv_total", "nv_key", "nv_layout", "nv_config", "nv_tma", "nv_macros", "nv_format", "nv_compile", "nv_launch",
    };
    return names[s];
}

struct SlotStats {
    std::atomic<uint64_t> ns{0};
    std::atomic<uint64_t> n{0};
};
inline SlotStats g_slots[kNumSlots];
inline std::atomic<uint64_t> g_entries{0};

inline bool prof_enabled() {
    static const bool e = deep_jit::get_env<int>("WEAVE_HOST_PATH_PROFILE", 0) != 0;
    return e;
}

struct ScopedTimer {
    int slot;
    bool stopped = false;
    std::chrono::steady_clock::time_point t0;
    explicit ScopedTimer(const int s): slot(s), t0(std::chrono::steady_clock::now()) {}
    void stop() {
        if (stopped) return;
        stopped = true;
        const auto dt = std::chrono::steady_clock::now() - t0;
        g_slots[slot].ns.fetch_add(static_cast<uint64_t>(dt.count()), std::memory_order_relaxed);
        g_slots[slot].n.fetch_add(1, std::memory_order_relaxed);
    }
    ~ScopedTimer() { stop(); }
};

#define HOST_PROF_SCOPE(slot) \
    std::optional<::deep_gemm::host_fast::ScopedTimer> host_prof_timer_##slot; \
    if (::deep_gemm::host_fast::prof_enabled()) \
        host_prof_timer_##slot.emplace(static_cast<int>(::deep_gemm::host_fast::slot))

// End a section before the enclosing scope ends (idempotent).
#define HOST_PROF_STOP(slot) \
    if (host_prof_timer_##slot) host_prof_timer_##slot->stop()

inline void prof_entry() {
    if (not prof_enabled()) return;
    const auto n = g_entries.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n % 1000 != 0) return;
    char buf[2048];
    int off = std::snprintf(buf, sizeof(buf), "HOSTPROF entries=%llu", static_cast<unsigned long long>(n));
    for (int s = 0; s < kNumSlots; ++ s) {
        const auto cnt = g_slots[s].n.load(std::memory_order_relaxed);
        if (cnt == 0) continue;
        const auto total = g_slots[s].ns.load(std::memory_order_relaxed);
        off += std::snprintf(buf + off, sizeof(buf) - off, " %s=%.3f/%llu",
                             slot_name(s), static_cast<double>(total) / static_cast<double>(cnt) / 1000.0,
                             static_cast<unsigned long long>(cnt));
        if (off >= static_cast<int>(sizeof(buf)) - 64) break;
    }
    std::fprintf(stderr, "%s\n", buf);
}

} // namespace deep_gemm::host_fast