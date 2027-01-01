// ==============================================================================
// AMD ROCm GPU 核启动器（位于独立 csrc/amd/ 目录）
// - 负责加载 MI308X 编译产物、打包 800 字节核参数并提交到 HIP stream 执行
// ==============================================================================

#include <hip/hip_runtime.h>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct FiRec { uint64_t t; uint32_t tag; uint32_t aux; };
struct FiBuf {
    void* rec;
    uint32_t* overflow;
    uint64_t timer_hz;
    uint32_t cap;
    uint32_t warps_per_cta;
    uint32_t n_slots;
    char arch[32];
};
static_assert(sizeof(FiRec) == 16, "FiRec must be 16B");
static_assert(sizeof(FiBuf) == 72, "FiBuf must be 72B");

static hipModule_t g_mod = nullptr;
static hipFunction_t g_fn = nullptr;
static std::string g_loaded_co;
static std::string g_loaded_sym;
static FiBuf g_fibuf{};
static bool g_fi_bound = false;

static int fail(char* err, size_t cap, const char* msg, hipError_t he = hipSuccess) {
    if (err && cap) {
        if (he != hipSuccess)
            snprintf(err, cap, "%s: %s (%d)", msg, hipGetErrorString(he), (int)he);
        else
            snprintf(err, cap, "%s", msg);
    }
    return -1;
}

extern "C" int megakernel_preload(const char* co_path, const char* sym, char* err, size_t err_cap) {
    if (!co_path || !sym) return fail(err, err_cap, "preload: null arg");
    if (g_mod && g_loaded_co == co_path && g_loaded_sym == sym) return 0;
    if (g_mod) { (void)hipModuleUnload(g_mod); g_mod = nullptr; g_fn = nullptr; g_fi_bound = false; }
    hipError_t e = hipModuleLoad(&g_mod, co_path);
    if (e != hipSuccess) return fail(err, err_cap, "hipModuleLoad", e);
    e = hipModuleGetFunction(&g_fn, g_mod, sym);
    if (e != hipSuccess) return fail(err, err_cap, "hipModuleGetFunction", e);
    g_loaded_co = co_path;
    g_loaded_sym = sym;
    return 0;
}

// Explicit teardown: release the loaded code object and reset every cached handle so a
// later preload starts clean.  Idempotent -- calling it with no module loaded is a no-op.
// Without this the module lived until process exit, leaking the hipModule_t across
// buffer destroy/recreate cycles.
extern "C" int megakernel_unload(char* err, size_t err_cap) {
    if (g_mod) {
        hipError_t e = hipModuleUnload(g_mod);
        g_mod = nullptr;
        g_fn = nullptr;
        g_fi_bound = false;
        g_loaded_co.clear();
        g_loaded_sym.clear();
        if (e != hipSuccess) return fail(err, err_cap, "hipModuleUnload", e);
    }
    return 0;
}

extern "C" int megakernel_launch(
    const char* co_path, const char* sym,
    const void* kernarg, size_t kernarg_bytes,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t smem, void* stream, char* err, size_t err_cap) {
    if (!g_fn || g_loaded_co != co_path || g_loaded_sym != sym) {
        int rc = megakernel_preload(co_path, sym, err, err_cap);
        if (rc) return rc;
    }
    size_t arg_sz = kernarg_bytes;
    void* cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void*>(kernarg),
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
        HIP_LAUNCH_PARAM_END
    };
    hipError_t e = hipModuleLaunchKernel(
        g_fn, gx, gy, gz, bx, by, bz, smem,
        reinterpret_cast<hipStream_t>(stream), nullptr, cfg);
    if (e != hipSuccess) return fail(err, err_cap, "hipModuleLaunchKernel", e);
    return 0;
}

namespace {

constexpr int kInlineZeroRegions = 17;
constexpr unsigned kZeroGrid = 80;
constexpr unsigned kZeroBlock = 256;

struct ZeroRegionsArgs {
    uint64_t ptrs[kInlineZeroRegions];
    size_t sizes[kInlineZeroRegions];
    int count;
};

static_assert(sizeof(uint4) == 16, "uint4 must be 16B");

__global__ void zero_regions_kernel(ZeroRegionsArgs args) {
    const size_t tid =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride =
        static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 zero{};

    for (int r = 0; r < args.count; ++r) {
        const size_t nbytes = args.sizes[r];
        if (nbytes == 0) continue;

        const uintptr_t addr = static_cast<uintptr_t>(args.ptrs[r]);
        char* const base = reinterpret_cast<char*>(addr);

        // Preserve general memset semantics for unaligned bases and byte tails.
        const size_t aligned_head =
            (16u - static_cast<size_t>(addr & 15u)) & 15u;
        const size_t head = aligned_head < nbytes ? aligned_head : nbytes;
        for (size_t i = tid; i < head; i += stride)
            base[i] = 0;

        const size_t nvec = (nbytes - head) / sizeof(uint4);
        uint4* const body = reinterpret_cast<uint4*>(base + head);
        for (size_t i = tid; i < nvec; i += stride)
            body[i] = zero;

        const size_t tail = head + nvec * sizeof(uint4);
        for (size_t i = tid; i < nbytes - tail; i += stride)
            base[tail + i] = 0;
    }
}

}  // namespace

// Clear the production 17-region batch with one stream-ordered kernel. Larger
// batches retain the generic hipMemsetAsync fallback.
extern "C" int megakernel_zero_regions(
    const uint64_t* ptrs, const size_t* sizes, int count,
    void* stream, char* err, size_t err_cap) {
    if (count < 0 || (count > 0 && (!ptrs || !sizes)))
        return fail(err, err_cap, "zero_regions: invalid arg");
    if (count == 0) return 0;

    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    // Overlapping slices may not be cleared by concurrent writers. Use the
    // original stream-ordered memsets for arbitrary external batches.
    bool fuse = count > 1 && count <= kInlineZeroRegions;
    for (int i = 0; i < count && fuse; ++i) {
        if (!sizes[i]) continue;
        if (!ptrs[i] || sizes[i] > UINT64_MAX - ptrs[i])
            return fail(err, err_cap, "zero_regions: invalid range");
        for (int j = 0; j < i; ++j) {
            if (sizes[j] && ptrs[i] < ptrs[j] + sizes[j] && ptrs[j] < ptrs[i] + sizes[i]) {
                fuse = false;
                break;
            }
        }
    }
    if (!fuse) {
        for (int i = 0; i < count; ++i) {
            if (sizes[i] == 0) continue;
            hipError_t e = hipMemsetAsync(
                reinterpret_cast<void*>(ptrs[i]), 0, sizes[i], st);
            if (e != hipSuccess)
                return fail(err, err_cap, "hipMemsetAsync", e);
        }
        return 0;
    }

    // Passed to the kernel by value: HIP copies the launch arguments before
    // returning, so no host pointer/array is retained after this call.
    ZeroRegionsArgs args{};
    args.count = count;
    for (int i = 0; i < count; ++i) {
        args.ptrs[i] = ptrs[i];
        args.sizes[i] = sizes[i];
    }

    hipLaunchKernelGGL(
        zero_regions_kernel,
        dim3(kZeroGrid), dim3(kZeroBlock), 0, st, args);
    hipError_t e = hipGetLastError();
    if (e != hipSuccess)
        return fail(err, err_cap, "zero_regions_kernel launch", e);
    return 0;
}

extern "C" int megakernel_fi_upload(const void* packet, char* err, size_t err_cap) {
    if (!g_mod) return fail(err, err_cap, "fi_upload: module not loaded");
    if (!packet) return fail(err, err_cap, "fi_upload: null packet");
    hipDeviceptr_t sym{};
    size_t bytes = 0;
    hipError_t e = hipModuleGetGlobal(&sym, &bytes, g_mod, "fi_lite_global");
    if (e != hipSuccess) return fail(err, err_cap, "hipModuleGetGlobal(fi_lite_global)", e);
    if (bytes < sizeof(FiBuf)) return fail(err, err_cap, "fi_lite_global < 72B");
    memcpy(&g_fibuf, packet, sizeof(FiBuf));
    e = hipMemcpy(reinterpret_cast<void*>(sym), &g_fibuf, sizeof(FiBuf), hipMemcpyHostToDevice);
    if (e != hipSuccess) return fail(err, err_cap, "hipMemcpy(fi_lite_global)", e);
    g_fi_bound = true;
    return 0;
}

extern "C" int megakernel_fi_reset(void* stream, char* err, size_t err_cap) {
    if (!g_fi_bound) return fail(err, err_cap, "fi_reset: not bound");
    size_t recbytes = (size_t)g_fibuf.n_slots * (size_t)g_fibuf.cap * sizeof(FiRec);
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    hipError_t e = hipMemsetAsync(g_fibuf.rec, 0, recbytes, st);
    if (e != hipSuccess) return fail(err, err_cap, "hipMemsetAsync(rec)", e);
    e = hipMemsetAsync(g_fibuf.overflow, 0, sizeof(uint32_t), st);
    if (e != hipSuccess) return fail(err, err_cap, "hipMemsetAsync(ovf)", e);
    return 0;
}

static std::string aug_meta(const char* meta_json) {
    std::string m = (meta_json && *meta_json) ? std::string(meta_json) : std::string("{}");
    size_t close = m.find_last_of('}');
    if (close == std::string::npos) return "{}";
    size_t first = m.find_first_not_of(" \t\r\n");
    bool empty_obj = true;
    for (size_t i = first + 1; i < close; ++i)
        if (m[i] != ' ' && m[i] != '\t' && m[i] != '\r' && m[i] != '\n') { empty_obj = false; break; }
    char inj[256];
    snprintf(inj, sizeof inj, "\"timer_hz\":%llu,\"gran\":0,\"arch\":\"%.31s\"",
             (unsigned long long)g_fibuf.timer_hz, g_fibuf.arch);
    m.insert(close, std::string(empty_obj ? "" : ",") + inj);
    return m;
}

extern "C" int megakernel_fi_download(
    const char* path, const char* meta_json, uint32_t* out_ovf, char* err, size_t err_cap) {
    if (!g_fi_bound) return fail(err, err_cap, "fi_download: not bound");
    hipError_t e = hipDeviceSynchronize();
    if (e != hipSuccess) return fail(err, err_cap, "hipDeviceSynchronize", e);
    size_t n = (size_t)g_fibuf.n_slots * (size_t)g_fibuf.cap;
    std::vector<FiRec> all(n);
    uint32_t ovf = 0;
    e = hipMemcpy(all.data(), g_fibuf.rec, n * sizeof(FiRec), hipMemcpyDeviceToHost);
    if (e != hipSuccess) return fail(err, err_cap, "hipMemcpy(rec)", e);
    e = hipMemcpy(&ovf, g_fibuf.overflow, sizeof(uint32_t), hipMemcpyDeviceToHost);
    if (e != hipSuccess) return fail(err, err_cap, "hipMemcpy(ovf)", e);
    if (out_ovf) *out_ovf = ovf;
    std::vector<uint32_t> cnt(g_fibuf.n_slots, 0);
    for (uint32_t s = 0; s < g_fibuf.n_slots; ++s)
        while (cnt[s] < g_fibuf.cap && all[(size_t)s * g_fibuf.cap + cnt[s]].tag != 0u) ++cnt[s];
    FILE* f = fopen(path, "wb");
    if (!f) return fail(err, err_cap, strerror(errno));
    const std::string meta = aug_meta(meta_json);
    const uint32_t hdr[6] = {
        g_fibuf.n_slots, g_fibuf.cap, g_fibuf.warps_per_cta,
        ovf, 0u, (uint32_t)meta.size()
    };
    fwrite("FILITE02", 1, 8, f);
    fwrite(hdr, 4, 6, f);
    fwrite(meta.data(), 1, meta.size(), f);
    fwrite(cnt.data(), 4, cnt.size(), f);
    for (uint32_t s = 0; s < g_fibuf.n_slots; ++s)
        if (cnt[s]) fwrite(&all[(size_t)s * g_fibuf.cap], sizeof(FiRec), cnt[s], f);
    fclose(f);
    return 0;
}
