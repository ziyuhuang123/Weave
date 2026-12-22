// ==============================================================================
// AMD ROCm HIP 内核 C++ 启动封装层（独立于 NVIDIA DeepGEMM 运行时）
// 负责加载 .hsaco 代码对象、打包 800 字节核参数并向指定 HIP stream 提交执行。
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

// Clear a batch of contiguous device regions in one C call via hipMemsetAsync,
// avoiding both per-tensor Python/pybind dispatch and ROCm multi-tensor compute
// kernel launch overhead on the steady-state per-step sync-state reset path.
extern "C" int megakernel_zero_regions(
    const uint64_t* ptrs, const size_t* sizes, int count,
    void* stream, char* err, size_t err_cap) {
    if (count < 0 || (count > 0 && (!ptrs || !sizes)))
        return fail(err, err_cap, "zero_regions: invalid arg");
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    for (int i = 0; i < count; ++i) {
        if (sizes[i] == 0) continue;
        hipError_t e = hipMemsetAsync(reinterpret_cast<void*>(ptrs[i]), 0, sizes[i], st);
        if (e != hipSuccess) return fail(err, err_cap, "hipMemsetAsync", e);
    }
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
