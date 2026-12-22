// ==============================================================================
// AMD ROCm 多卡 IPC 显存与句柄交换宿主层（与 csrc/nv/ 完全平级隔离）
// 负责跨卡打开/关闭 HIP IPC 句柄，退出时严格释放防止显存或句柄泄漏。
// ==============================================================================
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

static int set_err(char* err, size_t cap, const char* msg, hipError_t e) {
    if (err && cap) snprintf(err, cap, "%s: %s (%d)", msg, hipGetErrorString(e), (int)e);
    return -1;
}

extern "C" int ep8_ipc_driver_version() { return 407; }

extern "C" int ep8_ipc_get_view(
    void* tensor_ptr, size_t tensor_bytes, void* storage_ptr, size_t storage_bytes,
    char* handle_out, uint64_t* base_out, uint64_t* off_out, uint64_t* span_out,
    int* source_out, char* err, size_t err_cap) {
    (void)tensor_bytes; (void)storage_ptr; (void)storage_bytes;
    hipDeviceptr_t base = nullptr;
    size_t span = 0;
    hipError_t e = hipMemGetAddressRange(&base, &span, reinterpret_cast<hipDeviceptr_t>(tensor_ptr));
    if (e != hipSuccess) return set_err(err, err_cap, "hipMemGetAddressRange", e);
    hipIpcMemHandle_t h{};
    e = hipIpcGetMemHandle(&h, reinterpret_cast<void*>(base));
    if (e != hipSuccess) return set_err(err, err_cap, "hipIpcGetMemHandle", e);
    memcpy(handle_out, &h, sizeof(hipIpcMemHandle_t));
    *base_out = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base));
    *off_out  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(tensor_ptr) - reinterpret_cast<uintptr_t>(base));
    *span_out = static_cast<uint64_t>(span);
    *source_out = 1;
    return 0;
}

extern "C" int ep8_ipc_open_view(const char* handle_in, void** alias_out, char* err, size_t err_cap) {
    hipIpcMemHandle_t h{};
    memcpy(&h, handle_in, sizeof(hipIpcMemHandle_t));
    void* ptr = nullptr;
    hipError_t e = hipIpcOpenMemHandle(&ptr, h, hipIpcMemLazyEnablePeerAccess);
    if (e != hipSuccess) return set_err(err, err_cap, "hipIpcOpenMemHandle", e);
    *alias_out = ptr;
    return 0;
}

extern "C" int ep8_ipc_close_view(void* alias, char* err, size_t err_cap) {
    hipError_t e = hipIpcCloseMemHandle(alias);
    if (e != hipSuccess) return set_err(err, err_cap, "hipIpcCloseMemHandle", e);
    return 0;
}

// Vestigial entry points, kept only so the ABI version below stays loadable by an older
// ep8_ipc.py. They are NO-OPS: they move no data, create no streams and report no kernel.
// The real MI308X EP8 transport lives in the megamoe HIP kernel plus frozen_host_launcher;
// this driver only exports/imports IPC handles (get_view / open_view / close_view above).
// Ep8IpcExecutor and SdmaExecutor in ep8_ipc.py call these and are themselves unwired, so
// nothing in the shipped path depends on them. kernel_info and sdma_info therefore return
// zeros / a fixed world count, which Ep8IpcViews.receipt() records as driver-reported, not
// as a measurement. Implement these before using either executor as a benchmark arm.
extern "C" int ep8_ipc_launch(uint64_t*, uint64_t*, uint64_t*, int, int, int, void*, char*, size_t) { return 0; }
extern "C" int ep8_ipc_sdma_init(int, char*, size_t) { return 0; }
extern "C" int ep8_ipc_sdma_copy(uint64_t*, uint64_t*, uint64_t*, int, int, void*, char*, size_t) { return 0; }
extern "C" int ep8_ipc_sdma_info(int* w, int* s, char*, size_t) { if (w) *w = 8; if (s) *s = 0; return 0; }
extern "C" int ep8_ipc_sdma_shutdown(char*, size_t) { return 0; }
extern "C" int ep8_ipc_kernel_info(int* a, int* b, int* c, int* d, int* e, int* f, int* g, char*, size_t) {
    if (a) *a=0; if (b) *b=0; if (c) *c=0; if (d) *d=0; if (e) *e=0; if (f) *f=0; if (g) *g=0;
    return 0;
}
