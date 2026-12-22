#pragma once
// =============================================================================
// "Has process exit begun?" for destructors of namespace-scope singletons.
//
// ~DeviceRuntime / ~Runtime used to call cublasLtDestroy() from
// __run_exit_handlers.  The measured abort is always the same one, on every
// rank, after every result was already computed:
//
//   __run_exit_handlers -> LazyInit<DeviceRuntime>::~LazyInit
//     -> DeviceRuntime::~DeviceRuntime -> cublasLtDestroy
//       -> cublasLtShutdownCtx -> __libc_free
//         -> "double free or corruption (!prev)" / "(out)" -> SIGABRT
//
// i.e. the context is already gone by the time we release it.  The leading
// explanation is registration order: cuBLASLt registers its exit handlers
// lazily inside cublasLtCreate(), after the __cxa_atexit entries for these
// namespace-scope singletons were registered at extension load, and handlers run
// in reverse order.  A cuBLASLt-only program does not reproduce it, so the
// torch/CUDA teardown has to participate; which component frees first is not
// pinned down.  The guard below does not depend on that answer -- it simply
// keeps us from releasing a library-owned resource during process exit.
//
// Registering the flag immediately after handle creation puts it ahead of our
// own static destructors, so a destructor can tell "the process is exiting"
// (release nothing the library may already have freed) from "this object is
// being released while the process lives on" (clean up normally).
// =============================================================================

#include <atomic>
#include <cstdlib>

namespace deep_gemm {

inline std::atomic<bool>& process_exiting_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}

// Call once, right after acquiring a library-owned handle.
inline void register_process_exit_flag() {
    static const bool registered = [] {
        std::atexit([] { process_exiting_flag().store(true, std::memory_order_relaxed); });
        return true;
    }();
    (void) registered;
}

inline bool process_exiting() {
    return process_exiting_flag().load(std::memory_order_relaxed);
}

}  // namespace deep_gemm
