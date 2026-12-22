#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>

#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/lazy.hpp>

#include "../jit/compile_only.hpp"
#include "../utils/exception.hpp"
#include "../utils/process_exit.hpp"
#include "jit.hpp"

namespace deep_gemm {

class Runtime {
public:
    int num_sms = 0, tc_util = 0;

    // Cached per-device SM -> locality-domain maps (see apis/locality_domain.hpp).
    std::mutex locality_domain_mutex;
    std::unordered_map<int, torch::Tensor> sm_locality_domains_by_device;
    std::unordered_map<int, torch::Tensor> balanced_sm_locality_domains_by_device;

    // cuBLASLt utils
    // cuBLAS will select worse heuristics when workspace > 16 MiB with shape, e.g. m=128, n=7168, k=16384
    static constexpr size_t kCublasLtWorkspaceSize = 16 * 1024 * 1024;
    // cuBLASLt may use the workspace asynchronously, so concurrent streams cannot share it.
    // The JIT releases the GIL around compile/launch, so two Python threads can reach
    // this map at once; guard it like the locality-domain caches below.
    std::mutex cublaslt_workspace_mutex;
    std::unordered_map<c10::cuda::CUDAStream, torch::Tensor> cublaslt_workspaces;

    // Create the cuBLASLt handle ourselves
    cublasLtHandle_t cublaslt_handle;
    bool use_pytorch_managed_cublaslt_handle;
    bool use_temp_cublaslt_workspace;

    explicit Runtime() {
        // Whether to use PyTorch cuBLASLt
        // By default, we don't use it,
        // as `at::cuda::getCurrentCUDABlasLtHandle` has large CPU overhead with some PyTorch versions
        use_pytorch_managed_cublaslt_handle = deep_jit::get_env<int>("WEAVE_USE_PYTORCH_CUBLASLT_HANDLE", 0) > 0;
        // Whether to create workspace tensor on each call instead of holding one.
        // Enabled by compute-sanitizer tests, which trigger `cudaErrorCudartUnloading`
        // when the workspace tensor is destructed after CUDA driver shutdown.
        use_temp_cublaslt_workspace = deep_jit::get_env<int>("WEAVE_USE_TEMP_CUBLASLT_WORKSPACE", 0) > 0;

        if (not use_pytorch_managed_cublaslt_handle) {
            DG_CUBLASLT_CHECK(cublasLtCreate(&cublaslt_handle));
            register_process_exit_flag();
        }
    }

    // `runtime` is a namespace-scope global, so this runs during static destruction,
    // possibly after CUDA has been unloaded. A throwing check here would escape into
    // the static-destruction path and call std::terminate. Mirror the tolerance that
    // jit/handle.hpp::unload_library already applies to cudaLibraryUnload.
    ~Runtime() noexcept {
        // Never destroy during process exit: this runs from __run_exit_handlers,
        // where the library's own teardown may already have freed the context.
        // Measured abort: cublasLtDestroy -> cublasLtShutdownCtx -> free ->
        // "double free or corruption (!prev)". See process_exit.hpp.
        if (not use_pytorch_managed_cublaslt_handle and not process_exiting())
            (void) cublasLtDestroy(cublaslt_handle);

        // Release the cached CUDA tensors here rather than in member destruction:
        // a late cudaFree error must not escape a noexcept destructor. Leaking at
        // process exit is harmless; aborting the process is not.
        try {
            cublaslt_workspaces.clear();
            sm_locality_domains_by_device.clear();
            balanced_sm_locality_domains_by_device.clear();
        } catch (...) {
        }
    }

    cublasLtHandle_t get_cublaslt_handle() const {
        if (use_pytorch_managed_cublaslt_handle)
            return at::cuda::getCurrentCUDABlasLtHandle();

        // Self-managed handle
        return cublaslt_handle;
    }

    torch::Tensor get_cublaslt_workspace(const c10::cuda::CUDAStream& stream) {
        const auto options = dtype(torch::kByte).device(stream.device());
        if (use_temp_cublaslt_workspace)
            return torch::empty({kCublasLtWorkspaceSize}, options);

        std::lock_guard<std::mutex> lock(cublaslt_workspace_mutex);
        auto& workspace = cublaslt_workspaces[stream];
        if (not workspace.defined())
            workspace = torch::empty({kCublasLtWorkspaceSize}, options);
        return workspace;
    }

    void set_num_sms(const int& new_num_sms) {
        DG_HOST_ASSERT(0 < new_num_sms and
                       (new_num_sms <= jit->device.get_num_sms() or compile_only_target_num_sms().has_value()));
        num_sms = new_num_sms;
    }

    int get_num_sms() {
        if (num_sms == 0)
            num_sms = compile_only_target_num_sms().value_or(jit->device.get_num_sms());
        return num_sms;
    }

    bool is_cublaslt_available() {
        return get_num_sms() == jit->device.get_num_sms();
    }

    void set_tc_util(const int& new_tc_util) {
        DG_HOST_ASSERT(0 <= new_tc_util and new_tc_util <= 100);
        tc_util = new_tc_util;
    }

    int get_tc_util() const {
        return tc_util == 0 ? 100 : tc_util;
    }

};

inline auto runtime = deep_jit::LazyInit<Runtime>([](){ return std::make_shared<Runtime>(); });

}  // namespace deep_gemm
