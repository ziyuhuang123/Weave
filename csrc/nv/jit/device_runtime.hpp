#pragma once

#include <cctype>
#include <cublasLt.h>
#include <torch/version.h>
#include <ATen/cuda/CUDAContext.h>

#include "../utils/exception.hpp"
#include "../utils/lazy_init.hpp"
#include "../utils/process_exit.hpp"
#include "compile_only.hpp"

#define PYTORCH_SUPPORTS_GET_CUBLASLT_HANDLE (TORCH_VERSION_MAJOR > 2 or (TORCH_VERSION_MAJOR == 2 and TORCH_VERSION_MINOR >= 3))

namespace deep_gemm {

class DeviceRuntime {
    int num_sms = 0, tc_util = 0;
    bool enable_pdl = false;
    std::shared_ptr<cudaDeviceProp> cached_prop;

    // cuBLASLt utils
    static constexpr size_t kCublasLtWorkspaceSize = 32 * 1024 * 1024;

public:
    // Create the cuBLASLt handle ourselves
    cublasLtHandle_t cublaslt_handle;
    torch::Tensor cublaslt_workspace;
    bool use_pytorch_managed_cublaslt_handle;
    bool use_temp_cublaslt_workspace;

    explicit DeviceRuntime() {

        // Whether to use PyTorch cuBLASLt
        // By default, we don't use it,
        // as `at::cuda::getCurrentCUDABlasLtHandle` has large CPU overhead with some PyTorch versions
        use_pytorch_managed_cublaslt_handle = get_env<int>("WEAVE_USE_PYTORCH_CUBLASLT_HANDLE", 0) > 0;
#if not PYTORCH_SUPPORTS_GET_CUBLASLT_HANDLE
        DG_HOST_ASSERT(not use_pytorch_managed_cublaslt_handle and "PyTorch does not support to get cuBLASLt handle");
#endif

        // Whether to create workspace tensor on each call instead of holding one.
        // Enabled by compute-sanitizer tests, which trigger `cudaErrorCudartUnloading`
        // when the workspace tensor is destructed after CUDA driver shutdown.
        use_temp_cublaslt_workspace = get_env<int>("WEAVE_USE_TEMP_CUBLASLT_WORKSPACE", 0) > 0;

        if (not use_pytorch_managed_cublaslt_handle) {
            DG_CUBLASLT_CHECK(cublasLtCreate(&cublaslt_handle));
            register_process_exit_flag();
        }

        if (not use_temp_cublaslt_workspace)
            cublaslt_workspace = torch::empty({kCublasLtWorkspaceSize}, dtype(torch::kByte).device(at::kCUDA));
    }

    // See Runtime::~Runtime: this runs during static destruction, where a throwing
    // check would call std::terminate instead of reporting a teardown error.
    ~DeviceRuntime() noexcept {
        // Never destroy during process exit: this runs from __run_exit_handlers,
        // where the library's own teardown may already have freed the context.
        // Measured abort: cublasLtDestroy -> cublasLtShutdownCtx -> free ->
        // "double free or corruption (!prev)". See process_exit.hpp.
        if (not use_pytorch_managed_cublaslt_handle and not process_exiting())
            (void) cublasLtDestroy(cublaslt_handle);

        try {
            cublaslt_workspace = torch::Tensor();
        } catch (...) {
        }
    }

    cublasLtHandle_t get_cublaslt_handle() const {
#if PYTORCH_SUPPORTS_GET_CUBLASLT_HANDLE
        if (use_pytorch_managed_cublaslt_handle)
            return at::cuda::getCurrentCUDABlasLtHandle();
#endif

        // Self-managed handle
        return cublaslt_handle;
    }

    torch::Tensor get_cublaslt_workspace() const {
        if (use_temp_cublaslt_workspace)
            return torch::empty({kCublasLtWorkspaceSize}, dtype(torch::kByte).device(at::kCUDA));
        return cublaslt_workspace;
    }

    std::shared_ptr<cudaDeviceProp> get_prop() {
        if (cached_prop == nullptr) {
            int device_idx;
            cudaDeviceProp prop;
            DG_CUDA_RUNTIME_CHECK(cudaGetDevice(&device_idx));
            DG_CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&prop, device_idx));
            cached_prop = std::make_shared<cudaDeviceProp>(prop);
        }
        return cached_prop;
    }

    std::pair<int, int> get_arch_pair() {
        const auto prop = get_prop();
        return {prop->major, prop->minor};
    }

    std::string get_arch(const bool& number_only = false,
                         const bool& support_arch_family = false) {
        // Compile-only override (`WEAVE_JIT_COMPILE_ONLY=1` + `WEAVE_JIT_TARGET_ARCH`)
        if (const auto target_arch = compile_only_target_arch(); target_arch.has_value()) {
            if (not number_only)
                return *target_arch;
            std::string digits = *target_arch;
            while (not digits.empty() and not std::isdigit(static_cast<unsigned char>(digits.back())))
                digits.pop_back();
            return digits;
        }
        const auto [major, minor] = get_arch_pair();
        // cc 10.0 (B200) and cc 10.3 (B300) are one family; each gets its own target
        if (major == 10 and minor != 1) {
            // SM103 must be scheduled for its own SM.  Targeting the SM100
            // family here makes ptxas emit a 192 B stack frame and 180 local
            // loads where the SM103 target needs 56 B and none.
            const std::string base = (minor == 3) ? "103" : "100";
            if (number_only)
                return base;
            return base + (support_arch_family ? "f" : "a");
        }
        return std::to_string(major * 10 + minor) + (number_only ? "" : "a");
    }

    int get_arch_major() {
        return get_arch_pair().first;
    }

    void set_num_sms(const int& new_num_sms) {
        DG_HOST_ASSERT(0 <= new_num_sms and
                       (new_num_sms <= get_prop()->multiProcessorCount or compile_only_target_num_sms().has_value()));
        num_sms = new_num_sms;
    }

    int get_num_sms() {
        if (num_sms == 0)
            num_sms = compile_only_target_num_sms().value_or(get_prop()->multiProcessorCount);
        return num_sms;
    }

    void set_tc_util(const int& new_tc_util) {
        DG_HOST_ASSERT(0 <= new_tc_util and new_tc_util <= 100);
        tc_util = new_tc_util;
    }

    int get_tc_util() const {
        return tc_util == 0 ? 100 : tc_util;
    }

    void set_pdl(const bool& new_enable_pdl) {
        enable_pdl = new_enable_pdl;
    }

    bool get_pdl() const {
        return enable_pdl;
    }
};

// `inline`, not `static`: this header is included by more than one translation
// unit, and internal linkage would give each one its own DeviceRuntime - i.e. its
// own cuBLASLt handle and its own 32 MiB workspace. Matches `runtime` / `jit`.
inline auto device_runtime = LazyInit<DeviceRuntime>([](){ return std::make_shared<DeviceRuntime>(); });

} // namespace deep_gemm
