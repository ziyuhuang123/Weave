// ==============================================================================
// NVIDIA CUDA C++ 扩展唯一入口（weave_moe._C）
// - 配合 weave_moe.map 仅导出 PyInit__C，保证与原版 deep_gemm 同进程零冲突
// ==============================================================================
#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <deep_jit/backend/cuda/backend.hpp>
#include <deep_jit/python_api.hpp>

#include "apis/config.hpp"
#include "apis/attention.hpp"
#include "apis/einsum.hpp"
#include "apis/hyperconnection.hpp"
#include "apis/gemm.hpp"
#include "apis/layout.hpp"
#include "apis/locality_domain.hpp"
#include "apis/weave_knobs.hpp"
#include "apis/routing_features.hpp"
#ifdef WEAVE_CUDA_ROUTING_PICKER
#include "apis/routing_pick.hpp"
#endif
#include "apis/mega_moe.hpp"
#include "apis/sm90_mega.hpp"
#include "apis/mega_mhc.hpp"
#include "apis/mega_gate.hpp"
#include "apis/host_fast.hpp"
#include "jit/compile_only.hpp"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _C
#endif

// ReSharper disable once CppParameterMayBeConstPtrOrRef
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Weave MoE C++ library";

    // Register JIT objects
    deep_jit::register_python_api(m, deep_gemm::jit);

    // Register config APIs
    deep_gemm::config::register_apis(m);

    // Register kernels
    // TODO: make SM80 incompatible issues raise errors
    deep_gemm::attention::register_apis(m);
    deep_gemm::einsum::register_apis(m);
    deep_gemm::hyperconnection::register_apis(m);
    deep_gemm::gemm::register_apis(m);
    deep_gemm::layout::register_apis(m);
    deep_gemm::locality_domain::register_apis(m);
    deep_gemm::weave_api::register_apis(m);
    deep_gemm::routing_features::register_apis(m);
#ifdef WEAVE_CUDA_ROUTING_PICKER
    deep_gemm::routing_features::register_cuda_picker(m);
#endif
    deep_gemm::mega::register_apis(m);
    deep_gemm::mega::register_sm90_apis(m);
    deep_gemm::mega_mhc::register_apis(m);
    deep_gemm::mega_gate::register_apis(m);
    deep_gemm::host_fast::register_apis(m);

    // Startup precompile must not flip a process-global env var that a concurrent
    // real forward would also read; this override is scoped to the calling thread.
    m.def("set_thread_compile_only", &deep_gemm::set_thread_compile_only,
          pybind11::arg("enabled"),
          "Enable/disable compile-only JIT for the calling thread only");
    m.def("thread_compile_only_enabled", &deep_gemm::thread_compile_only_enabled,
          "Whether compile-only JIT is active for the calling thread");
    m.def("get_thread_compile_only", &deep_gemm::thread_compile_only_enabled,
          "Whether compile-only JIT is active for the calling thread");
}
