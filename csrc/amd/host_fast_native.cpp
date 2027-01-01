// Host-only pybind11 module for the ROCm quiet-step fast path.
// Pure C++17 + pybind11 + STL (see host_fast.hpp): no HIP, no CUDA, no torch
// linkage; built by the ordinary C++ compiler, not hipcc.
#include <pybind11/pybind11.h>

#include "../common/host_fast.hpp"

PYBIND11_MODULE(_hip_hostfast, m) {
    m.doc() = "Weave host-side quiet-step bookkeeping mirror (ROCm host path)";
    deep_gemm::host_fast::register_apis(m);
}
