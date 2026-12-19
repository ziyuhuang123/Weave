#pragma once

// Declaration only: including the v2 host headers from `csrc/python_api.cpp` would pull
// the v2 device headers into the same TU as weave's forked ones (redefinition errors).
#include <pybind11/pybind11.h>

namespace deep_gemm::v2 {

void register_apis(pybind11::module_& m);

}  // namespace deep_gemm::v2
