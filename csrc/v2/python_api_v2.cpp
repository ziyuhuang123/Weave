// Translation unit for the v2 (upstream MegaMoE) host snapshot.
//
// Kept separate from `csrc/python_api.cpp` on purpose: weave's forked device headers and
// the verbatim v2 snapshot both define `deep_gemm::MmaKind`, `deep_gemm::GemmType`,
// `deep_gemm::layout::kLCMCandidateBlockM`, ... with different bodies, so they cannot meet
// in one TU.  This file includes only the v2 device headers plus weave's device-header-free
// runtime/utils (shared JIT singleton, shared `set_num_sms`).

#include <pybind11/pybind11.h>
#include <torch/python.h>

#include "apis/pybind_glue.hpp"
#include "register.hpp"

namespace deep_gemm::v2 {

void register_apis(pybind11::module_& m) {
    mega::register_pybind_apis(m);
}

}  // namespace deep_gemm::v2
