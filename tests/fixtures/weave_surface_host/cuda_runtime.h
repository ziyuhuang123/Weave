// Host-only stand-in for a CUDA / PyTorch / CUTLASS header that is absent from a
// CPU-only checkout (third-party/cutlass and third-party/deep_jit are empty
// submodules).  It provides ONLY the macros / types that the host-side Weave
// knob parsing chain references; no CUDA API is ever called by the test.
// See tests/test_weave_knobs_surface.py for the include-order contract.
#pragma once

#define CUDART_VERSION 12090
typedef enum { cudaSuccess = 0 } cudaError_t;
static inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
static inline const char* cudaGetErrorString(cudaError_t) { return "no error"; }
