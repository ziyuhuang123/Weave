// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: sgl-project/DeepGEMM dev, include/deep_gemm/common/compile.cuh
// Upstream commit 6b106787ad0fb9463a1e524083ccbf65169ea929, MIT License.
// Copied by tools/import_upstream_v2.py; the only change is the include root
// (<deep_gemm/...> -> <deep_gemm/v2/...>) so this kernel compiles against its own
// verbatim infrastructure instead of weave's modified headers.
// ---------------------------------------------------------------------------
#pragma once

#include <cutlass/detail/helper_macros.hpp>

#if defined(__NVCC__) or (defined(__clang__) and defined(__CUDA__)) or defined(__CUDACC_RTC__) or defined(__CLION_IDE__)
#define DG_IN_CUDA_COMPILATION
#endif

#if defined(__NVCC__) || (defined(__clang__) and defined(__CUDA__))
#define CUTLASS_HOST_DEVICE_NOINLINE  __device__ __host__
#define CUTLASS_DEVICE_NOINLINE __device__
#elif defined(__CUDACC_RTC__)
#define CUTLASS_HOST_DEVICE_NOINLINE __device__
#define CUTLASS_DEVICE_NOINLINE __device__
#else
#define CUTLASS_HOST_DEVICE_NOINLINE
#define CUTLASS_DEVICE_NOINLINE
#endif
