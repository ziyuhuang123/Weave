// ---------------------------------------------------------------------------
// Adapted from deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
//         deep_gemm/include/deep_gemm/ptx/ld_st.cuh, MIT License,
// with additions absorbed from sgl-project/DeepGEMM (MIT License):
//   - commit 398a2ac (#145): ld_acquire_cta_shared(const uint4*)
//   - commit 6697ec1 (#179): fence_acq_rel_sys(), atomic_add_acq_rel(const uint32_t*, ...)
// Copied by tools/import_upstream_v2.py --profile fp8; include root rewritten to
// <deep_gemm/...> so this kernel compiles in isolation from v1/v2.
// ---------------------------------------------------------------------------
#pragma once
#include <deep_gemm/ptx/ld_st/01_phase_01.cuh>
#if defined(DG_IN_CUDA_COMPILATION)
#include <deep_gemm/ptx/ld_st/02_longlong4_t.cuh>
#include <deep_gemm/ptx/ld_st/03_phase_03.cuh>
#endif
