// ---------------------------------------------------------------------------
// Adapted from deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
//         deep_gemm/include/deep_gemm/scheduler/mega_moe/inference.cuh, MIT License,
// with optimizations absorbed from sgl-project/DeepGEMM (MIT License):
//   - commit 398a2ac (#145): acquire-load task-info slot reads (drop CTA fence)
//   - commit ba39c5f (#157) + 6697ec1 (#179): late shared L2 for BLOCK_M >= 192.  The L1-first
//     wave cap is disabled (is_l1_first = false): it regressed fp8xfp4 decode vs 09e7d8e.
//   - commit ca17027 (#162) + bb94f52 (#170): N-outer L2 weight swizzle (kSwizzleGroupM = 4).
//     Bucketed LPT expert ordering is disabled (kEnableLPT = false): its per-launch bucket
//     sort dominated short decode kernels.  A/B showed the swizzle itself is harmless.
// Copied by tools/import_upstream_v2.py --profile fp8; include root rewritten to
// <deep_gemm/...> so this kernel compiles in isolation from v1/v2.
// ---------------------------------------------------------------------------
#pragma once
#include <deep_gemm/scheduler/mega_moe/inference/01_phase_01.cuh>
#if defined(__CUDACC__) or defined(__CLION_IDE__)
#include <deep_gemm/scheduler/mega_moe/inference/02_l2kblockdependency.cuh>
#include <deep_gemm/scheduler/mega_moe/inference/03_reduce_whether_task_falls_in_thi.cuh>
#endif
#include <deep_gemm/scheduler/mega_moe/inference/04_phase_04.cuh>
