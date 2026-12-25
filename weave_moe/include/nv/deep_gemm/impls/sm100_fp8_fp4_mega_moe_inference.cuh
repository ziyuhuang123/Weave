// ---------------------------------------------------------------------------
// Adapted from deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
// deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh, MIT License,
// with Weave v2 extensions and optimizations absorbed from sgl-project/DeepGEMM (MIT License):
//   - commit 5121415 (#163) + a96d065 (#160): dispatch SF loads before __stcg stores
//   - commit a96d065 (#160) + 75cfbcd (#147): combine ready-rank caching, per-slot wait, skip unused UTCCP SFA
//   - commit 6697ec1 (#179) + 11f9132 (#178): dispatch SMEM union (expert_token_count /
//     dispatch_send_buffer share storage).  The centralized single-arrival-counter publish
//     was measured to regress decode and is NOT used: dispatch keeps the 09e7d8e per-expert
//     distributed publish, so MegaMoESignals::dispatch_arrival_count is retained but unused.
//   - commit 81651f7 (#174) + 5a5cbd9 (#135): SM103 register-direct pull async-proxy fences & 512B-aligned widths
//   - commit ca17027 (#162): unconditional TMA A EVICT_LAST cache hint
//   - commit ca17027 (#162) + bb94f52 (#170): N-outer L2 weight reuse & EVICT_LAST, BM240 24/8
//     stores.  Bucketed LPT ordering is compiled out (kEnableLPT = false) after a measured
//     decode regression; see the scheduler header.
// Copied by tools/import_upstream_v2.py --profile fp8; include root rewritten to
// <deep_gemm/...> so this kernel compiles in isolation from v1/v2.
// ---------------------------------------------------------------------------
#pragma once
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/01_phase_01.cuh>
    uint32_t kVHead = 0,
    uint32_t kReadyGroupSize = 1,
    uint32_t kDedupMode = 0,
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/02_phase_02.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/03_phase_03.cuh>
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/04_phase_04.cuh>
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/05_helpers_interleave_over_the_head.cuh>
                // the wait can never cross into another expert.
                if constexpr (kReadyGroupSize != 1u) {
                    const uint32_t group_end = kReadyGroupSize == 0u ? task_info.num_m_blocks : cute::min(
                        (task_info.m_block_idx / kReadyGroupSize + 1) * kReadyGroupSize, task_info.num_m_blocks);
                    const uint32_t expert_pool_base = pool_block_idx - task_info.m_block_idx;
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/06_tma_copy_tokens_and_sfa_then_arr.cuh>
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/07_reduce_amax_warp_pair_level.cuh>
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/08_load_the_first_selection.cuh>
#else
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/09_phase_09.cuh>
#endif
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference/10_phase_10.cuh>
