#pragma once
#include <deep_gemm/impls/sm100_bf16_mega_moe/01_dispatchers_always_define_them_e.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm100_bf16_mega_moe/02_phase_02.cuh>
#include <deep_gemm/impls/sm100_bf16_mega_moe/03_warps_pull_the_first_selected_v.cuh>
#include <deep_gemm/impls/sm100_bf16_mega_moe/04_gemm_epilogue_warps.cuh>
#include <deep_gemm/impls/sm100_bf16_mega_moe/05_barrier_with_dispatch_warps_so_t.cuh>
#else
#include <deep_gemm/impls/sm100_bf16_mega_moe/06_phase_06.cuh>
#endif
#include <deep_gemm/impls/sm100_bf16_mega_moe/07_phase_07.cuh>
