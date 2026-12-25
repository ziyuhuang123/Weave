#pragma once
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d/01_phase_01.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d/02_epilogue_configs.cuh>
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d/03_epilogue_warp_groups.cuh>
#else
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d/04_phase_04.cuh>
#endif
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d/05_phase_05.cuh>
