#pragma once
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d/01_phase_01.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1200)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d/02_tma_mbarrier_reports_gmem_bytes.cuh>
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d/03_phase_03.cuh>
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d/04_phase_04.cuh>
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d/05_phase_05.cuh>
#else
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d/06_phase_06.cuh>
#endif
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d/07_phase_07.cuh>
