#pragma once
#include <deep_gemm/impls/sm120_bf16_gemm/01_phase_01.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1200)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm120_bf16_gemm/02_phase_02.cuh>
#include <deep_gemm/impls/sm120_bf16_gemm/03_phase_03.cuh>
#else
#include <deep_gemm/impls/sm120_bf16_gemm/04_phase_04.cuh>
#endif
#include <deep_gemm/impls/sm120_bf16_gemm/05_phase_05.cuh>
