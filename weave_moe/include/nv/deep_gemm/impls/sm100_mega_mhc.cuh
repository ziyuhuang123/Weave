#pragma once
#include <deep_gemm/impls/sm100_mega_mhc/01_phase_01.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm100_mega_mhc/02_shared_memory.cuh>
#include <deep_gemm/impls/sm100_mega_mhc/03_phase_03.cuh>
#else
#include <deep_gemm/impls/sm100_mega_mhc/04_phase_04.cuh>
#endif
#include <deep_gemm/impls/sm100_mega_mhc/05_phase_05.cuh>
