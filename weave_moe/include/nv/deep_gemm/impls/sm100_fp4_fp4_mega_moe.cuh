#pragma once
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/01_dispatchers_always_define_them_e.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/02_phase_02.cuh>
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/03_warps_pull_the_first_selected_v.cuh>
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/04_tma_copy_tokens_and_sfa_then_arr.cuh>
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/05_load_from_tmem.cuh>
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/06_load_the_first_selection.cuh>
#else
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/07_phase_07.cuh>
#endif
#include <deep_gemm/impls/sm100_fp4_fp4_mega_moe/08_phase_08.cuh>
