#pragma once
#include <deep_gemm/impls/sm90_fp8_mega_moe/01_reduced_per_scatter_gap_the_scat.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/02_pipeline_cluster_1_no_tma_multic.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm90_fp8_mega_moe/03_phase_03.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/04_warp_local_bitonic_permutation_o.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/05_initialization.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/06_stores_so_this_acquire_also_cove.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/07_phase_07.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/08_phase_08.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/09_phase_09.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/10_phase_10.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/11_warps_after_them_every_token_sub.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/12_phase_12.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/13_phase_13.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/14_phase_14.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/15_phase_15.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/16_phase_16.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/17_phase_17.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/18_phase_18.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/19_phase_19.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/20_phase_20.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/21_phase_21.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/22_phase_22.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/23_phase_23.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/24_phase_24.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/25_epilogue_thread_0_after_a_512_th.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/26_warp_that_later_drains_the_queue.cuh>
#include <deep_gemm/impls/sm90_fp8_mega_moe/27_phase_27.cuh>
#else
#include <deep_gemm/impls/sm90_fp8_mega_moe/28_phase_28.cuh>
#endif
#include <deep_gemm/impls/sm90_fp8_mega_moe/29_phase_29.cuh>
