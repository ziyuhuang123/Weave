#pragma once
#include <deep_gemm/impls/sm120_fp8_fp4_sparse_mqa_logits/01_sharedstorage.cuh>
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1200) and (__CUDA_ARCH__ < 1300)) or defined(__CLION_IDE__)
#include <deep_gemm/impls/sm120_fp8_fp4_sparse_mqa_logits/02_kvtokenref.cuh>
#include <deep_gemm/impls/sm120_fp8_fp4_sparse_mqa_logits/03_phase_03.cuh>
#endif
#include <deep_gemm/impls/sm120_fp8_fp4_sparse_mqa_logits/04_phase_04.cuh>
