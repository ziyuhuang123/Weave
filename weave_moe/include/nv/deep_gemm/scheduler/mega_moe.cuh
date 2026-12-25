#pragma once

#include <deep_gemm/scheduler/mega_moe/knob_macros_a.cuh>

#ifndef WEAVE_READY_QUEUE
#  if defined(DG_TUNE_D4_READYQ)
#    define WEAVE_READY_QUEUE DG_TUNE_D4_READYQ
#  elif defined(DG_ISOLATED_D4_READYQ)
#    define WEAVE_READY_QUEUE DG_ISOLATED_D4_READYQ
#  else
#    define WEAVE_READY_QUEUE 0
#  endif
#endif
#ifndef DG_TUNE_D4_READYQ
#define DG_TUNE_D4_READYQ WEAVE_READY_QUEUE
#endif
#ifndef DG_ISOLATED_D4_READYQ
#define DG_ISOLATED_D4_READYQ WEAVE_READY_QUEUE
#endif

#include <deep_gemm/scheduler/mega_moe/knob_macros_b.cuh>
#include <deep_gemm/scheduler/mega_moe/d5_helpers.cuh>
#include <deep_gemm/scheduler/mega_moe/ptx_utils.cuh>
#include <deep_gemm/scheduler/mega_moe/task_info.cuh>
#if defined(__CUDACC__) or defined(__CLION_IDE__)
#include <deep_gemm/scheduler/mega_moe/core_a.cuh>
#include <deep_gemm/scheduler/mega_moe/core_b.cuh>
#include <deep_gemm/scheduler/mega_moe/core_c.cuh>
#include <deep_gemm/scheduler/mega_moe/core_d.cuh>
#endif
