#pragma once

#ifndef WEAVE_SCHED_MODE
#  if defined(DG_TUNE_D4_MODE)
#    define WEAVE_SCHED_MODE DG_TUNE_D4_MODE
#  elif defined(DG_ISOLATED_D4_MODE)
#    define WEAVE_SCHED_MODE DG_ISOLATED_D4_MODE
#  else
#    define WEAVE_SCHED_MODE 0
#  endif
#endif
#ifndef DG_TUNE_D4_MODE
#define DG_TUNE_D4_MODE WEAVE_SCHED_MODE
#endif
#ifndef DG_ISOLATED_D4_MODE
#define DG_ISOLATED_D4_MODE WEAVE_SCHED_MODE
#endif

#ifndef WEAVE_DEDUP_MODE
#  if defined(DG_TUNE_D5_DEDUP)
#    define WEAVE_DEDUP_MODE DG_TUNE_D5_DEDUP
#  elif defined(DG_ISOLATED_D5_DEDUP)
#    define WEAVE_DEDUP_MODE DG_ISOLATED_D5_DEDUP
#  else
#    define WEAVE_DEDUP_MODE 0
#  endif
#endif
#ifndef DG_TUNE_D5_DEDUP
#define DG_TUNE_D5_DEDUP WEAVE_DEDUP_MODE
#endif
#ifndef DG_ISOLATED_D5_DEDUP
#define DG_ISOLATED_D5_DEDUP WEAVE_DEDUP_MODE
#endif

#ifndef WEAVE_DEDUP_SCHED
#  if defined(DG_TUNE_D5_SCHED)
#    define WEAVE_DEDUP_SCHED DG_TUNE_D5_SCHED
#  elif defined(DG_ISOLATED_D5_SCHED)
#    define WEAVE_DEDUP_SCHED DG_ISOLATED_D5_SCHED
#  else
#    define WEAVE_DEDUP_SCHED 0
#  endif
#endif
#ifndef DG_TUNE_D5_SCHED
#define DG_TUNE_D5_SCHED WEAVE_DEDUP_SCHED
#endif
#ifndef DG_ISOLATED_D5_SCHED
#define DG_ISOLATED_D5_SCHED WEAVE_DEDUP_SCHED
#endif

#ifndef WEAVE_COMBINE_GROUP_TILES
#  if defined(DG_TUNE_D6_G)
#    define WEAVE_COMBINE_GROUP_TILES DG_TUNE_D6_G
#  elif defined(DG_ISOLATED_D6_G)
#    define WEAVE_COMBINE_GROUP_TILES DG_ISOLATED_D6_G
#  else
#    define WEAVE_COMBINE_GROUP_TILES 0u
#  endif
#endif
#ifndef DG_TUNE_D6_G
#define DG_TUNE_D6_G WEAVE_COMBINE_GROUP_TILES
#endif
#ifndef DG_ISOLATED_D6_G
#define DG_ISOLATED_D6_G WEAVE_COMBINE_GROUP_TILES
#endif

#ifndef WEAVE_COMBINE_REDUCE_WARPS
#  if defined(DG_TUNE_D6_REDUCE_WARPS)
#    define WEAVE_COMBINE_REDUCE_WARPS DG_TUNE_D6_REDUCE_WARPS
#  elif defined(DG_ISOLATED_D6_REDUCE_WARPS)
#    define WEAVE_COMBINE_REDUCE_WARPS DG_ISOLATED_D6_REDUCE_WARPS
#  else
#    define WEAVE_COMBINE_REDUCE_WARPS 0u
#  endif
#endif
#ifndef DG_TUNE_D6_REDUCE_WARPS
#define DG_TUNE_D6_REDUCE_WARPS WEAVE_COMBINE_REDUCE_WARPS
#endif
#ifndef DG_ISOLATED_D6_REDUCE_WARPS
#define DG_ISOLATED_D6_REDUCE_WARPS WEAVE_COMBINE_REDUCE_WARPS
#endif

#ifndef WEAVE_SCATTER_MODE
#  if defined(DG_TUNE_D7_SCATTER_MODE)
#    define WEAVE_SCATTER_MODE DG_TUNE_D7_SCATTER_MODE
#  else
#    define WEAVE_SCATTER_MODE 0
#  endif
#endif
#ifndef DG_TUNE_D7_SCATTER_MODE
#define DG_TUNE_D7_SCATTER_MODE WEAVE_SCATTER_MODE
#endif

#ifndef WEAVE_SCATTER_SMEM_ALIAS
#  if defined(DG_TUNE_D7_SMEM_ALIAS)
#    define WEAVE_SCATTER_SMEM_ALIAS DG_TUNE_D7_SMEM_ALIAS
#  else
#    define WEAVE_SCATTER_SMEM_ALIAS 1
#  endif
#endif
#ifndef DG_TUNE_D7_SMEM_ALIAS
#define DG_TUNE_D7_SMEM_ALIAS WEAVE_SCATTER_SMEM_ALIAS
#endif

#ifndef WEAVE_SCATTER_WARPS
#  if defined(DG_TUNE_D7_WARPS)
#    define WEAVE_SCATTER_WARPS DG_TUNE_D7_WARPS
#  elif defined(DG_TUNE_D7_SCATTER_WARPS)
#    define WEAVE_SCATTER_WARPS DG_TUNE_D7_SCATTER_WARPS
#  else
#    define WEAVE_SCATTER_WARPS 0
#  endif
#endif
#ifndef DG_TUNE_D7_WARPS
#define DG_TUNE_D7_WARPS WEAVE_SCATTER_WARPS
#endif
#ifndef DG_TUNE_D7_SCATTER_WARPS
#define DG_TUNE_D7_SCATTER_WARPS WEAVE_SCATTER_WARPS
#endif
#if WEAVE_SCATTER_WARPS != 0 && WEAVE_SCATTER_WARPS != 4 && WEAVE_SCATTER_WARPS != 8
#error "WEAVE_SCATTER_WARPS must be 0 (automatic), 4 or 8"
#endif

#ifndef WEAVE_SCATTER_HANDOFF_WAIT
#  if defined(DG_TUNE_D7_HANDOFF_WAIT)
#    define WEAVE_SCATTER_HANDOFF_WAIT DG_TUNE_D7_HANDOFF_WAIT
#  else
#    define WEAVE_SCATTER_HANDOFF_WAIT 1
#  endif
#endif
#ifndef DG_TUNE_D7_HANDOFF_WAIT
#define DG_TUNE_D7_HANDOFF_WAIT WEAVE_SCATTER_HANDOFF_WAIT
#endif

#ifndef WEAVE_SHARED_L2_EARLY_BLOCKS
#  if defined(DG_SHARED_L2_EARLY_BLOCKS)
#    define WEAVE_SHARED_L2_EARLY_BLOCKS DG_SHARED_L2_EARLY_BLOCKS
#  else
#    define WEAVE_SHARED_L2_EARLY_BLOCKS 10u
#  endif
#endif
#ifndef DG_SHARED_L2_EARLY_BLOCKS
#define DG_SHARED_L2_EARLY_BLOCKS WEAVE_SHARED_L2_EARLY_BLOCKS
#endif

#ifndef WEAVE_ENABLE_MULTICAST
#define WEAVE_ENABLE_MULTICAST 1
#endif



#include <cute/arch/cluster_sm90.hpp>
#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

// ============================================================================
// Unified 7-Axis Macro Normalization (DG_TUNE_* <-> DG_ISOLATED_* / DG_D3_*)
// ============================================================================
#if defined(DG_TUNE_D1_G) && !defined(DG_ISOLATED_D1_G)
#define DG_ISOLATED_D1_G DG_TUNE_D1_G
#endif
#ifndef DG_ISOLATED_D1_G
#define DG_ISOLATED_D1_G 0
#endif
#ifndef DG_TUNE_D1_G
#define DG_TUNE_D1_G DG_ISOLATED_D1_G
#endif

#if defined(DG_TUNE_D3_SCHED_STAGES) && !defined(DG_D3_SCHED_STAGES)
#define DG_D3_SCHED_STAGES DG_TUNE_D3_SCHED_STAGES
#endif
#ifndef DG_D3_SCHED_STAGES
#define DG_D3_SCHED_STAGES 2u
#endif

#if defined(DG_TUNE_D3_EXPERT_STEP_MODE) && !defined(DG_D3_EXPERT_STEP_MODE)
#define DG_D3_EXPERT_STEP_MODE DG_TUNE_D3_EXPERT_STEP_MODE
#endif
#ifndef DG_D3_EXPERT_STEP_MODE
#define DG_D3_EXPERT_STEP_MODE 0
#endif

#if defined(DG_TUNE_D4_EPW) && !defined(DG_ISOLATED_D4_EPW)
#define DG_ISOLATED_D4_EPW DG_TUNE_D4_EPW
#endif
#ifndef DG_ISOLATED_D4_EPW
#define DG_ISOLATED_D4_EPW 0
#endif
#ifndef DG_TUNE_D4_EPW
#define DG_TUNE_D4_EPW DG_ISOLATED_D4_EPW
#endif

#if defined(DG_TUNE_D4_STATIC) && !defined(DG_ISOLATED_D4_STATIC)
#define DG_ISOLATED_D4_STATIC DG_TUNE_D4_STATIC
#endif
#ifndef DG_ISOLATED_D4_STATIC
#define DG_ISOLATED_D4_STATIC 0
#endif
#ifndef DG_TUNE_D4_STATIC
#define DG_TUNE_D4_STATIC DG_ISOLATED_D4_STATIC
#endif

#if defined(DG_TUNE_D4_READYQ) && !defined(DG_ISOLATED_D4_READYQ)
#define DG_ISOLATED_D4_READYQ DG_TUNE_D4_READYQ
#endif
#ifndef DG_ISOLATED_D4_READYQ
#define DG_ISOLATED_D4_READYQ 0
#endif

#if defined(DG_TUNE_D4_MODE) && !defined(DG_ISOLATED_D4_MODE)
#define DG_ISOLATED_D4_MODE DG_TUNE_D4_MODE
#endif
#ifndef DG_ISOLATED_D4_MODE
#define DG_ISOLATED_D4_MODE 0
#endif

#define DG_ISOLATED_D4_LUT_ACTIVE ((DG_ISOLATED_D4_EPW > 0) || (DG_ISOLATED_D4_STATIC > 0))

#if defined(DG_TUNE_D5_DEDUP) && !defined(DG_ISOLATED_D5_DEDUP)
#define DG_ISOLATED_D5_DEDUP DG_TUNE_D5_DEDUP
#endif
#ifndef DG_ISOLATED_D5_DEDUP
#define DG_ISOLATED_D5_DEDUP 0
#endif
#ifndef DG_TUNE_D5_DEDUP
#define DG_TUNE_D5_DEDUP DG_ISOLATED_D5_DEDUP
#endif

#if defined(DG_ISOLATED_D5_SCHED) && !defined(DG_TUNE_D5_SCHED)
#define DG_TUNE_D5_SCHED DG_ISOLATED_D5_SCHED
#endif
#ifndef DG_TUNE_D5_SCHED
#define DG_TUNE_D5_SCHED ((DG_ISOLATED_D5_DEDUP == 2) ? 1 : 0)
#endif
