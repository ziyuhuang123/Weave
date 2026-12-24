#pragma once

// 1 = enable 2-die (locality-domain) task partitioning + cross-domain stealing.
// Host-generated JIT sources define this explicitly; other users default to off.
#ifndef WEAVE_LOCALITY_DOMAINS
#define WEAVE_LOCALITY_DOMAINS 0
#endif

// 1 = 64-bit XOR L2KBlockDependency order with a tight 1 L2 <-> 1 L1
// alternating wave schedule; 0 = the default L1-first order.
#ifndef WEAVE_L2_KBLOCK_DEP
#define WEAVE_L2_KBLOCK_DEP 0
#endif

// Number of L2 tasks scheduled per L1 task in interleaved scheduling (1..4).
#ifndef WEAVE_SCHED_L2_RATIO
#define WEAVE_SCHED_L2_RATIO 1
#endif

// ============================================================================
// Public B300 compile-time knobs. WEAVE_* is the primary spelling; archived
// DG_* names are accepted only as source-level compatibility aliases.
// ============================================================================
#ifndef WEAVE_READY_GROUP_SIZE
#  if defined(DG_TUNE_D1_G)
#    define WEAVE_READY_GROUP_SIZE DG_TUNE_D1_G
#  elif defined(DG_ISOLATED_D1_G)
#    define WEAVE_READY_GROUP_SIZE DG_ISOLATED_D1_G
#  else
#    define WEAVE_READY_GROUP_SIZE 0
#  endif
#endif
#ifndef DG_TUNE_D1_G
#define DG_TUNE_D1_G WEAVE_READY_GROUP_SIZE
#endif
#ifndef DG_ISOLATED_D1_G
#define DG_ISOLATED_D1_G WEAVE_READY_GROUP_SIZE
#endif

#ifndef WEAVE_WARP_SPLIT_MODE
#  if defined(DG_TUNE_D2_MODE)
#    define WEAVE_WARP_SPLIT_MODE DG_TUNE_D2_MODE
#  elif defined(DG_ISOLATED_D2_MODE)
#    define WEAVE_WARP_SPLIT_MODE DG_ISOLATED_D2_MODE
#  else
#    define WEAVE_WARP_SPLIT_MODE 0
#  endif
#endif
#ifndef DG_TUNE_D2_MODE
#define DG_TUNE_D2_MODE WEAVE_WARP_SPLIT_MODE
#endif
#ifndef DG_ISOLATED_D2_MODE
#define DG_ISOLATED_D2_MODE WEAVE_WARP_SPLIT_MODE
#endif

#ifndef WEAVE_REG_PULL_BYTES
#  if defined(DG_TUNE_D2_REG_PULL_BYTES)
#    define WEAVE_REG_PULL_BYTES DG_TUNE_D2_REG_PULL_BYTES
#  elif defined(DG_ISOLATED_D2_REG_PULL_BYTES)
#    define WEAVE_REG_PULL_BYTES DG_ISOLATED_D2_REG_PULL_BYTES
#  else
#    define WEAVE_REG_PULL_BYTES 0u
#  endif
#endif
#ifndef DG_TUNE_D2_REG_PULL_BYTES
#define DG_TUNE_D2_REG_PULL_BYTES WEAVE_REG_PULL_BYTES
#endif
#ifndef DG_ISOLATED_D2_REG_PULL_BYTES
#define DG_ISOLATED_D2_REG_PULL_BYTES WEAVE_REG_PULL_BYTES
#endif
#if WEAVE_REG_PULL_BYTES != 0 && WEAVE_REG_PULL_BYTES != 1024 && \
    WEAVE_REG_PULL_BYTES != 2048 && WEAVE_REG_PULL_BYTES != 4096
#error "WEAVE_REG_PULL_BYTES must be 0 (TMA SMEM staging), 1024, 2048 or 4096"
#endif

#ifndef WEAVE_HETERO_SM_LIMIT
#  if defined(DG_ISOLATED_D2_D8_SM_LIMIT)
#    define WEAVE_HETERO_SM_LIMIT DG_ISOLATED_D2_D8_SM_LIMIT
#  else
#    define WEAVE_HETERO_SM_LIMIT 74u
#  endif
#endif
#ifndef DG_ISOLATED_D2_D8_SM_LIMIT
#define DG_ISOLATED_D2_D8_SM_LIMIT WEAVE_HETERO_SM_LIMIT
#endif

#ifndef WEAVE_DISP_REGS
#  if defined(DG_ISOLATED_D2_DISP_REGS)
#    define WEAVE_DISP_REGS DG_ISOLATED_D2_DISP_REGS
#  else
#    define WEAVE_DISP_REGS 0u
#  endif
#endif
#ifndef DG_ISOLATED_D2_DISP_REGS
#define DG_ISOLATED_D2_DISP_REGS WEAVE_DISP_REGS
#endif

#ifndef WEAVE_EPI_REGS
#  if defined(DG_ISOLATED_D2_EPI_REGS)
#    define WEAVE_EPI_REGS DG_ISOLATED_D2_EPI_REGS
#  else
#    define WEAVE_EPI_REGS 0u
#  endif
#endif
#ifndef DG_ISOLATED_D2_EPI_REGS
#define DG_ISOLATED_D2_EPI_REGS WEAVE_EPI_REGS
#endif

#ifndef WEAVE_BLOCK_M
#  if defined(DG_TUNE_D3_BM)
#    define WEAVE_BLOCK_M DG_TUNE_D3_BM
#  elif defined(DG_D3_BM)
#    define WEAVE_BLOCK_M DG_D3_BM
#  else
#    define WEAVE_BLOCK_M 0
#  endif
#endif
#ifndef DG_TUNE_D3_BM
#define DG_TUNE_D3_BM WEAVE_BLOCK_M
#endif
#ifndef DG_D3_BM
#define DG_D3_BM WEAVE_BLOCK_M
#endif

#ifndef WEAVE_BLOCK_N
#  if defined(DG_TUNE_D3_BN)
#    define WEAVE_BLOCK_N DG_TUNE_D3_BN
#  elif defined(DG_D3_BN)
#    define WEAVE_BLOCK_N DG_D3_BN
#  else
#    define WEAVE_BLOCK_N 0
#  endif
#endif
#ifndef DG_TUNE_D3_BN
#define DG_TUNE_D3_BN WEAVE_BLOCK_N
#endif
#ifndef DG_D3_BN
#define DG_D3_BN WEAVE_BLOCK_N
#endif

#ifndef WEAVE_BLOCK_K
#  if defined(DG_TUNE_D3_BK)
#    define WEAVE_BLOCK_K DG_TUNE_D3_BK
#  elif defined(DG_D3_BK)
#    define WEAVE_BLOCK_K DG_D3_BK
#  else
#    define WEAVE_BLOCK_K 0
#  endif
#endif
#ifndef DG_TUNE_D3_BK
#define DG_TUNE_D3_BK WEAVE_BLOCK_K
#endif
#ifndef DG_D3_BK
#define DG_D3_BK WEAVE_BLOCK_K
#endif

#ifndef WEAVE_STORE_BLOCK_M
#  if defined(DG_TUNE_D3_STORE_M)
#    define WEAVE_STORE_BLOCK_M DG_TUNE_D3_STORE_M
#  elif defined(DG_D3_STORE_M)
#    define WEAVE_STORE_BLOCK_M DG_D3_STORE_M
#  else
#    define WEAVE_STORE_BLOCK_M 0
#  endif
#endif
#ifndef DG_TUNE_D3_STORE_M
#define DG_TUNE_D3_STORE_M WEAVE_STORE_BLOCK_M
#endif
#ifndef DG_D3_STORE_M
#define DG_D3_STORE_M WEAVE_STORE_BLOCK_M
#endif

#ifndef WEAVE_DYN_EPILOGUE
#  if defined(DG_TUNE_D3_DYN_EPI)
#    define WEAVE_DYN_EPILOGUE DG_TUNE_D3_DYN_EPI
#  elif defined(DG_D3_DYN_EPI)
#    define WEAVE_DYN_EPILOGUE DG_D3_DYN_EPI
#  else
#    define WEAVE_DYN_EPILOGUE 0
#  endif
#endif
#ifndef DG_TUNE_D3_DYN_EPI
#define DG_TUNE_D3_DYN_EPI WEAVE_DYN_EPILOGUE
#endif
#ifndef DG_D3_DYN_EPI
#define DG_D3_DYN_EPI WEAVE_DYN_EPILOGUE
#endif

#ifndef WEAVE_DYN_TMA_A
#  if defined(DG_TUNE_D3_DYN_TMA_A)
#    define WEAVE_DYN_TMA_A DG_TUNE_D3_DYN_TMA_A
#  elif defined(DG_D3_DYN_TMA_A)
#    define WEAVE_DYN_TMA_A DG_D3_DYN_TMA_A
#  else
#    define WEAVE_DYN_TMA_A 0
#  endif
#endif
#ifndef DG_TUNE_D3_DYN_TMA_A
#define DG_TUNE_D3_DYN_TMA_A WEAVE_DYN_TMA_A
#endif
#ifndef DG_D3_DYN_TMA_A
#define DG_D3_DYN_TMA_A WEAVE_DYN_TMA_A
#endif

#ifndef WEAVE_OVERLAP_EXPERT_SMEM
#  if defined(DG_TUNE_D3_OVERLAP_SMEM)
#    define WEAVE_OVERLAP_EXPERT_SMEM DG_TUNE_D3_OVERLAP_SMEM
#  elif defined(DG_D3_OVERLAP_EXPERT_SMEM)
#    define WEAVE_OVERLAP_EXPERT_SMEM DG_D3_OVERLAP_EXPERT_SMEM
#  else
#    define WEAVE_OVERLAP_EXPERT_SMEM 0
#  endif
#endif
#ifndef DG_TUNE_D3_OVERLAP_SMEM
#define DG_TUNE_D3_OVERLAP_SMEM WEAVE_OVERLAP_EXPERT_SMEM
#endif
#ifndef DG_D3_OVERLAP_EXPERT_SMEM
#define DG_D3_OVERLAP_EXPERT_SMEM WEAVE_OVERLAP_EXPERT_SMEM
#endif

#ifndef WEAVE_EXPERT_STEP_MODE
#  if defined(DG_TUNE_D3_EXPERT_STEP_MODE)
#    define WEAVE_EXPERT_STEP_MODE DG_TUNE_D3_EXPERT_STEP_MODE
#  elif defined(DG_D3_EXPERT_STEP_MODE)
#    define WEAVE_EXPERT_STEP_MODE DG_D3_EXPERT_STEP_MODE
#  else
#    define WEAVE_EXPERT_STEP_MODE 0
#  endif
#endif
#ifndef DG_TUNE_D3_EXPERT_STEP_MODE
#define DG_TUNE_D3_EXPERT_STEP_MODE WEAVE_EXPERT_STEP_MODE
#endif
#ifndef DG_D3_EXPERT_STEP_MODE
#define DG_D3_EXPERT_STEP_MODE WEAVE_EXPERT_STEP_MODE
#endif

// Per-phase GEMM tile heights (0 = the compiled BLOCK_M envelope).
#ifndef WEAVE_BLOCK_M_L1
#define WEAVE_BLOCK_M_L1 0
#endif
#ifndef WEAVE_BLOCK_M_L2
#define WEAVE_BLOCK_M_L2 0
#endif

#ifndef WEAVE_ACCUM_STAGES
#  if defined(DG_D3_ACCUM_STAGES)
#    define WEAVE_ACCUM_STAGES DG_D3_ACCUM_STAGES
#  else
#    define WEAVE_ACCUM_STAGES 2u
#  endif
#endif
#ifndef DG_D3_ACCUM_STAGES
#define DG_D3_ACCUM_STAGES WEAVE_ACCUM_STAGES
#endif

#ifndef WEAVE_TMA_STORE_STAGES
#  if defined(DG_D3_TMA_STORE_STAGES)
#    define WEAVE_TMA_STORE_STAGES DG_D3_TMA_STORE_STAGES
#  else
#    define WEAVE_TMA_STORE_STAGES 2u
#  endif
#endif
#ifndef DG_D3_TMA_STORE_STAGES
#define DG_D3_TMA_STORE_STAGES WEAVE_TMA_STORE_STAGES
#endif

#ifndef WEAVE_SCHED_STAGES
#  if defined(DG_TUNE_D3_SCHED_STAGES)
#    define WEAVE_SCHED_STAGES DG_TUNE_D3_SCHED_STAGES
#  elif defined(DG_D3_SCHED_STAGES)
#    define WEAVE_SCHED_STAGES DG_D3_SCHED_STAGES
#  else
#    define WEAVE_SCHED_STAGES 2u
#  endif
#endif
#ifndef DG_TUNE_D3_SCHED_STAGES
#define DG_TUNE_D3_SCHED_STAGES WEAVE_SCHED_STAGES
#endif
#ifndef DG_D3_SCHED_STAGES
#define DG_D3_SCHED_STAGES WEAVE_SCHED_STAGES
#endif

#ifndef WEAVE_EXPERTS_PER_WAVE
#  if defined(DG_TUNE_D4_EPW)
#    define WEAVE_EXPERTS_PER_WAVE DG_TUNE_D4_EPW
#  elif defined(DG_ISOLATED_D4_EPW)
#    define WEAVE_EXPERTS_PER_WAVE DG_ISOLATED_D4_EPW
#  else
#    define WEAVE_EXPERTS_PER_WAVE 0
#  endif
#endif
#ifndef DG_TUNE_D4_EPW
#define DG_TUNE_D4_EPW WEAVE_EXPERTS_PER_WAVE
#endif
#ifndef DG_ISOLATED_D4_EPW
#define DG_ISOLATED_D4_EPW WEAVE_EXPERTS_PER_WAVE
#endif

#ifndef WEAVE_STATIC_EXPERT_ORDER
#  if defined(DG_TUNE_D4_STATIC)
#    define WEAVE_STATIC_EXPERT_ORDER DG_TUNE_D4_STATIC
#  elif defined(DG_ISOLATED_D4_STATIC)
#    define WEAVE_STATIC_EXPERT_ORDER DG_ISOLATED_D4_STATIC
#  else
#    define WEAVE_STATIC_EXPERT_ORDER 0
#  endif
#endif
#ifndef DG_TUNE_D4_STATIC
#define DG_TUNE_D4_STATIC WEAVE_STATIC_EXPERT_ORDER
#endif
#ifndef DG_ISOLATED_D4_STATIC
#define DG_ISOLATED_D4_STATIC WEAVE_STATIC_EXPERT_ORDER
#endif
