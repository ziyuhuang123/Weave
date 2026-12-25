#pragma once
// =============================================================================
// Weave unified spatial / temporal / dataflow knobs.
//
// One ABI is shared by:
//   * NVIDIA B300 / B300 NVFP4: CUDA C++ (sm_100a / sm_103a)
//   * NVIDIA H20:                CUDA C++ (sm_90a)
//   * AMD MI308X:                HIP C++   (gfx942)
//
// Compile-time macros remain the fallback for reproducible ablations.  The
// runtime WeaveKnobs structure can override every policy field.  A selected
// r_mask packs the spatial schedule as:
//   bits [ 7: 0] N_c  (communication warps / waves per GPU)
//   bits [15: 8] N_e  (compute / epilogue warps or waves per GPU)
//   bits [23:16] number of role groups in one CTA/CU
//   bit  [31]    heterogeneous-SM/CU mixing is enabled
// =============================================================================

#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
// __forceinline__ is a built-in keyword under nvcc / clang-CUDA, but under HIP
// it is only a macro supplied by hip/hip_runtime.h.  megamoe_amd*.hip includes
// this scheduler header BEFORE any HIP runtime header, so the macro is not yet
// defined when clang -x hip parses it (gfx942 build failed with "unknown type
// name '__forceinline__'").  Provide a portable always-inline fallback that is
// semantically identical on both toolchains and leaves the CUDA path unchanged.
#if defined(__forceinline__)
#define WEAVE_FORCEINLINE __forceinline__
#else
#define WEAVE_FORCEINLINE __attribute__((always_inline)) inline
#endif
#define WEAVE_HOST_DEVICE __host__ __device__ WEAVE_FORCEINLINE
#define WEAVE_DEVICE __device__ WEAVE_FORCEINLINE
#else
#define WEAVE_HOST_DEVICE inline
#define WEAVE_DEVICE inline
#endif

#ifndef WEAVE_ABLATION_PRESET
#define WEAVE_ABLATION_PRESET 0
#endif
#if WEAVE_ABLATION_PRESET < 0 || WEAVE_ABLATION_PRESET > 3
#error "WEAVE_ABLATION_PRESET must be in [0, 3]"
#endif

// Public WEAVE_* names are primary. The archived WEAVE_KNOB_* spellings
// remain compile-time compatibility aliases only.
#ifndef WEAVE_ENABLE_COST_MODEL
#ifdef WEAVE_KNOB_ENABLE_RUNTIME_COST_MODEL
#define WEAVE_ENABLE_COST_MODEL WEAVE_KNOB_ENABLE_RUNTIME_COST_MODEL
#else
#define WEAVE_ENABLE_COST_MODEL ((WEAVE_ABLATION_PRESET == 0) ? 1u : 0u)
#endif
#endif
#ifndef WEAVE_KNOB_ENABLE_RUNTIME_COST_MODEL
#define WEAVE_KNOB_ENABLE_RUNTIME_COST_MODEL WEAVE_ENABLE_COST_MODEL
#endif
#ifndef WEAVE_COMM_UNITS
#ifdef WEAVE_KNOB_COMM_UNITS
#define WEAVE_COMM_UNITS WEAVE_KNOB_COMM_UNITS
#else
#define WEAVE_COMM_UNITS 4u
#endif
#endif
#ifndef WEAVE_KNOB_COMM_UNITS
#define WEAVE_KNOB_COMM_UNITS WEAVE_COMM_UNITS
#endif
#ifndef WEAVE_COMP_UNITS
#ifdef WEAVE_KNOB_COMP_UNITS
#define WEAVE_COMP_UNITS WEAVE_KNOB_COMP_UNITS
#else
#define WEAVE_COMP_UNITS 4u
#endif
#endif
#ifndef WEAVE_KNOB_COMP_UNITS
#define WEAVE_KNOB_COMP_UNITS WEAVE_COMP_UNITS
#endif
#ifndef WEAVE_DUALGROUP_MIN_TOKENS
#ifdef WEAVE_KNOB_DUALGROUP_MIN_TOKENS
#define WEAVE_DUALGROUP_MIN_TOKENS WEAVE_KNOB_DUALGROUP_MIN_TOKENS
#else
#define WEAVE_DUALGROUP_MIN_TOKENS 64u
#endif
#endif
#ifndef WEAVE_KNOB_DUALGROUP_MIN_TOKENS
#define WEAVE_KNOB_DUALGROUP_MIN_TOKENS WEAVE_DUALGROUP_MIN_TOKENS
#endif
#ifndef WEAVE_BM_TIER_MODE
#ifdef WEAVE_KNOB_BM_TIER_MODE
#define WEAVE_BM_TIER_MODE WEAVE_KNOB_BM_TIER_MODE
#else
#define WEAVE_BM_TIER_MODE 2u
#endif
#endif
#ifndef WEAVE_KNOB_BM_TIER_MODE
#define WEAVE_KNOB_BM_TIER_MODE WEAVE_BM_TIER_MODE
#endif
#ifndef WEAVE_BN1
#ifdef WEAVE_KNOB_BN1
#define WEAVE_BN1 WEAVE_KNOB_BN1
#else
#define WEAVE_BN1 128u
#endif
#endif
#ifndef WEAVE_KNOB_BN1
#define WEAVE_KNOB_BN1 WEAVE_BN1
#endif
#ifndef WEAVE_BN2_MODE
#ifdef WEAVE_KNOB_BN2_MODE
#define WEAVE_BN2_MODE WEAVE_KNOB_BN2_MODE
#else
#define WEAVE_BN2_MODE 0u
#endif
#endif
#ifndef WEAVE_KNOB_BN2_MODE
#define WEAVE_KNOB_BN2_MODE WEAVE_BN2_MODE
#endif
#ifndef WEAVE_BK
#ifdef WEAVE_KNOB_BK
#define WEAVE_BK WEAVE_KNOB_BK
#else
#define WEAVE_BK 128u
#endif
#endif
#ifndef WEAVE_KNOB_BK
#define WEAVE_KNOB_BK WEAVE_BK
#endif
#ifndef WEAVE_S2_NGROUP_MODE
#ifdef WEAVE_KNOB_S2_NGROUP_MODE
#define WEAVE_S2_NGROUP_MODE WEAVE_KNOB_S2_NGROUP_MODE
#else
#define WEAVE_S2_NGROUP_MODE 0u
#endif
#endif
#ifndef WEAVE_KNOB_S2_NGROUP_MODE
#define WEAVE_KNOB_S2_NGROUP_MODE WEAVE_S2_NGROUP_MODE
#endif
#ifndef WEAVE_HETERO_SM_MASK
#ifdef WEAVE_KNOB_HETERO_SM_MASK
#define WEAVE_HETERO_SM_MASK WEAVE_KNOB_HETERO_SM_MASK
#else
#define WEAVE_HETERO_SM_MASK 0u
#endif
#endif
#ifndef WEAVE_KNOB_HETERO_SM_MASK
#define WEAVE_KNOB_HETERO_SM_MASK WEAVE_HETERO_SM_MASK
#endif
#ifndef WEAVE_OVERLAP_PIPELINE
#ifdef WEAVE_KNOB_OVERLAP_PIPELINE
#define WEAVE_OVERLAP_PIPELINE WEAVE_KNOB_OVERLAP_PIPELINE
#else
#define WEAVE_OVERLAP_PIPELINE ((WEAVE_ABLATION_PRESET >= 2) ? 0u : 1u)
#endif
#endif
#ifndef WEAVE_KNOB_OVERLAP_PIPELINE
#define WEAVE_KNOB_OVERLAP_PIPELINE WEAVE_OVERLAP_PIPELINE
#endif
#ifndef WEAVE_SCATTER_MODE
#ifdef WEAVE_KNOB_SCATTER_MODE
#define WEAVE_SCATTER_MODE WEAVE_KNOB_SCATTER_MODE
#else
#define WEAVE_SCATTER_MODE 1u
#endif
#endif
#ifndef WEAVE_KNOB_SCATTER_MODE
#define WEAVE_KNOB_SCATTER_MODE WEAVE_SCATTER_MODE
#endif
#ifndef WEAVE_GEMM_STAGES
#ifdef WEAVE_KNOB_GEMM_STAGES
#define WEAVE_GEMM_STAGES WEAVE_KNOB_GEMM_STAGES
#else
#define WEAVE_GEMM_STAGES 2u
#endif
#endif
#ifndef WEAVE_KNOB_GEMM_STAGES
#define WEAVE_KNOB_GEMM_STAGES WEAVE_GEMM_STAGES
#endif
#ifndef WEAVE_ALL_WAVE_COMBINE
#ifdef WEAVE_KNOB_ALL_WAVE_COMBINE
#define WEAVE_ALL_WAVE_COMBINE WEAVE_KNOB_ALL_WAVE_COMBINE
#else
#define WEAVE_ALL_WAVE_COMBINE ((WEAVE_ABLATION_PRESET >= 2) ? 0u : 1u)
#endif
#endif
#ifndef WEAVE_KNOB_ALL_WAVE_COMBINE
#define WEAVE_KNOB_ALL_WAVE_COMBINE WEAVE_ALL_WAVE_COMBINE
#endif
#ifndef WEAVE_SPIN_BEFORE_SLEEP
#ifdef WEAVE_KNOB_SPIN_BEFORE_SLEEP
#define WEAVE_SPIN_BEFORE_SLEEP WEAVE_KNOB_SPIN_BEFORE_SLEEP
#else
#define WEAVE_SPIN_BEFORE_SLEEP 256u
#endif
#endif
#ifndef WEAVE_KNOB_SPIN_BEFORE_SLEEP
#define WEAVE_KNOB_SPIN_BEFORE_SLEEP WEAVE_SPIN_BEFORE_SLEEP
#endif
#ifndef WEAVE_SELECTIVE_DEDUP
#ifdef WEAVE_KNOB_SELECTIVE_DEDUP
#define WEAVE_SELECTIVE_DEDUP WEAVE_KNOB_SELECTIVE_DEDUP
#else
#define WEAVE_SELECTIVE_DEDUP ((WEAVE_ABLATION_PRESET >= 3) ? 0u : 1u)
#endif
#endif
#ifndef WEAVE_KNOB_SELECTIVE_DEDUP
#define WEAVE_KNOB_SELECTIVE_DEDUP WEAVE_SELECTIVE_DEDUP
#endif
#ifndef WEAVE_REGISTER_DIRECT_COMM
#ifdef WEAVE_KNOB_REGISTER_DIRECT_COMM
#define WEAVE_REGISTER_DIRECT_COMM WEAVE_KNOB_REGISTER_DIRECT_COMM
#else
#define WEAVE_REGISTER_DIRECT_COMM 1u
#endif
#endif
#ifndef WEAVE_KNOB_REGISTER_DIRECT_COMM
#define WEAVE_KNOB_REGISTER_DIRECT_COMM WEAVE_REGISTER_DIRECT_COMM
#endif
#ifndef WEAVE_PARALLEL_ROUTE_PLAN
#ifdef WEAVE_KNOB_PARALLEL_ROUTE_PLAN
#define WEAVE_PARALLEL_ROUTE_PLAN WEAVE_KNOB_PARALLEL_ROUTE_PLAN
#else
#define WEAVE_PARALLEL_ROUTE_PLAN 1u
#endif
#endif
#ifndef WEAVE_KNOB_PARALLEL_ROUTE_PLAN
#define WEAVE_KNOB_PARALLEL_ROUTE_PLAN WEAVE_PARALLEL_ROUTE_PLAN
#endif
#ifndef WEAVE_LOCAL_FIRST_ORDER
#ifdef WEAVE_KNOB_LOCAL_FIRST_ORDER
#define WEAVE_LOCAL_FIRST_ORDER WEAVE_KNOB_LOCAL_FIRST_ORDER
#else
#define WEAVE_LOCAL_FIRST_ORDER 1u
#endif
#endif
#ifndef WEAVE_KNOB_LOCAL_FIRST_ORDER
#define WEAVE_KNOB_LOCAL_FIRST_ORDER WEAVE_LOCAL_FIRST_ORDER
#endif
#ifndef WEAVE_FUSED_SWIGLU_REQUANT
#ifdef WEAVE_KNOB_FUSED_SWIGLU_REQUANT
#define WEAVE_FUSED_SWIGLU_REQUANT WEAVE_KNOB_FUSED_SWIGLU_REQUANT
#else
#define WEAVE_FUSED_SWIGLU_REQUANT 1u
#endif
#endif
#ifndef WEAVE_KNOB_FUSED_SWIGLU_REQUANT
#define WEAVE_KNOB_FUSED_SWIGLU_REQUANT WEAVE_FUSED_SWIGLU_REQUANT
#endif
#ifndef WEAVE_TAIL_FINE_GRAINED
#ifdef WEAVE_KNOB_TAIL_FINE_GRAINED
#define WEAVE_TAIL_FINE_GRAINED WEAVE_KNOB_TAIL_FINE_GRAINED
#else
#define WEAVE_TAIL_FINE_GRAINED ((WEAVE_ABLATION_PRESET >= 2) ? 0u : 1u)
#endif
#endif
#ifndef WEAVE_KNOB_TAIL_FINE_GRAINED
#define WEAVE_KNOB_TAIL_FINE_GRAINED WEAVE_TAIL_FINE_GRAINED
#endif
#ifndef WEAVE_V_HEAD
#ifdef WEAVE_KNOB_V_HEAD
#define WEAVE_V_HEAD WEAVE_KNOB_V_HEAD
#else
#define WEAVE_V_HEAD 0xffffffffu
#endif
#endif
#ifndef WEAVE_KNOB_V_HEAD
#define WEAVE_KNOB_V_HEAD WEAVE_V_HEAD
#endif
#ifndef WEAVE_PRECISION_MODE
#ifdef WEAVE_KNOB_PRECISION_MODE
#define WEAVE_PRECISION_MODE WEAVE_KNOB_PRECISION_MODE
#else
#define WEAVE_PRECISION_MODE 0u
#endif
#endif
#ifndef WEAVE_KNOB_PRECISION_MODE
#define WEAVE_KNOB_PRECISION_MODE WEAVE_PRECISION_MODE
#endif
#if WEAVE_PRECISION_MODE > 3
#error "WEAVE_PRECISION_MODE must be in [0, 3]"
#endif

// =============================================================================
// Verified architectural knob space (Spatial / Temporal / Implementation).
//
// These macros are the compile-time defaults carried into JIT configuration.
// Host dispatchers override them per launch through WeaveKnobs and the
// per-backend JIT define blocks.
//
// The public tunable surface is 15 knobs (Spatial 5, Temporal 3,
// Implementation 7) and is documented in weave_moe/mega/knobs.py.  Six
// former knobs are retired from that surface but stay as INTERNAL compile-time
// macros whose `#ifndef` fallback below is 0, so every kernel keeps compiling
// when the host does not emit them:
//   WEAVE_REDUCE_WARPS, WEAVE_COMBINE_SYNC_CHUNK, WEAVE_REG_BALANCE,
//   WEAVE_LOCAL_SCATTER_DEDUP, WEAVE_SM0_STREAM_SCHED   -> defaulted in this file
//   WEAVE_READY_QUEUE                                   -> NOT defaulted here
// WEAVE_READY_QUEUE has no `#ifndef` in this header on purpose.  Its fallback
// lives at the use sites, in the alias chain that derives it from
// DG_TUNE_D4_READYQ / DG_ISOLATED_D4_READYQ and otherwise defines it as 0:
//   scheduler/mega_moe.cuh (before the weave_policy_runtime.cuh include that
//   pulls this header in).
// A plain default in this header would be seen first by translation units that
// include it before those chains and would silently turn a
// `-DDG_TUNE_D4_READYQ=1` request into 0.
// Three public knobs have renamed host spellings: WEAVE_ADAPT_BM,
// WEAVE_BLOCK_M_L1 and WEAVE_BLOCK_M_L2 remain the device-side macro names and
// the legacy environment aliases of WEAVE_ADAPT_GEMM_CONFIG, WEAVE_GEMM1_CONFIG
// and WEAVE_GEMM2_CONFIG.
// =============================================================================

// --- Spatial ---------------------------------------------------------------
// 0 = auto (4 warps on SM103/H20, 4 on MI308X); 4 or 8 = fixed dispatch warps.
#ifndef WEAVE_DISPATCH_WARPS
#define WEAVE_DISPATCH_WARPS 0u
#endif
#if WEAVE_DISPATCH_WARPS != 0 && WEAVE_DISPATCH_WARPS != 4 && WEAVE_DISPATCH_WARPS != 8
#error "WEAVE_DISPATCH_WARPS must be 0 (auto), 4 or 8"
#endif
// 0 = every SM/CU participates in scatter; K = only K SMs/CUs drain the queue.
#ifndef WEAVE_SCATTER_ACTIVE_SMS
#define WEAVE_SCATTER_ACTIVE_SMS 0u
#endif
// 0 = auto; 1 = single domain; 2 = dual-die SM103; 4 = XCD MI308X.
#ifndef WEAVE_LOCALITY_DOMAINS
#define WEAVE_LOCALITY_DOMAINS 0u
#endif

// Strict binary scatter ownership (never mixed):
//   0 = epilogue_only: epilogue warps issue the remote FC2 stores directly;
//   1 = comm_only:     epilogue warps only stage locally and publish
//                      descriptors; communication warps own every remote store.
#ifndef WEAVE_SCATTER_OWNER
#define WEAVE_SCATTER_OWNER 0u
#endif
#if WEAVE_SCATTER_OWNER > 1
#error "WEAVE_SCATTER_OWNER must be 0 (epilogue_only) or 1 (comm_only)"
#endif

// --- Temporal --------------------------------------------------------------
// 0 = default L1-first order; 1 = 64-bit XOR L2KBlockDependency bitmask with a
// tight 1 L2 <-> 1 L1 alternating wave schedule.
#ifndef WEAVE_L2_KBLOCK_DEP
#define WEAVE_L2_KBLOCK_DEP 0u
#endif
// 0 = auto ring capacity from get_num_max_live_pool_blocks; N = forced ring
// block count (validated against the workspace capacity).
#ifndef WEAVE_RING_BLOCKS
#define WEAVE_RING_BLOCKS 0u
#endif
// 0 = global barrier before combine; 1 = barrier-free per-token cnt==topk
// tail-interleaved early reduce.
#ifndef WEAVE_EARLY_STREAM_REDUCE
#define WEAVE_EARLY_STREAM_REDUCE 0u
#endif
// Integer permille encoding of the TMEM epilogue pipeline depth:
//   0 = auto (2.0 at BM<=240 with one prefetch stage; 1.75 at BM=256),
//   100 = 1.0 single stage, 175 = 1.75 overlapping, 200 = 2.0 two stages.
#ifndef WEAVE_TMEM_PIPELINE_MODE
#define WEAVE_TMEM_PIPELINE_MODE 0u
#endif
// 0 = pull the opening head budget as one prefix; N = tokens per head-pull
// chunk, interleaving dispatch and the first GEMM waves.
#ifndef WEAVE_HEAD_PULL_CHUNK
#define WEAVE_HEAD_PULL_CHUNK 0u
#endif
