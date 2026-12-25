#if !V44_COMBINE || !V45_TAIL || !V45_META || !V45_STAGE || (V45_PULL != 2)
#error "V46_SP requires V44_COMBINE=1 V45_TAIL=1 V45_META=1 V45_STAGE=1 V45_PULL=2"
#endif
#include "dual_cta_util.hpp"  // bounded-claim helpers; v46_claim_lt is the per-thread form of v43_claim_bounded

// ---- official-knob driven role layout (see weave_ep16_knobs.hpp) ---------------------------------------
// ---- DUAL_CTA hardware-s_barrier 8-wave arm ---------------------------------------------------------------
// WEAVE_CU_WAVE_SPLIT=1 selects the pure 0-8 compute configuration explicitly; the official 0=auto
// value selects the SAME layout at compile time whenever fixed BM=128/128 stage tiles make the
// hardware contract hold (WEAVE_AUTO_PURE08).  When that layout is paired with those fixed tiles the
// kernel automatically routes every pure 8/0 compute CTA through ONE unified 8-wave group whose
// GEMM1/GEMM2 bodies synchronise with hardware s_barrier (dual_cta_gemm_8wave.hpp for BM=128,
// dual_cta_gemm_bm64_8wave.hpp for BM=64).  DUAL_CTA_HR1_8W remains an
// internal assertion for build scripts that want an explicit compatibility check; it is not required
// to select the hardware path.
#ifndef DUAL_CTA_HR1_8W
#define DUAL_CTA_HR1_8W 0
#endif
#if DUAL_CTA_PATHB
#define DUAL_CTA_HW_SPLIT_OK 1
#define DUAL_CTA_HW_BM_OK 1
#define DUAL_CTA_8W_ACTIVE 1
#define DUAL_CTA_BM64_8W_ACTIVE 1
#else
#define DUAL_CTA_HW_SPLIT_OK (((WEAVE_CU_WAVE_SPLIT) == 1) || (((WEAVE_CU_WAVE_SPLIT) == 0) && WEAVE_AUTO_PURE08))
#define DUAL_CTA_HW_BM_OK (!(WEAVE_ADAPT_BM) && (((WEAVE_BLOCK_M_L1) == 128 && (WEAVE_BLOCK_M_L2) == 128) || \
                                          ((WEAVE_BLOCK_M_L1) == 64 && (WEAVE_BLOCK_M_L2) == 64)))
#define DUAL_CTA_BM64_8W_ACTIVE (DUAL_CTA_8W_ACTIVE && (WEAVE_BLOCK_M_L1) == 64 && (WEAVE_BLOCK_M_L2) == 64)
#if DUAL_CTA_HR1_8W
#if !DUAL_CTA_HW_SPLIT_OK
#error "DUAL_CTA_HR1_8W requires WEAVE_CU_WAVE_SPLIT=1 (pure 8/0 compute CTAs)"
#endif
#if !DUAL_CTA_HW_BM_OK
#error "DUAL_CTA_HR1_8W requires fixed WEAVE_BLOCK_M_L1/WEAVE_BLOCK_M_L2 in {64,128} with equal stage tiles and WEAVE_ADAPT_BM=0"
#endif
#endif
#define DUAL_CTA_8W_ACTIVE (DUAL_CTA_HW_SPLIT_OK && DUAL_CTA_HW_BM_OK)
#endif

#ifndef V46_N08
#define V46_N08 (WEAVE_LAYOUT_N08)
#endif
#ifndef V46_N44
#define V46_N44 (WEAVE_LAYOUT_N44)
#endif
#define V46_N80 (80u - (V46_N08) - (V46_N44))
#define V46_WCOMM (8u * (V46_N08) + 4u * (V46_N44))
#ifndef V46_NRP
#define V46_NRP (WEAVE_LAYOUT_NRP)
#endif
#define V46_CW_POOL (WEAVE_LAYOUT_CW_POOL)
#ifndef V46_NR_PCT
#define V46_NR_PCT 25u
#endif
#define V46_NNR (WEAVE_LAYOUT_NNR)
#define V46_NPULL (WEAVE_LAYOUT_NPULL)
#ifndef V46_P0PCT
#define V46_P0PCT (WEAVE_V_HEAD)   // official WEAVE_V_HEAD: q0 local-head split
#endif
#ifndef V46_P1PCT
#define V46_P1PCT 50u
#endif
#ifndef GEMM1X4_DYN_BM
#define GEMM1X4_DYN_BM (WEAVE_ADAPT_BM)   // official WEAVE_ADAPT_BM: no hidden fixed-BM override
#endif
#ifndef GEMM1X4_BM48
#define GEMM1X4_BM48 0
#endif
#ifndef V55_COALESCE_SCHED
#define V55_COALESCE_SCHED 0
#endif
#ifndef V55_N1G
#define V55_N1G 2u
#endif
#ifndef V55_N2G
#define V55_N2G 8u
#endif
#ifndef V55_SWIZZLE
#define V55_SWIZZLE 0
#endif
#ifndef V55_NOSPEC_G2
#define V55_NOSPEC_G2 0
#endif

// DUAL_CTA Iron Rule 2 -- STRICT comm_only Scatter ownership.
// Compute/epilogue waves (W00..W03 of every pure-compute CTA) never issue a remote or local
// Scatter store.  They publish completed rows only through bucket_done and from there the
// Communication waves (W04..W07 on the 0/8 CTAs) own every Scatter copy.  The two dedup knobs
// remain live in the communication copy path (v45_bucket_data_fast): WEAVE_LOCAL_SCATTER_DEDUP
// selects the nexp==1 fast copy and WEAVE_DEDUP_MODE selects whether that fast copy is local-only.
// S1F direct completion is deliberately disabled here: its direct store and its completion
// publication are two halves of the same ownership transfer and must be disabled together.
#define DUAL_CTA_S1F_LOCAL_EN 0
#define DUAL_CTA_S1F_XNODE_EN 0
#define DUAL_CTA_S1F_EN 0
// Iron Rule 1/3/4 internal protocol words.  These live in reserved plan_flags space and do not
// change the public 21-knob surface or any runtime ABI.
#define DUAL_CTA_HEAD_RCNT   353u   // remote-head pull completions (all 8 compute waves)
#define DUAL_CTA_HEAD_READY  354u   // remote-head payload fully staged
#define DUAL_CTA_TAIL_START  355u   // diagnostic: first combine worker entry
#define DUAL_CTA_TAIL_END    356u   // diagnostic: last combine worker exit
#define V55_G1CX 416u  // [4][4] per-XCC GEMM1 claim cursors (free pf 416..447 when the v54 levers are off)
#ifndef V46_N2G
#define V46_N2G 4u
#endif
static_assert((V46_N08) + (V46_N44) <= 80u, "V46: N08 + N44 must be <= 80");
static_assert((V46_WCOMM) >= 16u, "V46: W_comm = 8*N08 + 4*N44 must be >= 16");
static_assert((V46_WCOMM) >= (V46_CW_POOL) + 2u, "V46: need >= 1 NR wave and >= 1 pull wave");
static_assert((V46_NPULL) >= 1u, "V46: NPULL >= 1");
static_assert((V46_P0PCT) <= 100u, "V46_P0PCT in 0..100");
static_assert((V46_P1PCT) <= 100u, "V46_P1PCT in 0..100");
#if DUAL_CTA_PATHB
// Path B (160x256, 2 CTAs/CU = 80 CUs): unified 3-CU-mode & spatial-knob layout.
// WEAVE_CU_WAVE_SPLIT: 0(auto)/2(4-4) -> 16 comm CTAs (CUs 0..15 run 4 comm + 4 compute);
//                      1(0-8)         ->  4 comm CTAs (76 pure 0-8 compute CUs + hybrid);
//                      3(8-0)         ->  8 comm CTAs on 4 dedicated 8-comm CUs (0..3 & 80..83), 76 pure 0-8 compute CUs.
#define DUAL_CTA_PB_NCOMM_BASE (((WEAVE_CU_WAVE_SPLIT) == 1) ? 4u : (((WEAVE_CU_WAVE_SPLIT) == 3) ? 8u : 16u))
#define DUAL_CTA_PB_NRP (((DUAL_CTA_PB_NCOMM_BASE) <= 4u) ? 1u : 2u)
#define DUAL_CTA_PB_NNR_RAW (((WEAVE_REDUCE_WARPS) == 0) ? 0u : ((((WEAVE_REDUCE_WARPS) + 3u) / 4u) > 2u ? 2u : (((WEAVE_REDUCE_WARPS) + 3u) / 4u)))
#define DUAL_CTA_PB_NNR_CTA (((DUAL_CTA_PB_NCOMM_BASE) >= 8u) ? (DUAL_CTA_PB_NNR_RAW) : 0u)
#define DUAL_CTA_PB_NPULL_DEF ((DUAL_CTA_PB_NCOMM_BASE) - 2u - (DUAL_CTA_PB_NRP) - (DUAL_CTA_PB_NNR_CTA))
#define DUAL_CTA_PB_NPULL_DW ((((WEAVE_DISPATCH_WARPS) > 0 && (WEAVE_DISPATCH_WARPS) <= 4) && (DUAL_CTA_PB_NPULL_DEF) >= 2u) ? ((DUAL_CTA_PB_NPULL_DEF) / 2u) : (DUAL_CTA_PB_NPULL_DEF))
#define DUAL_CTA_PB_NPULL_CTA (((WEAVE_DISPATCH_ACTIVE_SMS) > 0 && (WEAVE_DISPATCH_ACTIVE_SMS) <= 24) ? (unsigned)(WEAVE_DISPATCH_ACTIVE_SMS) : (((DUAL_CTA_PB_NPULL_DW) >= 1u) ? (DUAL_CTA_PB_NPULL_DW) : 1u))
#define DUAL_CTA_PB_NCOMM_CTA (2u + (DUAL_CTA_PB_NRP) + (DUAL_CTA_PB_NNR_CTA) + (DUAL_CTA_PB_NPULL_CTA))
#undef V46_WCOMM
#undef V46_NRP
#undef V46_NNR
#undef V46_NPULL
#define V46_WCOMM (4u * (DUAL_CTA_PB_NCOMM_CTA))
#define V46_NRP   (DUAL_CTA_PB_NRP)
#define V46_NNR   (4u * (DUAL_CTA_PB_NNR_CTA))
#define V46_NPULL (4u * (DUAL_CTA_PB_NPULL_CTA))
#undef V46_CW_POOL
#define V46_CW_POOL (8u + 4u * (V46_NRP))
#ifdef DUAL_CTA_PATHB_NCOMM_CTA
#undef DUAL_CTA_PATHB_NCOMM_CTA
#endif
#define DUAL_CTA_PATHB_NCOMM_CTA (DUAL_CTA_PB_NCOMM_CTA)
#ifdef DUAL_CTA_8W_ACTIVE
#undef DUAL_CTA_8W_ACTIVE
#endif
#define DUAL_CTA_8W_ACTIVE 1
#ifdef DUAL_CTA_BM64_8W_ACTIVE
#undef DUAL_CTA_BM64_8W_ACTIVE
#endif
#define DUAL_CTA_BM64_8W_ACTIVE 1
#endif
#define DUAL_CTA_REG_PULL_EFF (((WEAVE_REG_PULL_BYTES) == 0) ? 8192u : (unsigned)(WEAVE_REG_PULL_BYTES))
#define DUAL_CTA_READY_GRP_EFF (((WEAVE_READY_GROUP_SIZE) == 0) ? 16u : (unsigned)(WEAVE_READY_GROUP_SIZE))
#define DUAL_CTA_DEDUP_REMOTE_ROWS(n) (((WEAVE_DEDUP_MODE) == 0) ? (n) : 1u)
#define DUAL_CTAC_BM (((WEAVE_BLOCK_M_L2) == 32) ? 32u : 64u)
#define DUAL_CTAC_SH (((WEAVE_BLOCK_M_L2) == 32) ? 5u : 6u)


// ---- plan_flags map (u32[1024], zeroed every launch).  Live non-v46 words: 0, 200..215, 232, 250. ----
// s13: every 128-byte line holds ONE access class, so no plain-stored word shares a line with a hot atomic cursor:
//   384..415  hot claim / done cursors (atomics only)
//   448..479  control flags + arrival counters (atomics / st_agent)
//   480..511  plan-time words (plain stores by the pass builders, read only after the plan flag)
//   512..767  CNT[4][64]  per-pass expert counts, then row cursors      (one pass = two lines)
//   768..1023 OFF[4][64]  per-pass expert row offsets, LE + 1 <= 64
#define V46_NP 4u
#define V46_PFH 384u
#define V46_G1C       (V46_PFH + 0u)    // [4] GEMM1 claim cursor (items = T*n1b)
#define V46_G2C       (V46_PFH + 4u)    // [4] GEMM2 claim cursor (items = T*n2c)
#define V46_G1D       (V46_PFH + 8u)    // [4] GEMM1 items done
#define V46_G2D       (V46_PFH + 12u)   // [4] GEMM2 items done
#define V46_REM       (V46_PFH + 16u)   // [4] tokens with nexp>0 not yet scattered
#define V46_PF 448u
#define V46_META_L    (V46_PF + 0u)
#define V46_LH_CNT    (V46_PF + 1u)
#define V46_LBUILD    (V46_PF + 2u)
#define V46_LS_CNT    (V46_PF + 3u)
#define V46_LOCAL_RDY (V46_PF + 4u)
#define V46_P1_PLAN   (V46_PF + 5u)     // remote passes q1 + q2 planned and scattered
#define V46_P1_HCNT   (V46_PF + 6u)
#define V46_P1_BUILD  (V46_PF + 7u)
#define V46_P1_SCNT   (V46_PF + 8u)
#define V46_PULL_CNT  (V46_PF + 9u)     // [4]
#define V46_PULL_RDY  (V46_PF + 13u)    // [4]
#define V46_SDONE     (V46_PF + 17u)    // [4] pass scattered
#define V46_Q0_LBUILD (V46_PF + 21u)    // q0 descriptors + padding ready (head fast path)
#define V46_Q0_SCNT   (V46_PF + 22u)    // compute groups that finished q0 scatter
#define V46_Q0_RDY    (V46_PF + 23u)    // q0 ids/weights scattered: GEMM1 q0 may start
#define V46_Q0_NT     (V46_PW + 21u)    // q0 descriptor cursor after the head build
#define V46_Q0_ROW    (V46_PW + 22u)    // q0 row cursor after the head build
#define V46_PW 480u
#define V46_T         (V46_PW + 0u)     // [4] stage-2 descriptors of pass p (GEMM2 tile count)
#define V46_BASE      (V46_PW + 4u)     // [4] first stage-2 descriptor of pass p
#define V46_RBASE     (V46_PW + 8u)     // [4] first row of pass p
#define V46_NROW      (V46_PW + 12u)
#define V46_NDESC     (V46_PW + 13u)
#define V46_VROWS     (V46_PW + 14u)    // valid (unpadded) rows of the local passes (sort_stats[0] = local + remote)
// Independent stage-1 / stage-2 tile rows.  A stage-2 descriptor d is split into V46_NSUB implicit
// stage-1 sub-tiles d.row_start + s*L1 with min(L1, d.valid_rows - s*L1) valid rows.  The descriptor
// storage and the row space are unchanged, so the production RR/16 allocation is untouched.
#define V46_NSUB 1u
static_assert(V46_NSUB >= 1u && V46_NSUB <= 8u, "stage1 sub-tiles per stage2 tile must be 1..8");
#define V46_CNT(p)    (512u + 64u * (p))   // [4][64]
#define V46_OFF(p)    (768u + 64u * (p))   // [4][64]
#define V46_LE_MAX 63u
// error codes 950..979
#define V46_NONE 0xffffffffu

__device__ __forceinline__ unsigned v46_tsplit_pct(unsigned NT, unsigned pct) {
  const unsigned a = ((NT * pct) / 100u + 63u) & ~63u;
  return (a < NT) ? a : NT;
}
__device__ __forceinline__ unsigned v46_tsl(unsigned NT) { return v46_tsplit_pct(NT, V46_P0PCT); }
__device__ __forceinline__ unsigned v46_tsr(unsigned NT) { return v46_tsplit_pct(NT, V46_P1PCT); }
// q1 / q2 carry remote-node sources (planned by plan_remote), q0 / q3 local-node sources (planned by plan_local)
__device__ __forceinline__ bool v46_is_remote(unsigned p) { return p == 1u || p == 2u; }
__device__ __forceinline__ unsigned v46_n2g(unsigned n2b) {
  const unsigned g = (V46_N2G);
#if V55_COALESCE_SCHED
  if ((V55_N2G) >= 8u && n2b >= 32u && (n2b & 7u) == 0u) return 8u;
#endif
  if (g >= 4u && (n2b & 3u) == 0u) return 4u;
  if (g >= 2u && (n2b & 1u) == 0u) return 2u;
  return 1u;
}
#if V55_COALESCE_SCHED
__device__ __forceinline__ unsigned v55_xcc() {
  return __builtin_amdgcn_s_getreg((20 << 0) | (0 << 6) | (3 << 11)) & 0xfu;
}
__device__ __forceinline__ unsigned v55_claim_grp(unsigned* cur, unsigned bound, unsigned grp) {
  unsigned c = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  while (c + grp <= bound) {
    if (__hip_atomic_compare_exchange_strong(cur, &c, c + grp, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return c;
  }
  while (c < bound) {
    if (__hip_atomic_compare_exchange_strong(cur, &c, c + 1u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return c;
  }
  return V46_NONE;
}
#endif
// token range of pass p: q0 [0,TSL)  q1 [0,TSR)  q2 [TSR,NT)  q3 [TSL,NT); both splits are 64-aligned, so every
// K41 payload chunk (16 / 32 / 64 tokens) and every 64-token scatter block lies in exactly one pass
__device__ __forceinline__ void v46_pass_range(unsigned p, unsigned NT, unsigned& tb, unsigned& te) {
  const unsigned TS = v46_is_remote(p) ? v46_tsr(NT) : v46_tsl(NT);
  if (p == 0u || p == 1u) { tb = 0u; te = TS; }
  else { tb = TS; te = NT; }
}
// LDS slot shift of this wave's 4-wave group (0 for waves 0..3, 32 for waves 4..7) as an SGPR value
//
__device__ __forceinline__ unsigned v46_grp_sh() {
#if DUAL_CTA_PATHB
  return 0u;
#else
  return (__builtin_amdgcn_readfirstlane(threadIdx.x) >= 256u) ? 32u : 0u;
#endif
}
__device__ __forceinline__ unsigned v46_bcast(unsigned v, unsigned char* arena) {
#if DUAL_CTA_PATHB
  (void)arena;
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 32760u));
  __syncthreads();
  if (threadIdx.x == 0u) sh[0] = v;
  __syncthreads();
  return __builtin_amdgcn_readfirstlane(sh[0]);
#else
  const unsigned grp_sh = v46_grp_sh();
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
  weave_4wave_barrier_65440(arena);
  if ((threadIdx.x & 255u) == 0u) sh[0] = v;
  weave_4wave_barrier_65440(arena);
  return __builtin_amdgcn_readfirstlane(sh[0]);
#endif
}
// single-thread waits (agent scope); false on error / timeout (records `code` if no error yet)
__device__ __forceinline__ bool v46_wait_ge(const unsigned* p, unsigned target, const WeaveDispatchExt& env,
                                            const Ep16TurboContext& x, unsigned code) {
  const auto t0 = __builtin_amdgcn_s_memrealtime();
  unsigned sp = 0u;
  while (v42_ld_agent_rlx(p) < target) {
    if ((sp & 63u) == 0u) {
      if (ep16_load_relaxed((unsigned*)env.base.error)) return false;
      if (__builtin_amdgcn_s_memrealtime() - t0 > x.timeout_ticks) { v983_error((unsigned*)env.base.error, code); return false; }
    }
    if (sp < 64u) asm volatile("s_nop 0\n" ::: "memory");
    else __builtin_amdgcn_s_sleep(1);
    ++sp;
  }
  v42_acq_agent();
  return true;
}
__device__ __forceinline__ bool v46_wait_magic(const unsigned* p, const WeaveDispatchExt& env,
                                               const Ep16TurboContext& x, unsigned code) {
  const auto t0 = __builtin_amdgcn_s_memrealtime();
  unsigned sp = 0u;
  while (v42_ld_sys_rlx(p) != V809_PROGRESS_MAGIC) {
    if ((sp & 63u) == 0u) {
      if (ep16_load_relaxed((unsigned*)env.base.error)) return false;
      if (__builtin_amdgcn_s_memrealtime() - t0 > x.timeout_ticks) { v983_error((unsigned*)env.base.error, code); return false; }
    }
    if (sp < 128u) asm volatile("s_nop 0\n" ::: "memory");
    else __builtin_amdgcn_s_sleep(1);
    ++sp;
  }
  v42_acq_sys();
  return true;
}
// bounded claim: returns the claimed index, or V46_NONE once the cursor reached `bound` (never overshoots)
__device__ __forceinline__ unsigned v46_claim_lt(unsigned* cur, unsigned bound) {
  unsigned c = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  while (c < bound) {
    if (__hip_atomic_compare_exchange_strong(cur, &c, c + 1u, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT)) return c;
  }
  return V46_NONE;
}
// wave64 sum (all 64 lanes active) returned as an SGPR value. BitMode ds_swizzle xor 1..16 inside
// each 32-lane half + readlane 0 / 32, i.e. no HIP __shfl lane-id arithmetic (whose `lane & ~63` term was CSE'd
// across the whole kernel and spilled around the Atrex loop)
__device__ __forceinline__ unsigned v46_wave_sum(unsigned v) {
  int s = static_cast<int>(v);
  s += __builtin_amdgcn_ds_swizzle(s, 0x041f);   // and 0x1f, or 0, xor 1
  s += __builtin_amdgcn_ds_swizzle(s, 0x081f);   // xor 2
  s += __builtin_amdgcn_ds_swizzle(s, 0x101f);   // xor 4
  s += __builtin_amdgcn_ds_swizzle(s, 0x201f);   // xor 8
  s += __builtin_amdgcn_ds_swizzle(s, 0x401f);   // xor 16
  return static_cast<unsigned>(__builtin_amdgcn_readlane(s, 0) + __builtin_amdgcn_readlane(s, 32));
}

// -------------------------------------------------------------------------------------------------------------
// descriptor builder for one pass (single thread).  BM rule and 16-row padding identical to v41_mb_route_plan.
