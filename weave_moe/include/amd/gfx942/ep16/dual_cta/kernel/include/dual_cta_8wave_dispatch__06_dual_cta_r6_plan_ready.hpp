
#ifndef DUAL_CTA_R6_SCHED
#define DUAL_CTA_R6_SCHED 0
#endif
#if DUAL_CTA_R2X && DUAL_CTA_R2X_44 && DUAL_CTA_R6_SCHED
#if !(DUAL_CTA_R2X_COMPACT && DUAL_CTA_R2X_MERGE && DUAL_CTA_R2X_EARLY_EXIT)
#error "DUAL_CTA_R6_SCHED needs the compacted merged work lists (DUAL_CTA_R2X_COMPACT/MERGE/EARLY_EXIT)"
#endif
// tid 0 only: wait until every pass of the plan is visible and pulled (the md==0 condition of v46_decide).
__device__ __forceinline__ bool dual_cta_r6_plan_ready(const V983Ov1Ext& o, const unsigned* pf) {
  if (v42_ld_agent_rlx(pf + V46_LOCAL_RDY) == 0u) return false;
  if (v42_ld_agent_rlx(pf + V46_Q0_RDY) == 0u) return false;
  if (v42_ld_agent_rlx(pf + V46_P1_PLAN) == 0u) return false;
  #pragma unroll
  for (unsigned q = 0u; q < V46_NP; ++q)
    if (v42_ld_agent_rlx(pf + V46_T + q) != 0u && v42_ld_agent_rlx(pf + V46_PULL_RDY + q) == 0u) return false;
  return true;
}
__device__ __forceinline__ bool dual_cta_atrex4_r6(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena FI_CTX_PARAM) {
  const unsigned tid = threadIdx.x;
  volatile WeaveBk64LocalU32* sh = dual_cta_8w_sh(DUAL_CTA_8W_SH_WORD);
  volatile WeaveBk64LocalU32* lam_sh = dual_cta_8w_sh(DUAL_CTA_8W_SH_LAM);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
#if DUAL_CTA_PROFILE_PHASES
  unsigned long long prof_g1 = 0ull, prof_g2 = 0ull, prof_ovh = 0ull, prof_idle = 0ull;
  unsigned long long prof_first_g1 = 0ull, prof_first_g2 = 0ull, prof_last_g1 = 0ull, prof_last_g2 = 0ull;
  unsigned long long prof_wait = 0ull;
  unsigned prof_ng1 = 0u, prof_ng2 = 0u;
#endif
  unsigned n1b = __builtin_amdgcn_readfirstlane(env.ck.ck_intermediate / 128u);
  unsigned n2b = __builtin_amdgcn_readfirstlane(o.hidden / 128u);
  unsigned n2g = __builtin_amdgcn_readfirstlane(v46_n2g(n2b));
  unsigned n2c = (n2g == 8u) ? (n2b >> 3u) : ((n2g == 4u) ? (n2b >> 2u) : ((n2g == 2u) ? (n2b >> 1u) : n2b));
  asm volatile("" : "+s"(n1b), "+s"(n2b), "+s"(n2g), "+s"(n2c));
  // ---- one-time plan gate + LDS table ----
  {
#if DUAL_CTA_PROFILE_PHASES
    const unsigned long long tw0 = __builtin_amdgcn_s_memrealtime();
#endif
    if (tid == 0u) {
      lam_sh[0] = 0xffffffffu;
      unsigned ok = 1u, spins = 0u;
      while (!dual_cta_r6_plan_ready(o, pf)) {
        __builtin_amdgcn_s_sleep(2);
        if (ep16_load_relaxed((unsigned*)env.base.error) != 0u) { ok = 0u; break; }
        if (++spins > (1u << 22)) { v983_error((unsigned*)env.base.error, 971u); ok = 0u; break; }
      }
      v42_acq_agent();
      if (ok && blockIdx.x == (DUAL_CTA_PATHB_NCOMM_CTA)) {
        unsigned e0 = 0u;
        __hip_atomic_compare_exchange_strong(pf + DUAL_CTAM_MODE, &e0, 4u, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT);
      }
      sh[0] = ok;
    }
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
    if (__builtin_amdgcn_readfirstlane(sh[0]) == 0u) return false;
    if (tid < 64u) dual_ctac_build(env, pf, dual_cta_claim_le(env, pf));
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
#if DUAL_CTA_PROFILE_PHASES
    prof_wait += __builtin_amdgcn_s_memrealtime() - tw0;
#endif
  }
  unsigned stage = 0u, xmask = 0u;   // tid 0 private claim state
  for (;;) {
#if DUAL_CTA_PROFILE_PHASES
    const unsigned long long prof_t0 = __builtin_amdgcn_s_memrealtime();
#endif
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
    if (tid == 0u) {
      const unsigned LE = dual_cta_claim_le(env, pf);
      const unsigned NT = dual_ctam_tab()[LE];
      const unsigned nn1 = n1b / (V55_N1G);
      const unsigned xcd = v55_xcc() & 3u;
      unsigned w = V46_W_EXIT;
      for (;;) {
        const unsigned N = (stage == 0u) ? NT * nn1 : NT * n2c;
        unsigned* cur = pf + ((stage == 0u) ? DUAL_CTAM_G1C : DUAL_CTAM_G2C);
        unsigned got = 0xffffffffu;
        #pragma unroll
        for (unsigned dx = 0u; dx < DUAL_CTA_XCD_N; ++dx) {
          const unsigned xx = (xcd + dx) & 3u;
          if ((xmask >> xx) & 1u) continue;
          const unsigned bound = dual_cta_xcd_slots(N, xx);
          const unsigned l = __hip_atomic_fetch_add(cur + xx, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          const unsigned g = dual_cta_xcd_work(l, xx);
          if (l < bound && g < N) { got = g; break; }
          xmask |= 1u << xx;
        }
        if (got != 0xffffffffu) {
          unsigned c, j;
          if (stage == 0u) {
            dual_ctac_map(LE, nn1, got, c, j);
            w = V46_WORD(V46_ACT_G1, 0u, j * (V55_N1G), DUAL_CTAC_FLAG | c);
          } else {
            dual_ctac_map(LE, n2c, got, c, j);
            w = V46_WORD(V46_ACT_G2, 0u, j, DUAL_CTAC_FLAG | c);
          }
          break;
        }
        if (stage == 0u) { stage = 1u; xmask = 0u; continue; }
        break;
      }
      if (ep16_load_relaxed((unsigned*)env.base.error) != 0u) w = V46_W_ERR;
      sh[0] = w;
    }
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
    const unsigned w = __builtin_amdgcn_readfirstlane(sh[0]);
    const unsigned act = w >> 30u;
#if DUAL_CTA_PROFILE_PHASES
    prof_ovh += __builtin_amdgcn_s_memrealtime() - prof_t0;
    if (act == V46_ACT_END) {
      if (tid == 0u && trace) {
        const unsigned b = 16u + blockIdx.x * 16u;
        trace[b + 1u] = prof_g1; trace[b + 2u] = prof_g2;
        trace[b + 3u] = prof_ovh; trace[b + 4u] = prof_first_g1;
        trace[b + 6u] = prof_first_g2; trace[b + 7u] = prof_last_g1;
        trace[b + 9u] = prof_last_g2; trace[b + 11u] = prof_idle;
        trace[b + 14u] = prof_ng1; trace[b + 15u] = prof_ng2;
        unsigned hw_id_, xcc_id_;  // R6_HWID
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(hw_id_));
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(xcc_id_));
        trace[b + 5u] = prof_wait; trace[b + 13u] = ((unsigned long long)xcc_id_ << 32) | hw_id_;
      }
      return ((w >> 28u) & 3u) == 0u;
    }
#else
    if (act == V46_ACT_END) return ((w >> 28u) & 3u) == 0u;
#endif
    const unsigned sub = (w >> 20u) & 0xffu, mt = w & 0x1ffffu, s1s = (w >> 17u) & 7u;
    if (act == V46_ACT_G1) {
#if DUAL_CTA_PROFILE_PHASES
      const unsigned long long tw = __builtin_amdgcn_s_memrealtime();
      if (!prof_first_g1) prof_first_g1 = tw;
#endif
      dual_cta_gemm1_item4(env, o, arena, mt, s1s, sub FI_CTX_ARG);
#if DUAL_CTA_PROFILE_PHASES
      prof_last_g1 = __builtin_amdgcn_s_memrealtime();
      prof_g1 += prof_last_g1 - tw;
      ++prof_ng1;
#endif
    } else {
#if DUAL_CTA_PROFILE_PHASES
      const unsigned long long tw = __builtin_amdgcn_s_memrealtime();
      if (!prof_first_g2) prof_first_g2 = tw;
#endif
      if (!dual_cta_gemm2_item4(env, o, x, arena, mt, sub, n2g, (unsigned*)x.compute_done FI_CTX_ARG)) return false;
#if DUAL_CTA_PROFILE_PHASES
      prof_last_g2 = __builtin_amdgcn_s_memrealtime();
      prof_g2 += prof_last_g2 - tw;
      ++prof_ng2;
#endif
    }
  }
}
#endif  // DUAL_CTA_R6_SCHED
#include "dual_cta_r8.hpp"

// -------------------------------------------------------------------------------------------------------------
// Atrex loop, ONE unified 8-wave group (all 512 threads).  Same decision function, same global bounded-CAS
// cursors and exit test as the 4-wave version; only group width and barrier primitive change.
// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool dual_cta_atrex8(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena FI_CTX_PARAM) {
  const unsigned tid = threadIdx.x;
  volatile WeaveBk64LocalU32* sh = dual_cta_8w_sh(DUAL_CTA_8W_SH_WORD);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  unsigned n1b = __builtin_amdgcn_readfirstlane(env.ck.ck_intermediate / 128u);
  unsigned n2b = __builtin_amdgcn_readfirstlane(o.hidden / 128u);
  unsigned n2g = __builtin_amdgcn_readfirstlane(v46_n2g(n2b));
#if V55_COALESCE_SCHED
  unsigned n2c = (n2g == 8u) ? (n2b >> 3u) : ((n2g == 4u) ? (n2b >> 2u) : ((n2g == 2u) ? (n2b >> 1u) : n2b));
#else
  unsigned n2c = (n2g == 4u) ? (n2b >> 2u) : ((n2g == 2u) ? (n2b >> 1u) : n2b);
#endif
  asm volatile("" : "+s"(n1b), "+s"(n2b), "+s"(n2g), "+s"(n2c));
  volatile WeaveBk64LocalU32* seen_sh = dual_cta_8w_sh(DUAL_CTA_8W_SH_SEEN);
  volatile WeaveBk64LocalU32* lam_sh  = dual_cta_8w_sh(DUAL_CTA_8W_SH_LAM);
  if (tid == 0u) { seen_sh[0] = 0u; lam_sh[0] = 0xffffffffu; }
  for (;;) {
    hr1_barrier();
    if (tid == 0u) {
      unsigned seen = seen_sh[0];
      unsigned w = v46_decide(env, o, seen, n1b, n2c, v54_xcd());
      seen_sh[0] = seen;
#if DUAL_CTA_R2X_EARLY_EXIT && DUAL_CTA_R2X_COMPACT
      if (w == V46_W_CLAIMED &&
          __hip_atomic_load(pf + DUAL_CTAM_G2D, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >=
          __hip_atomic_load(pf + DUAL_CTAM_G2T, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
        w = V46_W_EXIT;
#endif
      if ((w >> 30u) == V46_ACT_IDLE && trace &&
          __builtin_amdgcn_s_memrealtime() - trace[16u + blockIdx.x * 16u] > 4ull * x.timeout_ticks) {
        v983_error((unsigned*)env.base.error, 970u);
        w = V46_W_ERR;
      }
      sh[0] = w;
    }
    hr1_barrier();
    const unsigned w = __builtin_amdgcn_readfirstlane(sh[0]);
    const unsigned act = w >> 30u;
    if (act == V46_ACT_END) return ((w >> 28u) & 3u) == 0u;
#if DUAL_CTA_R2X_MERGE
    // q == 1 on an IDLE word: the launch just entered merged order; wave 0 builds the LDS claim table.
    // The next hr1_barrier (lgkmcnt(0) + s_barrier) publishes it before tid 0 decides again.
    if (act == V46_ACT_IDLE && ((w >> 28u) & 3u) == 1u) {
      if (tid < 64u) {
        const unsigned md = __hip_atomic_load(pf + DUAL_CTAM_MODE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#if DUAL_CTA_R2X_COMPACT
        if (md == 4u) dual_ctac_build(env, pf, dual_cta_claim_le(env, pf)); else
#endif
        dual_ctam_build(pf, dual_cta_claim_le(env, pf), dual_ctam_mask(md));
      }
      continue;
    }
#endif
    if (act == V46_ACT_IDLE) { __builtin_amdgcn_s_sleep(2); continue; }
    const unsigned q = (w >> 28u) & 3u, sub = (w >> 20u) & 0xffu;
    const unsigned mt = w & 0x1ffffu, s1s = (w >> 17u) & 7u;
    if (act == V46_ACT_G1) {
      dual_cta_gemm1_item8(env, o, arena, mt, s1s, sub FI_CTX_ARG);
      if (tid == 0u && (mt & 0x10000u) == 0u) {
#if V55_COALESCE_SCHED
        unsigned g1inc = (V55_N1G); if (g1inc > n1b - sub) g1inc = n1b - sub;
#else
        const unsigned g1inc = 1u;
#endif
        const unsigned d = __hip_atomic_fetch_add(pf + V46_G1D + q, g1inc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + g1inc;
        if (d == pf[V46_T + q] * n1b * (V46_NSUB) && trace) trace[1312u + q] = __builtin_amdgcn_s_memrealtime();
      }
    } else {
      if (!dual_cta_gemm2_item8(env, o, x, arena, mt, sub, n2g, (unsigned*)x.compute_done FI_CTX_ARG)) return false;
      if (tid == 0u && (mt & DUAL_CTAC_FLAG) == 0u) {
        const unsigned d = __hip_atomic_fetch_add(pf + V46_G2D + q, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (d == pf[V46_T + q] * n2c && trace) trace[1316u + q] = __builtin_amdgcn_s_memrealtime();
      }
    }
  }
}

