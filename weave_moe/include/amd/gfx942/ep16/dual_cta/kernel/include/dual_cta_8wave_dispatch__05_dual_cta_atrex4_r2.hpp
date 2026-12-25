__device__ __forceinline__ bool dual_cta_atrex4_r2(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena FI_CTX_PARAM) {
  const unsigned tid = threadIdx.x;
  volatile WeaveBk64LocalU32* sh = dual_cta_8w_sh(DUAL_CTA_8W_SH_WORD);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
#if DUAL_CTA_PROFILE_PHASES
  unsigned long long prof_g1 = 0ull, prof_g2 = 0ull, prof_ovh = 0ull, prof_idle = 0ull;
  unsigned long long prof_wait = 0ull, prof_og2 = 0ull;
  unsigned long long prof_first_g1 = 0ull, prof_first_g2 = 0ull;
  unsigned long long prof_last_g1 = 0ull, prof_last_g2 = 0ull;
  unsigned prof_ng1 = 0u, prof_ng2 = 0u;
#endif
  unsigned n1b = __builtin_amdgcn_readfirstlane(env.ck.ck_intermediate / 128u);
  unsigned n2b = __builtin_amdgcn_readfirstlane(o.hidden / 128u);
  unsigned n2g = __builtin_amdgcn_readfirstlane(v46_n2g(n2b));
  unsigned n2c = (n2g == 8u) ? (n2b >> 3u) : ((n2g == 4u) ? (n2b >> 2u) : ((n2g == 2u) ? (n2b >> 1u) : n2b));
  asm volatile("" : "+s"(n1b), "+s"(n2b), "+s"(n2g), "+s"(n2c));
  volatile WeaveBk64LocalU32* seen_sh = dual_cta_8w_sh(DUAL_CTA_8W_SH_SEEN);
  volatile WeaveBk64LocalU32* lam_sh  = dual_cta_8w_sh(DUAL_CTA_8W_SH_LAM);
  if (tid == 0u) { seen_sh[0] = 0u; lam_sh[0] = 0xffffffffu; }
#if DUAL_CTA_ATREX_1BAR
#define DUAL_CTA_STORE_DECISION() do { \
    if (tid == 0u) { \
      unsigned seen = seen_sh[0]; \
      unsigned w = v46_decide(env, o, seen, n1b, n2c, v54_xcd()); \
      seen_sh[0] = seen; \
      if (w == V46_W_CLAIMED && \
          __hip_atomic_load(pf + DUAL_CTAM_G2D, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= \
          __hip_atomic_load(pf + DUAL_CTAM_G2T, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) \
        w = V46_W_EXIT; \
      if ((w >> 30u) == V46_ACT_IDLE && trace && \
          __builtin_amdgcn_s_memrealtime() - trace[16u + blockIdx.x * 16u] > 4ull * x.timeout_ticks) { \
        v983_error((unsigned*)env.base.error, 970u); \
        w = V46_W_ERR; \
      } \
      sh[0] = w; \
    } \
  } while (0)
  r2x::bar<DUAL_CTA_R2X_4W_SW>();
  DUAL_CTA_STORE_DECISION();
  r2x::bar<DUAL_CTA_R2X_4W_SW>();
#endif
  for (;;) {
#if !DUAL_CTA_ATREX_1BAR
#if DUAL_CTA_PROFILE_PHASES
    const unsigned long long prof_t0 = __builtin_amdgcn_s_memrealtime();
#endif
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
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
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
#if DUAL_CTA_PROFILE_PHASES
    const unsigned long long prof_t1 = __builtin_amdgcn_s_memrealtime();
    prof_ovh += prof_t1 - prof_t0;
    {
      const unsigned pa = __builtin_amdgcn_readfirstlane(sh[0]) >> 30u;
      if (pa == V46_ACT_IDLE) prof_wait += prof_t1 - prof_t0;
      else if (pa == V46_ACT_G2) prof_og2 += prof_t1 - prof_t0;
    }
#endif
#endif
    const unsigned w = __builtin_amdgcn_readfirstlane(sh[0]);
    const unsigned act = w >> 30u;
#if DUAL_CTA_PROFILE_PHASES
    if (act == V46_ACT_END) {
      if (tid == 0u && trace) {
        const unsigned b = 16u + blockIdx.x * 16u;
        trace[b + 1u] = prof_g1; trace[b + 2u] = prof_g2;
        trace[b + 3u] = prof_ovh; trace[b + 4u] = prof_first_g1;
        trace[b + 6u] = prof_first_g2; trace[b + 7u] = prof_last_g1;
        trace[b + 9u] = prof_last_g2; trace[b + 11u] = prof_idle;
        trace[b + 14u] = prof_ng1; trace[b + 15u] = prof_ng2;
        trace[b + 5u] = prof_wait; trace[b + 13u] = prof_og2;
      }
      return ((w >> 28u) & 3u) == 0u;
    }
#else
    if (act == V46_ACT_END) return ((w >> 28u) & 3u) == 0u;
#endif
#if DUAL_CTA_R2X_MERGE
    if (act == V46_ACT_IDLE && ((w >> 28u) & 3u) == 1u) {
      if (tid < 64u) {
        const unsigned md = __hip_atomic_load(pf + DUAL_CTAM_MODE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#if DUAL_CTA_R2X_COMPACT
        if (md == 4u) dual_ctac_build(env, pf, dual_cta_claim_le(env, pf)); else
#endif
        dual_ctam_build(pf, dual_cta_claim_le(env, pf), dual_ctam_mask(md));
      }
#if DUAL_CTA_ATREX_1BAR
      DUAL_CTA_STORE_DECISION();
      r2x::bar<DUAL_CTA_R2X_4W_SW>();
#endif
      continue;
    }
#endif
    if (act == V46_ACT_IDLE) {
#if DUAL_CTA_PROFILE_PHASES
      const unsigned long long ti = __builtin_amdgcn_s_memrealtime();
      __builtin_amdgcn_s_sleep(2);
      prof_idle += __builtin_amdgcn_s_memrealtime() - ti;
#else
      __builtin_amdgcn_s_sleep(2);
#endif
#if DUAL_CTA_ATREX_1BAR
      DUAL_CTA_STORE_DECISION();
      r2x::bar<DUAL_CTA_R2X_4W_SW>();
#endif
      continue;
    }
    const unsigned q = (w >> 28u) & 3u, sub = (w >> 20u) & 0xffu;
    const unsigned mt = w & 0x1ffffu, s1s = (w >> 17u) & 7u;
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
      if (tid == 0u && (mt & 0x10000u) == 0u) {
        unsigned g1inc = (V55_N1G); if (g1inc > n1b - sub) g1inc = n1b - sub;
        const unsigned d = __hip_atomic_fetch_add(pf + V46_G1D + q, g1inc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + g1inc;
        if (d == pf[V46_T + q] * n1b * (V46_NSUB) && trace) trace[1312u + q] = __builtin_amdgcn_s_memrealtime();
      }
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
      if (tid == 0u && (mt & DUAL_CTAC_FLAG) == 0u) {
        const unsigned d = __hip_atomic_fetch_add(pf + V46_G2D + q, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (d == pf[V46_T + q] * n2c && trace) trace[1316u + q] = __builtin_amdgcn_s_memrealtime();
      }
    }
#if DUAL_CTA_ATREX_1BAR
    DUAL_CTA_STORE_DECISION();
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
#endif
  }
#if DUAL_CTA_ATREX_1BAR
#undef DUAL_CTA_STORE_DECISION
#endif
}
