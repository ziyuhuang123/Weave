  (void)v54_x;
#if GEMM1X4_G2_SWZ
  const bool gemm1x4_swz = (n2c >= 4u);
  const unsigned gemm1x4_xcc = v55_xcc() & 3u;
  // GEMM1X4: ready GEMM2 head of XCC queue xx of pass q (V46_NONE if empty / head not ready)
  auto gemm1x4_g2_take = [&](unsigned q, unsigned xx) -> unsigned {
    const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q];
    const unsigned cnt_x = (n2c + 3u - xx) / 4u;
    unsigned* cur = pf + GEMM1X4_G2CX + q * 4u + xx;
    unsigned c = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (c < T * cnt_x) {
#if GEMM1X4_NT0
      unsigned j_ = 0u;
      const unsigned mtl = gemm1x4_nt0_map(c, cnt_x, T, j_);
#else
      const unsigned mtl = c / cnt_x;
      const unsigned j_ = c - mtl * cnt_x;
#endif
      if (!v46_s1_ready(s1d, B + mtl, n1b)) break;
      if (__hip_atomic_compare_exchange_strong(cur, &c, c + 1u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
        return V46_WORD(V46_ACT_G2, q, j_ * 4u + xx, B + mtl);
    }
    return V46_NONE;
  };
#endif
  // (1) ready GEMM2 heads, pass order 1, 2, 0, 3
  #pragma unroll
  for (unsigned j = 0u; j < V46_NP; ++j) {
    const unsigned q = v46_g2_pass(j);
    if (v46_is_remote(q) && (seen & 2u) == 0u) continue;
    if (q != 0u && !v46_is_remote(q) && !local_full) continue;   // q3 waits for the full local plan
    if (q == 0u && !q0_ready) continue;
#if GEMM1X4_G2_SWZ
    if (gemm1x4_swz) {
      const unsigned w = gemm1x4_g2_take(q, gemm1x4_xcc);
      if (w != V46_NONE) return w;
#if GEMM1X4_G2_SWZ >= 2
      // SWZ=2: work-conserving -- a ready head of another XCC queue is taken before any GEMM1 item
      #pragma unroll
      for (unsigned dx = 1u; dx < 4u; ++dx) {
        const unsigned w2 = gemm1x4_g2_take(q, (gemm1x4_xcc + dx) & 3u);
        if (w2 != V46_NONE) return w2;
      }
#endif
      continue;
    }
#endif
    const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q], bound = T * n2c;
    unsigned* cur = pf + V46_G2C + q;
    unsigned c = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (c < bound) {
#if GEMM1X4_NT0
      unsigned j_ = 0u;
      const unsigned mtl = gemm1x4_nt0_map(c, n2c, T, j_);
      if (!v46_s1_ready(s1d, B + mtl, n1b)) break;
      if (__hip_atomic_compare_exchange_strong(cur, &c, c + 1u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
        return V46_WORD(V46_ACT_G2, q, j_, B + mtl);
#else
      const unsigned mtl = c / n2c;
      if (!v46_s1_ready(s1d, B + mtl, n1b)) break;
      if (__hip_atomic_compare_exchange_strong(cur, &c, c + 1u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
        return V46_WORD(V46_ACT_G2, q, c - mtl * n2c, B + mtl);
#endif
    }
  }
  // (2) GEMM1 items: q0 head bootstrap, then q1/q2 before remaining local tiles.
  #pragma unroll
  for (unsigned j = 0u; j < V46_NP; ++j) {
    const unsigned q = v46_g1_pass(j, remote_g1_first);
    if (v46_is_remote(q) && (seen & 2u) == 0u) continue;
    if ((seen & (4u << q)) == 0u) continue;
    if (q == 0u && !q0_ready) continue;            // head fast path only needs q0
    if (q == 3u && !local_full) continue;          // q3 waits for the full local plan
    if (q == 3u && (seen & 4u) == 0u) continue;   // own-rank staging is certified by PULL_RDY[0]
    const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q];
#if V55_COALESCE_SCHED && (V46_NSUB == 1)
#if V55_SWIZZLE
    const unsigned n1g_per_mt = n1b / (V55_N1G);
    if (n1g_per_mt >= 4u) {
      const unsigned xcc = v55_xcc();
      const unsigned cnt_x = (n1g_per_mt + 3u - xcc) / 4u;
      const unsigned c = v46_claim_lt(pf + V55_G1CX + q * 4u + xcc, T * cnt_x);
      if (c != V46_NONE) {
#if GEMM1X4_NT0
        unsigned j_ = 0u;
        const unsigned mtl = gemm1x4_nt0_map(c, cnt_x, T, j_);
        const unsigned n1grp = j_ * 4u + xcc;
#else
        const unsigned mtl = c / cnt_x;
        const unsigned n1grp = (c % cnt_x) * 4u + xcc;
#endif
        if (mtl == 0u && trace) dual_cta_trace_min(&trace[1308u + q], __builtin_amdgcn_s_memrealtime());
        return V46_WORD(V46_ACT_G1, q, n1grp * (V55_N1G), B + mtl);
      }
      continue;
    }
#endif
    {
      const unsigned c = v55_claim_grp(pf + V46_G1C + q, T * n1b, (V55_N1G));
      if (c != V46_NONE) {
        if (c == 0u && trace) trace[1308u + q] = __builtin_amdgcn_s_memrealtime();
        const unsigned mtl = c / n1b;
        return V46_WORD(V46_ACT_G1, q, c - mtl * n1b, B + mtl);
      }
    }
#else
    const unsigned c = v46_claim_lt(pf + V46_G1C + q, T * n1b * (V46_NSUB));
    if (c != V46_NONE) {
      if (c == 0u && trace) trace[1308u + q] = __builtin_amdgcn_s_memrealtime();
      const unsigned g1pm = n1b * (V46_NSUB);
      const unsigned mtl = c / g1pm, rem = c - mtl * g1pm;
      const unsigned s1s = rem / n1b;
      return V46_WORD(V46_ACT_G1, q, rem - s1s * n1b, ((s1s) << 17u) | (B + mtl));
    }
#endif
  }
#if GEMM1X4_G2_SWZ
  // (3s) GEMM1X4: steal ready GEMM2 heads from the other XCC queues (only when no GEMM1 item was available)
  if (gemm1x4_swz) {
    #pragma unroll
    for (unsigned j = 0u; j < V46_NP; ++j) {
      const unsigned q = v46_g2_pass(j);
      if (v46_is_remote(q) && (seen & 2u) == 0u) continue;
      #pragma unroll
      for (unsigned dx = 1u; dx < 4u; ++dx) {
        const unsigned w = gemm1x4_g2_take(q, (gemm1x4_xcc + dx) & 3u);
        if (w != V46_NONE) return w;
      }
    }
  }
#endif
#if GEMM1X4_G1_STEAL && V55_COALESCE_SCHED && V55_SWIZZLE && (V46_NSUB == 1)
  // (3g) GEMM1X4: steal GEMM1 items from the other XCC queues (pass tail only: own queue (2) was empty)
  {
    const unsigned n1g_per_mt = n1b / (V55_N1G);
    if (n1g_per_mt >= 4u) {
      const unsigned xcc0 = v55_xcc();
      #pragma unroll
      for (unsigned j = 0u; j < V46_NP; ++j) {
        const unsigned q = v46_g1_pass(j, remote_g1_first);
        if (v46_is_remote(q) && (seen & 2u) == 0u) continue;
        if ((seen & (4u << q)) == 0u) continue;
        if (q == 0u && !q0_ready) continue;            // head fast path: q0 ids/weights must be scattered
        if (q == 3u && !local_full) continue;          // q3 waits for the full local plan
        if (q == 3u && (seen & 4u) == 0u) continue;
        const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q];
        #pragma unroll
        for (unsigned dx = 1u; dx < 4u; ++dx) {
          const unsigned xx = (xcc0 + dx) & 3u;
          const unsigned cnt_x = (n1g_per_mt + 3u - xx) / 4u;
          const unsigned c = v46_claim_lt(pf + V55_G1CX + q * 4u + xx, T * cnt_x);
          if (c != V46_NONE) {
#if GEMM1X4_NT0
            unsigned j_ = 0u;
            const unsigned mtl = gemm1x4_nt0_map(c, cnt_x, T, j_);
            const unsigned n1grp = j_ * 4u + xx;
#else
            const unsigned mtl = c / cnt_x;
            const unsigned n1grp = (c % cnt_x) * 4u + xx;
#endif
            return V46_WORD(V46_ACT_G1, q, n1grp * (V55_N1G), B + mtl);
          }
        }
      }
    }
  }
#endif
#if !V55_NOSPEC_G2
  // (3) GEMM2 of an M tile whose GEMM1 items are all claimed, pass order 1, 2, 0, 3
  #pragma unroll
  for (unsigned j = 0u; j < V46_NP; ++j) {
    const unsigned q = v46_g2_pass(j);
    if (v46_is_remote(q) && (seen & 2u) == 0u) continue;
    if (q != 0u && !v46_is_remote(q) && !local_full) continue;
    if (q == 0u && !q0_ready) continue;
    const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q], bound = T * n2c;
    unsigned* cur = pf + V46_G2C + q;
    unsigned c = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    while (c < bound) {
      const unsigned mtl = c / n2c;
      if (__hip_atomic_load(pf + V46_G1C + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < (mtl + 1u) * n1b * (V46_NSUB)) break;
      if (__hip_atomic_compare_exchange_strong(cur, &c, c + 1u, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
        return V46_WORD(V46_ACT_G2, q, c - mtl * n2c, B + mtl);
    }
  }
#endif
  // (4) exit test
  if (local_full && (seen & 2u)) {
    bool all = true;
#if GEMM1X4_G2_SWZ
    if (gemm1x4_swz) {
      #pragma unroll
      for (unsigned q = 0u; q < V46_NP; ++q) {
        #pragma unroll
        for (unsigned xx = 0u; xx < 4u; ++xx)
          if (__hip_atomic_load(pf + GEMM1X4_G2CX + q * 4u + xx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
              pf[V46_T + q] * ((n2c + 3u - xx) / 4u)) all = false;
      }
    } else {
      #pragma unroll
      for (unsigned q = 0u; q < V46_NP; ++q)
        if (__hip_atomic_load(pf + V46_G2C + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < pf[V46_T + q] * n2c) all = false;
    }
#else
    #pragma unroll
    for (unsigned q = 0u; q < V46_NP; ++q)
      if (__hip_atomic_load(pf + V46_G2C + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < pf[V46_T + q] * n2c) all = false;
#endif
    if (all) return V46_W_EXIT;
  }
  return V46_WORD(V46_ACT_IDLE, 0u, 0u, 0u);
