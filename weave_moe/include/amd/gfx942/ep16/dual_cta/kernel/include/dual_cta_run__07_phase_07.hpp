  // ---- v54 Fleet 4-XCD home queues: identical phase order / pass order / readiness gates as the base, but
  // every flat cursor is replaced by 4 per-XCD cursors driven own-first with a clean steal fallback. ----
  const bool q3ok = true;   // v46 blood line has no V48 Q3R gate; folds every !q3ok test away
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(env.ck.ck_a + 64u);
  const unsigned xcd = v54_x;
  unsigned from = 0u;
  // (1) ready GEMM2 heads, pass order 1, 2, 0, 3
  #pragma unroll
  for (unsigned j = 0u; j < V46_NP; ++j) {
    const unsigned q = v46_g2_pass(j);
    if (v46_is_remote(q) && (seen & 2u) == 0u) continue;
    if (!v46_is_remote(q) && !local_full) continue;
    const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q];
    const unsigned c = v54_claim<1u>(pf + V54_G2C + q * 4u, T * n2c, n2c, T, B, tiles, xcd,
                                     n1b, s1d, pf + V54_G1C + q * 4u, from);
    if (c != V46_NONE) {
      const unsigned mtl = c / n2c;
      return V46_WORD(V46_ACT_G2, q, c - mtl * n2c, B + mtl);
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
    const unsigned c = v54_claim<0u>(pf + V54_G1C + q * 4u, T * n1b, n1b, T, B, tiles, xcd,
                                     n1b, s1d, pf + V54_G1C + q * 4u, from);
    if (c != V46_NONE) {
      // A foreign XCD taking a GEMM1 item out of home queue `from` invalidates the same-XCD proof for that
      // queue in this pass, so the narrow-scope acquire must fall back to buffer_inv sc1 from now on.
      if (from != xcd)
        __hip_atomic_fetch_add(pf + V54_G1X + q * 4u + from, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (c == 0u && trace) trace[1308u + q] = __builtin_amdgcn_s_memrealtime();
      const unsigned mtl = c / n1b;
      return V46_WORD(V46_ACT_G1, q, c - mtl * n1b, B + mtl);
    }
  }
  // (3) GEMM2 of an M tile whose GEMM1 items are all claimed, pass order 1, 2, 0, 3
  #pragma unroll
  for (unsigned j = 0u; j < V46_NP; ++j) {
    const unsigned q = v46_g2_pass(j);
    if (v46_is_remote(q) && (seen & 2u) == 0u) continue;
    if (!v46_is_remote(q) && !local_full) continue;
    const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q];
    const unsigned c = v54_claim<2u>(pf + V54_G2C + q * 4u, T * n2c, n2c, T, B, tiles, xcd,
                                     n1b, s1d, pf + V54_G1C + q * 4u, from);
    if (c != V46_NONE) {
      const unsigned mtl = c / n2c;
      return V46_WORD(V46_ACT_G2, q, c - mtl * n2c, B + mtl);
    }
  }
  // (4) exit test: every one of the 16 GEMM2 home queues must have reached its pass bound
  if (local_full && (seen & 2u)) {
    bool all = true;
    #pragma unroll
    for (unsigned q = 0u; q < V46_NP; ++q) {
      const unsigned bd = pf[V46_T + q] * n2c;
      #pragma unroll
      for (unsigned y = 0u; y < 4u; ++y)
        if (__hip_atomic_load(pf + V54_G2C + q * 4u + y, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < bd) all = false;
    }
    if (all) return V46_W_EXIT;
  }
  return V46_WORD(V46_ACT_IDLE, 0u, 0u, 0u);
