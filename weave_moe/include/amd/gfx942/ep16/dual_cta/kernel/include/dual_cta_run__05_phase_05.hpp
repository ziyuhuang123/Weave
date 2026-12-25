  // Iron Rule 4 scheduler.  Each decision prefers the stage that lost the
  // previous round, so a continuously ready GEMM2 queue cannot drain all of L2
  // before GEMM1 (or vice versa).  Own-XCD work is attempted first, followed by
  // the dynamic tail steal from the other three XCD queues.
  {
    const unsigned xcd = v55_xcc() & 3u;
    const unsigned LE = dual_cta_claim_le(env, pf);
    const unsigned nn1 = n1b / (V55_N1G);
    if ((n1b % (V55_N1G)) != 0u) return V46_W_ERR;
    const auto g1_ok = [&](unsigned q) -> bool {
      if (v46_is_remote(q) && (seen & 2u) == 0u) return false;
      if ((seen & (4u << q)) == 0u) return false;
      if (q == 0u && !q0_ready) return false;
      if (q == 3u && (!local_full || (seen & 4u) == 0u)) return false;
      return pf[V46_T + q] != 0u;
    };
    const auto g2_ok = [&](unsigned q) -> bool {
      if (v46_is_remote(q) && (seen & 2u) == 0u) return false;
      if (q != 0u && !v46_is_remote(q) && !local_full) return false;
      if (q == 0u && !q0_ready) return false;
      return pf[V46_T + q] != 0u;
    };
    // G2 queue head: inspect readiness before advancing the contiguous cursor.
    const auto g2_take = [&](unsigned q, unsigned xx) -> unsigned {
      const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q];
      const unsigned N = T * n2c;
      const unsigned bound = dual_cta_xcd_slots(N, xx);
      unsigned* cur = pf + GEMM1X4_G2CX + q * 4u + xx;
      unsigned l = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      while (l < bound) {
        const unsigned g = dual_cta_xcd_work(l, xx);
        if (g >= N) break;
        unsigned mt, cidx;
        dual_cta_map_g2(pf + V46_OFF(q), LE, B + T, n2c, g, mt, cidx);
        if (!v46_s1_ready(s1d, mt, n1b)) break;
        if (__hip_atomic_compare_exchange_strong(cur, &l, l + 1u, __ATOMIC_RELAXED,
                                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
          return V46_WORD(V46_ACT_G2, q, cidx, mt);
      }
      return V46_NONE;
    };
    const auto g1_take = [&](unsigned q, unsigned xx) -> unsigned {
      const unsigned T = pf[V46_T + q], B = pf[V46_BASE + q];
      const unsigned N = T * nn1;
      const unsigned bound = dual_cta_xcd_slots(N, xx);
      unsigned* cur = pf + V55_G1CX + q * 4u + xx;
      unsigned g = 0u;
      if (!dual_cta_claim_work_xcd(cur, bound, xx, N, g)) return V46_NONE;
      unsigned mt, n1;
      dual_cta_map_g1(pf + V46_OFF(q), LE, B + T, n1b, g, mt, n1);
      if (mt == B && trace) dual_cta_trace_min(&trace[1308u + q], __builtin_amdgcn_s_memrealtime());
      return V46_WORD(V46_ACT_G1, q, n1, mt);
    };
    const auto try_g1 = [&](bool steal) -> unsigned {
      #pragma unroll
      for (unsigned j = 0u; j < V46_NP; ++j) {
        const unsigned q = v46_g1_pass(j, remote_g1_first);
        if (!g1_ok(q)) continue;
        if (!steal) {
          const unsigned w = g1_take(q, xcd);
          if (w != V46_NONE) return w;
        } else {
          #pragma unroll
          for (unsigned dx = 1u; dx < DUAL_CTA_XCD_N; ++dx) {
            const unsigned w = g1_take(q, (xcd + dx) & 3u);
            if (w != V46_NONE) return w;
          }
        }
      }
      return V46_NONE;
    };
    const auto try_g2 = [&](bool steal) -> unsigned {
      #pragma unroll
      for (unsigned j = 0u; j < V46_NP; ++j) {
        const unsigned q = v46_g2_pass(j);
        if (!g2_ok(q)) continue;
        if (!steal) {
          const unsigned w = g2_take(q, xcd);
          if (w != V46_NONE) return w;
        } else {
          #pragma unroll
          for (unsigned dx = 1u; dx < DUAL_CTA_XCD_N; ++dx) {
            const unsigned w = g2_take(q, (xcd + dx) & 3u);
            if (w != V46_NONE) return w;
          }
        }
      }
      return V46_NONE;
    };
#if DUAL_CTA_R2X_MERGE
    {
      unsigned md = __hip_atomic_load(pf + DUAL_CTAM_MODE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      // Passes outside the merged mask (q0 in mode 3) use their own per-pass cursors.  In mode 0 nothing is
      // claimable from a per-pass cursor (a large launch merges q0 too).
      const unsigned pmask = (md == 3u) ? 0xEu : 0xFu;
      const auto pq_take = [&](bool g1, bool steal) -> unsigned {
        #pragma unroll
        for (unsigned q = 0u; q < V46_NP; ++q) {
          if ((pmask >> q) & 1u) continue;
          if (g1 ? !g1_ok(q) : !g2_ok(q)) continue;
          #pragma unroll
          for (unsigned dx = (steal ? 1u : 0u); dx < (steal ? DUAL_CTA_XCD_N : 1u); ++dx) {
            const unsigned xx = (xcd + dx) & 3u;
            const unsigned w = g1 ? g1_take(q, xx) : g2_take(q, xx);
            if (w != V46_NONE) return w;
          }
        }
        return V46_NONE;
      };
      if (md == 0u) {
        bool all = local_full && (seen & 2u) != 0u && q0_ready;
        #pragma unroll
        for (unsigned q = 0u; q < V46_NP; ++q)
          if (pf[V46_T + q] != 0u && (seen & (4u << q)) == 0u) all = false;
        unsigned want = all ? ((DUAL_CTA_R2X_COMPACT) ? 4u : 2u) : 0u;
        if (!all) {
          const unsigned now = static_cast<unsigned>(__builtin_amdgcn_s_memrealtime()) | 1u;
          unsigned t0 = 0u;
          __hip_atomic_compare_exchange_strong(pf + DUAL_CTAM_T0, &t0, now, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
          if (t0 != 0u && now - t0 >= DUAL_CTAM_WAIT) want = 1u;   // permanent per-pass fallback
        }
        if (want != 0u) {
          unsigned e0 = 0u;
          __hip_atomic_compare_exchange_strong(pf + DUAL_CTAM_MODE, &e0, want, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
          md = (e0 == 0u) ? want : e0;
        }
      }
      if (md != 1u) {
        // First merged decision of this CTA: ask wave 0 to build the LDS table (needs 64 lanes).
        const bool mg = (md >= 2u);
        const unsigned mmask = dual_ctam_mask(md);
        if (mg && (seen & 0x400u) == 0u) { seen |= 0x400u; return V46_WORD(V46_ACT_IDLE, 1u, 0u, 0u); }
        const unsigned NT = mg ? dual_ctam_tab()[LE] : 0u;
        const auto g1m = [&](unsigned xx) -> unsigned {
          const unsigned N = NT * nn1;
          unsigned g = 0u;
          if (N == 0u || !dual_cta_claim_work_xcd(pf + DUAL_CTAM_G1C + xx, dual_cta_xcd_slots(N, xx), xx, N, g)) return V46_NONE;
#if DUAL_CTA_R2X_COMPACT
          if (md == 4u) {
            unsigned c, jc;
            dual_ctac_map(LE, nn1, g, c, jc);
            return V46_WORD(V46_ACT_G1, 0u, jc * (V55_N1G), DUAL_CTAC_FLAG | c);
          }
#endif
          unsigned q, mt, j;
          dual_ctam_map(LE, nn1, g, q, mt, j, mmask);
          if (mt == pf[V46_BASE + q] && trace) dual_cta_trace_min(&trace[1308u + q], __builtin_amdgcn_s_memrealtime());
          return V46_WORD(V46_ACT_G1, q, j * (V55_N1G), mt);
        };
        const auto g2m = [&](unsigned xx) -> unsigned {
          const unsigned N = NT * n2c;
          const unsigned bound = dual_cta_xcd_slots(N, xx);
          unsigned* cur = pf + DUAL_CTAM_G2C + xx;
          unsigned l = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          while (l < bound) {
            const unsigned g = dual_cta_xcd_work(l, xx);
            if (g >= N) break;
            unsigned q, mt, cidx;
#if DUAL_CTA_R2X_COMPACT
            if (md == 4u) {
              dual_ctac_map(LE, n2c, g, mt, cidx);
              if (!v46_s1_ready(s1d, mt, n1b)) break;
              if (__hip_atomic_compare_exchange_strong(cur, &l, l + 1u, __ATOMIC_RELAXED,
                                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
                return V46_WORD(V46_ACT_G2, 0u, cidx, DUAL_CTAC_FLAG | mt);
              continue;
            }
#endif
            dual_ctam_map(LE, n2c, g, q, mt, cidx, mmask);
            if (!v46_s1_ready(s1d, mt, n1b)) break;
            if (__hip_atomic_compare_exchange_strong(cur, &l, l + 1u, __ATOMIC_RELAXED,
                                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))
              return V46_WORD(V46_ACT_G2, q, cidx, mt);
          }
          return V46_NONE;
        };
        const auto stage = [&](bool g1, bool steal) -> unsigned {
          unsigned w = (md == 3u) ? pq_take(g1, steal) : V46_NONE;
          #pragma unroll
          for (unsigned dx = (steal ? 1u : 0u); dx < (steal ? DUAL_CTA_XCD_N : 1u) && w == V46_NONE; ++dx)
            w = g1 ? g1m((xcd + dx) & 3u) : g2m((xcd + dx) & 3u);
          return w;
        };
#if DUAL_CTA_SCHED_G1_RUN > 1
        const unsigned g1_run = (seen >> 16u) & 0xffu;
        const bool pg1 = g1_run < (DUAL_CTA_SCHED_G1_RUN);
#else
        const bool pg1 = (seen & 0x200u) != 0u;
#endif
        unsigned w = stage(pg1, false);
        if (w == V46_NONE) w = stage(!pg1, false);
        if (w == V46_NONE) w = stage(pg1, true);
        if (w == V46_NONE) w = stage(!pg1, true);
        if (w != V46_NONE) {
#if DUAL_CTA_SCHED_G1_RUN > 1
          if ((w >> 30u) == V46_ACT_G1) {
            const unsigned r = ((seen >> 16u) & 0xffu) + 1u;
            seen = (seen & ~0xff0000u) | ((r < (DUAL_CTA_SCHED_G1_RUN) ? r : (DUAL_CTA_SCHED_G1_RUN)) << 16u);
            seen |= 0x200u;
          } else {
            seen &= ~(0xff0000u | 0x200u);
          }
#else
          if ((w >> 30u) == V46_ACT_G1) seen &= ~0x200u; else seen |= 0x200u;
#endif
          return w;
        }
        if (!mg) return V46_WORD(V46_ACT_IDLE, 0u, 0u, 0u);
#if DUAL_CTA_R2X_EARLY_EXIT && DUAL_CTA_R2X_COMPACT
        // Compact mode names tiles by the derived compact id, so the per-pass
        // G2D counters are intentionally inert.  The exact tile-completion gate
        // runs in the outer Atrex loop, outside this register-critical body.
        return V46_W_CLAIMED;
#else
        bool done = true;
#if DUAL_CTA_R2X_EARLY_EXIT
        if (!dual_cta_xcd_all_claimed(pf + DUAL_CTAM_G2C, NT * n2c)) done = false;
        #pragma unroll
        for (unsigned q = 0u; q < V46_NP; ++q)
          if (!((mmask >> q) & 1u) && !dual_cta_xcd_all_claimed(pf + GEMM1X4_G2CX + q * 4u, pf[V46_T + q] * n2c))
            done = false;
#else
        #pragma unroll
        for (unsigned q = 0u; q < V46_NP; ++q)
          if (__hip_atomic_load(pf + V46_G2D + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
              pf[V46_T + q] * n2c) done = false;
#endif
        return done ? V46_W_EXIT : V46_WORD(V46_ACT_IDLE, 0u, 0u, 0u);
# endif
      }
    }
#endif
    // Bit 9 means "prefer GEMM1 on the next decision".  After a successful claim
    // flip it, so both stages alternate instead of repeatedly retrying the last
    // stage.  The old code stored "last stage" and then tested it as a preference,
    // which drained nearly all GEMM1 before GEMM2 could start.
    const bool prefer_g1 = (seen & 0x200u) != 0u;
    unsigned w = V46_NONE;
    if (prefer_g1) {
      w = try_g1(false); if (w == V46_NONE) w = try_g2(false);
      if (w == V46_NONE) w = try_g1(true);
      if (w == V46_NONE) w = try_g2(true);
    } else {
      w = try_g2(false); if (w == V46_NONE) w = try_g1(false);
      if (w == V46_NONE) w = try_g2(true);
      if (w == V46_NONE) w = try_g1(true);
    }
    if (w != V46_NONE) {
      if ((w >> 30u) == V46_ACT_G1) seen &= ~0x200u;
      else seen |= 0x200u;
      return w;
    }
    // Exit only after every claimed GEMM2 item has completed (DUAL_CTA_R2X_EARLY_EXIT: once every item is claimed).
    if (local_full && (seen & 2u)) {
#if DUAL_CTA_R2X_EARLY_EXIT && DUAL_CTA_R2X_COMPACT
      return V46_W_CLAIMED;
#else
      bool all = true;
      #pragma unroll
      for (unsigned q = 0u; q < V46_NP; ++q)
#if DUAL_CTA_R2X_EARLY_EXIT
        if (!dual_cta_xcd_all_claimed(pf + GEMM1X4_G2CX + q * 4u, pf[V46_T + q] * n2c)) all = false;
#else
        if (__hip_atomic_load(pf + V46_G2D + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
            pf[V46_T + q] * n2c) all = false;
#endif
      if (all) return V46_W_EXIT;
#endif
    }
    return V46_WORD(V46_ACT_IDLE, 0u, 0u, 0u);
  }
