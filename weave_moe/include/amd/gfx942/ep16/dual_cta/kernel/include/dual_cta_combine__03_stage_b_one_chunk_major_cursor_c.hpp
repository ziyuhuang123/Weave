// Stage B: one chunk-major cursor claim. Returns bit0 = did work, bit1 = all MBs' scatter complete.
__device__ __forceinline__ unsigned v44_scatter_step(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned& g2_seen, unsigned& sc_seen FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned M = v41_num_mb(NT);
  const unsigned my_node = e.rank >> 3u;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
  unsigned all_done = 1u, did = 0u;
  for (unsigned b = 0u; b < M; ++b) {
#if V44_QUIET
    if ((sc_seen >> b) & 1u) continue;
    if (v42_ld_agent_rlx(pf + 96u + b) != 0u) { sc_seen |= 1u << b; continue; }  // completion only, no data read
#else
    if (v42_ld_agent_nz_acq(pf + 96u + b) != 0u) continue;  // MB b scatter complete
#endif
    all_done = 0u;
    if (did) break;
#if V44_QUIET
    if (((g2_seen >> b) & 1u) == 0u) {
      if (v42_ld_agent_rlx(pf + 48u + b) == 0u) continue;  // MB b GEMM2 not globally complete yet
      v42_acq_agent();  // once per MB per wave
      g2_seen |= 1u << b;
    }
#else
    if (v42_ld_agent_nz_acq(pf + 48u + b) == 0u) continue;  // MB b GEMM2 not globally complete yet
#endif
    unsigned cb_beg, cb_end, t_beg, t_end;
    v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
    const unsigned nt_b = t_end - t_beg;
    const unsigned total = ((nt_b + 63u) >> 6u) * 1024u;
    unsigned c0 = 0u;
    if (lane == 0u) {
      c0 = ep16_load_agent_relaxed(pf + V44_PF_SCAT_CUR + b);   // skip the RMW once the MB is fully claimed
      if (c0 < total)
        c0 = __hip_atomic_fetch_add(pf + V44_PF_SCAT_CUR + b, V44_SCAT_CLAIM, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    c0 = __builtin_amdgcn_readfirstlane(c0);
    if (c0 >= total) continue;  // MB b fully claimed; other waves are finishing it
    did = 1u;
    unsigned ready = 0u, my_src = 0u, my_t = 0u, my_nexp = 0u;
    const unsigned it = c0 + lane;
    if (lane < V44_SCAT_CLAIM && it < total) {
      const unsigned c = it >> 10u, r = it & 1023u, so = r >> 6u, tt = r & 63u;
      const unsigned t = t_beg + c * 64u + tt;
      if (t < t_end) {
        my_src = (so < 8u) ? (((my_node ^ 1u) << 3u) + so) : ((my_node << 3u) + (so - 8u));
        my_t = t;
        my_nexp = local_nexp[static_cast<uint64_t>(my_src) * NT + t];
        if (my_nexp != 0u) {
          unsigned* bdp = reinterpret_cast<unsigned*>(o.bucket_done) + (my_src * e.capacity + t);
          unsigned sp = 0u;
          for (;;) {
            unsigned exp_bd = my_nexp;
            if (__hip_atomic_compare_exchange_strong(bdp, &exp_bd, 0xffffffffu, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                                     __HIP_MEMORY_SCOPE_AGENT)) { ready = 1u; break; }
            if (exp_bd == 0xffffffffu) break;          // owned elsewhere (cannot happen with the cursor)
            if (++sp > (1u << 20u)) { v983_error(reinterpret_cast<unsigned*>(e.error), 944u); break; }
            __builtin_amdgcn_s_sleep(1);
          }
        }
      }
    }
    uint64_t mr = v42_ballot_eq(ready, 1u);
    while (mr) {   // V43G MTB: <=4 claimed tokens per vmcnt(0) + one MB-counter atomic
      unsigned gsrc[4] = {0u, 0u, 0u, 0u}, gtt[4] = {0u, 0u, 0u, 0u}, gn = 0u;
      #pragma unroll
      for (unsigned g = 0u; g < 4u; ++g) {
        if (mr != 0ull) {
          const unsigned l = (unsigned)__builtin_ctzll(mr);
          mr &= (mr - 1ull);
          const unsigned s2 = __shfl(my_src, l), t2 = __shfl(my_t, l), n2 = __shfl(my_nexp, l);
          FI_BG(V1988_FI_CORE, 9u, s2 * e.capacity + t2);
          ep16_bucket_v41_data(env, o, x, s2, t2, n2);
          FI_EG(V1988_FI_CORE, 9u, s2 * e.capacity + t2);
          gsrc[g] = s2; gtt[g] = t2; gn = g + 1u;
        }
      }
      asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
      __syncwarp();
      if (lane == 0u) {
        #pragma unroll
        for (unsigned g = 0u; g < 4u; ++g)
          if (g < gn) ep16_bucket_v41_flag(env, o, x, gsrc[g], gtt[g]);
        const unsigned prev = __hip_atomic_fetch_sub(pf + 80u + b, gn, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == gn) {
          v41_st_agent_u32(pf + 96u + b, 1u);
          auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
          if (trace) trace[1320u + b] = __builtin_amdgcn_s_memrealtime(); // t_scat_done[b]
        }
      }
      __syncwarp();
    }
  }
  return did | (all_done << 1u);
}

__device__ __forceinline__ void v44_combine_loop(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker, bool do_bucket, bool do_node_red, bool do_home FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const unsigned nb_nr = __builtin_amdgcn_readfirstlane((NT + 63u) >> 6u);
  const unsigned nb_h = __builtin_amdgcn_readfirstlane((e.t_local + 63u) >> 6u);
  if (nb_nr > 128u || nb_h > 128u) {
    if (lane == 0u) v983_error(reinterpret_cast<unsigned*>(e.error), 945u);
    return;
  }
  uint64_t nr0 = 0ull, nr1 = 0ull, h0 = 0ull, h1 = 0ull;
  if (do_node_red) { nr0 = v44_lowmask(nb_nr < 64u ? nb_nr : 64u); nr1 = v44_lowmask(nb_nr > 64u ? nb_nr - 64u : 0u); }
  if (do_home)     { h0 = v44_lowmask(nb_h < 64u ? nb_h : 64u);    h1 = v44_lowmask(nb_h > 64u ? nb_h - 64u : 0u); }
  unsigned pos_nr = nb_nr ? (worker % nb_nr) : 0u;
  unsigned pos_h = nb_h ? (worker % nb_h) : 0u;
  bool scat_live = do_bucket;
  unsigned g2_seen = 0u, sc_seen = 0u;
  bool pf0_seen = false;
  const auto start = __builtin_amdgcn_s_memrealtime();

  for (;;) {
    unsigned did = 0u;
    // C. Node Reduce first: completes 64-token return chunks -> inter-node RDMA return fires early
    if (nr0 | nr1) {
      const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(nr0, nr1, nb_nr, pos_nr));
      const unsigned r = __builtin_amdgcn_readfirstlane(v44_visit_nr(env, o, x, blk FI_CTX_ARG));
      did |= r & 1u;
      if (r & 2u) v44_clear_blk(nr0, nr1, blk);
      pos_nr = blk + 1u;
    }
    // D. Home Combine
#if V44_QUIET
    if ((h0 | h1) && !pf0_seen && v42_ld_agent_rlx(pf + 0u) != 0u) { v42_acq_agent(); pf0_seen = true; }
    if ((h0 | h1) && pf0_seen) {
#else
    if ((h0 | h1) && v42_ld_agent_nz_acq(pf + 0u) != 0u) {
#endif
      const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(h0, h1, nb_h, pos_h));
      const unsigned r = __builtin_amdgcn_readfirstlane(v44_visit_home(env, o, x, blk FI_CTX_ARG));
      did |= r & 1u;
      if (r & 2u) v44_clear_blk(h0, h1, blk);
      pos_h = blk + 1u;
    }
    // B. Chunk-major scatter claim
    if (scat_live) {
      const unsigned r = __builtin_amdgcn_readfirstlane(v44_scatter_step(env, o, x, g2_seen, sc_seen FI_CTX_ARG));
      did |= r & 1u;
      if (r & 2u) scat_live = false;
    }
    if (!(nr0 | nr1 | h0 | h1) && !scat_live) return;
    unsigned stop = 0u;
    if (lane == 0u) {
      stop = ep16_load_relaxed(reinterpret_cast<unsigned*>(e.error));
      if (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks) {
        v983_error(reinterpret_cast<unsigned*>(e.error), 914u);
        stop = 1u;
      }
    }
    if (__shfl(stop, 0u)) return;
    if (!did) __builtin_amdgcn_s_sleep(2);
  }
}
