// ---------------------------------------------------------------------------------------------
#ifndef V45_STREAM
#define V45_STREAM 0
#endif
#if V45_STREAM
#ifndef V45_STREAM_CLAIM
#define V45_STREAM_CLAIM 16u
#endif
// st bits: 0 = MB plan seen (masks valid), 1 = local mask empty, 2 = MB globally scattered (pf[96+b])
__device__ __forceinline__ unsigned v45_sweep_mb(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned b,
    uint64_t& m0, uint64_t& m1, unsigned& pos, unsigned& st, unsigned worker, unsigned& seed FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned M = v41_num_mb(NT);
  const unsigned my_node = e.rank >> 3u;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  if (st & 4u) return 0u;
  if (v42_ld_agent_rlx(pf + 96u + b) != 0u) { st |= 4u; return 0u; }
  unsigned cb_beg, cb_end, t_beg, t_end;
  v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
  const unsigned nblk = __builtin_amdgcn_readfirstlane(((t_end - t_beg + 63u) >> 6u) * 16u);
  if ((st & 1u) == 0u) {
    if (v42_ld_agent_rlx(pf + 32u + b) == 0u) return 8u;      // MB b route plan not published yet
    v42_acq_agent();
    m0 = v44_lowmask(nblk < 64u ? nblk : 64u);
    m1 = v44_lowmask(nblk > 64u ? nblk - 64u : 0u);
    pos = nblk ? (worker % nblk) : 0u;
    st |= 1u;
  }
  if (!(m0 | m1)) { st |= 2u; return 8u; }
  const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(m0, m1, nblk, pos));
  const unsigned c = blk >> 4u, so = blk & 15u;
  const unsigned src = (so < 8u) ? (((my_node ^ 1u) << 3u) + so) : ((my_node << 3u) + (so - 8u));
  const unsigned t = t_beg + c * 64u + lane;
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
  unsigned* bdp = reinterpret_cast<unsigned*>(o.bucket_done) + (src * e.capacity + (t < t_end ? t : t_beg));
  unsigned nexp = 0u, bd = 0xffffffffu;
  if (t < t_end) {
    nexp = local_nexp[static_cast<uint64_t>(src) * NT + t];
    if (nexp != 0u) bd = ep16_load_agent_relaxed(bdp);
  }
  const uint64_t open = v42_ballot_eq((nexp != 0u && bd != 0xffffffffu) ? 1u : 0u, 1u);
  if (open == 0ull) { v44_clear_blk(m0, m1, blk); pos = blk + 1u; return 8u; }
  const bool cand = (nexp != 0u && bd == nexp);
  const uint64_t cm = v42_ballot_eq(cand ? 1u : 0u, 1u);
  if (cm == 0ull) { pos = blk + 1u; return 8u; }
  const unsigned pc = __builtin_amdgcn_readfirstlane((unsigned)__builtin_popcountll(cm));
  const unsigned rot = __builtin_amdgcn_readfirstlane(seed % pc);
  seed += 1u;
  unsigned won = 0u;
  if (cand) {
    const unsigned rk = v44_mbcnt(cm);
    if (((rk + pc - rot) % pc) < V45_STREAM_CLAIM) {
      unsigned exp_bd = nexp;
      won = __hip_atomic_compare_exchange_strong(bdp, &exp_bd, 0xffffffffu, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT) ? 1u : 0u;
    }
  }
  const uint64_t mr = v42_ballot_eq(won, 1u);
  if (mr == 0ull) { pos = blk; return 8u; }                    // lost every CAS: re-visit this block next time
  v42_acq_agent();
  uint64_t m2 = mr;
  while (m2) {
    const unsigned l = (unsigned)__builtin_ctzll(m2);
    m2 &= (m2 - 1ull);
    const unsigned t2 = t_beg + c * 64u + l, n2 = __shfl(nexp, l);
    FI_BG(V1988_FI_CORE, 9u, src * e.capacity + t2);
    V45_BUCKET_DATA(env, o, x, src, t2, n2);
    FI_EG(V1988_FI_CORE, 9u, src * e.capacity + t2);
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");   // every data store of the batch has completed
  __syncwarp();
  if (won) ep16_bucket_v41_flag(env, o, x, src, t);      // owning lanes publish in parallel
  __syncwarp();
  if (lane == 0u) {
    const unsigned gn = (unsigned)__builtin_popcountll(mr);
    const unsigned prev = __hip_atomic_fetch_sub(pf + 80u + b, gn, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev == gn) {
      v41_st_agent_u32(pf + 96u + b, 1u);
      auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
      if (trace) trace[1320u + b] = __builtin_amdgcn_s_memrealtime();
    }
  }
  __syncwarp();
  if ((open & ~mr) == 0ull) { v44_clear_blk(m0, m1, blk); pos = blk + 1u; }
  else pos = blk;                                          // drain the rest of this block next
  return 1u;
}
// returns bit0 = did work, bit1 = scatter globally complete for every MB
__device__ __forceinline__ unsigned v45_scatter_sweep(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    uint64_t& a0, uint64_t& a1, unsigned& ap, unsigned& as, uint64_t& b0, uint64_t& b1, unsigned& bp, unsigned& bs,
    unsigned worker, unsigned& seed FI_CTX_PARAM) {
  const unsigned M = v41_num_mb(x.node_tokens);
  unsigned r = v45_sweep_mb(env, o, x, 0u, a0, a1, ap, as, worker, seed FI_CTX_ARG);
  if (!(r & 1u) && M > 1u) r |= v45_sweep_mb(env, o, x, 1u, b0, b1, bp, bs, worker, seed FI_CTX_ARG);
  if (M > 1u && !(bs & 4u) && (r & 1u) == 0u) {  // refresh MB1 global-done bit even when MB0 did work
    auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
    if (v42_ld_agent_rlx(pf + 97u) != 0u) bs |= 4u;
  }
  const bool all = (as & 4u) && (M < 2u || (bs & 4u));
  return (r & 1u) | (all ? 2u : 0u);
}
#endif  // V45_STREAM

// ---------------------------------------------------------------------------------------------
// T2: priority loop  C (drain) > D (drain) > B
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void v45_combine_loop(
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
  unsigned seed = __builtin_amdgcn_readfirstlane(worker * 7u);
  bool scat_live = do_bucket;
  unsigned g2_seen = 0u, sc_seen = 0u;
#if V45_STREAM
  uint64_t sa0 = 0ull, sa1 = 0ull, sb0 = 0ull, sb1 = 0ull;
  unsigned sap = 0u, sas = 0u, sbp = 0u, sbs = 0u;
  unsigned sseed = __builtin_amdgcn_readfirstlane(worker * 13u);
#endif
  bool pf0_seen = false;
  const auto start = __builtin_amdgcn_s_memrealtime();

  for (;;) {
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
    unsigned did = 0u;
    // C. NodeReduce (unlocks the inter-node RDMA return)
    if (nr0 | nr1) {
      const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(nr0, nr1, nb_nr, pos_nr));
      const unsigned r = __builtin_amdgcn_readfirstlane(v45_visit_nr(env, o, x, blk, seed FI_CTX_ARG));
      seed += 1u;
      if (r & 2u) v44_clear_blk(nr0, nr1, blk);
      if (r & 1u) {
        did = 1u;
        pos_nr = blk;            // drain this block first
#if V45_PRIO
        continue;
#endif
      } else {
        pos_nr = blk + 1u;
      }
    }
    // D. Home Combine
    if ((h0 | h1) && !pf0_seen && v42_ld_agent_rlx(pf + 0u) != 0u) { v42_acq_agent(); pf0_seen = true; }
    if ((h0 | h1) && pf0_seen) {
      const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(h0, h1, nb_h, pos_h));
      const unsigned r = __builtin_amdgcn_readfirstlane(v45_visit_home(env, o, x, blk, seed FI_CTX_ARG));
      seed += 1u;
      if (r & 2u) v44_clear_blk(h0, h1, blk);
      if (r & 1u) {
        did = 1u;
        pos_h = blk;
#if V45_PRIO
        continue;
#endif
      } else {
        pos_h = blk + 1u;
      }
    }
    // B. Chunk-major scatter claim
    if (scat_live) {
#if V45_STREAM
      const unsigned r = __builtin_amdgcn_readfirstlane(
          v45_scatter_sweep(env, o, x, sa0, sa1, sap, sas, sb0, sb1, sbp, sbs, worker, sseed FI_CTX_ARG));
#else
      const unsigned r = __builtin_amdgcn_readfirstlane(v45_scatter_step(env, o, x, g2_seen, sc_seen FI_CTX_ARG));
#endif
      did |= r & 1u;
      if (r & 2u) scat_live = false;
    }
    if (!did) __builtin_amdgcn_s_sleep(2);
  }
}
#define V45_COMBINE_LOOP v45_combine_loop
