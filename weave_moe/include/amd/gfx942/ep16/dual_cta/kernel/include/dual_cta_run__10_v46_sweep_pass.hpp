// -------------------------------------------------------------------------------------------------------------
#ifndef V46_STREAM_CLAIM
#define V46_STREAM_CLAIM (WEAVE_READY_GROUP_SIZE)
#endif
__device__ __forceinline__ unsigned v46_sweep_pass(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned p,
    uint64_t& m0, uint64_t& m1, unsigned& pos, unsigned& st, unsigned worker, unsigned& seed FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  if (st & 4u) return 0u;
  if (v42_ld_agent_rlx(pf + V46_SDONE + p) != 0u) { st |= 4u; return 0u; }
  unsigned tb, te;
  v46_pass_range(p, NT, tb, te);
  const unsigned nblk = __builtin_amdgcn_readfirstlane(((te - tb + 63u) >> 6u) * 8u);
  if ((st & 1u) == 0u) {
    const unsigned gate = (p == 0u) ? V46_Q0_RDY : (v46_is_remote(p) ? V46_P1_PLAN : V46_LOCAL_RDY);
    if (v42_ld_agent_rlx(pf + gate) == 0u) return 8u;
    v42_acq_agent();
    m0 = v44_lowmask(nblk < 64u ? nblk : 64u);
    m1 = v44_lowmask(nblk > 64u ? nblk - 64u : 0u);
    pos = nblk ? ((worker + (WEAVE_SCATTER_OWNER)) % nblk) : 0u;
    st |= 1u;
  }
  if (!(m0 | m1)) { st |= 2u; return 8u; }
  const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(m0, m1, nblk, pos));
  const unsigned c = blk >> 3u, so = blk & 7u;
  const unsigned node = v46_is_remote(p) ? ((e.rank >> 3u) ^ 1u) : (e.rank >> 3u);
  const unsigned src = node * 8u + so;
  const unsigned t = tb + c * 64u + lane;
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
  unsigned* bdp = reinterpret_cast<unsigned*>(o.bucket_done) + (src * e.capacity + (t < te ? t : tb));
  unsigned nexp = 0u, bd = 0xffffffffu;
  if (t < te) {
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
    if (((rk + pc - rot) % pc) < V46_STREAM_CLAIM) {
      unsigned exp_bd = nexp;
      // s13 R1: ACQUIRE on success pairs with the RELEASE bucket_done increments of v46_gemm2_item
      won = __hip_atomic_compare_exchange_strong(bdp, &exp_bd, 0xffffffffu, V46_CAS_ORDER, __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT) ? 1u : 0u;
    }
  }
  const uint64_t mr = v42_ballot_eq(won, 1u);
  if (mr == 0ull) { pos = blk; return 8u; }
  v42_acq_agent();
  uint64_t m2 = mr;
  while (m2) {
    const unsigned l = (unsigned)__builtin_ctzll(m2);
    m2 &= (m2 - 1ull);
    const unsigned t2 = tb + c * 64u + l, n2 = __builtin_amdgcn_readlane(nexp, l);
    FI_BG(V1988_FI_CORE, 9u, src * e.capacity + t2);
    V45_BUCKET_DATA(env, o, x, src, t2, n2);
    FI_EG(V1988_FI_CORE, 9u, src * e.capacity + t2);
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
#if V46_R3 >= 2
  __threadfence_system();   // s13 R3: once per batch, before any arrival flag of the batch
#endif
#if V46_R3 >= 1
  if (won) v46_bucket_flag(env, o, x, src, t);
#else
  if (won) ep16_bucket_v41_flag(env, o, x, src, t);
#endif
  __syncwarp();
  if (lane == 0u) {
    const unsigned gn = (unsigned)__builtin_popcountll(mr);
    const unsigned prev = __hip_atomic_fetch_sub(pf + V46_REM + p, gn, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev == gn) {
      v41_st_agent_u32(pf + V46_SDONE + p, 1u);
      auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
      if (trace) trace[1320u + p] = __builtin_amdgcn_s_memrealtime();
    }
  }
  __syncwarp();
  if ((open & ~mr) == 0ull) { v44_clear_blk(m0, m1, blk); pos = blk + 1u; }
  else pos = blk;
  return 1u;
}

// =============================================================================================================
// DUAL_CTA Iron Rule 3: zero-CAS Combine.  NodeReduce and Home ownership is a deterministic stripe over the
// 636 combine-capable waves (worker-4).  Each token has exactly one owner, so the per-token atomic_fetch_or
// claim word is unnecessary.  Per-peer arrival flags remain the readiness contract.  Scatter ownership is
// likewise deterministic, but only the 92 communication workers that are not GDA engines may enter it.
// =============================================================================================================
#ifndef DUAL_CTA_NSCAT_RAW
#define DUAL_CTA_NSCAT_MAX ((V46_WCOMM) - 8u)
#define DUAL_CTA_NSCAT_SW (((WEAVE_SCATTER_WARPS) > 0 && (WEAVE_SCATTER_WARPS) >= 8 && (DUAL_CTA_NSCAT_MAX) >= 8u) ? ((DUAL_CTA_NSCAT_MAX) / 2u) : (DUAL_CTA_NSCAT_MAX))
#define DUAL_CTA_NSCAT_REQ (((WEAVE_SCATTER_ACTIVE_SMS) > 0) ? ((unsigned)(WEAVE_SCATTER_ACTIVE_SMS) * 4u) : (DUAL_CTA_NSCAT_SW))
#define DUAL_CTA_NSCAT_RAW (((DUAL_CTA_NSCAT_REQ) > (DUAL_CTA_NSCAT_MAX)) ? (DUAL_CTA_NSCAT_MAX) : (((DUAL_CTA_NSCAT_REQ) < 4u) ? 4u : (DUAL_CTA_NSCAT_REQ)))
#endif
#ifdef DUAL_CTA_NSCAT
#undef DUAL_CTA_NSCAT
#endif
#define DUAL_CTA_NSCAT (DUAL_CTA_NSCAT_RAW)
static_assert(DUAL_CTA_NSCAT > 0u, "DUAL_CTA needs communication Scatter owners");

__device__ __forceinline__ unsigned dual_cta_scat_rank(unsigned worker) {
  // Dense Scatter rank over cw 4..CW_POOL-1 (20 owners: RX 4..7 + planner 8..23),
  // the NNR reduce pool (10 owners), and cw CW_POOL+NNR..WCOMM-1 (62 pull owners).
  // cw 0..3 are RDMA SQ/CQ engines and never issue Scatter.  Opening the NNR pool
  // balances the late Scatter drain across every communication wave; compute and
  // epilogue waves remain strictly excluded.
  if (worker < 8u || worker >= (V46_WCOMM)) return (DUAL_CTA_NSCAT);
  return worker - 8u;
}

__device__ __forceinline__ unsigned dual_cta_visit_nr_owned(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned t FI_CTX_PARAM) {
  const unsigned NT = x.node_tokens;
  if (t >= NT) return 0u;
  auto* nrdy = reinterpret_cast<unsigned*>(x.node_ready);
#if DUAL_CTA_R8_2WAVE
  if (ep16_load_agent_relaxed(nrdy + t) != 0u) return 0u;
#else
  if (ep16_load_relaxed(nrdy + t) != 0u) return 0u;
#endif
  if (v42_ld_sys_rlx(reinterpret_cast<const unsigned*>(x.node_arrival) + t) <
      reinterpret_cast<const unsigned*>(x.node_expected)[t]) return 0u;
#if DUAL_CTA_E3_QUIET_HT
  asm volatile("buffer_inv sc0\ns_waitcnt vmcnt(0)\n" ::: "memory");
#else
  v42_acq_sys();
#endif
  FI_BG(V1988_FI_CORE, 41u, t);
  V45_NODE_REDUCE(env, o, x, t);
  FI_EG(V1988_FI_CORE, 41u, t);
  if (unsigned long long* tr_f = dual_cta_fresh_sptr(reinterpret_cast<unsigned long long*>(o.trace))) {
    auto* tr = tr_f;
    const unsigned long long now = __builtin_amdgcn_s_memrealtime();
    if (tr[1340u] == 0ull) tr[1340u] = now;
    tr[1341u] = now;
  }
  return 1u;
}

__device__ __forceinline__ unsigned dual_cta_visit_home_owned(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned t FI_CTX_PARAM) {
  const auto& e = env.base;
  if (t >= e.t_local) return 0u;
  auto* hdone = reinterpret_cast<unsigned*>(o.home_done);
  if (ep16_load_agent_relaxed(hdone + t) != 0u) return 0u;
  if (!v44_home_ready_rlx(env, o, x, t)) return 0u;
#if DUAL_CTA_E3_QUIET_HT
  v42_acq_sys();
#else
  v42_acq_agent();
#endif
  FI_BG(V1988_FI_CORE, 12u, t);
  V44_HOME(env, o, x, t);
  FI_EG(V1988_FI_CORE, 12u, t);
  if (unsigned long long* tr_f = dual_cta_fresh_sptr(reinterpret_cast<unsigned long long*>(o.trace))) {
    auto* tr = tr_f;
    const unsigned long long now = __builtin_amdgcn_s_memrealtime();
    if (tr[1342u] == 0ull) tr[1342u] = now;
    tr[1343u] = now;
  }
  return 1u;
}

// One Scatter owner scans its deterministic slots for one pass.  Inter-node passes are called first by
// the caller.  Ownership is exclusive, so bucket_done is a readiness value instead of a CAS mutex.
__device__ __forceinline__ unsigned dual_cta_scatter_owned_pass(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned p, unsigned rank, unsigned& pos, unsigned steal_n FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned m = e.rank;
  const unsigned node = v46_is_remote(p) ? ((m >> 3u) ^ 1u) : (m >> 3u);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  if (v42_ld_agent_rlx(pf + V46_SDONE + p) != 0u) return 0u;
  unsigned tb, te;
  v46_pass_range(p, NT, tb, te);
  const unsigned span = (te > tb) ? (te - tb) : 0u;
  // H9 2-Node 16-GPU fix: cover all 8 source ranks (including m and remote partner m^8) so SDONE always retires!
  const unsigned total = 8u * span;
  if (total == 0u) return 0u;
  const unsigned sstride = steal_n ? steal_n : (DUAL_CTA_NSCAT);
  const unsigned me = steal_n ? rank : (rank % (DUAL_CTA_NSCAT));
  const unsigned limit = (DUAL_CTA_READY_GRP_EFF);
  if (pos < me || pos > total) pos = me;
  unsigned attempts = 0u, did = 0u, slot = pos;
  for (; slot < total && attempts < limit; slot += sstride) {
    ++attempts;
    const unsigned r = slot / span;
    const unsigned toff = slot - r * span;
    const unsigned t = tb + toff;
    const unsigned src = node * 8u + r;
    const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
    const unsigned nexp = local_nexp[static_cast<uint64_t>(src) * NT + t];
    if (nexp == 0u) continue;
    unsigned* bdp = reinterpret_cast<unsigned*>(o.bucket_done) + (src * e.capacity + t);
    if (ep16_load_agent_relaxed(bdp) != nexp) continue;
#if DUAL_CTA_R6_SCAT_STEAL
    {
      unsigned won = 0u;
      if (lane == 0u) {
        unsigned ex = nexp;
        won = __hip_atomic_compare_exchange_strong(bdp, &ex, 0xffffffffu, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                                   __HIP_MEMORY_SCOPE_AGENT) ? 1u : 0u;
      }
      if (__builtin_amdgcn_readfirstlane(won) == 0u) continue;
    }
#else
    // Exclusive owner: claim without CAS.  GEMM2's RELEASE publication makes the rows visible.
    __hip_atomic_store(bdp, 0xffffffffu, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
#if DUAL_CTA_R6_SCAT_NOACQ
    asm volatile("buffer_inv sc0\ns_waitcnt vmcnt(0)\n" ::: "memory");
#else
    v42_acq_agent();
#endif
    FI_BG(V1988_FI_CORE, 9u, src * e.capacity + t);
    V45_BUCKET_DATA(env, o, x, src, t, nexp);
    // Per-tile publish: one drain and one release flag for the complete token tile.
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncwarp();
#if V46_R3 >= 2
    __threadfence_system();
#endif
    if (lane == 0u) v46_bucket_flag(env, o, x, src, t);
    FI_EG(V1988_FI_CORE, 9u, src * e.capacity + t);
    __syncwarp();
    if (lane == 0u) {
#if DUAL_CTA_R8_CNT
      __hip_atomic_fetch_add(pf + 369u, nexp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
      const unsigned prev = __hip_atomic_fetch_sub(pf + V46_REM + p, 1u,
                                                   (DUAL_CTA_R6_SCAT_RLX) ? __ATOMIC_RELAXED : __ATOMIC_ACQ_REL,
                                                   __HIP_MEMORY_SCOPE_AGENT);
      if (prev == 1u) {
        v41_st_agent_u32(pf + V46_SDONE + p, 1u);
        auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
        if (auto* trf = dual_cta_fresh_sptr(trace)) trf[1320u + p] = __builtin_amdgcn_s_memrealtime();
      }
    }
    __syncwarp();
    did = 1u;
  }
  pos = (slot < total) ? slot : me;
  return did;
}

__device__ __forceinline__ bool dual_cta_local_work_pending(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned rank, unsigned nworkers, bool do_bucket) {
  const auto& e = env.base;
  const unsigned NT = x.node_tokens;
  const auto* nrdy = reinterpret_cast<const unsigned*>(x.node_ready);
  for (unsigned t = rank; t < NT; t += nworkers)
#if DUAL_CTA_R8_2WAVE
    if (ep16_load_agent_relaxed(nrdy + t) == 0u) return true;
#else
    if (ep16_load_relaxed(nrdy + t) == 0u) return true;
#endif
  const unsigned* hdone = reinterpret_cast<const unsigned*>(o.home_done);
  for (unsigned t = rank; t < e.t_local; t += nworkers)
    if (ep16_load_agent_relaxed(hdone + t) == 0u) return true;
  if (do_bucket) {
    auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
    #pragma unroll
    for (unsigned p = 0u; p < 4u; ++p)
      if (v42_ld_agent_rlx(pf + V46_SDONE + p) == 0u) return true;
  }
  return false;
}

__device__ __forceinline__ bool dual_cta_combine_tail(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker, unsigned nworkers, unsigned prio, bool do_bucket FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned NT = x.node_tokens;
  const unsigned lane = threadIdx.x & 63u;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  const unsigned rank = (worker >= 8u) ? (worker - 8u) : nworkers;
  (void)prio;   // DUAL_CTA is always inter-node-first: q1/q2 Scatter precedes NodeReduce/Home.
  if (rank >= nworkers) return true;
#if DUAL_CTA_E3_PRIO
  __builtin_amdgcn_s_setprio(0);
#endif
  FI_BG(V1988_FI_CORE, 48u, worker);
#if DUAL_CTA_R8_2WAVE
  v42_acq_agent();
#endif
  if (lane == 0u && trace) {
    dual_cta_trace_min(&trace[3000u], __builtin_amdgcn_s_memrealtime());
    v41_st_agent_u32(pf + DUAL_CTA_TAIL_START, 1u);
  }
  const unsigned scatter_rank = dual_cta_scat_rank(worker);
  const bool scatter_owner = ((WEAVE_SCATTER_OWNER) != 0) && do_bucket && scatter_rank < DUAL_CTA_NSCAT;
  constexpr unsigned kNC = (V46_WCOMM) - 8u;
#if DUAL_CTA_R6_SCAT_STEAL || ((WEAVE_SCATTER_OWNER) == 0)
  const bool stealer = do_bucket && !scatter_owner && rank >= kNC && nworkers > kNC;
  const unsigned srank = stealer ? rank - kNC : 0u, nsteal = stealer ? nworkers - kNC : 0u;
#else
  const bool stealer = false;
  const unsigned srank = 0u, nsteal = 0u;
#endif
  const unsigned sp0 = stealer ? srank : scatter_rank;
  unsigned scpos[4] = {sp0, sp0, sp0, sp0};
  const auto start = __builtin_amdgcn_s_memrealtime();
  for (;;) {
    if (!dual_cta_local_work_pending(env, o, x, rank, nworkers, scatter_owner || stealer)) break;
    unsigned did = 0u;
    // Inter-node RDMA returns are streamed first.  q1/q2 Scatter feeds the peer's NodeReduce and the
    // inter-node return engine while the local q0/q3 GEMM2 work is still draining.
    if (scatter_owner) {
      did |= dual_cta_scatter_owned_pass(env, o, x, 1u, scatter_rank, scpos[1], 0u FI_CTX_ARG);
      did |= dual_cta_scatter_owned_pass(env, o, x, 2u, scatter_rank, scpos[2], 0u FI_CTX_ARG);
      did |= dual_cta_scatter_owned_pass(env, o, x, 0u, scatter_rank, scpos[0], 0u FI_CTX_ARG);
      did |= dual_cta_scatter_owned_pass(env, o, x, 3u, scatter_rank, scpos[3], 0u FI_CTX_ARG);
    }
    if (stealer) {
      did |= dual_cta_scatter_owned_pass(env, o, x, 1u, srank, scpos[1], nsteal FI_CTX_ARG);
      did |= dual_cta_scatter_owned_pass(env, o, x, 2u, srank, scpos[2], nsteal FI_CTX_ARG);
      did |= dual_cta_scatter_owned_pass(env, o, x, 0u, srank, scpos[0], nsteal FI_CTX_ARG);
      did |= dual_cta_scatter_owned_pass(env, o, x, 3u, srank, scpos[3], nsteal FI_CTX_ARG);
    }
    // Every owned token is visited once.  Multiple tokens per worker are possible for small grids.
    for (unsigned t = rank; t < NT; t += nworkers) {
      did |= dual_cta_visit_nr_owned(env, o, x, t FI_CTX_ARG);
      if (did && !(DUAL_CTA_E3_QUIET_HT)) break;   // remote-return priority
    }
    if ((DUAL_CTA_E3_QUIET_HT) || !(did & 1u)) {
      for (unsigned t = rank; t < e.t_local; t += nworkers) {
        did |= dual_cta_visit_home_owned(env, o, x, t FI_CTX_ARG);
        if (did && !(DUAL_CTA_E3_QUIET_HT)) break;
      }
    }
    if (!did) {
      unsigned stop = 0u;
      if (lane == 0u) {
        stop = ep16_load_relaxed(reinterpret_cast<unsigned*>(e.error));
        if (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks) {
          v983_error(reinterpret_cast<unsigned*>(e.error), 914u);
          stop = 1u;
        }
      }
      if (__builtin_amdgcn_readlane(stop, 0)) break;
      __builtin_amdgcn_s_sleep((DUAL_CTA_R8_2WAVE) ? 6 : 2);
    }
  }
  if (lane == 0u && trace) {
    dual_cta_trace_max(&trace[3001u], __builtin_amdgcn_s_memrealtime());
    v41_st_agent_u32(pf + DUAL_CTA_TAIL_END, 1u);
  }
  FI_EG(V1988_FI_CORE, 48u, worker);
  return ep16_load_relaxed(reinterpret_cast<unsigned*>(e.error)) == 0u;
}

// -------------------------------------------------------------------------------------------------------------
// v46_combine_loop: prio 0 = NodeReduce > Home > Scatter (v45 order), prio 1 = Scatter > NodeReduce > Home.
// Scatter pass order q1 > q2 > q0 > q3 (the remote passes feed NodeReduce + the inter-node return RDMA).
