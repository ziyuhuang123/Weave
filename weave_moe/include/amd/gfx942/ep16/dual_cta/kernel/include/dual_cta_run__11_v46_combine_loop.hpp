// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void v46_combine_loop(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker, unsigned prio, bool do_bucket, bool do_node_red, bool do_home FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const unsigned nb_nr = __builtin_amdgcn_readfirstlane((NT + 63u) >> 6u);
  const unsigned nb_h = __builtin_amdgcn_readfirstlane((e.t_local + 63u) >> 6u);
  if (nb_nr > 16u || nb_h > 128u) {   // NT <= 1024 keeps every scatter pass within 128 blocks
    if (lane == 0u) v983_error(reinterpret_cast<unsigned*>(e.error), 975u);
    return;
  }
  uint64_t nr0 = 0ull, nr1 = 0ull, h0 = 0ull, h1 = 0ull;
  if (do_node_red) { nr0 = v44_lowmask(nb_nr < 64u ? nb_nr : 64u); nr1 = v44_lowmask(nb_nr > 64u ? nb_nr - 64u : 0u); }
  if (do_home)     { h0 = v44_lowmask(nb_h < 64u ? nb_h : 64u);    h1 = v44_lowmask(nb_h > 64u ? nb_h - 64u : 0u); }
  unsigned pos_nr = nb_nr ? (worker % nb_nr) : 0u;
  unsigned pos_h = nb_h ? (worker % nb_h) : 0u;
  unsigned seed = __builtin_amdgcn_readfirstlane(worker * 7u);
#if (V46_DBG & 2)
  return;
#endif
  bool scat_live = do_bucket;
  // Official WEAVE_READY_QUEUE=1 is the remote/return-first queue: every
  // combine worker drains ready scatter rows (including S1F direct returns)
  // before NodeReduce/Home.  The other queue modes preserve the caller's
  // phase order, so the knob changes real tail execution rather than only the
  // GEMM2 claim permutation.
  unsigned eprio = prio;
#if WEAVE_READY_QUEUE == 1
  eprio = 1u;
#endif
#if WEAVE_SM0_STREAM_SCHED > 0
  // SM0 stream bias: 1 -> worker 0, 2 -> workers 0..1, 3 -> workers 0..3
  // keep the return/S1F scatter stream saturated; all other workers retain the
  // caller's priority so this is independently observable from READY_QUEUE.
  constexpr unsigned kSm0StreamN = 1u << ((WEAVE_SM0_STREAM_SCHED) - 1u);
  eprio = (worker < kSm0StreamN) ? 1u : prio;
#endif
  // sweep state per pass: a = q1, b = q2, c = q0, d = q3
  uint64_t a0 = 0ull, a1 = 0ull, b0 = 0ull, b1 = 0ull, c0 = 0ull, c1 = 0ull, d0 = 0ull, d1 = 0ull;
  unsigned ap = 0u, as = 0u, bp = 0u, bs = 0u, cp = 0u, cs = 0u, dp = 0u, ds = 0u;
  unsigned sseed = __builtin_amdgcn_readfirstlane(worker * 13u);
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
    if (__builtin_amdgcn_readlane(stop, 0)) return;  // (lane 0 wrote stop)
    unsigned did = 0u;
    if (eprio && scat_live) {
      unsigned r = __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 1u, a0, a1, ap, as, worker, sseed FI_CTX_ARG));
      if (!(r & 1u)) r |= __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 2u, b0, b1, bp, bs, worker, sseed FI_CTX_ARG));
      if (!(r & 1u)) r |= __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 0u, c0, c1, cp, cs, worker, sseed FI_CTX_ARG));
      if (!(r & 1u)) r |= __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 3u, d0, d1, dp, ds, worker, sseed FI_CTX_ARG));
      if ((as & 4u) && (bs & 4u) && (cs & 4u) && (ds & 4u)) scat_live = false;
      if (r & 1u) continue;
    }
    if (nr0 | nr1) {
      const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(nr0, nr1, nb_nr, pos_nr));
      const unsigned r = __builtin_amdgcn_readfirstlane(v45_visit_nr(env, o, x, blk, seed FI_CTX_ARG));
      seed += 1u;
      if (r & 2u) v44_clear_blk(nr0, nr1, blk);
      if (r & 1u) { pos_nr = blk; continue; }
      pos_nr = blk + 1u;
    }
    if ((h0 | h1) && !pf0_seen && v42_ld_agent_rlx(pf + 0u) != 0u) { v42_acq_agent(); pf0_seen = true; }
    if ((h0 | h1) && pf0_seen) {
      const unsigned blk = __builtin_amdgcn_readfirstlane(v44_next_blk(h0, h1, nb_h, pos_h));
      const unsigned r = __builtin_amdgcn_readfirstlane(v45_visit_home(env, o, x, blk, seed FI_CTX_ARG));
      seed += 1u;
      if (r & 2u) v44_clear_blk(h0, h1, blk);
      if (r & 1u) { pos_h = blk; continue; }
      pos_h = blk + 1u;
    }
    if (!eprio && scat_live) {
      unsigned r = __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 1u, a0, a1, ap, as, worker, sseed FI_CTX_ARG));
      if (!(r & 1u)) r |= __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 2u, b0, b1, bp, bs, worker, sseed FI_CTX_ARG));
      if (!(r & 1u)) r |= __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 0u, c0, c1, cp, cs, worker, sseed FI_CTX_ARG));
      if (!(r & 1u)) r |= __builtin_amdgcn_readfirstlane(v46_sweep_pass(env, o, x, 3u, d0, d1, dp, ds, worker, sseed FI_CTX_ARG));
      did |= r & 1u;
      if ((as & 4u) && (bs & 4u) && (cs & 4u) && (ds & 4u)) scat_live = false;
    }
    if (!did) __builtin_amdgcn_s_sleep(2);
  }
}

#include "dual_cta_8wave_dispatch.hpp"   // DUAL_CTA: hardware-s_barrier unified 8-wave Atrex for pure 8/0 CTAs

// -------------------------------------------------------------------------------------------------------------
// v46_main: role dispatch of one wave (called from stage_ep16_turbo_overlap under #if V46_SP)
// -------------------------------------------------------------------------------------------------------------
#ifndef V46_DBG
#define V46_DBG 0
#endif
__device__ __forceinline__ void v46_main(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned cta, unsigned wave FI_CTX_PARAM) {
  const auto& e = env.base;
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  const unsigned lane = threadIdx.x & 63u;
  const bool dual = (e.t_local >= 16u);
  const unsigned N08 = V46_N08, N44 = V46_N44;
  const unsigned ncg = N44 + (dual ? 2u : 1u) * (V46_N80);
  const unsigned NPULL = V46_NPULL, NNR = V46_NNR;
  const unsigned nwf = NPULL + 4u * ncg;   // front-stage and P0-pull workers
  const unsigned ncomb = 4u * ncg + (V46_WCOMM - 8u);   // dense combine workers: cw 8..WCOMM-1 + all compute waves
  unsigned cw = V46_NONE, grp = V46_NONE;
  if (cta < N08) {
    cw = cta * 8u + wave;
  } else if (cta < N08 + N44) {
    if (wave >= 4u) cw = 8u * N08 + 4u * (cta - N08) + (wave - 4u);
    else grp = cta - N08;
  } else {
    const unsigned k = cta - N08 - N44;
    if (dual) grp = N44 + 2u * k + ((wave >= 4u) ? 1u : 0u);
    else if (wave < 4u) grp = N44 + k;
  }
  cw = __builtin_amdgcn_readfirstlane(cw);
  grp = __builtin_amdgcn_readfirstlane(grp);
  if (cw != V46_NONE) {
    if (cw < 4u) {
      ep16_gda_wave4(env, o, x, cw FI_CTX_ARG);
      return;
    }
    if (cw < 8u) {
      FI_BG(V1988_FI_CORE, 45u, cw);
      v41_combine_loop(env, o, x, cw - 4u, 4u, true, false, false, false FI_CTX_ARG);
      FI_EG(V1988_FI_CORE, 45u, cw);
    } else if (cw < V46_CW_POOL) {
#if !(V46_DBG & 4)
      v46_plan_remote(env, o, x, arena, (cw - 8u) >> 2u, V46_NRP FI_CTX_ARG);
#endif
      dual_cta_combine_tail(env, o, x, cw, ncomb, 0u, true FI_CTX_ARG);
    } else if (cw < V46_CW_POOL + NNR) {
      // The NNR pool owns NodeReduce/Home and also participates in the
      // communication-only Scatter drain, always after inter-node passes.
      dual_cta_combine_tail(env, o, x, cw, ncomb, 0u, true FI_CTX_ARG);
    } else {
      const unsigned pw = cw - V46_CW_POOL - NNR;
      // pull order q0 (with the compute groups) -> q3 (local, gated only on LBUILD) -> q1 -> q2: the remote pulls
      // are bounded by the remote RDMA arrival, so pulling the local tail first never delays them
      v45_front_stage(env, o, x, pw, nwf, pw, NPULL FI_CTX_ARG);
      v46_pull_pass(env, o, x, 0u, pw, nwf FI_CTX_ARG);
      v46_pull_pass(env, o, x, 3u, pw, NPULL FI_CTX_ARG);
      v46_pull_pass(env, o, x, 1u, pw, NPULL FI_CTX_ARG);
      v46_pull_pass(env, o, x, 2u, pw, NPULL FI_CTX_ARG);
      dual_cta_combine_tail(env, o, x, cw, ncomb, 1u, true FI_CTX_ARG);
    }
    if (lane == 0u && trace) trace[16u + cta * 16u + 5u] = v983_clock();
    return;
  }
  if (grp == V46_NONE) return;
#if V54_CACHE_S1 && V54_S1_INV == 0
  // v54: one OR per compute CTA, before the front stage and therefore before the plan rendezvous that gates
  // every GEMM item.  If the XCD id does not distinguish all four XCDs the mask stays != 0xF and the
  // narrow-scope acquire is disabled globally (correctness guard, see dual_cta_xcd.hpp).
  if (threadIdx.x == 0u)
    __hip_atomic_fetch_or(reinterpret_cast<unsigned*>(o.plan_flags) + V54_XMASK, 1u << v54_xcd(),
                          __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#endif
  const unsigned wk = NPULL + grp * 4u + (wave & 3u);
  const unsigned head_worker = grp * 4u + (wave & 3u);
  const unsigned head_workers = 4u * ncg;
  const unsigned head_second_workers = 2u * ncg;
  const unsigned head_second_worker = (grp >> 1u) * 4u + (wave & 3u);
  // DUAL_CTA_R2X_NOPRE: skip the four-wave q0 prelude; all eight waves copy the head, then enter the R2X
  // 8-wave Atrex together (the prelude's old 4-wave body held half of every CTA for ~500 us).
  const bool pure_head_split = dual && ((V46_N44) == 0u) && !(DUAL_CTA_R2X_NOPRE);
  // IRON RULE 1: all W00..W07 contribute one remote token at entry.  On the
  // pure-compute layout W00..W03 account and immediately leave; W04..W07 drain
  // the remaining WEAVE_V_HEAD range after publishing the q0 plan.  This keeps
  // every CTA's q0 rendezvous off the tail of the head copy while the other
  // four waves are still issuing remote pulls.
  if (pure_head_split) {
    dual_cta_pre4_reset();
    dual_cta_remote_head_begin(env, o, x, head_worker, head_workers, wave < 4u FI_CTX_ARG);
  } else {
    FI_BG(V1988_FI_CORE, 46u, head_worker);
    dual_cta_remote_head_copy(env, o, x, head_worker, head_workers, env.base.payload_bytes FI_CTX_ARG);
    dual_cta_remote_head_publish(env, o, head_workers FI_CTX_ARG);
    FI_EG(V1988_FI_CORE, 46u, head_worker);
  }
  // HEAD: compute groups contribute only to the 48 B/token local meta record.
  // Payload staging stays on the persistent pull workers, so this group can
  // reach q0 planning and GEMM1 instead of copying every local row first.
  v45_front_stage<false>(env, o, x, wk, nwf, 0u, 1u FI_CTX_ARG);
#if (V46_DBG & 16)
  return;
#endif
  if (!v46_plan_local(env, o, x, arena, grp, ncg FI_CTX_ARG)) return;
  v46_pull_pass(env, o, x, 0u, wk, nwf FI_CTX_ARG);
  if (pure_head_split) {
    if (wave < 4u) {
      // W00..W03: q0 is ready while W04..W07 are still in the head copy.
      // Consume one q0 GEMM1 item with the four-wave body, then the leader
      // builds q3 before the unified eight-wave rendezvous.
      if (!dual_cta_head_g1_prelude(env, o, x, arena FI_CTX_ARG)) return;
      if (grp == 0u && !v46_plan_local_tail(env, o, x, arena FI_CTX_ARG)) return;
    } else {
      dual_cta_remote_head_finish(env, o, x, head_worker, head_second_worker,
                             head_workers, head_second_workers FI_CTX_ARG);
      dual_cta_pre4_signal();
    }
  } else if (grp == 0u && !v46_plan_local_tail(env, o, x, arena FI_CTX_ARG)) {
    return;
  }
#if (V46_DBG & 1)
  const bool ok = true;
#elif DUAL_CTA_8W_ACTIVE && ((V46_N44) == 0)
  // Pure-compute layout: every CTA outside the 0/8 comm prefix is an 8/0
  // compute CTA.  The 8-wave path requires the dual group (t_local >= 16);
  // rejecting a single-group launch here keeps every s_barrier reached by all
  // eight waves.  Compiling out the unreachable 4-wave matmul also prevents the
  // allocator from merging its live ranges into the 8-wave kernel body.
  if (!dual) {
    v983_error(reinterpret_cast<unsigned*>(e.error), 976u);
    return;
  }
  const bool ok = dual_cta_atrex8(env, o, x, arena FI_CTX_ARG);
#elif DUAL_CTA_8W_ACTIVE
  // Mixed layout: 8/0 CTAs use the unified hardware-s_barrier body.  A 4/4 CTA
  // has only W00..W03 compute threads here; W04..W07 already took their comm
  // role above.  DUAL_CTA_R2X_44 gives those four waves the full sequential R2 item
  // with its own four-wave software rendezvous.
  const bool is_8w = dual && cta >= (V46_N08 + V46_N44);
#if DUAL_CTA_R2X_44
  const bool ok = is_8w
      ? dual_cta_atrex8(env, o, x, arena FI_CTX_ARG)
      : dual_cta_atrex4_r2(env, o, x, arena FI_CTX_ARG);
#else
  const bool ok = is_8w
      ? dual_cta_atrex8(env, o, x, arena FI_CTX_ARG)
      : v46_atrex(env, o, x, arena FI_CTX_ARG);
#endif
#else
  const bool ok = v46_atrex(env, o, x, arena FI_CTX_ARG);
#endif
  if ((threadIdx.x & 255u) == 0u && trace) {
    trace[16u + cta * 16u + 9u] = trace[1312u];
    trace[16u + cta * 16u + 10u] = v983_clock();
  }
  if (!ok) return;
  // IRON RULE 3: every one of the eight compute waves enters the zero-CAS
  // private-shard Combine tail.  These workers are never Scatter owners.
  dual_cta_combine_tail(env, o, x, V46_WCOMM + grp * 4u + (wave & 3u), ncomb, 0u, true FI_CTX_ARG);
  if ((threadIdx.x & 255u) == 0u && trace) trace[16u + cta * 16u + 11u] = v983_clock();
}

#include "dual_cta_8wave_dispatch.hpp"
#include "dual_cta_r8.hpp"
#if DUAL_CTA_PATHB
// =============================================================================================================
// v46_main_pathb: Production 2-Node 16xMI308X Path B (160 CTAs x 256 threads, 32 KiB dynamic LDS).
// Supports ALL THREE MI308X CU wave-split modes with zero deadlock and full compute saturation:
//   WEAVE_CU_WAVE_SPLIT = 0 (auto) / 2 (4-4): NCOMM_CTA comm CTAs on CUs [0..NCOMM_CTA) paired with compute CTAs
//   WEAVE_CU_WAVE_SPLIT = 1 (0-8):            4 comm CTAs (GDA/RX/plan_remote/pull) + 156 compute CTAs (76 pure 0-8 CUs)
//   WEAVE_CU_WAVE_SPLIT = 3 (8-0):            4 dedicated 8-comm CUs (cta 0..3 & 80..83) + 76 pure 0-8 compute CUs
// Deadlock-free ordering: compute CTAs run v45_front_stage<false> FIRST (publishing local meta PROGRESS_MAGIC)
// before plan_local -> pull q0 -> plan_local_tail(grp 0) -> dual_cta_remote_head_copy -> dual_cta_atrex4_r8 -> dual_cta_combine_tail.
// =============================================================================================================
__device__ __forceinline__ void v46_main_pathb(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned cta, unsigned wave FI_CTX_PARAM) {
  const auto& e = env.base;
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  const unsigned lane = threadIdx.x & 63u;
  constexpr unsigned NCTA = 160u;
  constexpr unsigned NCOMM_CTA = DUAL_CTA_PB_NCOMM_CTA;
  constexpr unsigned NCG = NCTA - NCOMM_CTA;
  constexpr unsigned NWCOMM = 4u * NCOMM_CTA;
  constexpr unsigned NRP = V46_NRP;
  constexpr unsigned NNR_CTA = DUAL_CTA_PB_NNR_CTA;
  constexpr unsigned NPULL = V46_NPULL;
  constexpr unsigned nwf = NPULL + 4u * NCG;
  constexpr unsigned ncomb = 4u * NCG + (NWCOMM - 8u);

  unsigned cidx = V46_NONE, grp = V46_NONE;
#if (WEAVE_CU_WAVE_SPLIT) == 3
  // 8-0 mode: pair comm CTAs on the same physical CUs (cta 0..K-1 and cta 80..80+(NCOMM-K)-1)
  constexpr unsigned K0 = (NCOMM_CTA + 1u) / 2u;
  constexpr unsigned K1 = NCOMM_CTA - K0;
  if (cta < K0) {
    cidx = cta;
  } else if (cta >= 80u && cta < 80u + K1) {
    cidx = K0 + (cta - 80u);
  } else if (cta < 80u) {
    grp = cta - K0;
  } else {
    grp = (80u - K0) + (cta - (80u + K1));
  }
#else
  if (cta < NCOMM_CTA) cidx = cta;
  else grp = cta - NCOMM_CTA;
#endif
  cidx = __builtin_amdgcn_readfirstlane(cidx);
  grp = __builtin_amdgcn_readfirstlane(grp);

  // Zero VGPRs live across dual_cta_atrex4_r8: keep role/idx strictly in SGPRs and recompute tail_w/tail_prio after GEMM!
  unsigned do_gemm_u = 0u, gemm_role = 0u, gemm_idx = 0u;
  if (cidx != V46_NONE) {
    const unsigned cw = __builtin_amdgcn_readfirstlane(cidx * 4u + wave);
    if (cidx == 0u) {
      ep16_gda_wave4(env, o, x, wave FI_CTX_ARG);
      return;
    }
    if (cidx == 1u) {
      FI_BG(V1988_FI_CORE, 45u, cw);
      v41_combine_loop(env, o, x, wave, 4u, true, false, false, false FI_CTX_ARG);
      FI_EG(V1988_FI_CORE, 45u, cw);
      if (lane == 0u && trace) trace[16u + cta * 16u + 5u] = v983_clock();
      return;
    } else if (cidx < 2u + NRP) {
      v46_plan_remote(env, o, x, arena, cidx - 2u, NRP FI_CTX_ARG);
      do_gemm_u = ((DUAL_CTA_R8_HYB_EFF) > 0 && cidx >= (DUAL_CTA_R8_HYB_LO)) ? 1u : 0u; gemm_role = 1u; gemm_idx = cidx;
    } else if (cidx < 2u + NRP + NNR_CTA) {
      // Dedicated streaming Reduce CTA (WEAVE_REDUCE_WARPS > 0): skips GEMM and runs NR/Home during Middle!
    } else {
      const unsigned pw = __builtin_amdgcn_readfirstlane((cidx - (2u + NRP + NNR_CTA)) * 4u + wave);
      v45_front_stage(env, o, x, pw, nwf, pw, NPULL FI_CTX_ARG);
      v46_pull_pass(env, o, x, 0u, pw, nwf FI_CTX_ARG);
      v46_pull_pass(env, o, x, 3u, pw, NPULL FI_CTX_ARG);
      v46_pull_pass(env, o, x, 1u, pw, NPULL FI_CTX_ARG);
      v46_pull_pass(env, o, x, 2u, pw, NPULL FI_CTX_ARG);
      do_gemm_u = ((DUAL_CTA_R8_HYB_EFF) > 0 && cidx >= (DUAL_CTA_R8_HYB_LO)) ? 1u : 0u; gemm_role = 1u; gemm_idx = cidx;
    }
  } else {
    // Compute CTA (grp in [0, NCG)): stage local meta FIRST (zero RDMA circular wait!), then plan_local + q0 pull + head pull
    const unsigned wk = __builtin_amdgcn_readfirstlane(NPULL + grp * 4u + wave);
    const unsigned head_worker = __builtin_amdgcn_readfirstlane(grp * 4u + wave);
    const unsigned head_workers = 4u * NCG;
    v45_front_stage<false>(env, o, x, wk, nwf, 0u, 1u FI_CTX_ARG);
    if (!v46_plan_local(env, o, x, arena, grp, NCG FI_CTX_ARG)) return;
    v46_pull_pass(env, o, x, 0u, wk, nwf FI_CTX_ARG);
    if (grp == 0u && !v46_plan_local_tail(env, o, x, arena FI_CTX_ARG)) return;
#if !DUAL_CTA_R8_2WAVE
    FI_BG(V1988_FI_CORE, 46u, head_worker);
    dual_cta_remote_head_copy(env, o, x, head_worker, head_workers, env.base.payload_bytes FI_CTX_ARG);
    __syncthreads();
    if (wave == 0u) dual_cta_remote_head_publish_n(env, o, head_workers, 4u FI_CTX_ARG);
    FI_EG(V1988_FI_CORE, 46u, head_worker);
#else
    __syncthreads();
#endif
    if (threadIdx.x == 0u && trace) trace[16u + cta * 16u + 8u] = v983_clock();
    do_gemm_u = 1u; gemm_role = 0u; gemm_idx = grp;
  }
  do_gemm_u = __builtin_amdgcn_readfirstlane(do_gemm_u);
  gemm_role = __builtin_amdgcn_readfirstlane(gemm_role);
  gemm_idx = __builtin_amdgcn_readfirstlane(gemm_idx);
  if (do_gemm_u) {
    const bool ok = dual_cta_atrex4_r8(env, o, x, arena, gemm_role, gemm_idx FI_CTX_ARG);
    if (gemm_role == 0u && threadIdx.x == 0u && trace) {
      trace[16u + blockIdx.x * 16u + 9u] = trace[1312u];
      trace[16u + blockIdx.x * 16u + 10u] = v983_clock();
    }
    if (!ok) return;
  }
  // Recompute tail worker id purely from SGPRs (blockIdx.x + readfirstlane(threadIdx.x>>6)) -> ZERO VGPRs live across GEMM!
  const unsigned cta2 = blockIdx.x;
  const unsigned w2 = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6u);
  unsigned tail_w = 0u, tail_prio = 0u;
  bool is_comm2 = false;
#if (WEAVE_CU_WAVE_SPLIT) == 3
  if (cta2 < K0) { is_comm2 = true; tail_w = cta2 * 4u + w2; }
  else if (cta2 >= 80u && cta2 < 80u + K1) { is_comm2 = true; tail_w = (K0 + cta2 - 80u) * 4u + w2; }
  else { const unsigned g2 = (cta2 < 80u) ? (cta2 - K0) : ((80u - K0) + (cta2 - (80u + K1))); tail_w = NWCOMM + g2 * 4u + w2; }
#else
  if (cta2 < NCOMM_CTA) { is_comm2 = true; tail_w = cta2 * 4u + w2; }
  else { tail_w = NWCOMM + (cta2 - NCOMM_CTA) * 4u + w2; }
#endif
  tail_prio = is_comm2 ? 1u : 0u;
  dual_cta_combine_tail(env, o, x, __builtin_amdgcn_readfirstlane(tail_w), ncomb, __builtin_amdgcn_readfirstlane(tail_prio), true FI_CTX_ARG);
  if (is_comm2) {
    if ((threadIdx.x & 63u) == 0u && trace) trace[16u + cta2 * 16u + 5u] = v983_clock();
  } else if (threadIdx.x == 0u && trace) {
    trace[16u + cta2 * 16u + 11u] = v983_clock();
  }
}
#endif

