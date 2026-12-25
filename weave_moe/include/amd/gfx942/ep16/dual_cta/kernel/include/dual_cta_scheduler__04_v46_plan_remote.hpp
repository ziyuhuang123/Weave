  // (D3) scatter the local tail (q3), then publish the full local plan.
  const unsigned ntok = 8u * NT;
  for (unsigned idx = tid; idx < ntok; idx += 256u) {
    const unsigned so = idx / NT, t = idx - so * NT, src = ln * 8u + so;
    if (t < TS || t >= src_rows[src]) continue;
    if (local_nexp[static_cast<uint64_t>(src) * NT + t] == 0u) continue;
    const auto* tm = reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[src] + 64ull) + t;
    uint4 v0, v1, v2;
    v41_ld3_sc1_u4(reinterpret_cast<const unsigned char*>(tm) + 0u,
                   reinterpret_cast<const unsigned char*>(tm) + 16u,
                   reinterpret_cast<const unsigned char*>(tm) + 32u, v0, v1, v2);
    v46_tok_scatter(env, o, v0, v1, v2, src, t, pf + V46_CNT(3u));
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    const unsigned d = __hip_atomic_fetch_add(pf + V46_LS_CNT, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d == 1u) {
      if (v41_ld_agent_u32(pf + V46_REM + 3u) == 0u) v41_st_agent_u32(pf + V46_SDONE + 3u, 1u);
      v41_st_agent_u32(pf + V46_LOCAL_RDY, 1u);
      if (trace) { trace[1380u] = __builtin_amdgcn_s_memrealtime(); trace[1302u] = trace[1380u]; }
    }
  }
  FI_EG(V1988_FI_CORE, 18u, 0u);
  return true;
}


// -------------------------------------------------------------------------------------------------------------
// v46_plan_remote: NRP comm 4-wave groups (rg = 0 leads).  Waits ONLY for LBUILD and the 8 remote metas.
// Builds q1 (t < TSR) and q2 (t >= TSR) at the aligned descriptor NDESC / row NROW, scatters their ids, publishes
// P1_PLAN.  Loads are batched 4 tokens per thread (one s_waitcnt per batch of 4 sc1 loads).
// sort_stats (s13 instrumentation) = {valid rows q0..q3, padded row span incl. gaps, descriptor span, LE}.
// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void v46_plan_remote(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned rg, unsigned nrg FI_CTX_PARAM) {
  const auto& e = env.base;
  const auto& ck = env.ck;
  unsigned tid = threadIdx.x & 255u;
  asm volatile("" : "+v"(tid));
  const unsigned NT = x.node_tokens, m = e.rank, rn = (m >> 3u) ^ 1u;
  const unsigned LE = ck.ck_local_experts;
  const unsigned RR = ck.ck_route_rows;
  const unsigned TSR = v46_tsr(NT);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* src_rows = reinterpret_cast<unsigned*>(e.source_bucket_rows);
  const auto* peer_prog_tbl = reinterpret_cast<const uint64_t*>(e.peer_progress_table);
  const auto* peer_meta_tbl = reinterpret_cast<const uint64_t*>(e.peer_meta_table);
  auto* local_nexp = reinterpret_cast<unsigned*>(o.home_slots);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  unsigned ok = 1u;
  if (tid == 0u) ok = (v46_wait_ge(pf + V46_LBUILD, 1u, env, x, 960u) && v41_ld_agent_u32(pf + V46_LBUILD) == 1u) ? 1u : 0u;
  if (tid < 8u) {
    const unsigned src = rn * 8u + tid;
    if (v46_wait_magic(reinterpret_cast<const unsigned*>(peer_prog_tbl[src]), env, x, 961u)) {
      const uint64_t tl = v41_ld_sc1_u64(reinterpret_cast<const void*>(peer_meta_tbl[src]));
      src_rows[src] = static_cast<unsigned>(tl);   // every rg writes the same value
    }
  }
  __builtin_amdgcn_s_waitcnt(0);
  ok = v46_bcast(ok && !ep16_load_relaxed((unsigned*)e.error) ? 1u : 0u, arena);
  v42_acq_agent();   // every wave: drop any L1 line of src_rows / local_nexp cached by a co-resident group
  if (!ok) return;
  FI_BG(V1988_FI_CORE, 18u, rg);
  if (rg == 0u && tid == 0u && trace) { trace[1301u] = __builtin_amdgcn_s_memrealtime(); }   // all 16 metas
  const unsigned G = nrg * 256u, g = rg * 256u + tid;
  const unsigned ntok = 8u * NT;
  // ---- histogram (4 tokens / thread / batch) ----
  unsigned r1 = 0u, r2 = 0u;
  for (unsigned b0 = g; b0 < ntok; b0 += 4u * G) {
    unsigned so[4], tt[4];
    bool live[4];
    const unsigned char* tp[4];
    #pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) {
      const unsigned idx = b0 + j * G;
      const unsigned s = (idx < ntok) ? (idx / NT) : 0u;
      const unsigned t = (idx < ntok) ? (idx - s * NT) : 0u;
      so[j] = s; tt[j] = t;
      live[j] = (idx < ntok) && (t < src_rows[rn * 8u + s]);
      tp[j] = reinterpret_cast<const unsigned char*>(reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[rn * 8u + s] + 64ull) + (live[j] ? t : 0u));
    }
    uint4 a0, a1, a2, a3, c0, c1, c2, c3;
    v41_ld4_sc1_u4(tp[0], tp[1], tp[2], tp[3], a0, a1, a2, a3);
    v41_ld4_sc1_u4(tp[0] + 16u, tp[1] + 16u, tp[2] + 16u, tp[3] + 16u, c0, c1, c2, c3);
    #pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) {
      const unsigned idx = b0 + j * G;
      if (idx >= ntok) continue;
      const uint4 va = (j == 0u) ? a0 : ((j == 1u) ? a1 : ((j == 2u) ? a2 : a3));
      const uint4 vc = (j == 0u) ? c0 : ((j == 1u) ? c1 : ((j == 2u) ? c2 : c3));
      const unsigned pj = (tt[j] < TSR) ? 1u : 2u;
      const unsigned nexp = live[j] ? v46_tok_hist(va, vc, e.topk, m, LE, pf + V46_CNT(pj)) : 0u;
      local_nexp[static_cast<uint64_t>(rn * 8u + so[j]) * NT + tt[j]] = nexp;
      if (nexp) { if (pj == 1u) ++r1; else ++r2; }
    }
  }
  r1 = v46_wave_sum(r1);
  r2 = v46_wave_sum(r2);
  if ((threadIdx.x & 63u) == 0u) {
    if (r1) __hip_atomic_fetch_add(pf + V46_REM + 1u, r1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (r2) __hip_atomic_fetch_add(pf + V46_REM + 2u, r2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    __hip_atomic_fetch_add(pf + V46_P1_HCNT, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  }
  // ---- leader builds q1 + q2 (the plan header line is NOT touched: it shares a line with q0's descriptors) ----
  if (rg == 0u) {
    unsigned bok = 0u;
    if (tid == 0u) {
      if (v46_wait_ge(pf + V46_P1_HCNT, nrg, env, x, 962u)) {
        auto* descs = reinterpret_cast<WeaveMTileDesc*>(ck.ck_a + 64u);
        unsigned row = pf[V46_NROW], nt = pf[V46_NDESC], vsum = 0u;
        bool b = v46_build_pass(pf, descs, 1u, LE, row, nt, RR, vsum);
        b = v46_build_pass(pf, descs, 2u, LE, row, nt, RR, vsum) && b;
        pf[V46_NROW] = row;
        pf[V46_NDESC] = nt;
        if (e.sort_stats) {
          auto* ss = reinterpret_cast<unsigned*>(e.sort_stats);
          ss[0] = pf[V46_VROWS] + vsum;
          ss[1] = row;
          ss[2] = nt;
          ss[3] = LE;
        }
        if (!b) v983_error((unsigned*)e.error, 963u);
        bok = b ? 1u : 0u;
      }
    }
    bok = v46_bcast(bok, arena);
    if (bok) {
      v46_pad_pass(env, o, pf, 1u, LE, tid, arena);
      v46_pad_pass(env, o, pf, 2u, LE, tid, arena);
    }
    if (tid == 0u) {
      __threadfence();
      v41_st_agent_u32(pf + V46_P1_BUILD, bok ? 1u : 2u);
    }
  }
  ok = 1u;
  if (tid == 0u) ok = (v46_wait_ge(pf + V46_P1_BUILD, 1u, env, x, 964u) && v41_ld_agent_u32(pf + V46_P1_BUILD) == 1u) ? 1u : 0u;
  if (v46_bcast(ok, arena) == 0u) { FI_EG(V1988_FI_CORE, 18u, rg); return; }
  // ---- scatter ids (4 tokens / thread / batch) ----
  for (unsigned b0 = g; b0 < ntok; b0 += 4u * G) {
    unsigned so[4], tt[4];
    bool live[4];
    const unsigned char* tp[4];
    #pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) {
      const unsigned idx = b0 + j * G;
      const unsigned s = (idx < ntok) ? (idx / NT) : 0u;
      const unsigned t = (idx < ntok) ? (idx - s * NT) : 0u;
      so[j] = s; tt[j] = t;
      live[j] = (idx < ntok) && (t < src_rows[rn * 8u + s]) &&
                (local_nexp[static_cast<uint64_t>(rn * 8u + s) * NT + t] != 0u);
      tp[j] = reinterpret_cast<const unsigned char*>(reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[rn * 8u + s] + 64ull) + (live[j] ? t : 0u));
    }
    const uint64_t anyl = __ballot(live[0] || live[1] || live[2] || live[3]);
    if (anyl == 0ull) continue;
    uint4 a0, a1, a2, a3, c0, c1, c2, c3, w0, w1, w2, w3;
    v41_ld4_sc1_u4(tp[0], tp[1], tp[2], tp[3], a0, a1, a2, a3);
    v41_ld4_sc1_u4(tp[0] + 16u, tp[1] + 16u, tp[2] + 16u, tp[3] + 16u, c0, c1, c2, c3);
    v41_ld4_sc1_u4(tp[0] + 32u, tp[1] + 32u, tp[2] + 32u, tp[3] + 32u, w0, w1, w2, w3);
    #pragma unroll
    for (unsigned j = 0u; j < 4u; ++j) {
      if (!live[j]) continue;
      const uint4 va = (j == 0u) ? a0 : ((j == 1u) ? a1 : ((j == 2u) ? a2 : a3));
      const uint4 vc = (j == 0u) ? c0 : ((j == 1u) ? c1 : ((j == 2u) ? c2 : c3));
      const uint4 vw = (j == 0u) ? w0 : ((j == 1u) ? w1 : ((j == 2u) ? w2 : w3));
      v46_tok_scatter(env, o, va, vc, vw, rn * 8u + so[j], tt[j], pf + V46_CNT((tt[j] < TSR) ? 1u : 2u));
    }
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    const unsigned d = __hip_atomic_fetch_add(pf + V46_P1_SCNT, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d == nrg) {
      if (v41_ld_agent_u32(pf + V46_REM + 1u) == 0u) v41_st_agent_u32(pf + V46_SDONE + 1u, 1u);
      if (v41_ld_agent_u32(pf + V46_REM + 2u) == 0u) v41_st_agent_u32(pf + V46_SDONE + 2u, 1u);
      v41_st_agent_u32(pf + V46_P1_PLAN, 1u);
      if (trace) trace[1381u] = __builtin_amdgcn_s_memrealtime();
    }
  }
  FI_EG(V1988_FI_CORE, 18u, rg);
}

#include "dual_cta_xcd.hpp"   // v58: Fleet 4-XCD home queues + narrow-scope acquire (macro-gated)
#include "dual_cta_run.hpp"  // pull / GEMM items / Atrex / 4-pass scatter / combine / role dispatch
