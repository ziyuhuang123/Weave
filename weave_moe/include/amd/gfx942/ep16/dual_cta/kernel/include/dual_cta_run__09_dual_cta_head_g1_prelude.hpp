}

// -------------------------------------------------------------------------------------------------------------
// Iron Rule 1 prelude: the W00..W03 half of each pure-compute CTA claims one
// q0 GEMM1 item through the production two-level cursor and executes it with
// the validated four-wave body.  The other half is still draining the bounded
// remote head.  Both halves then rendezvous at the unified s_barrier body.
// -------------------------------------------------------------------------------------------------------------
#if DUAL_CTA_R2X && DUAL_CTA_R2X_PRE4
#include "dual_cta_r2_8wave.hpp"
// DUAL_CTA_R2X_PRE4 prelude: identical claim / accounting to the four-wave prelude below, but (1) the GEMM1 item runs
// on the fused R2X group-0 body (LDS [0, 26368)) with the W00..W03 software barrier, and (2) W00..W03 keep
// claiming q0 items until this CTA's four head-drain waves have published (LDS counter DUAL_CTA_PRE4_FLAG == 4).
__device__ __forceinline__ bool dual_cta_head_g1_prelude(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena FI_CTX_PARAM) {
  const unsigned tid = threadIdx.x & 255u;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u));
  volatile unsigned* flag = reinterpret_cast<volatile unsigned*>(g_v1262_phase_arena + DUAL_CTA_PRE4_FLAG);
  const unsigned n1b = env.ck.ck_intermediate / 128u;
  bool q0_ok = true;
  for (unsigned it = 0u;; ++it) {
    if (tid == 0u) {
      unsigned word = V46_NONE;
      if (it == 0u)
        q0_ok = v46_wait_ge(pf + V46_Q0_RDY, 1u, env, x, 977u) && v41_ld_agent_u32(pf + V46_Q0_RDY) == 1u;
#if DUAL_CTA_R2X_MERGE
      // Large launch: leave q0 to the all-pass merged queue (mode 2).  Small launch: pin mode 3 before the
      // first per-pass q0 claim so the merged queue never contains q0.
      if (it == 0u && q0_ok) {
        if (!dual_ctam_small(env, pf)) q0_ok = false;
        else {
          unsigned e0 = 0u;
          __hip_atomic_compare_exchange_strong(pf + DUAL_CTAM_MODE, &e0, 3u, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT);
          if (e0 != 0u && e0 != 3u) q0_ok = false;
        }
      }
#endif
      if (q0_ok && (it == 0u || *flag < 4u)) {
        const unsigned LE = dual_cta_claim_le(env, pf);
        const unsigned T = pf[V46_T], B = pf[V46_BASE];
        if ((n1b % (V55_N1G)) != 0u) {
          v983_error(reinterpret_cast<unsigned*>(env.base.error), 978u);
        } else {
          const unsigned N = T * (n1b / (V55_N1G));
          const unsigned xx = v55_xcc() & 3u;
          unsigned g = 0u;
          if (dual_cta_claim_work_xcd(pf + V55_G1CX + xx, dual_cta_xcd_slots(N, xx), xx, N, g)) {
            unsigned mt = 0u, n1 = 0u;
            dual_cta_map_g1(pf + V46_OFF(0u), LE, B + T, n1b, g, mt, n1);
            if (mt == B && trace) dual_cta_trace_min(&trace[1308u], __builtin_amdgcn_s_memrealtime());
            word = V46_WORD(V46_ACT_G1, 0u, n1, mt);
          }
        }
      }
      sh[0] = word;
    }
    weave_4wave_barrier_65440(arena);
    const unsigned w = __builtin_amdgcn_readfirstlane(sh[0]);
    if (w == V46_NONE) break;
    const unsigned sub = (w >> 20u) & 0xffu;
    const unsigned mt = w & 0x1ffffu;
    const V964DispatchExt& e = env.base;
    const WeaveCkExt& ck = env.ck;
    const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
    const WeaveMTileDesc d_raw = tiles[mt];
    const unsigned expert_id = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    const unsigned valid_rows = __builtin_amdgcn_readfirstlane(d_raw.valid_rows);
    const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    const unsigned run = ck.ck_route_rows;
    unsigned rk = __builtin_amdgcn_readfirstlane(e.rank), cap = __builtin_amdgcn_readfirstlane(e.capacity);
    unsigned pbw = __builtin_amdgcn_readfirstlane(e.payload_bytes), sgw = __builtin_amdgcn_readfirstlane(e.scale_groups);
    asm volatile("" : "+s"(rk), "+s"(cap), "+s"(pbw), "+s"(sgw));
    const uint64_t pay_u = v46_rfl_u64(reinterpret_cast<const uint64_t*>(e.peer_payload_table)[rk]);
    const uint64_t scl_u = v46_rfl_u64(reinterpret_cast<const uint64_t*>(e.peer_scale_table)[rk]);
    const unsigned rc = rk * cap;
    const unsigned char* recv_payload = reinterpret_cast<const unsigned char*>(pay_u - static_cast<uint64_t>(rc) * pbw);
    const float* recv_scale = reinterpret_cast<const float*>(scl_u - static_cast<uint64_t>(rc) * sgw * 4ull);
    const int32_t* ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
    unsigned g1inc = 0u;
    if (valid_rows != 0u) {
      // R4: wave 0 fills the LDS row table, the four-wave barrier publishes it to W00..W03.
      r2x::rtab_fill(tid, ids, nullptr, (int)valid_rows, [&](int r) { return (int)row_start + r; });
      weave_4wave_barrier_65440(arena);
      #pragma clang loop unroll(disable)
      for (unsigned j = 0u; j < (V55_N1G) && sub + j < n1b; ++j) {
        const unsigned g1_aux = (mt << 16u) | ((sub + j) & 0xffffu);
        FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
        r2x::unit<1, 1>(g_v1262_phase_arena, (int)tid, (int)valid_rows, (int)(sub + j),
                        (int)expert_id, recv_payload, reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
                        reinterpret_cast<const float*>(ck.ck_b_scale), reinterpret_cast<uint8_t*>(ck.ck_quant_output),
                        reinterpret_cast<float*>(ck.ck_quant_scale), nullptr, ck.ck_hidden, ck.ck_intermediate, run,
                        nullptr, nullptr, nullptr, 0u, 0u);
        FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
        ++g1inc;
      }
    }
    if (tid == 0u) {
      const unsigned done_inc = (valid_rows != 0u) ? g1inc : ((sub == 0u) ? n1b : 0u);
      if (done_inc)
        __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.stage1_tile_done) + mt * (V46_NSUB), done_inc,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      const unsigned d = __hip_atomic_fetch_add(pf + V46_G1D, g1inc, __ATOMIC_RELAXED,
                                                __HIP_MEMORY_SCOPE_AGENT) + g1inc;
      if (d == pf[V46_T] * n1b && trace) trace[1312u] = __builtin_amdgcn_s_memrealtime();
    }
    weave_4wave_barrier_65440(arena);
  }
  return true;
}
// W04..W07: one LDS increment per wave once its head drain has been published.
__device__ __forceinline__ void dual_cta_pre4_signal() {
  if ((threadIdx.x & 63u) == 0u)
    __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(g_v1262_phase_arena + DUAL_CTA_PRE4_FLAG), 1u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
}
// Kernel entry, all eight waves present: reset the PRE4 counter and both four-wave barrier counter sets.
__device__ __forceinline__ void dual_cta_pre4_reset() {
  const unsigned t = threadIdx.x;
  if (t < 8u) reinterpret_cast<volatile unsigned*>(g_v1262_phase_arena + 65440u)[t] = 0u;
  if (t == 8u) *reinterpret_cast<volatile unsigned*>(g_v1262_phase_arena + DUAL_CTA_PRE4_FLAG) = 0u;
  __syncthreads();
}
#else
__device__ __forceinline__ void dual_cta_pre4_signal() {}
__device__ __forceinline__ void dual_cta_pre4_reset() {}
__device__ __forceinline__ bool dual_cta_head_g1_prelude(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena FI_CTX_PARAM) {
  const unsigned tid = threadIdx.x & 255u;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u));
  if (tid == 0u) {
    unsigned word = V46_NONE;
    const bool q0_ok = v46_wait_ge(pf + V46_Q0_RDY, 1u, env, x, 977u) &&
                       v41_ld_agent_u32(pf + V46_Q0_RDY) == 1u;
    if (q0_ok) {
      const unsigned LE = dual_cta_claim_le(env, pf);
      const unsigned T = pf[V46_T], B = pf[V46_BASE];
      const unsigned n1b = env.ck.ck_intermediate / 128u;
      if ((n1b % (V55_N1G)) != 0u) {
        v983_error(reinterpret_cast<unsigned*>(env.base.error), 978u);
      } else {
        const unsigned nn1 = n1b / (V55_N1G);
        const unsigned N = T * nn1;
        const unsigned xx = v55_xcc() & 3u;
        const unsigned bound = dual_cta_xcd_slots(N, xx);
        unsigned* cur = pf + V55_G1CX + xx;
        unsigned g = 0u;
        if (dual_cta_claim_work_xcd(cur, bound, xx, N, g)) {
          unsigned mt = 0u, n1 = 0u;
          dual_cta_map_g1(pf + V46_OFF(0u), LE, B + T, n1b, g, mt, n1);
          if (mt == B && trace) dual_cta_trace_min(&trace[1308u], __builtin_amdgcn_s_memrealtime());
          word = V46_WORD(V46_ACT_G1, 0u, n1, mt);
        }
      }
    }
    sh[0] = word;
  }
  weave_4wave_barrier_65440(arena);
  const unsigned w = __builtin_amdgcn_readfirstlane(sh[0]);
  if (w != V46_NONE) {
    const unsigned sub = (w >> 20u) & 0xffu;
    const unsigned mt = w & 0x1ffffu;
    const unsigned n1b = env.ck.ck_intermediate / 128u;
    const V964DispatchExt& e = env.base;
    const WeaveCkExt& ck = env.ck;
    const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
    const WeaveMTileDesc d_raw = tiles[mt];
    const unsigned expert_id = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    const unsigned valid_rows = __builtin_amdgcn_readfirstlane(d_raw.valid_rows);
    const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    const unsigned num_tokens = e.world * e.capacity;
    const unsigned run = ck.ck_route_rows;
    const unsigned rk = __builtin_amdgcn_readfirstlane(e.rank);
    const unsigned cap = __builtin_amdgcn_readfirstlane(e.capacity);
    const unsigned pbw = __builtin_amdgcn_readfirstlane(e.payload_bytes);
    const unsigned sgw = __builtin_amdgcn_readfirstlane(e.scale_groups);
    const uint64_t pay_e = reinterpret_cast<const uint64_t*>(e.peer_payload_table)[rk];
    const uint64_t scl_e = reinterpret_cast<const uint64_t*>(e.peer_scale_table)[rk];
    const uint64_t pay_u = v46_rfl_u64(pay_e), scl_u = v46_rfl_u64(scl_e);
    const unsigned rc = rk * cap;
    const unsigned char* recv_payload = reinterpret_cast<const unsigned char*>(pay_u - static_cast<uint64_t>(rc) * pbw);
    const float* recv_scale = reinterpret_cast<const float*>(scl_u - static_cast<uint64_t>(rc) * sgw * 4ull);
    const int32_t* ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids) + row_start;
    unsigned g1inc = 0u;
    if (valid_rows != 0u) {
      for (unsigned j = 0u; j < (V55_N1G) && sub + j < n1b; ++j) {
        // Validated deep-prefetch 400T wave body: unlike the old zerob schedule,
        // its K-loop has no in-loop vmcnt(0) drain.
        const unsigned g1_aux = (mt << 16u) | ((sub + j) & 0xffffu);
        FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
        if constexpr ((WEAVE_BLOCK_M_L1) == 64u) {
          weave_s1_400t_2x2<64u>(ids, (int32_t)expert_id, recv_payload,
              reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
              reinterpret_cast<const float*>(ck.ck_b_scale),
              reinterpret_cast<uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, sub + j,
              num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
        } else {
          weave_s1_400t_2x2<128u>(ids, (int32_t)expert_id, recv_payload,
              reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
              reinterpret_cast<const float*>(ck.ck_b_scale),
              reinterpret_cast<uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, sub + j,
              num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
        }
        FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
        ++g1inc;
      }
    }
    if (tid == 0u) {
      // This prelude bypasses v46_gemm1_item_n's wrapper.  Publish the exact
      // stage-1 tile completion GEMM2 waits on, including the zero-row case.
      const unsigned done_inc = (valid_rows != 0u) ? g1inc : ((sub == 0u) ? n1b : 0u);
      if (done_inc)
        __hip_atomic_fetch_add(
            reinterpret_cast<unsigned*>(o.stage1_tile_done) + mt * (V46_NSUB), done_inc,
            __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      const unsigned d = __hip_atomic_fetch_add(pf + V46_G1D, g1inc, __ATOMIC_RELAXED,
                                                __HIP_MEMORY_SCOPE_AGENT) + g1inc;
      if (d == pf[V46_T] * n1b && trace) trace[1312u] = __builtin_amdgcn_s_memrealtime();
    }
  }
  weave_4wave_barrier_65440(arena);
  return w != V46_WORD(V46_ACT_END, 1u, 0u, 0u);
}
#endif  // DUAL_CTA_R2X_PRE4

__device__ __forceinline__ bool v46_atrex(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned char* arena FI_CTX_PARAM) {
  const unsigned tid = threadIdx.x & 255u;
  const unsigned grp_sh = v46_grp_sh();
  volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  const unsigned n1b = env.ck.ck_intermediate / 128u;
  const unsigned n2b = o.hidden / 128u;
  const unsigned n2g = v46_n2g(n2b);
#if V55_COALESCE_SCHED
  const unsigned n2c = (n2g == 8u) ? (n2b >> 3u) : ((n2g == 4u) ? (n2b >> 2u) : ((n2g == 2u) ? (n2b >> 1u) : n2b));
#else
  const unsigned n2c = (n2g == 4u) ? (n2b >> 2u) : ((n2g == 2u) ? (n2b >> 1u) : n2b);
#endif
  // the readiness bits `seen` are private to tid0 and live in LDS (65488 + grp_sh, the slot of the
  // unused rdy-wait cache), so no divergent (tid0-only) loop-carried VGPR crosses the GEMM1/GEMM2 bodies
  volatile WeaveBk64LocalU32* seen_sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65488u + grp_sh));
  if (tid == 0u) seen_sh[0] = 0u;
  unsigned last_acq_mt = 0xffffffffu;
  for (;;) {
    weave_4wave_barrier_65440(arena);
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
    weave_4wave_barrier_65440(arena);
    const unsigned w = __builtin_amdgcn_readfirstlane(sh[0]);
    const unsigned act = w >> 30u;
    if (act == V46_ACT_END) return ((w >> 28u) & 3u) == 0u;
    if (act == V46_ACT_IDLE) { __builtin_amdgcn_s_sleep(2); continue; }
    const unsigned q = (w >> 28u) & 3u, sub = (w >> 20u) & 0xffu;
    const unsigned mt = w & 0x1ffffu, s1s = (w >> 17u) & 7u;
    if (act == V46_ACT_G1) {
      v46_gemm1_item(env, o, arena, mt, s1s, sub FI_CTX_ARG);
      if (tid == 0u) {
#if V55_COALESCE_SCHED
        unsigned g1inc = (V55_N1G); if (g1inc > n1b - sub) g1inc = n1b - sub;
#else
        const unsigned g1inc = 1u;
#endif
        const unsigned d = __hip_atomic_fetch_add(pf + V46_G1D + q, g1inc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + g1inc;
        if (d == pf[V46_T + q] * n1b * (V46_NSUB) && trace) trace[1312u + q] = __builtin_amdgcn_s_memrealtime();
      }
    } else {
      if (!v46_gemm2_item(env, o, x, arena, mt, sub, n2g, last_acq_mt, (unsigned*)x.compute_done,
                          q, v54_xcd(), V54_TARG(pf, q) FI_CTX_ARG)) return false;
      if (tid == 0u) {
        const unsigned d = __hip_atomic_fetch_add(pf + V46_G2D + q, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (d == pf[V46_T + q] * n2c && trace) trace[1316u + q] = __builtin_amdgcn_s_memrealtime();
      }
    }
  }
}

// -------------------------------------------------------------------------------------------------------------
// s13 R3: v46-private copy of ep16_bucket_v41_flag with RELEASE (system scope) arrival flags.  The caller has
// issued s_waitcnt vmcnt(0) and ONE __threadfence_system() after all data stores of the batch.
// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void v46_bucket_flag(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned src, unsigned t) {
  const auto& e = env.base;
  const unsigned key = src * e.capacity + t;
  if ((src >> 3u) == (e.rank >> 3u)) {
    auto* ph = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(o.peer_home_arrival_table)[src]);
    __hip_atomic_store(ph + t, 1u, (DUAL_CTA_R6_SCAT_RLX) ? __ATOMIC_RELAXED : __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  } else {
    auto* na = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(x.node_arrival_table)[src & 7u]);
    __hip_atomic_fetch_add(na + t, 1u, (DUAL_CTA_R6_SCAT_RLX) ? __ATOMIC_RELAXED : __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  ep16_st_agent_relaxed(reinterpret_cast<unsigned*>(o.bucket_sent) + key, 1u);
}

// -------------------------------------------------------------------------------------------------------------
// 4-pass streaming scatter (generalizes v45_sweep_mb).  Block = (64-token chunk c, in-node source so), chunk-major.
// A token is claimed by CAS bucket_done: nexp -> 0xffffffff, i.e. only after all its expert rows left GEMM2.
// st bits: 0 = pass plan seen, 1 = local mask empty, 2 = pass globally scattered (SDONE)
