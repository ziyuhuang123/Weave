#if !V44_COMBINE || !V44_FASTTOK || !V44_QUIET
#error "V45_TAIL requires -DV44_COMBINE=1 -DV44_FASTTOK=1 -DV44_QUIET=1"
#endif
#ifndef V45_TRIES
#define V45_TRIES 3u
#endif
#ifndef V45_SEL_WIN
#define V45_SEL_WIN 16u
#endif
#ifndef V45_SCAT_FAST
#define V45_SCAT_FAST 1
#endif
#ifndef V45_NR_FAST
#define V45_NR_FAST 1
#endif
#ifndef V45_SCAT_CLAIM
#define V45_SCAT_CLAIM 8u
#endif
#ifndef V45_PRIO
#define V45_PRIO 1
#endif
static_assert(V45_SCAT_CLAIM >= 1u && V45_SCAT_CLAIM <= 64u, "V45_SCAT_CLAIM in 1..64");

// Official WEAVE_SCATTER_STAGING: 0 = SC1, 1 = SC0, 2 = SC0|SC1 write-through.
#define V45_SC01 17
__device__ void v45_raw_buf_store_i32x4(WeaveI32x4 vdata, WeaveI32x4 srsrc, int32_t voffset, int32_t soffset,
                                        int32_t aux) __asm("llvm.amdgcn.raw.buffer.store.v4i32");
__device__ __forceinline__ WeaveI32x4 v45_i4(uint4 v) {
  WeaveI32x4 r;
  r[0] = static_cast<int32_t>(v.x); r[1] = static_cast<int32_t>(v.y);
  r[2] = static_cast<int32_t>(v.z); r[3] = static_cast<int32_t>(v.w);
  return r;
}
__device__ __forceinline__ void v45_bst(WeaveI32x4 rs, uint32_t voff, uint4 v) {
  v45_raw_buf_store_i32x4(v45_i4(v), rs, static_cast<int32_t>(voff), 0, V45_SC01);
}

// ---------------------------------------------------------------------------------------------
// T4: NodeReduce with compiler-tracked sc0 sc1 stores (arithmetic identical to v44_node_reduce_fast)
// ---------------------------------------------------------------------------------------------
#if V45_NR_FAST
__device__ __forceinline__ void v45_node_reduce_fast(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned t) {
  const unsigned lane = threadIdx.x & 63u;
  const unsigned H = o.hidden, NT = x.node_tokens;
  const unsigned mask = __builtin_amdgcn_readfirstlane(reinterpret_cast<const unsigned*>(x.node_rank_mask)[t]);
  const uint32_t rsb = NT * H * 2u;
  const WeaveI32x4 rp = weave_make_buf_rsrc(reinterpret_cast<const void*>(x.node_partial), 8u * rsb);
  const WeaveI32x4 ro = weave_make_buf_rsrc(reinterpret_cast<uint16_t*>(x.node_output) + static_cast<uint64_t>(t) * H, H * 2u);
  const uint32_t tb = t * H * 2u;
  constexpr unsigned kHalf = 512u;
  constexpr unsigned kNH = ((WEAVE_COMBINE_SYNC_CHUNK) >= 512) ? ((WEAVE_COMBINE_SYNC_CHUNK) / kHalf) : 8u;
  constexpr bool kColSync = ((WEAVE_COMBINE_SYNC_CHUNK) >= 512 && (WEAVE_COMBINE_SYNC_CHUNK) < 4096);
  static_assert(kNH >= 1u && kNH <= 8u, "combine chunk / 512 in 1..8");
  unsigned col = lane * 8u;
  for (; col + (kNH - 1u) * kHalf < H; col += kNH * kHalf) {
    #pragma unroll
    for (unsigned hh = 0u; hh < kNH; ++hh) {
      uint4 a[8];
      #pragma unroll
      for (unsigned q = 0u; q < 8u; ++q) {
        a[q] = make_uint4(0u, 0u, 0u, 0u);
        if ((mask >> q) & 1u) a[q] = v44_bld(rp, q * rsb + tb + (col + hh * kHalf) * 2u);
      }
      float sa[8] = {};
      #pragma unroll
      for (unsigned q = 0u; q < 8u; ++q) v42_acc_bf16x8(sa, a[q], ((mask >> q) & 1u) != 0u);
      v45_bst(ro, (col + hh * kHalf) * 2u, v44_pack_bf16x8(sa));
    }
    if (kColSync) { ep16_vmcnt0(); __syncwarp(); }
  }
  for (; col < H; col += kHalf) {
    uint4 a[8];
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) {
      a[q] = make_uint4(0u, 0u, 0u, 0u);
      if ((mask >> q) & 1u) a[q] = v44_bld(rp, q * rsb + tb + col * 2u);
    }
    float sa[8] = {};
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) v42_acc_bf16x8(sa, a[q], ((mask >> q) & 1u) != 0u);
    v45_bst(ro, col * 2u, v44_pack_bf16x8(sa));
  }
  ep16_vmcnt0();
  __syncwarp();
  if (lane == 0u) ep16_st_sys_relaxed(reinterpret_cast<unsigned*>(x.node_ready) + t, 1u);
  __syncwarp();
  (void)env;
}
#define V45_NODE_REDUCE(env, o, x, t) v45_node_reduce_fast(env, o, x, t)
#else
#define V45_NODE_REDUCE(env, o, x, t) V44_NODE_REDUCE(env, o, x, t)
#endif

// ---------------------------------------------------------------------------------------------
// T1: rotated single-token claim with immediate retry
// ---------------------------------------------------------------------------------------------
// st: 0 = complete / out of range, 1 = ready & unclaimed, 2 = not ready or owned by another wave.
// Returns the ballot of tokens this wave now owns (0 or one bit).  `cand` is lane-uniform.
__device__ __forceinline__ uint64_t v45_claim_one(unsigned* claim_word, unsigned st, unsigned seed) {
  const unsigned lane = threadIdx.x & 63u;
  uint64_t cand = v42_ballot_eq(st, 1u);
  #pragma unroll 1
  for (unsigned tr = 0u; tr < V45_TRIES && cand != 0ull; ++tr) {
    const unsigned pc = __builtin_amdgcn_readfirstlane((unsigned)__builtin_popcountll(cand));
    const unsigned win = (pc < V45_SEL_WIN) ? pc : V45_SEL_WIN;
    const unsigned sel = __builtin_amdgcn_readfirstlane((seed + tr) % win);
    const bool pick = (((cand >> lane) & 1ull) != 0ull) && (v44_mbcnt(cand) == sel);
    unsigned won = 0u;
    if (pick)
      won = ((__hip_atomic_fetch_or(claim_word, 0x80000000u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) &
              0x80000000u) == 0u) ? 1u : 0u;
    const uint64_t w = v42_ballot_eq(won, 1u);
    if (w) return w;
    cand &= ~v42_ballot_eq(pick ? 1u : 0u, 1u);   // that token is owned elsewhere -> next candidate now
  }
  return 0ull;
}

__device__ __forceinline__ unsigned v45_visit_nr(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned blk, unsigned seed FI_CTX_PARAM) {
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned t = blk * 64u + lane;
  auto* nrdy = reinterpret_cast<unsigned*>(x.node_ready);
  unsigned st = 0u;
  if (t < NT && !ep16_load_relaxed(nrdy + t)) {
    st = 2u;
    if ((ep16_load_relaxed(nrdy + NT + t) & 0x80000000u) == 0u &&
        v42_ld_sys_rlx(reinterpret_cast<const unsigned*>(x.node_arrival) + t) >=
            reinterpret_cast<const unsigned*>(x.node_expected)[t])
      st = 1u;
  }
  uint64_t mm = v45_claim_one(nrdy + NT + (t < NT ? t : 0u), st, seed);
  const uint64_t open = v44_ballot_nz(st) & ~mm;
  const unsigned did = mm ? 1u : 0u;
  if (mm) V44_CLAIM_ACQ();
  while (mm) {
    const unsigned l = (unsigned)__builtin_ctzll(mm);
    mm &= (mm - 1ull);
    const unsigned t2 = blk * 64u + l;
    FI_BG(V1988_FI_CORE, 41u, t2);
    V45_NODE_REDUCE(env, o, x, t2);
    FI_EG(V1988_FI_CORE, 41u, t2);
  }
  if (did && o.trace) {
    // Separate production window: NodeReduce published node_ready, which is
    // the gate the GDA return engine waits on.  Slot 1340 is first production,
    // 1341 is most recent production; do not sum these with RX/TX counters.
    auto* tr = reinterpret_cast<unsigned long long*>(o.trace);
    const unsigned long long now = __builtin_amdgcn_s_memrealtime();
    if (tr[1340u] == 0ull) tr[1340u] = now;
    tr[1341u] = now;
  }
  return did | (open ? 0u : 2u);
}

__device__ __forceinline__ unsigned v45_visit_home(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned blk, unsigned seed FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned t = blk * 64u + lane;
  auto* hdone = reinterpret_cast<unsigned*>(o.home_done);
  unsigned st = 0u;
  if (t < e.t_local && !ep16_load_agent_relaxed(hdone + t)) {
    st = 2u;
    if ((ep16_load_agent_relaxed(hdone + e.t_local + t) & 0x80000000u) == 0u && v44_home_ready_rlx(env, o, x, t))
      st = 1u;
  }
  uint64_t mm = v45_claim_one(hdone + e.t_local + (t < e.t_local ? t : 0u), st, seed);
  const uint64_t open = v44_ballot_nz(st) & ~mm;
  const unsigned did = mm ? 1u : 0u;
  if (mm) V44_CLAIM_ACQ();
  while (mm) {
    const unsigned l = (unsigned)__builtin_ctzll(mm);
    mm &= (mm - 1ull);
    const unsigned t2 = blk * 64u + l;
    FI_BG(V1988_FI_CORE, 12u, t2);
    V44_HOME(env, o, x, t2);
    FI_EG(V1988_FI_CORE, 12u, t2);
  }
  if (did && o.trace) {
    // Separate consumption window: Home summed the returned partials and
    // published home_done.  Slot 1342 is first consumption, 1343 is latest.
    auto* tr = reinterpret_cast<unsigned long long*>(o.trace);
    const unsigned long long now = __builtin_amdgcn_s_memrealtime();
    if (tr[1342u] == 0ull) tr[1342u] = now;
    tr[1343u] = now;
  }
  return did | (open ? 0u : 2u);
}

// ---------------------------------------------------------------------------------------------
// T3: scatter data half with compiler-tracked loads/stores (no wait inside; caller drains once per batch)
// ---------------------------------------------------------------------------------------------
#if V45_SCAT_FAST
#include "dual_cta_scatter_staging_3path.hpp"
__device__ __forceinline__ void v45_bucket_data_fast(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned src, unsigned t, unsigned nexp) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned H = o.hidden;
  const unsigned key = src * e.capacity + t;
  const auto* rows = reinterpret_cast<const unsigned*>(o.bucket_route_rows) + static_cast<uint64_t>(key) * e.topk;
  const unsigned my_node = e.rank >> 3u;
  const bool same_node = ((src >> 3u) == my_node);
  uint16_t* dst_base = nullptr;
  if (same_node) {
    dst_base = reinterpret_cast<uint16_t*>(reinterpret_cast<const uint64_t*>(o.peer_return_payload_table)[src]) +
               static_cast<uint64_t>(t) * H;
  } else {
    dst_base = reinterpret_cast<uint16_t*>(reinterpret_cast<const uint64_t*>(x.node_partial_table)[src & 7u]) +
               (static_cast<uint64_t>(e.rank & 7u) * x.node_tokens + t) * H;
  }
  const uint16_t* g2o = reinterpret_cast<const uint16_t*>(o.gemm2_output);
  dual_cta_scatter_stage_rows(g2o, rows, nexp, H, dst_base, lane);
}
#define V45_BUCKET_DATA(env, o, x, s, t, n) v45_bucket_data_fast(env, o, x, s, t, n)
#else
#define V45_BUCKET_DATA(env, o, x, s, t, n) ep16_bucket_v41_data(env, o, x, s, t, n)
#endif

// Stage B: one chunk-major cursor claim (same cursor, gating and CAS as v44_scatter_step, V44_QUIET path);
// the whole claimed batch shares ONE s_waitcnt vmcnt(0) and ONE pf[80+b] decrement.
__device__ __forceinline__ unsigned v45_scatter_step(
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
    if ((sc_seen >> b) & 1u) continue;
    if (v42_ld_agent_rlx(pf + 96u + b) != 0u) { sc_seen |= 1u << b; continue; }
    all_done = 0u;
    if (did) break;
    if (((g2_seen >> b) & 1u) == 0u) {
      if (v42_ld_agent_rlx(pf + 48u + b) == 0u) continue;  // MB b GEMM2 not globally complete yet
      v42_acq_agent();
      g2_seen |= 1u << b;
    }
    unsigned cb_beg, cb_end, t_beg, t_end;
    v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
    const unsigned nt_b = t_end - t_beg;
    const unsigned total = ((nt_b + 63u) >> 6u) * 1024u;
    unsigned c0 = 0u;
    if (lane == 0u) {
      c0 = ep16_load_agent_relaxed(pf + V44_PF_SCAT_CUR + b);
      if (c0 < total)
        c0 = __hip_atomic_fetch_add(pf + V44_PF_SCAT_CUR + b, V45_SCAT_CLAIM, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    c0 = __builtin_amdgcn_readfirstlane(c0);
    if (c0 >= total) continue;
    did = 1u;
    unsigned ready = 0u, my_src = 0u, my_t = 0u, my_nexp = 0u;
    const unsigned it = c0 + lane;
    if (lane < V45_SCAT_CLAIM && it < total) {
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
            if (exp_bd == 0xffffffffu) break;
            if (++sp > (1u << 20u)) { v983_error(reinterpret_cast<unsigned*>(e.error), 944u); break; }
            __builtin_amdgcn_s_sleep(1);
          }
        }
      }
    }
    const uint64_t mr = v42_ballot_eq(ready, 1u);
    if (mr == 0ull) continue;
    uint64_t m2 = mr;
    while (m2) {
      const unsigned l = (unsigned)__builtin_ctzll(m2);
      m2 &= (m2 - 1ull);
      const unsigned s2 = __shfl(my_src, l), t2 = __shfl(my_t, l), n2 = __shfl(my_nexp, l);
      FI_BG(V1988_FI_CORE, 9u, s2 * e.capacity + t2);
      V45_BUCKET_DATA(env, o, x, s2, t2, n2);
      FI_EG(V1988_FI_CORE, 9u, s2 * e.capacity + t2);
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");   // every data store of the batch has completed
    __syncwarp();
    if (ready) ep16_bucket_v41_flag(env, o, x, my_src, my_t);   // owning lanes publish in parallel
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
  }
  return did | (all_done << 1u);
}

// ---------------------------------------------------------------------------------------------
// T5 (V45_STREAM): non-blocking streaming scatter sweep .
//   MB b becomes sweepable at pf[32+b] (its route plan has published local_nexp, the zeroed bucket_done
//   counters and pf[80+b]) instead of pf[48+b] (all of MB b's GEMM2 done).  A token (src,t) is claimed only
//   when bucket_done == nexp, i.e. all its local expert rows have left the GEMM2 epilogue, by the same
//   CAS nexp -> 0xffffffff that gives v44 its exclusivity; a not-yet-finished token is skipped (never spun on).
//   Blocks are 64 tokens of one source, in the v44 cursor order (chunk-major, remote-node sources first);
//   a block leaves the wave's private 128-bit mask once every live token in it has been claimed.  After a
//   successful claim the wave issues an agent acquire (pairs with the GEMM2 epilogue's release on
//   row_n_done), then copies with V45_BUCKET_DATA, one vmcnt(0), parallel flags, one pf[80+b] decrement.
