#ifndef V44_SCAT_CLAIM
#define V44_SCAT_CLAIM 8u
#endif
#ifndef V44_TOK_CLAIM
#define V44_TOK_CLAIM 1u
#endif
#define V44_PF_SCAT_CUR 600u   // pf[600+b]: chunk-major scatter cursor of MB b (plan_flags is zeroed per launch)
#ifndef V44_QUIET
#define V44_QUIET 0
#endif
// (V44_QUIET=1): the combine loop polls its gate flags with relaxed loads and issues ONE acquire
// the first time a flag is seen set (cached in a register), instead of an acquire (buffer_inv sc1) on every
// iteration of every polling wave; a successful token claim is followed by s_waitcnt vmcnt(0) only, because
// node_partial / return_recv_payload / node_recv live in the MTYPE-UC arena (no cache can hold stale lines).
#if V44_QUIET
#define V44_CLAIM_ACQ() asm volatile("s_waitcnt vmcnt(0)" ::: "memory")
#else
#define V44_CLAIM_ACQ() v42_acq_sys()
#endif

__device__ __forceinline__ unsigned v44_mbcnt(uint64_t m) {
  return __builtin_amdgcn_mbcnt_hi(static_cast<unsigned>(m >> 32u),
                                   __builtin_amdgcn_mbcnt_lo(static_cast<unsigned>(m), 0u));
}
__device__ __forceinline__ uint64_t v44_ballot_nz(unsigned v) {
  return __builtin_amdgcn_uicmp(v, 0u, 33u);  // 33 == ICMP_NE
}
__device__ __forceinline__ uint64_t v44_lowmask(unsigned n) {  // n in [0,64]
  return (n >= 64u) ? ~0ull : ((n == 0u) ? 0ull : ((1ull << n) - 1ull));
}
// next set bit at or after pos (cyclic) in the 128-bit (m0,m1) mask of nblk blocks; caller guarantees m0|m1 != 0
__device__ __forceinline__ unsigned v44_next_blk(uint64_t m0, uint64_t m1, unsigned nblk, unsigned pos) {
  if (pos >= nblk) pos = 0u;
  if (pos < 64u) {
    const uint64_t a = m0 & ~v44_lowmask(pos);
    if (a) return (unsigned)__builtin_ctzll(a);
    if (m1) return 64u + (unsigned)__builtin_ctzll(m1);
    return (unsigned)__builtin_ctzll(m0);
  }
  const uint64_t b = m1 & ~v44_lowmask(pos - 64u);
  if (b) return 64u + (unsigned)__builtin_ctzll(b);
  if (m0) return (unsigned)__builtin_ctzll(m0);
  return 64u + (unsigned)__builtin_ctzll(m1);
}
__device__ __forceinline__ void v44_clear_blk(uint64_t& m0, uint64_t& m1, unsigned blk) {
  if (blk < 64u) m0 &= ~(1ull << blk); else m1 &= ~(1ull << (blk - 64u));
}

#ifndef V44_FASTTOK
#define V44_FASTTOK 0
#endif
#if V44_FASTTOK
// per-token NodeReduce / HomeCombine with compiler-tracked sc1 buffer loads.
// The v41/v42 helpers end every 4-load batch with an inline-asm s_waitcnt vmcnt(0) (24 serialized
// round trips per 4096-wide token).  Here all <=8 partial rows of TWO 512-column slices are issued
// before the first use; the compiler inserts the (partial) vmcnt waits.  Arithmetic order per
// element is identical to the original (rows accumulated in q = 0..7 order, then node_recv).
#define V44_SC1 16   // CPol::SC1 on gfx940+ (same coherence as the inline "global_load ... sc1")
__device__ __forceinline__ uint4 v44_bld(WeaveI32x4 rs, uint32_t voff) {
  const WeaveI32x4 v = weave_raw_buf_load_i32x4(rs, static_cast<int32_t>(voff), 0, V44_SC1);
  return make_uint4((unsigned)v[0], (unsigned)v[1], (unsigned)v[2], (unsigned)v[3]);
}
__device__ __forceinline__ uint4 v44_bld_sys(WeaveI32x4 rs, uint32_t voff) {
  const WeaveI32x4 v = weave_raw_buf_load_i32x4(rs, static_cast<int32_t>(voff), 0, 17);
  return make_uint4((unsigned)v[0], (unsigned)v[1], (unsigned)v[2], (unsigned)v[3]);
}
__device__ __forceinline__ uint4 v44_pack_bf16x8(const float* s) {
  uint4 o;
  o.x = weave_comm_bf16(s[0]) | (static_cast<unsigned>(weave_comm_bf16(s[1])) << 16u);
  o.y = weave_comm_bf16(s[2]) | (static_cast<unsigned>(weave_comm_bf16(s[3])) << 16u);
  o.z = weave_comm_bf16(s[4]) | (static_cast<unsigned>(weave_comm_bf16(s[5])) << 16u);
  o.w = weave_comm_bf16(s[6]) | (static_cast<unsigned>(weave_comm_bf16(s[7])) << 16u);
  return o;
}

__device__ __forceinline__ void v44_node_reduce_fast(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned t) {
  const unsigned lane = threadIdx.x & 63u;
  const unsigned H = o.hidden, NT = x.node_tokens;
  const unsigned mask = __builtin_amdgcn_readfirstlane(reinterpret_cast<const unsigned*>(x.node_rank_mask)[t]);
  const uint32_t rsb = NT * H * 2u;                         // bytes per local-rank partial plane
  const WeaveI32x4 rp = weave_make_buf_rsrc(reinterpret_cast<const void*>(x.node_partial), 8u * rsb);
  const uint32_t tb = t * H * 2u;
  unsigned col = lane * 8u;
  for (; col + 512u < H; col += 1024u) {
    uint4 a[8], b[8];
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) {
      a[q] = make_uint4(0u, 0u, 0u, 0u); b[q] = a[q];
      if ((mask >> q) & 1u) {
        a[q] = v44_bld(rp, q * rsb + tb + col * 2u);
        b[q] = v44_bld(rp, q * rsb + tb + (col + 512u) * 2u);
      }
    }
    float sa[8] = {}, sb[8] = {};
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) {
      v42_acc_bf16x8(sa, a[q], ((mask >> q) & 1u) != 0u);
      v42_acc_bf16x8(sb, b[q], ((mask >> q) & 1u) != 0u);
    }
    ep16_st_sys_u4(reinterpret_cast<uint16_t*>(x.node_output) + static_cast<uint64_t>(t) * H + col, v44_pack_bf16x8(sa));
    ep16_st_sys_u4(reinterpret_cast<uint16_t*>(x.node_output) + static_cast<uint64_t>(t) * H + col + 512u, v44_pack_bf16x8(sb));
  }
  for (; col < H; col += 512u) {
    uint4 a[8];
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) {
      a[q] = make_uint4(0u, 0u, 0u, 0u);
      if ((mask >> q) & 1u) a[q] = v44_bld(rp, q * rsb + tb + col * 2u);
    }
    float sa[8] = {};
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) v42_acc_bf16x8(sa, a[q], ((mask >> q) & 1u) != 0u);
    ep16_st_sys_u4(reinterpret_cast<uint16_t*>(x.node_output) + static_cast<uint64_t>(t) * H + col, v44_pack_bf16x8(sa));
  }
  ep16_vmcnt0();
  __syncwarp();
  if (lane == 0u) ep16_st_sys_relaxed(reinterpret_cast<unsigned*>(x.node_ready) + t, 1u);
  __syncwarp();
  (void)env;
}

#ifndef DUAL_CTA_R6_HOME_MLP
#define DUAL_CTA_R6_HOME_MLP 0
#endif
__device__ __forceinline__ void v44_home_fast(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned t) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned H = o.hidden;
  const unsigned hmask = __builtin_amdgcn_readfirstlane(reinterpret_cast<const unsigned*>(o.home_expected)[t]);
  const unsigned node_base = (e.rank >> 3u) * 8u;
  const uint32_t rsb = e.capacity * H * 2u;                  // bytes per source-rank return plane
  const WeaveI32x4 rr = weave_make_buf_rsrc(reinterpret_cast<const uint16_t*>(o.return_recv_payload) +
                                            static_cast<uint64_t>(node_base) * e.capacity * H, 8u * rsb);
  const WeaveI32x4 rn = weave_make_buf_rsrc(reinterpret_cast<const void*>(x.node_recv), x.node_tokens * H * 2u);
  const bool has_n = (hmask & 256u) != 0u;
  const uint32_t tb = t * H * 2u;
  uint16_t* outp = reinterpret_cast<uint16_t*>(o.final_output) + static_cast<uint64_t>(t) * H;
  unsigned col = lane * 8u;
#if DUAL_CTA_R6_HOME_MLP
  for (; col + 1536u < H; col += 2048u) {
    uint4 a[4][8], na[4];
    #pragma unroll
    for (unsigned c = 0u; c < 4u; ++c) {
      na[c] = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (unsigned q = 0u; q < 8u; ++q) {
        a[c][q] = make_uint4(0u, 0u, 0u, 0u);
        if ((hmask >> q) & 1u) a[c][q] = v44_bld(rr, q * rsb + tb + (col + c * 512u) * 2u);
      }
      if (has_n) na[c] = v44_bld_sys(rn, tb + (col + c * 512u) * 2u);
    }
    #pragma unroll
    for (unsigned c = 0u; c < 4u; ++c) {
      float sa[8] = {};
      #pragma unroll
      for (unsigned q = 0u; q < 8u; ++q) v42_acc_bf16x8(sa, a[c][q], ((hmask >> q) & 1u) != 0u);
      if (has_n) {
        const unsigned wa[4] = {na[c].x, na[c].y, na[c].z, na[c].w};
        #pragma unroll
        for (unsigned k = 0u; k < 4u; ++k) {
          sa[2u * k]      += weave_comm_bf16_val(static_cast<uint16_t>(wa[k] & 65535u));
          sa[2u * k + 1u] += weave_comm_bf16_val(static_cast<uint16_t>(wa[k] >> 16u));
        }
      }
      *reinterpret_cast<uint4*>(outp + col + c * 512u) = v44_pack_bf16x8(sa);
    }
  }
#endif
  for (; col + 512u < H; col += 1024u) {
    uint4 a[8], b[8], na = make_uint4(0u, 0u, 0u, 0u), nb = na;
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) {
      a[q] = make_uint4(0u, 0u, 0u, 0u); b[q] = a[q];
      if ((hmask >> q) & 1u) {
        a[q] = v44_bld(rr, q * rsb + tb + col * 2u);
        b[q] = v44_bld(rr, q * rsb + tb + (col + 512u) * 2u);
      }
    }
    if (has_n) { na = v44_bld_sys(rn, tb + col * 2u); nb = v44_bld_sys(rn, tb + (col + 512u) * 2u); }
    float sa[8] = {}, sb[8] = {};
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) {
      v42_acc_bf16x8(sa, a[q], ((hmask >> q) & 1u) != 0u);
      v42_acc_bf16x8(sb, b[q], ((hmask >> q) & 1u) != 0u);
    }
    if (has_n) {   // identical to ep16_home_v41: plain fp32 add of the node_recv row
      const unsigned wa[4] = {na.x, na.y, na.z, na.w}, wb[4] = {nb.x, nb.y, nb.z, nb.w};
      #pragma unroll
      for (unsigned k = 0u; k < 4u; ++k) {
        sa[2u * k]      += weave_comm_bf16_val(static_cast<uint16_t>(wa[k] & 65535u));
        sa[2u * k + 1u] += weave_comm_bf16_val(static_cast<uint16_t>(wa[k] >> 16u));
        sb[2u * k]      += weave_comm_bf16_val(static_cast<uint16_t>(wb[k] & 65535u));
        sb[2u * k + 1u] += weave_comm_bf16_val(static_cast<uint16_t>(wb[k] >> 16u));
      }
    }
    *reinterpret_cast<uint4*>(outp + col) = v44_pack_bf16x8(sa);
    *reinterpret_cast<uint4*>(outp + col + 512u) = v44_pack_bf16x8(sb);
  }
  for (; col < H; col += 512u) {
    uint4 a[8], na = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) {
      a[q] = make_uint4(0u, 0u, 0u, 0u);
      if ((hmask >> q) & 1u) a[q] = v44_bld(rr, q * rsb + tb + col * 2u);
    }
    if (has_n) na = v44_bld_sys(rn, tb + col * 2u);
    float sa[8] = {};
    #pragma unroll
    for (unsigned q = 0u; q < 8u; ++q) v42_acc_bf16x8(sa, a[q], ((hmask >> q) & 1u) != 0u);
    if (has_n) {
      const unsigned wa[4] = {na.x, na.y, na.z, na.w};
      #pragma unroll
      for (unsigned k = 0u; k < 4u; ++k) {
        sa[2u * k]      += weave_comm_bf16_val(static_cast<uint16_t>(wa[k] & 65535u));
        sa[2u * k + 1u] += weave_comm_bf16_val(static_cast<uint16_t>(wa[k] >> 16u));
      }
    }
    *reinterpret_cast<uint4*>(outp + col) = v44_pack_bf16x8(sa);
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
  if (lane == 0u) ep16_st_agent_relaxed(reinterpret_cast<unsigned*>(o.home_done) + t, 1u);
  __syncwarp();
}
#define V44_NODE_REDUCE(env, o, x, t) v44_node_reduce_fast(env, o, x, t)
#define V44_HOME(env, o, x, t) v44_home_fast(env, o, x, t)
#else
#define V44_NODE_REDUCE(env, o, x, t) ep16_node_reduce(env, o, x, t, 0u, 1u)
#define V44_HOME(env, o, x, t) ep16_home_v41(env, o, x, t)
#endif

// Stage C visit of one 64-token block. Returns bit0 = did work, bit1 = block globally complete.
// r82 fix (C1b): a token whose claim bit (parts word bit 31) is already set is "owned elsewhere" and is
// NOT a candidate (r81 bug: every wave retried the lowest in-flight token, i.e. one token per block at a
// time globally).  Readiness is polled with relaxed loads; one acquire fence follows a successful claim.
__device__ __forceinline__ unsigned v44_visit_nr(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned blk FI_CTX_PARAM) {
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned t = blk * 64u + lane;
  auto* nrdy = reinterpret_cast<unsigned*>(x.node_ready);
  unsigned st = 0u;  // 0 complete / out of range, 1 ready & unclaimed, 2 not ready or owned by another wave
  if (t < NT && !ep16_load_relaxed(nrdy + t)) {
    st = 2u;
    if ((ep16_load_relaxed(nrdy + NT + t) & 0x80000000u) == 0u &&
        v42_ld_sys_rlx(reinterpret_cast<const unsigned*>(x.node_arrival) + t) >=
            reinterpret_cast<const unsigned*>(x.node_expected)[t])
      st = 1u;
  }
  const uint64_t cand = v42_ballot_eq(st, 1u);
  unsigned mine = 0u;
  if (st == 1u && v44_mbcnt(cand) < V44_TOK_CLAIM) {
    mine = ((__hip_atomic_fetch_or(nrdy + NT + t, 0x80000000u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) &
             0x80000000u) == 0u) ? 1u : 0u;
  }
  uint64_t mm = v42_ballot_eq(mine, 1u);
  const uint64_t open = v44_ballot_nz(st) & ~mm;
  const unsigned did = mm ? 1u : 0u;
  if (mm) V44_CLAIM_ACQ();   // pairs with the producers' system-scope release of node_arrival
  while (mm) {
    const unsigned l = (unsigned)__builtin_ctzll(mm);
    mm &= (mm - 1ull);
    const unsigned t2 = blk * 64u + l;
    FI_BG(V1988_FI_CORE, 41u, t2);
    V44_NODE_REDUCE(env, o, x, t2);
    FI_EG(V1988_FI_CORE, 41u, t2);
  }
  return did | (open ? 0u : 2u);
}

// relaxed twin of ep16_home_ready_v41 (the acquire is issued once by the claiming wave)
__device__ __forceinline__ bool v44_home_ready_rlx(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned t) {
  const auto& e = env.base;
  const unsigned hmask = reinterpret_cast<const unsigned*>(o.home_expected)[t];
  const unsigned node_base = (e.rank >> 3u) * 8u;
  for (unsigned j = 0u; j < 8u; ++j) {
    if (hmask & (1u << j)) {
      if (!v42_ld_sys_rlx(reinterpret_cast<const unsigned*>(x.return_ready) +
                          static_cast<uint64_t>(node_base + j) * e.capacity + t))
        return false;
    }
  }
  if (hmask & 256u) {
    if (!v42_ld_agent_rlx(reinterpret_cast<const unsigned*>(x.node_recv_ready) + t)) return false;
  }
  return true;
}

// Stage D visit of one 64-token block (home tokens t < t_local).
__device__ __forceinline__ unsigned v44_visit_home(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned blk FI_CTX_PARAM) {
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
  const uint64_t cand = v42_ballot_eq(st, 1u);
  unsigned mine = 0u;
  if (st == 1u && v44_mbcnt(cand) < V44_TOK_CLAIM) {
    mine = ((__hip_atomic_fetch_or(hdone + e.t_local + t, 0x80000000u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) &
             0x80000000u) == 0u) ? 1u : 0u;
  }
  uint64_t mm = v42_ballot_eq(mine, 1u);
  const uint64_t open = v44_ballot_nz(st) & ~mm;
  const unsigned did = mm ? 1u : 0u;
  if (mm) V44_CLAIM_ACQ();   // pairs with the system-scope release of return_ready / node_recv_ready
  while (mm) {
    const unsigned l = (unsigned)__builtin_ctzll(mm);
    mm &= (mm - 1ull);
    const unsigned t2 = blk * 64u + l;
    FI_BG(V1988_FI_CORE, 12u, t2);
    V44_HOME(env, o, x, t2);
    FI_EG(V1988_FI_CORE, 12u, t2);
  }
  return did | (open ? 0u : 2u);
}

