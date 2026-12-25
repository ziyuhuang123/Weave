// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool v46_build_pass(unsigned* pf, WeaveMTileDesc* descs, unsigned p, unsigned LE,
                                               unsigned& row, unsigned& nt, unsigned RR, unsigned& vsum) {
  const unsigned cap_desc = RR / 16u;
  if (LE > V46_LE_MAX) return false;   // OFF[p] holds LE + 1 <= 64 words
  pf[V46_BASE + p] = nt;
  pf[V46_RBASE + p] = row;
  bool ok = true;
  for (unsigned lid = 0u; lid < LE; ++lid) {
    const unsigned cnt = pf[V46_CNT(p) + lid];
    vsum += cnt;
    // DUAL_CTA: OFF[p] now carries the first descriptor of each expert.  This is
    // monotonic (experts are emitted in lid order) and lets the Atrex
    // scheduler recover per-expert tile counts without allocating new state.
    // The row end of the pass lives in OFF[p]+LE.
    pf[V46_OFF(p) + lid] = nt;
    unsigned rem = cnt;
    while (rem > 0u) {
#if WEAVE_ADAPT_BM
#if DUAL_CTA_R2X
      const unsigned bm = (rem > 48u) ? 64u : ((rem > 32u) ? 48u : ((rem > 16u) ? 32u : 16u));
#else
      const unsigned bm = (rem > 64u) ? 128u : ((rem > 32u) ? 64u : ((rem > 16u) ? 32u : 16u));
#endif
#else
      // Official WEAVE_BLOCK_M_L2: fixed stage-2 tile rows (the last tile of an expert is partial).
      const unsigned bm = (WEAVE_BLOCK_M_L2);
#endif
      const unsigned vr = (rem > bm) ? bm : rem;
      if (nt >= cap_desc) { ok = false; rem = 0u; break; }
      WeaveMTileDesc d{};
      d.expert_id = lid;
      d.row_start = row;
      d.bm = static_cast<uint16_t>(bm);
      d.valid_rows = static_cast<uint16_t>(vr);
      d.tile_idx = nt;
      descs[nt++] = d;
      row += ((vr + 15u) & ~15u);
      rem -= vr;
    }
  }
  pf[V46_OFF(p) + LE] = row;
  pf[V46_T + p] = nt - pf[V46_BASE + p];
  if (row > RR) ok = false;
  return ok;
}
// DUAL_CTA padding from descriptor ranges.  The builder no longer stores row
// offsets: OFF[p]+lid is the first descriptor of expert lid and OFF[p]+LE is
// the row end.  Every descriptor owns [row_start+valid_rows, next_row_start),
// so the padded row holes are reconstructed exactly, including a final
// descriptor's 16-row tail.  Counts[p] is then rewritten to row cursors.
__device__ __forceinline__ void v46_pad_pass(const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned* pf,
                                             unsigned p, unsigned LE, unsigned tid, unsigned char* arena) {
  v42_acq_agent();
  const auto& e = env.base;
  const auto& ck = env.ck;
  auto* descs = reinterpret_cast<WeaveMTileDesc*>(ck.ck_a + 64u);
  auto* s1_ids = reinterpret_cast<int32_t*>(ck.ck_sorted_token_ids);
  auto* s2_ids = reinterpret_cast<int32_t*>(ck.ck_m64_sorted_ids);
  auto* r_rid = reinterpret_cast<unsigned*>(o.row_route_id);
  auto* r_wt = reinterpret_cast<float*>(o.stage2_weights);
  auto* row_dir = reinterpret_cast<unsigned*>(e.sorted_weights);
  const int32_t pad1 = static_cast<int32_t>(e.world * e.capacity);
  const int32_t pad2 = static_cast<int32_t>(ck.ck_route_rows);
  const unsigned base = pf[V46_BASE + p], T = pf[V46_T + p];
  const unsigned row_end = pf[V46_OFF(p) + LE];
  for (unsigned di = tid; di < T; di += 256u) {
    const WeaveMTileDesc d = descs[base + di];
    const unsigned beg = d.row_start + d.valid_rows;
    const unsigned end = (di + 1u < T) ? descs[base + di + 1u].row_start : row_end;
    for (unsigned r = beg; r < end; ++r) {
      s1_ids[r] = pad1;
      s2_ids[r] = pad2;
      r_rid[r] = 0xffffffffu;
      r_wt[r] = 0.0f;
#if DUAL_CTA_S1F_EN
      row_dir[r] = 0u;
#endif
    }
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  for (unsigned lid = tid; lid < LE; lid += 256u) {
    const unsigned d0 = pf[V46_OFF(p) + lid];
    const unsigned d1 = pf[V46_OFF(p) + lid + 1u];
    pf[V46_CNT(p) + lid] = (d0 < d1 && d0 < base + T) ? descs[d0].row_start : row_end;
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
}
// one routed (src,t): count (hist) or scatter (ids) its local experts
__device__ __forceinline__ unsigned v46_tok_hist(const uint4& v0, const uint4& v1, unsigned topk, unsigned m,
                                                 unsigned LE, unsigned* cnt) {
  const uint4 vz = make_uint4(0u, 0u, 0u, 0u);
  unsigned nexp = 0u;
  #pragma unroll
  for (unsigned k = 0u; k < 12u; ++k) {
    if (k < topk) {
      const uint16_t em = v41_pick_u16(v0, v1, vz, k);
      if (em != 0xffffu && (em >> 12u) == m) {
        ++nexp;
        const unsigned lid = em & 0xfffu;
        if (lid < LE) __hip_atomic_fetch_add(cnt + lid, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
  return nexp;
}
__device__ __forceinline__ void v46_tok_scatter(const WeaveDispatchExt& env, const V983Ov1Ext& o,
                                                const uint4& v0, const uint4& v1, const uint4& v2,
                                                unsigned src, unsigned t, unsigned* cur) {
  const auto& e = env.base;
  const auto& ck = env.ck;
  const unsigned m = e.rank, LE = ck.ck_local_experts;
  const bool fp16 = (e.flags & 2u) != 0u;
  auto* s1_ids = reinterpret_cast<int32_t*>(ck.ck_sorted_token_ids);
  auto* s2_ids = reinterpret_cast<int32_t*>(ck.ck_m64_sorted_ids);
  auto* r_rid = reinterpret_cast<unsigned*>(o.row_route_id);
  auto* r_wt = reinterpret_cast<float*>(o.stage2_weights);
  auto* b_rows = reinterpret_cast<unsigned*>(o.bucket_route_rows);
  auto* row_dir = reinterpret_cast<unsigned*>(e.sorted_weights);
  (void)row_dir;
  const unsigned key = src * e.capacity + t;
  unsigned k_loc = 0u;
  unsigned last_row = 0xffffffffu;
  #pragma unroll
  for (unsigned k = 0u; k < 12u; ++k) {
    if (k < e.topk) {
      const uint16_t em = v41_pick_u16(v0, v1, v2, k);
      if (em != 0xffffu && (em >> 12u) == m) {
        const unsigned lid = em & 0xfffu;
        if (lid < LE) {
          const uint16_t wb = v41_pick_u16(v0, v1, v2, 12u + k);
          const unsigned row = __hip_atomic_fetch_add(cur + lid, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          s1_ids[row] = static_cast<int32_t>(key);
          s2_ids[row] = static_cast<int32_t>(row);
          r_rid[row] = (src * (e.capacity + 1u) + t) | (k_loc << 24u);
          r_wt[row] = weave_weight_value(wb, fp16);
          b_rows[static_cast<uint64_t>(key) * e.topk + k_loc] = row;
#if DUAL_CTA_S1F_EN
          row_dir[row] = 0u;
#endif
          last_row = row;
          ++k_loc;
        }
      }
    }
  }
#if DUAL_CTA_S1F_EN
  if (k_loc == 1u) {
    const bool intra = (src >> 3u) == (m >> 3u);
    if ((intra && DUAL_CTA_S1F_LOCAL_EN) || (!intra && DUAL_CTA_S1F_XNODE_EN))
      row_dir[last_row] = 0x80000000u | ((src & 0x0fu) << 16u) | (t & 0xffffu);
  }
#else
  (void)last_row;
#endif
}

// -------------------------------------------------------------------------------------------------------------
// v46_plan_local: grid-level over the n_comp_groups compute groups.  Needs ONLY the 8 local-node metas (xGMI).
//   (A) grp0: 8 local PROGRESS_MAGIC -> src_rows -> META_L
//   (B) all : scan + per-pass histogram + local_nexp + REM[0/3]            -> LH_CNT
//   (C) grp0: q0 + q3 descriptors, plan table, padding, cursors, 64-row / 256-B aligned remote start -> LBUILD
//   (D) all : stage1/stage2 ids, weights, row_route_id, bucket_route_rows  -> LS_CNT -> LOCAL_RDY (+ empty SDONE)
// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool v46_plan_local(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned grp, unsigned ncg FI_CTX_PARAM) {
  const auto& e = env.base;
  const auto& ck = env.ck;
  unsigned tid = threadIdx.x & 255u;
  asm volatile("" : "+v"(tid));
  const unsigned NT = x.node_tokens, m = e.rank, ln = m >> 3u;
  const unsigned LE = ck.ck_local_experts;
  const unsigned TS = v46_tsl(NT);
  const unsigned RR = ck.ck_route_rows;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* src_rows = reinterpret_cast<unsigned*>(e.source_bucket_rows);
  const auto* peer_prog_tbl = reinterpret_cast<const uint64_t*>(e.peer_progress_table);
  const auto* peer_meta_tbl = reinterpret_cast<const uint64_t*>(e.peer_meta_table);
  auto* local_nexp = reinterpret_cast<unsigned*>(o.home_slots);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  FI_BG(V1988_FI_CORE, 17u, grp);
  // (A)
  if (grp == 0u) {
    if (tid < 8u) {
      const unsigned src = ln * 8u + tid;
      if (v46_wait_magic(reinterpret_cast<const unsigned*>(peer_prog_tbl[src]), env, x, 950u)) {
        const uint64_t tl = v41_ld_sc1_u64(reinterpret_cast<const void*>(peer_meta_tbl[src]));
        src_rows[src] = static_cast<unsigned>(tl);
      }
    }
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    if (tid == 0u) {
      __threadfence();
      if (trace) trace[1382u] = __builtin_amdgcn_s_memrealtime();   // v46: 8 local metas arrived
      v41_st_agent_u32(pf + V46_META_L, ep16_load_relaxed((unsigned*)e.error) ? 2u : 1u);
    }
  }
  unsigned ok = 1u;
  if (tid == 0u) ok = (v46_wait_ge(pf + V46_META_L, 1u, env, x, 951u) && v41_ld_agent_u32(pf + V46_META_L) == 1u) ? 1u : 0u;
  if (v46_bcast(ok, arena) == 0u) { FI_EG(V1988_FI_CORE, 17u, grp); return false; }

  // (B0) HEAD HISTOGRAM: q0 only.  The q3 histogram used to share this first
  // pass even though its descriptors cannot be built until the leader's tail.
  // Loading 4x fewer token records here removes the pre-GEMM1 q3 work from the
  // critical head path; the leader performs the q3 histogram concurrently with
  // the other compute groups' q0 GEMM1 below.
  const unsigned gtid = grp * 256u + tid, gstr = ncg * 256u;
  const unsigned ntok = 8u * NT;
  const unsigned nq0 = 8u * TS;
  unsigned r0 = 0u;
  if (nq0 != 0u) {
    for (unsigned j = gtid; j < nq0; j += gstr) {
      const unsigned so = j / TS, t = j - so * TS, src = ln * 8u + so;
      unsigned nexp = 0u;
      if (t < src_rows[src]) {
        const auto* tm = reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[src] + 64ull) + t;
        uint4 v0, v1;
        v41_ld2_sc1_u4(reinterpret_cast<const unsigned char*>(tm) + 0u,
                       reinterpret_cast<const unsigned char*>(tm) + 16u, v0, v1);
        nexp = v46_tok_hist(v0, v1, e.topk, m, LE, pf + V46_CNT(0u));
      }
      local_nexp[static_cast<uint64_t>(src) * NT + t] = nexp;
      if (nexp) ++r0;
    }
  }
  r0 = v46_wave_sum(r0);
  if ((threadIdx.x & 63u) == 0u) {
    if (r0) __hip_atomic_fetch_add(pf + V46_REM + 0u, r0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    __hip_atomic_fetch_add(pf + V46_LH_CNT, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  }

  // (C0) HEAD FAST PATH: grp0 builds ONLY q0, pads it and publishes Q0_LBUILD.  The q3 build,
  // q3 padding and the full local plan follow after every compute group has scattered q0.
  if (grp == 0u) {
    unsigned bok = 0u;
    if (tid == 0u) {
      if (v46_wait_ge(pf + V46_LH_CNT, ncg, env, x, 952u)) {
        auto* descs = reinterpret_cast<WeaveMTileDesc*>(ck.ck_a + 64u);
        unsigned q0_row = 0u, q0_nt = 0u, vsum0 = 0u;
        bool b = v46_build_pass(pf, descs, 0u, LE, q0_row, q0_nt, RR, vsum0);
        if (q0_row > RR) b = false;
        pf[V46_Q0_NT] = q0_nt;
        pf[V46_Q0_ROW] = q0_row;
        pf[V46_VROWS] = vsum0;
        if (!b) v983_error((unsigned*)e.error, 953u);
        bok = b ? 1u : 0u;
      }
    }
    bok = v46_bcast(bok, arena);
    if (bok) v46_pad_pass(env, o, pf, 0u, LE, tid, arena);
    if (tid == 0u) {
      __threadfence();
      if (trace && bok) trace[1387u] = __builtin_amdgcn_s_memrealtime();
      v41_st_agent_u32(pf + V46_Q0_LBUILD, bok ? 1u : 2u);
    }
  }
  ok = 1u;
  if (tid == 0u) ok = (v46_wait_ge(pf + V46_Q0_LBUILD, 1u, env, x, 955u) && v41_ld_agent_u32(pf + V46_Q0_LBUILD) == 1u) ? 1u : 0u;
  if (v46_bcast(ok, arena) == 0u) { FI_EG(V1988_FI_CORE, 17u, grp); return false; }

  // (D0) scatter q0 ids/weights only.  When the last compute group finishes, q0 GEMM1 becomes runnable.
  for (unsigned idx = gtid; idx < ntok; idx += gstr) {
    const unsigned so = idx / NT, t = idx - so * NT, src = ln * 8u + so;
    if (t >= TS || t >= src_rows[src]) continue;
    if (local_nexp[static_cast<uint64_t>(src) * NT + t] == 0u) continue;
    const auto* tm = reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[src] + 64ull) + t;
    uint4 v0, v1, v2;
    v41_ld3_sc1_u4(reinterpret_cast<const unsigned char*>(tm) + 0u,
                   reinterpret_cast<const unsigned char*>(tm) + 16u,
                   reinterpret_cast<const unsigned char*>(tm) + 32u, v0, v1, v2);
    v46_tok_scatter(env, o, v0, v1, v2, src, t, pf + V46_CNT(0u));
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    const unsigned d0 = __hip_atomic_fetch_add(pf + V46_Q0_SCNT, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d0 == ncg) {
      if (v41_ld_agent_u32(pf + V46_REM + 0u) == 0u) v41_st_agent_u32(pf + V46_SDONE + 0u, 1u);
      v41_st_agent_u32(pf + V46_Q0_RDY, 1u);
      if (trace) { trace[1386u] = __builtin_amdgcn_s_memrealtime(); trace[17u] = trace[1386u]; }
    }
  }

  // All compute groups leave for GEMM1(q0) here.  The leader group runs v46_plan_local_tail after its
  // own q0 pull, so the q3 build/scatter overlaps head GEMM1 on the other compute groups.
  FI_EG(V1988_FI_CORE, 17u, grp);
  return true;
}

// -------------------------------------------------------------------------------------------------------------
// v46_plan_local_tail: leader compute group only, after its q0 pull.  Builds/pads/scatters q3 and publishes
// LBUILD (remote planning may start) and finally LOCAL_RDY (q3 GEMM1 and every local GEMM2 may start).
// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool v46_plan_local_tail(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena FI_CTX_PARAM) {
  const auto& e = env.base;
  const auto& ck = env.ck;
  const unsigned tid = threadIdx.x & 255u;
  const unsigned NT = x.node_tokens, m = e.rank, ln = m >> 3u;
  const unsigned LE = ck.ck_local_experts;
  const unsigned TS = v46_tsl(NT);
  const unsigned RR = ck.ck_route_rows;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* src_rows = reinterpret_cast<unsigned*>(e.source_bucket_rows);
  const auto* peer_meta_tbl = reinterpret_cast<const uint64_t*>(e.peer_meta_table);
  auto* local_nexp = reinterpret_cast<unsigned*>(o.home_slots);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  FI_BG(V1988_FI_CORE, 18u, 0u);

  // (B3) q3 histogram, leader 4-wave group only.  This runs after the leader has
  // pulled q0 and while the other compute groups execute q0 GEMM1.
  const unsigned nspan3 = NT - TS;
  if (nspan3 != 0u) {
    const unsigned nq3 = 8u * nspan3;
    unsigned r3 = 0u;
    for (unsigned j = tid; j < nq3; j += 256u) {
      const unsigned so = j / nspan3, t = TS + (j - so * nspan3), src = ln * 8u + so;
      unsigned nexp = 0u;
      if (t < src_rows[src]) {
        const auto* tm = reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[src] + 64ull) + t;
        uint4 v0, v1;
        v41_ld2_sc1_u4(reinterpret_cast<const unsigned char*>(tm) + 0u,
                       reinterpret_cast<const unsigned char*>(tm) + 16u, v0, v1);
        nexp = v46_tok_hist(v0, v1, e.topk, m, LE, pf + V46_CNT(3u));
      }
      local_nexp[static_cast<uint64_t>(src) * NT + t] = nexp;
      if (nexp) ++r3;
    }
    r3 = v46_wave_sum(r3);
    if ((threadIdx.x & 63u) == 0u && r3)
      __hip_atomic_fetch_add(pf + V46_REM + 3u, r3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    if (tid == 0u && trace) trace[1385u] = __builtin_amdgcn_s_memrealtime();
  }

  // (C3) q3 descriptors continue q0's row/descriptor cursors.
  unsigned bok = 0u;
  if (tid == 0u) {
    auto* plan = reinterpret_cast<WeaveTilePlanTable*>(ck.ck_a);
    auto* descs = reinterpret_cast<WeaveMTileDesc*>(ck.ck_a + 64u);
    unsigned row = pf[V46_Q0_ROW], nt = pf[V46_Q0_NT], vsum = pf[V46_VROWS];
    bool b = v46_build_pass(pf, descs, 3u, LE, row, nt, RR, vsum);
    // s13 R4: the remote section starts on a fresh 64-row and 256-B descriptor boundary.
    row = (row + 63u) & ~63u;
    {
      const uint64_t a0 = reinterpret_cast<uint64_t>(descs + nt);
      nt += static_cast<unsigned>((((a0 + 255ull) & ~255ull) - a0) >> 4u);
    }
    if (row > RR) b = false;
    pf[V46_NROW] = row;
    pf[V46_NDESC] = nt;
    pf[V46_VROWS] = vsum;
    plan->total_valid_rows = 0u;
    plan->total_padded_rows = RR;
    plan->total_m_tiles = nt;
    plan->pad_gather_slot = e.world * e.capacity;
    unsigned zero_v = 0u;
    asm volatile("" : "+v"(zero_v));
    for (unsigned bk = 0u; bk < 4u; ++bk) { plan->num_tiles[bk] = zero_v; plan->bucket_offset[bk] = zero_v; }
    if (!b) v983_error((unsigned*)e.error, 953u);
    bok = b ? 1u : 0u;
  }
  bok = v46_bcast(bok, arena);
  if (bok) v46_pad_pass(env, o, pf, 3u, LE, tid, arena);
  if (tid == 0u) {
    __threadfence();
    v41_st_agent_u32(pf + V46_LBUILD, bok ? 1u : 2u);
  }
  unsigned ok = 1u;
  if (tid == 0u) ok = (v46_wait_ge(pf + V46_LBUILD, 1u, env, x, 954u) && v41_ld_agent_u32(pf + V46_LBUILD) == 1u) ? 1u : 0u;
  if (v46_bcast(ok, arena) == 0u) { FI_EG(V1988_FI_CORE, 18u, 0u); return false; }

