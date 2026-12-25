// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void v46_pull_pass(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned p, unsigned worker, unsigned nworkers FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned K41 = v41_kdisp(NT);
  const unsigned m = e.rank;
  const unsigned partner = m ^ 8u;
  const bool is_rem = v46_is_remote(p);
  const unsigned node = is_rem ? ((m >> 3u) ^ 1u) : (m >> 3u);
  const unsigned skip = m & 7u;   // m (local passes) and partner (remote passes) have the same in-node index
  const unsigned PB = e.payload_bytes;
  const unsigned SG = e.scale_groups;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto start = __builtin_amdgcn_s_memrealtime();
  const auto* peer_rdy_tbl = reinterpret_cast<const uint64_t*>(o.peer_payload_ready_table);
#if (V46_DBG & 8)
  return;
#endif
  const unsigned pgate = is_rem ? V46_P1_BUILD : ((p == 0u) ? V46_Q0_LBUILD : V46_LBUILD);
  if (lane == 0u) v46_wait_ge(pf + pgate, 1u, env, x, 965u);
  __syncwarp();
  v42_acq_agent();
  if (ep16_load_relaxed((unsigned*)e.error)) return;
  unsigned tb, te;
  v46_pass_range(p, NT, tb, te);
#if !DUAL_CTA_R8_2WAVE
  if (p == 1u) {
    const unsigned head_end = v46_tsplit_pct(NT, (WEAVE_V_HEAD));
    if (tb < head_end) tb = (head_end < te) ? head_end : te;
  }
#endif
  const unsigned cb_beg = tb / K41;
  const unsigned cb_end = (te + K41 - 1u) / K41;
  const unsigned ncb = cb_end - cb_beg;
  const auto* peer_pay_tbl = reinterpret_cast<const uint64_t*>(e.peer_payload_table);
  const auto* peer_scl_tbl = reinterpret_cast<const uint64_t*>(e.peer_scale_table);
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
#if DUAL_CTA_XSHADOW
  auto* local_pay_base = dual_cta_xshadow_pay(env);
  auto* local_scl_base = dual_cta_xshadow_scl(env);
  constexpr unsigned kNSrc = 8u;
#else
  auto* local_pay_base = reinterpret_cast<unsigned char*>(peer_pay_tbl[m]) - static_cast<uint64_t>(m) * e.capacity * PB;
  auto* local_scl_base = reinterpret_cast<float*>(peer_scl_tbl[m]) - static_cast<uint64_t>(m) * e.capacity * SG;
  constexpr unsigned kNSrc = 7u;
#endif
  const unsigned BT = V45_PULL_BT;
  const unsigned bpc = (K41 + BT - 1u) / BT;
  const unsigned nb = ncb * kNSrc * bpc;
  const unsigned ns = (PB + 1023u) >> 10u;
  const uint32_t pay_rng = e.capacity * PB, scl_rng = e.capacity * SG * 4u;
  FI_BG(V1988_FI_CORE, 16u, p);
  for (unsigned bi = worker; bi < nb; bi += nworkers) {
    const unsigned ci = bi / (kNSrc * bpc);
    const unsigned rr = bi - ci * kNSrc * bpc;
    const unsigned r = rr / bpc;
    const unsigned sub = rr - r * bpc;
#if DUAL_CTA_XSHADOW
    const unsigned src = __builtin_amdgcn_readfirstlane(node * 8u + r);
#else
    const unsigned src = __builtin_amdgcn_readfirstlane(node * 8u + r + ((r >= skip) ? 1u : 0u));
#endif
    const unsigned toff = sub * BT;
    const unsigned tbb = __builtin_amdgcn_readfirstlane((cb_beg + ci) * K41 + toff);
    if (lane == 0u) {
      const auto* rdy_p = reinterpret_cast<const unsigned*>(peer_rdy_tbl[src]) + (cb_beg + ci) * K41;
      v45_spin_rdy(rdy_p, env, x, start, 966u);
    }
    __syncwarp();
    if (ep16_load_relaxed((unsigned*)e.error)) break;
    unsigned nexp_l = 0u;
    {
      const unsigned tl = tbb + lane;
      if (lane < BT && toff + lane < K41 && tl < te && tl < NT)
        nexp_l = local_nexp[static_cast<uint64_t>(src) * NT + tl];
    }
    uint64_t live = __ballot(nexp_l != 0u);
    if (live == 0ull) continue;
    const WeaveI32x4 rsx = weave_make_buf_rsrc(reinterpret_cast<const void*>(peer_pay_tbl[src]), pay_rng);
    const WeaveI32x4 rdx = weave_make_buf_rsrc(local_pay_base + static_cast<uint64_t>(src) * e.capacity * PB, pay_rng);
    for (unsigned hit = 0u; hit < 12u; ++hit) {
      uint64_t rem = ((WEAVE_DEDUP_MODE) == 0) ? __ballot(nexp_l > hit) : ((hit == 0u) ? live : 0ull);
      if (rem == 0ull) break;
      unsigned tcur = static_cast<unsigned>(__builtin_ctzll(rem)), s = 0u;
      while (rem) {
        constexpr unsigned RW = (DUAL_CTA_REG_PULL_EFF) / 1024u;
        int32_t vo[RW];
        #pragma unroll
        for (unsigned k = 0u; k < RW; ++k) {
          const unsigned off = s * 1024u + lane * 16u;
          vo[k] = (rem != 0ull && off < PB) ? static_cast<int32_t>((tbb + tcur) * PB + off) : static_cast<int32_t>(V45_OOB);
          if (rem != 0ull) {
            if (++s == ns) {
              s = 0u;
              rem &= rem - 1ull;
              tcur = rem ? static_cast<unsigned>(__builtin_ctzll(rem)) : 0u;
            }
          }
        }
        WeaveI32x4 v[RW];
        #pragma unroll
        for (unsigned k = 0u; k < RW; ++k) v[k] = weave_raw_buf_load_i32x4(rsx, vo[k], 0, V44_SC1);
        #pragma unroll
        for (unsigned k = 0u; k < RW; ++k) v45_raw_buf_store_i32x4(v[k], rdx, vo[k], 0, 0);
      }
    }
    {
      const WeaveI32x4 rss = weave_make_buf_rsrc(reinterpret_cast<const void*>(peer_scl_tbl[src]), scl_rng);
      const WeaveI32x4 rds = weave_make_buf_rsrc(local_scl_base + static_cast<uint64_t>(src) * e.capacity * SG, scl_rng);
      for (unsigned g0 = 0u; g0 < SG; g0 += 64u) {
        const unsigned gg = g0 + lane;
        uint64_t r2 = live;
        int32_t so[8];
        #pragma unroll
        for (unsigned k = 0u; k < 8u; ++k) {
          const unsigned tt = r2 ? static_cast<unsigned>(__builtin_ctzll(r2)) : 0u;
          so[k] = (r2 != 0ull && gg < SG) ? static_cast<int32_t>(((tbb + tt) * SG + gg) * 4u) : static_cast<int32_t>(V45_OOB);
          if (r2) r2 &= r2 - 1ull;
        }
        float f[8];
        #pragma unroll
        for (unsigned k = 0u; k < 8u; ++k) f[k] = weave_raw_buf_load_f32(rss, so[k], 0, V44_SC1);
        #pragma unroll
        for (unsigned k = 0u; k < 8u; ++k) v45f_buf_store_f32(f[k], rds, so[k], 0, 0);
      }
    }
  }
#if !DUAL_CTA_XSHADOW
  if (is_rem) {
    for (unsigned ci = worker; ci < ncb; ci += nworkers) {
      if (lane == 0u) {
        const auto* rdy_p = reinterpret_cast<const unsigned*>(peer_rdy_tbl[partner]) + (cb_beg + ci) * K41;
        v45_spin_rdy(rdy_p, env, x, start, 967u);
      }
      __syncwarp();
    }
  } else {
    // The compute groups no longer copy local payload themselves (head fast
    // path).  The pull must therefore certify that the self rank's payload
    // chunks covered by this pass are staged before any GEMM1 descriptor in
    // the pass can read the arena.  q0 waits only its own head chunks, so the
    // first GEMM1 tile does not wait for the full local payload stage.
    for (unsigned ci = worker; ci < ncb; ci += nworkers) {
      if (lane == 0u) {
        const auto* rdy_p = reinterpret_cast<const unsigned*>(peer_rdy_tbl[m]) + (cb_beg + ci) * K41;
        v45_spin_rdy(rdy_p, env, x, start, 968u);
      }
      __syncwarp();
    }
  }
#endif
  FI_EG(V1988_FI_CORE, 16u, p);
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
  if (ep16_load_relaxed((unsigned*)e.error)) return;
  if (lane == 0u) {
    __threadfence();
    const unsigned d = __hip_atomic_fetch_add(pf + V46_PULL_CNT + p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d == nworkers) {
      // q1 has two disjoint producers: all eight compute waves copied [0,head) and the pull pool
      // copied [head,TSR).  PULL_RDY[1] is published only after both counters are complete.
      bool ready = true;
#if !DUAL_CTA_R8_2WAVE
      if (p == 1u)
        ready = v42_ld_agent_rlx(pf + DUAL_CTA_HEAD_READY) != 0u;
#endif
      if (ready) {
        v41_st_agent_u32(pf + V46_PULL_RDY + p, 1u);
        auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
        if (trace) trace[1304u + p] = __builtin_amdgcn_s_memrealtime();
      }
    }
  }
  __syncwarp();
}

// -------------------------------------------------------------------------------------------------------------
// s13 memory-ordering levels (compile time; s14 measured V46_R1=2 V46_R3=2):
//   V46_R1 (GEMM2 -> bucket_done -> scatter chain)
//     0 = s12: RELEASE row_n_done, RELAXED bucket_done, RELAXED CAS + acquire after the ballot
//     1 = formal acquire/release chain without redundant full fences: ACQ_REL row_n_done (its release part is the
//         buffer_wbl2 sc1 + s_waitcnt vmcnt(0) of a __threadfence), completing group acquire + RELEASE bucket_done,
//         ACQUIRE CAS + acquire after the ballot
//     2 = level 1 + the explicit __threadfence() before the row_n_done add and before the bucket_done adds
//   V46_R3 (scatter data -> arrival flag)
//     0 = s12: SC0|SC1 write-through data stores, s_waitcnt vmcnt(0), RELAXED system flag (ep16_bucket_v41_flag)
//     1 = RELEASE system-scope flags (v46_bucket_flag)
//     2 = level 1 + one __threadfence_system() per batch
// -------------------------------------------------------------------------------------------------------------
#ifndef DUAL_CTA_R6_SCAT_NOACQ
#define DUAL_CTA_R6_SCAT_NOACQ 0
#endif
#ifndef DUAL_CTA_R6_SCAT_RLX
#define DUAL_CTA_R6_SCAT_RLX 0
#endif
#ifndef DUAL_CTA_R6_NOACQ_G2DONE
#define DUAL_CTA_R6_NOACQ_G2DONE 0
#endif
#ifndef DUAL_CTA_R8_HYB
#define DUAL_CTA_R8_HYB 0
#endif
#ifndef DUAL_CTA_R8_CNT
#define DUAL_CTA_R8_CNT ((DUAL_CTA_R8_HYB) == 2)
#endif
#ifndef DUAL_CTA_R6_TAIL_ALL
#define DUAL_CTA_R6_TAIL_ALL 0
#endif
#ifndef DUAL_CTA_R6_SCAT_STEAL
#define DUAL_CTA_R6_SCAT_STEAL 0
#endif
#ifndef V46_R1
#define V46_R1 1
#endif
#ifndef V46_R3
#define V46_R3 0
#endif
#if V46_R1 >= 1
#define V46_RND_ORDER __ATOMIC_ACQ_REL
#define V46_BD_ORDER __ATOMIC_RELEASE
#define V46_CAS_ORDER __ATOMIC_ACQUIRE
#else
#define V46_RND_ORDER __ATOMIC_RELEASE
#define V46_BD_ORDER __ATOMIC_RELAXED
#define V46_CAS_ORDER __ATOMIC_RELAXED
#endif

// -------------------------------------------------------------------------------------------------------------
// single-item GEMM1 / GEMM2 (bodies of weave_v4_gemm1_direct / weave_v4_gemm2_direct restricted to BM in {32,64},
// use_bn64 = false, g2_base = 0, skip_rdy_wait = true; run = RR in both stages)
// -------------------------------------------------------------------------------------------------------------
// uniform 64-bit value -> SGPR pair.  readfirstlane returns int: each half is converted to unsigned BEFORE widening
// (a sign-extended low half would turn every arena base whose low 32 bits are >= 2^31 into 0xffffffff........)
__device__ __forceinline__ uint64_t v46_rfl_u64(uint64_t v) {
  const unsigned lo = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(v)));
  const unsigned hi = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(v >> 32u)));
  return (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
}
__device__ __forceinline__ void v46_gemm1_item_n(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, unsigned mt, unsigned s1s,
    unsigned n1, unsigned max_n1g FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned tid = threadIdx.x & 255u;
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  const unsigned num_tokens = e.world * e.capacity;
  const unsigned run = ck.ck_route_rows;
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
  const WeaveMTileDesc d_raw = tiles[mt];
  const unsigned expert_id = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
  const unsigned vr2 = __builtin_amdgcn_readfirstlane(d_raw.valid_rows);
#if WEAVE_ADAPT_BM
  const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start);
  const unsigned bm = __builtin_amdgcn_readfirstlane(d_raw.bm);
  const unsigned valid_rows = vr2;
#else
  // Independent stage-1 tile: sub-tile s1s of the stage-2 descriptor, at WEAVE_BLOCK_M_L1 rows.
  const unsigned bm = (WEAVE_BLOCK_M_L1);
  const unsigned s1off = s1s * bm;
  const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start) + s1off;
  const unsigned valid_rows = (s1off < vr2) ? ((vr2 - s1off > bm) ? bm : (vr2 - s1off)) : 0u;
#endif
  unsigned rk = __builtin_amdgcn_readfirstlane(e.rank), cap = __builtin_amdgcn_readfirstlane(e.capacity);
  unsigned pbw = __builtin_amdgcn_readfirstlane(e.payload_bytes), sgw = __builtin_amdgcn_readfirstlane(e.scale_groups);
  asm volatile("" : "+s"(rk), "+s"(cap), "+s"(pbw), "+s"(sgw));
  const uint64_t pay_e = reinterpret_cast<const uint64_t*>(e.peer_payload_table)[rk];
  const uint64_t scl_e = reinterpret_cast<const uint64_t*>(e.peer_scale_table)[rk];
  const uint64_t pay_u = v46_rfl_u64(pay_e), scl_u = v46_rfl_u64(scl_e);
  const unsigned rc = rk * cap;
  const unsigned char* recv_payload = reinterpret_cast<const unsigned char*>(pay_u - static_cast<uint64_t>(rc) * pbw);
  const float* recv_scale = reinterpret_cast<const float*>(scl_u - static_cast<uint64_t>(rc) * sgw * 4ull);
  const unsigned g1_aux = (bm << 16u) | valid_rows;
  FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
  const int32_t* ids = stage1_ids + row_start;
#if V55_COALESCE_SCHED && (V46_NSUB == 1)
  const unsigned n1b_l = ck.ck_intermediate / 128u;
  unsigned n1g = (V55_N1G); if (n1g > n1b_l - n1) n1g = n1b_l - n1;
  if (n1g > max_n1g) n1g = max_n1g;
#else
  unsigned n1g = 1u; if (n1g > max_n1g) n1g = max_n1g;
#endif
  if (valid_rows != 0u) {
  #pragma unroll
  for (unsigned n1i = n1; n1i < n1 + n1g; ++n1i) {
#if WEAVE_ADAPT_BM
    if (bm == 16u) {
      weave_s1_1x4_1x4<16u, (GEMM1X4_G1_SMALL)>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else if (bm == 32u) {
      weave_s1_1x4_1x4<32u, (GEMM1X4_G1_BM32)>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else if (bm == 64u) {
#if GEMM1X4_G1_BODY
      weave_s1_1x4_1x4<64u, (GEMM1X4_G1_BODY)>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#elif V61_G1_1X4
      weave_s1_1x4_bk128_zerob<64u>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#else
      weave_dispatch_stage1_bk64<64u>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#endif
    } else {
      weave_dispatch_stage1_bk64<128u>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    }
#else
    if constexpr ((WEAVE_BLOCK_M_L1) == 16) {
      weave_s1_1x4_1x4<16u, (GEMM1X4_G1_SMALL)>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else if constexpr ((WEAVE_BLOCK_M_L1) == 32) {
      weave_s1_1x4_1x4<32u, (GEMM1X4_G1_BM32)>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else if constexpr ((WEAVE_BLOCK_M_L1) == 64) {
#if GEMM1X4_G1_BODY
      weave_s1_1x4_1x4<64u, (GEMM1X4_G1_BODY)>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#elif V61_G1_1X4
      weave_s1_1x4_bk128_zerob<64u>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#else
      weave_dispatch_stage1_bk64<64u>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#endif
    } else {
      weave_dispatch_stage1_bk64<128u>(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    }
#endif
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  }
  }
  FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
  if (tid == 0u) {
    const unsigned slot = mt * (V46_NSUB) + ((WEAVE_ADAPT_BM) ? 0u : s1s);
    // A zero-valid stage-1 sub-tile still owes GEMM2 n1b completion counts; publish them once, on n1==0.
    const unsigned n1b_all = ck.ck_intermediate / 128u;
    const unsigned done_inc = (valid_rows != 0u) ? n1g : ((n1 == 0u) ? n1b_all : 0u);
    if (done_inc)
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.stage1_tile_done) + slot, done_inc,
                             __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// Production wrapper: the normal four-wave claim covers V55_N1G blocks.
__device__ __forceinline__ void v46_gemm1_item(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, unsigned mt, unsigned s1s,
    unsigned n1 FI_CTX_PARAM) {
  v46_gemm1_item_n(env, o, arena, mt, s1s, n1, (V55_N1G) FI_CTX_ARG);
}

