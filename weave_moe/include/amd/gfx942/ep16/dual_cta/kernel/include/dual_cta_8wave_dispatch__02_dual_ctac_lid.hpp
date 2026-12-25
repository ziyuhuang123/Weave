
#ifndef DUAL_CTA_S1_ACQ
#define DUAL_CTA_S1_ACQ 1
#endif
#ifndef DUAL_CTA_R2X_G2SW
#define DUAL_CTA_R2X_G2SW 0
#endif
#ifndef DUAL_CTA_PATHB
#define DUAL_CTA_PATHB 0
#endif
#ifndef DUAL_CTA_PROFILE_PHASES
#define DUAL_CTA_PROFILE_PHASES 0   // harness-only per-CTA phase accounting
#endif
#ifndef DUAL_CTA_ATREX_1BAR
#define DUAL_CTA_ATREX_1BAR 0       // publish the next decision across one four-wave barrier
#endif
#if DUAL_CTA_PATHB
// Path B: the work unit ends at 26368 B, followed by the compact claim table at
// 26624 and the row table at 28672.  Keep every live control slot below 32 KiB.
#define DUAL_CTA_8W_SH_WORD 30720u
#define DUAL_CTA_8W_SH_W    30724u
#define DUAL_CTA_8W_SH_DONE 30728u
#define DUAL_CTA_8W_SH_LAM  30732u
#define DUAL_CTA_8W_SH_SEEN 30736u
// A 256-thread CTA is exactly one four-wave group, so workgroup s_barrier is the
// native four-wave rendezvous.  Path B has no software LDS barrier in the K loop.
#define DUAL_CTA_R2X_4W_SW 0
#else
#define DUAL_CTA_8W_SH_WORD 65472u   // Atrex decision word
#define DUAL_CTA_8W_SH_W    65476u   // GEMM2 readiness broadcast
#define DUAL_CTA_8W_SH_DONE 65480u   // row_n_done broadcast
#define DUAL_CTA_8W_SH_LAM  65484u   // last acquired GEMM2 M tile
#define DUAL_CTA_8W_SH_SEEN 65488u   // v46_decide readiness bits
#define DUAL_CTA_R2X_4W_SW 1
#endif

#if DUAL_CTA_R2X_COMPACT
// Compacted tile c (DUAL_CTA_R2X_COMPACT, merged mode 4): expert lid, valid rows (uniform) and the absolute stage row of
// local row r (per lane).  Reads the per-CTA LDS table built by dual_ctac_build: [0..64] tile prefix per expert,
// [65 + q*64 + lid] = (rs >> 4) << 17 | cnt per pass segment.  Segments are concatenated in pass order q0..q3.
__device__ __forceinline__ unsigned dual_ctac_lid(unsigned LE, unsigned c) {
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  unsigned lo = 0u, hi = LE;
  while (hi - lo > 1u) {
    const unsigned mid = (lo + hi) >> 1u;
    if (__builtin_amdgcn_readfirstlane(tb[mid]) <= c) lo = mid; else hi = mid;
  }
  return lo;
}
__device__ __forceinline__ unsigned dual_ctac_valid(unsigned lid, unsigned c) {
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  unsigned n = 0u;
  #pragma unroll
  for (unsigned q = 0u; q < V46_NP; ++q) n += __builtin_amdgcn_readfirstlane(tb[65u + q * 64u + lid]) & 0x1ffffu;
  const unsigned t0 = (c - __builtin_amdgcn_readfirstlane(tb[lid])) << (DUAL_CTAC_SH);
  return (n > t0) ? ((n - t0 >= (DUAL_CTAC_BM)) ? (DUAL_CTAC_BM) : n - t0) : 0u;
}
__device__ __forceinline__ int dual_ctac_pos(unsigned lid, unsigned c, int r) {
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  const int g = (int)((c - tb[lid]) << (DUAL_CTAC_SH)) + r;
  int acc = 0, p = 0;
  #pragma unroll
  for (unsigned q = 0u; q < V46_NP; ++q) {
    const unsigned pk = tb[65u + q * 64u + lid];
    const int rs = (int)((pk >> 17u) << 4u), cnt = (int)(pk & 0x1ffffu);
    if (g >= acc && g < acc + cnt) p = rs + (g - acc);
    acc += cnt;
  }
  return p;
}
#endif

__device__ __forceinline__ volatile WeaveBk64LocalU32* dual_cta_8w_sh(unsigned off) {
  return reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + off));
}

// -------------------------------------------------------------------------------------------------------------
// GEMM1 item, unified 8-wave group.  Honours the production V55 coalesced claim (n1g n1-blocks per item),
// WEAVE_BLOCK_M_L1 sub-tiling, WEAVE_ADAPT_BM tiles and the exact stage1_tile_done publication.
// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void dual_cta_gemm1_item8(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena,
    unsigned mt, unsigned s1s, unsigned n1 FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned tid = threadIdx.x;
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  const unsigned num_tokens = e.world * e.capacity;
  const unsigned run = ck.ck_route_rows;
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
#if DUAL_CTA_R2X_COMPACT
  // merged mode 4: mt = DUAL_CTAC_FLAG | compacted tile c; no descriptor is read
  const bool cmp = (mt & DUAL_CTAC_FLAG) != 0u;
  const unsigned cidx_t = mt & 0xffffu;
  WeaveMTileDesc d_raw;
  if (cmp) {
    const unsigned lid = dual_ctac_lid(dual_cta_claim_le(env, reinterpret_cast<const unsigned*>(o.plan_flags)), cidx_t);
    d_raw = WeaveMTileDesc{lid, 0u, 64u, (uint16_t)dual_ctac_valid(lid, cidx_t), 0u};
  } else {
    d_raw = tiles[mt];
  }
#else
  const WeaveMTileDesc d_raw = tiles[mt];
#endif
  const unsigned expert_id = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
  const unsigned vr2 = __builtin_amdgcn_readfirstlane(d_raw.valid_rows);
#if WEAVE_ADAPT_BM
  const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start);
  const unsigned bm = __builtin_amdgcn_readfirstlane(d_raw.bm);
  const unsigned valid_rows = vr2;
#else
  const unsigned bm = (WEAVE_ADAPT_BM) ? (DUAL_CTAC_BM) : (WEAVE_BLOCK_M_L1);
  const unsigned s1off = s1s * bm;
  const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start) + s1off;
  const unsigned valid_rows = (s1off < vr2) ? ((vr2 - s1off > bm) ? bm : (vr2 - s1off)) : 0u;
#endif
#if DUAL_CTA_XSHADOW
  const unsigned char* recv_payload = dual_cta_xshadow_pay(env);
  const float* recv_scale = dual_cta_xshadow_scl(env);
#else
  unsigned rk = __builtin_amdgcn_readfirstlane(e.rank), cap = __builtin_amdgcn_readfirstlane(e.capacity);
  unsigned pbw = __builtin_amdgcn_readfirstlane(e.payload_bytes), sgw = __builtin_amdgcn_readfirstlane(e.scale_groups);
  asm volatile("" : "+s"(rk), "+s"(cap), "+s"(pbw), "+s"(sgw));
  const uint64_t pay_e = reinterpret_cast<const uint64_t*>(e.peer_payload_table)[rk];
  const uint64_t scl_e = reinterpret_cast<const uint64_t*>(e.peer_scale_table)[rk];
  const uint64_t pay_u = v46_rfl_u64(pay_e), scl_u = v46_rfl_u64(scl_e);
  const unsigned rc = rk * cap;
  const unsigned char* recv_payload = reinterpret_cast<const unsigned char*>(pay_u - static_cast<uint64_t>(rc) * pbw);
  const float* recv_scale = reinterpret_cast<const float*>(scl_u - static_cast<uint64_t>(rc) * sgw * 4ull);
#endif
  const unsigned g1_aux = (bm << 16u) | valid_rows;
  FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
  const int32_t* ids = stage1_ids + row_start;
#if V55_COALESCE_SCHED && (V46_NSUB == 1)
  const unsigned n1b_l = ck.ck_intermediate / 128u;
  unsigned n1g = (V55_N1G); if (n1g > n1b_l - n1) n1g = n1b_l - n1;
#else
  const unsigned n1g = 1u;
#endif
#if DUAL_CTA_R2X
  if (valid_rows != 0u) {
    // Two 4-wave groups, one n1 block each (V55 coalesced claim: n1g = 2 for every supported model).
    const unsigned grp = __builtin_amdgcn_readfirstlane(tid >> 8u);
    uint8_t* glds = g_v1262_phase_arena + grp * R2X_GRP_LDS;
    const int nk1 = (int)(ck.ck_hidden >> 7u);
    // R4: wave 0 fills the LDS row table of this tile, the CTA barrier publishes it to both groups.
#if DUAL_CTA_R2X_COMPACT
    if (cmp) r2x::rtab_fill(tid, stage1_ids, nullptr, (int)valid_rows,
                            [&](int r) { return dual_ctac_pos(expert_id, cidx_t, r); });
    else
#endif
    r2x::rtab_fill(tid, stage1_ids, nullptr, (int)valid_rows, [&](int r) { return (int)row_start + r; });
    hr1_barrier();
    #pragma clang loop unroll(disable)
    for (unsigned b0 = n1; b0 < n1 + n1g; b0 += 2u) {
      const unsigned nb = b0 + grp;
      // Re-define the per-item scalars every iteration: otherwise LICM hoists the per-row id / weight
      // addresses out of this loop and keeps them live (spilled) across the whole K-loop body.
      const unsigned char* pay_l = recv_payload; const float* rsc_l = recv_scale;
      unsigned vr_l = valid_rows, ex_l = expert_id;
      asm volatile("" : "+s"(pay_l), "+s"(rsc_l), "+s"(vr_l), "+s"(ex_l));
      if (nb < n1 + n1g)
        r2x::unit<1>(glds, (int)(tid & 255u), (int)vr_l, (int)nb, (int)ex_l,
                     pay_l, reinterpret_cast<const uint8_t*>(ck.ck_b), rsc_l,
                     reinterpret_cast<const float*>(ck.ck_b_scale), reinterpret_cast<uint8_t*>(ck.ck_quant_output),
                     reinterpret_cast<float*>(ck.ck_quant_scale), nullptr, ck.ck_hidden, ck.ck_intermediate, run,
                     nullptr, nullptr, nullptr, 0u, 0u);
      else
        r2x::idle<0>(nk1 + 2);
    }
  }
#else
  if (valid_rows != 0u) {
    #pragma unroll
    for (unsigned n1i = n1; n1i < n1 + n1g; ++n1i) {
      // DUAL_CTA_HR1_8W enforces fixed 128-row stage tiles, so every descriptor takes the cooperative body.
#if DUAL_CTA_BM64_8W_ACTIVE
      dual_cta_s1_8wave_bm64(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#else
      hr1_s1_8wave(ids, (int32_t)expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), row_start, valid_rows, n1i,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
#endif
    }
  }
#endif  // DUAL_CTA_R2X
  __builtin_amdgcn_s_waitcnt(0);
  hr1_barrier();                                          // all 512 rejoin
  FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
  if (tid == 0u) {
    const unsigned slot = (mt & 0xffffu) * (V46_NSUB) + ((WEAVE_ADAPT_BM) ? 0u : s1s);
    const unsigned n1b_all = ck.ck_intermediate / 128u;
    const unsigned done_inc = (valid_rows != 0u) ? n1g : ((n1 == 0u) ? n1b_all : 0u);
    if (done_inc)
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.stage1_tile_done) + slot, done_inc,
                             (DUAL_CTA_E3_SC1_NOBW) ? __ATOMIC_RELAXED : __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// -------------------------------------------------------------------------------------------------------------
// GEMM2 item, unified 8-wave group.  Includes the production S1F direct epilogue, the V54 MALL bypass and the
// exact row_n_done / bucket_done / compute_done publication.
