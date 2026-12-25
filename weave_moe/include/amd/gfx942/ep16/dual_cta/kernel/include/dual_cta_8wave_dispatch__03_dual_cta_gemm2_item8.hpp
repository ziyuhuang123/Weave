// -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool dual_cta_gemm2_item8(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned char* arena,
    unsigned mt, unsigned cidx, unsigned n2g, unsigned* compute_done_ptr FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned tid = threadIdx.x;
  volatile WeaveBk64LocalU32* sh_done = dual_cta_8w_sh(DUAL_CTA_8W_SH_DONE);
  volatile WeaveBk64LocalU32* sh_lam  = dual_cta_8w_sh(DUAL_CTA_8W_SH_LAM);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  const unsigned n1_blocks = ck.ck_intermediate / 128u;
  const unsigned n2_blocks = o.hidden / 128u;
  const int32_t* stage2_ids = reinterpret_cast<const int32_t*>(ck.ck_m64_sorted_ids);
  const float* weights = reinterpret_cast<const float*>(o.stage2_weights);
  const unsigned* row_route_id = reinterpret_cast<const unsigned*>(o.row_route_id);
  const unsigned run = ck.ck_route_rows;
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
  const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start);
  const unsigned bm = __builtin_amdgcn_readfirstlane(d_raw.bm);
  const unsigned valid_rows = __builtin_amdgcn_readfirstlane(d_raw.valid_rows);
#if DUAL_CTA_R2X_COMPACT
  const unsigned mts = (mt & 0xffffu) + (cmp ? __builtin_amdgcn_readfirstlane(dual_ctam_tab()[321u]) : 0u);
#else
  const unsigned mts = mt & 0xffffu;
#endif   // done-counter slot (descriptor or compacted tile)
  FI_BG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
  const unsigned last_acq_mt = __builtin_amdgcn_readfirstlane(sh_lam[0]);
  const unsigned lam_key = (mt & DUAL_CTAC_FLAG) ? (DUAL_CTAC_FLAG | mts) : mt;
  if (lam_key != last_acq_mt) {
    volatile WeaveBk64LocalU32* sh_w = dual_cta_8w_sh(DUAL_CTA_8W_SH_W);
    hr1_barrier();
    if (tid == 0u) {
      const unsigned* s1p = reinterpret_cast<const unsigned*>(o.stage1_tile_done) + mts * (V46_NSUB);
      unsigned backoff = 1u, spins = 0u, ok = 1u;
      while (!v46_s1_ready(reinterpret_cast<const unsigned*>(o.stage1_tile_done), mts, n1_blocks)) {
        if (spins < 128u) asm volatile("s_nop 0\n" ::: "memory");
        else v983_sleep(backoff);
        ++spins;
        if (spins >= V1895_WAIT_SPINS) {
          v983_error(reinterpret_cast<unsigned*>(e.error), 207u);
          ok = 0u;
          break;
        }
        if (backoff <= 64u) ++backoff;
      }
      (void)s1p;
      sh_w[0] = ok;
    }
    hr1_barrier();
    if (__builtin_amdgcn_readfirstlane(sh_w[0]) == 0u) {
      FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
      return false;
    }
#if DUAL_CTA_S1_ACQ == 0
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
#elif DUAL_CTA_S1_ACQ == 2 || !V54_S1_BYPASS_MALL
    asm volatile("buffer_inv sc1\ns_waitcnt vmcnt(0)\n" ::: "memory");
#else
    asm volatile("buffer_inv sc0\ns_waitcnt vmcnt(0)\n" ::: "memory");
#endif
    if (tid == 0u) sh_lam[0] = lam_key;
    hr1_barrier();
  }
  FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
  const unsigned g2_aux = ((n2g & 0x7u) << 28u) | ((bm & 0xfffu) << 16u) | (valid_rows & 0xffffu);
  FI_BG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
  const int32_t* ids = stage2_ids + row_start;
  uint16_t* c_out = reinterpret_cast<uint16_t*>(o.gemm2_output);
#ifndef DUAL_CTA_S1F_EN
#define DUAL_CTA_S1F_EN 0
#endif
#if DUAL_CTA_R2X
  if (valid_rows != 0u) {
    // Two 4-wave groups, 256 output columns per R2 work unit: chunks c0+grp of the n2g x 128 claim (n2g in {4,8}).
    if ((n2g & 1u) && tid == 0u) v983_error(reinterpret_cast<unsigned*>(e.error), 977u);
    const unsigned grp = __builtin_amdgcn_readfirstlane(tid >> 8u);
    uint8_t* glds = g_v1262_phase_arena + grp * R2X_GRP_LDS;
    const int nk2 = (int)(ck.ck_intermediate >> 7u);
    const unsigned nch = n2g >> 1u;
    const unsigned c_base = (cidx * n2g) >> 1u;
    // R4: wave 0 fills the LDS row table of this tile, the CTA barrier publishes it to both groups.
#if DUAL_CTA_R2X_COMPACT
    if (cmp) r2x::rtab_fill(tid, stage2_ids, weights, (int)valid_rows,
                            [&](int r) { return dual_ctac_pos(expert_id, cidx_t, r); });
    else
#endif
    r2x::rtab_fill(tid, stage2_ids, weights, (int)valid_rows, [&](int r) { return (int)row_start + r; });
    hr1_barrier();
    #pragma clang loop unroll(disable)
    for (unsigned c0 = 0u; c0 < nch; c0 += 2u) {
      const unsigned c = c0 + grp;
      // Same anti-LICM re-definition as GEMM1 (the chunk loop runs twice for n2g = 8).
      const unsigned* row_dir = (DUAL_CTA_S1F_EN) ? reinterpret_cast<const unsigned*>(e.sorted_weights) : nullptr;
      const uint64_t* peer_tab = reinterpret_cast<const uint64_t*>(o.peer_return_payload_table);
      const uint64_t* node_tab = reinterpret_cast<const uint64_t*>(x.node_partial_table);
      unsigned node_row_base = (e.rank & 7u) * x.node_tokens;
      unsigned my_node = e.rank >> 3u;
      const float* wts_l = weights;
      unsigned vr_l = valid_rows, ex_l = expert_id;
      asm volatile("" : "+s"(wts_l), "+s"(vr_l), "+s"(ex_l), "+s"(row_dir),
                        "+s"(peer_tab), "+s"(node_tab), "+s"(node_row_base), "+s"(my_node));
      if (c < nch)
        r2x::unit<0, DUAL_CTA_R2X_G2SW>(glds, (int)(tid & 255u), (int)vr_l, (int)(c_base + c), (int)ex_l,
                     reinterpret_cast<const uint8_t*>(ck.ck_quant_output), reinterpret_cast<const uint8_t*>(o.ck_w2),
                     reinterpret_cast<const float*>(ck.ck_quant_scale), reinterpret_cast<const float*>(o.ck_w2_scale),
                     c_out, nullptr, wts_l, ck.ck_intermediate, o.hidden, run,
                     row_dir, peer_tab, node_tab, node_row_base, my_node);
      else
        r2x::idle<DUAL_CTA_R2X_G2SW>(nk2 + 1);
    }
  }
#else
  #pragma clang loop unroll(disable)
  for (unsigned g = 0u; g < n2g; ++g) {
    const unsigned n2 = cidx * n2g + g;
    // Fixed 128-row stage-2 tiles: one cooperative 8-wave body per 128-column block.
    // Compute first: no S1F or dense-output address is in scope across its K-loop.
#if DUAL_CTA_BM64_8W_ACTIVE
    dual_cta_s2_8wave_compute_bm64(ids, (int32_t)expert_id,
        reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
        reinterpret_cast<const uint8_t*>(o.ck_w2),
        reinterpret_cast<const float*>(ck.ck_quant_scale),
        reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
        valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena);
#else
    hr1_s2_8wave_compute(ids, (int32_t)expert_id,
        reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
        reinterpret_cast<const uint8_t*>(o.ck_w2),
        reinterpret_cast<const float*>(ck.ck_quant_scale),
        reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
        valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena);
#endif
    // Start the store-address live ranges only after the K-loop has finished.
    asm volatile("" ::: "memory");
    const unsigned* row_dir = (DUAL_CTA_S1F_EN)
        ? reinterpret_cast<const unsigned*>(e.sorted_weights) : nullptr;
    const uint64_t* peer_tab = reinterpret_cast<const uint64_t*>(o.peer_return_payload_table);
    const uint64_t* node_tab = reinterpret_cast<const uint64_t*>(x.node_partial_table);
    const unsigned node_row_base = (e.rank & 7u) * x.node_tokens;
    const unsigned my_node = e.rank >> 3u;
#if DUAL_CTA_BM64_8W_ACTIVE
    dual_cta_s2_8wave_store_bm64(c_out, row_start, valid_rows, n2, run, o.hidden,
                            row_dir, peer_tab, node_tab, node_row_base, my_node);
#else
    hr1_s2_8wave_store(c_out, row_start, valid_rows, n2, run, o.hidden,
                       row_dir, peer_tab, node_tab, node_row_base, my_node);
#endif
  }
#endif  // DUAL_CTA_R2X
  __builtin_amdgcn_s_waitcnt(0);
  hr1_barrier();
  // Re-materialise only when the epilogue publishes S1F completions; this is after all GEMM2 K-loops.
  const unsigned* s1f_row_dir = (DUAL_CTA_S1F_EN)
      ? reinterpret_cast<const unsigned*>(e.sorted_weights) : nullptr;
  FI_EG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
  if (tid == 0u) {
    sh_done[0] = __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.row_n_done) + mts, n2g,
                                        __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + n2g;
  }
  hr1_barrier();
  const unsigned completed = __builtin_amdgcn_readfirstlane(sh_done[0]);
  if (completed == n2_blocks) {
#if V46_R1 >= 2
    __threadfence();
#endif
#if V46_R1 >= 1
    v42_acq_agent();
#endif
    for (unsigned r = tid; r < valid_rows; r += 512u) {
#if DUAL_CTA_R2X
      const unsigned row = (unsigned)r2x::rtab()[r].x;   // R4: same LDS row table as the GEMM2 body (valid <= 64)
#else
      const unsigned row = row_start + r;
#endif
      const unsigned id = row_route_id[row];
      if (id == 0xffffffffu) continue;
      const unsigned g2p = id & 0xffffffu;
      const unsigned long long divmod = v983_divmod_u32(g2p, e.capacity + 1u);
      const unsigned src = (unsigned)(divmod >> 32);
      const unsigned slot = (unsigned)divmod;
      const unsigned key = src * e.capacity + slot;
      if (s1f_row_dir != nullptr && s1f_row_dir[row] != 0u) {
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        if ((src >> 3u) == (e.rank >> 3u)) {
          auto* ph = reinterpret_cast<unsigned*>(
              reinterpret_cast<const uint64_t*>(o.peer_home_arrival_table)[src]);
          __hip_atomic_store(ph + slot, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
          auto* na = reinterpret_cast<unsigned*>(
              reinterpret_cast<const uint64_t*>(x.node_arrival_table)[src & 7u]);
          __hip_atomic_fetch_add(na + slot, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        ep16_st_agent_relaxed(reinterpret_cast<unsigned*>(o.bucket_sent) + key, 1u);
        __hip_atomic_store(reinterpret_cast<unsigned*>(o.bucket_done) + key, 0xffffffffu,
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        auto* pfp = reinterpret_cast<unsigned*>(o.plan_flags);
        const unsigned p = ((src >> 3u) != (e.rank >> 3u))
            ? ((slot < v46_tsr(x.node_tokens)) ? 1u : 2u)
            : ((slot < v46_tsl(x.node_tokens)) ? 0u : 3u);
        const unsigned prev = __hip_atomic_fetch_sub(pfp + V46_REM + p, 1u, __ATOMIC_ACQ_REL,
                                                     __HIP_MEMORY_SCOPE_AGENT);
        if (prev == 1u) v41_st_agent_u32(pfp + V46_SDONE + p, 1u);
        continue;
      }
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.bucket_done) + key, 1u,
                             V46_BD_ORDER, __HIP_MEMORY_SCOPE_AGENT);
    }
    hr1_barrier();
    if (tid == 0u && compute_done_ptr) {
      __hip_atomic_fetch_add(compute_done_ptr, o.n2_blocks, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#if DUAL_CTA_R2X_COMPACT
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.plan_flags) + DUAL_CTAM_G2D, 1u,
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
    }
  }
  return true;
}


// =============================================================================================================
// DUAL_CTA_R2X_44: one native four-wave R2X compute group on W00..W03 of a 4/4 CTA.  W04..W07 are ordinary
// communication workers and never enter these functions.  Every intra-item rendezvous therefore uses the
// four-wave software barrier at LDS 65440; no CTA-wide s_barrier exists in this path.
//
// A 4/4 CU runs the same standalone R2 geometry as the 8/0 pair: group 0 executes the complete R2 work item
// sequentially (both GEMM1 n1 sub-blocks; all GEMM2 256-column chunks).  Keeping the item boundary unchanged
// lets both layouts share the exact claim cursors, completion counters and per-tile work accounting.
// =============================================================================================================
#ifndef DUAL_CTA_R2X_44
#define DUAL_CTA_R2X_44 0
#endif
#ifndef DUAL_CTA_R6_GUARD
#define DUAL_CTA_R6_GUARD 0
#endif
#ifndef DUAL_CTAR8_RREL
#define DUAL_CTAR8_RREL 368u
#define DUAL_CTAR8_RSCT 369u
#endif
#ifndef DUAL_CTA_R8_CNT
#define DUAL_CTA_R8_CNT ((DUAL_CTA_R8_HYB) == 2)
#endif
