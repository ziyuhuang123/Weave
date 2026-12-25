
__device__ __forceinline__ void dual_cta_gemm1_item4(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena,
    unsigned mt, unsigned s1s, unsigned n1 FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned tid = threadIdx.x;
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
#if DUAL_CTA_R2X_COMPACT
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

#if DUAL_CTA_R6_GUARD
  {
    const unsigned le_g = dual_cta_claim_le(env, reinterpret_cast<const unsigned*>(o.plan_flags));
    if (expert_id >= le_g || vr2 > 64u) {
      if (tid == 0u) {
        auto* tr_g = reinterpret_cast<unsigned long long*>(o.trace);
        const unsigned k_g = __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.plan_flags) + 1000u, 1u,
                                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & 3u;
        if (tr_g) {
          tr_g[3600u + 8u * k_g + 0u] = 1u; tr_g[3600u + 8u * k_g + 1u] = mt;
          tr_g[3600u + 8u * k_g + 2u] = expert_id; tr_g[3600u + 8u * k_g + 3u] = vr2;
          tr_g[3600u + 8u * k_g + 4u] = blockIdx.x; tr_g[3600u + 8u * k_g + 5u] = le_g;
          tr_g[3600u + 8u * k_g + 6u] = reinterpret_cast<const unsigned*>(o.plan_flags)[357];
          tr_g[3600u + 8u * k_g + 7u] = __builtin_amdgcn_s_memrealtime();
        }
        v983_error(reinterpret_cast<unsigned*>(e.error), 990u);
      }
      return;
    }
  }
#endif
  const unsigned bm = (WEAVE_ADAPT_BM) ? (DUAL_CTAC_BM) : (WEAVE_BLOCK_M_L1);
  const unsigned s1off = s1s * bm;
  const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start) + s1off;
  const unsigned valid_rows = (s1off < vr2) ? ((vr2 - s1off > bm) ? bm : (vr2 - s1off)) : 0u;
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
  const unsigned n1b_l = ck.ck_intermediate / 128u;
  unsigned n1g = (V55_N1G); if (n1g > n1b_l - n1) n1g = n1b_l - n1;
  unsigned g1inc = 0u;
  if constexpr (!(WEAVE_ADAPT_BM) && ((WEAVE_BLOCK_M_L1) == 32) && ((DUAL_CTAC_BM) == 64)) {
    if (vr2 != 0u) {
      const unsigned nsub_in = __builtin_amdgcn_readfirstlane((vr2 > 32u) ? 2u : 1u);
      #pragma clang loop unroll(disable)
      for (unsigned sp_i = 0u; sp_i < nsub_in; ++sp_i) {
        if (sp_i != 0u) r2x::bar<DUAL_CTA_R2X_4W_SW>();
        const unsigned roff = sp_i * 32u;
        const unsigned vr_s = __builtin_amdgcn_readfirstlane((vr2 - roff > 32u) ? 32u : (vr2 - roff));
#if DUAL_CTA_R2X_COMPACT
        if (cmp) r2x::rtab_fill(tid, stage1_ids, nullptr, (int)vr_s,
                                [&](int r) { return dual_ctac_pos(expert_id, cidx_t, (int)roff + r); });
        else
#endif
        r2x::rtab_fill(tid, stage1_ids, nullptr, (int)vr_s, [&](int r) { return (int)(row_start + roff) + r; });
        r2x::bar<DUAL_CTA_R2X_4W_SW>();
        #pragma clang loop unroll(disable)
        for (unsigned j = 0u; j < n1g; ++j) {
#if DUAL_CTA_E3_PRIO
          if ((blockIdx.x >= 80u) ^ ((j & 1u) != 0u)) __builtin_amdgcn_s_setprio(2);
          else __builtin_amdgcn_s_setprio(1);
#endif
          const unsigned char* pay_l = recv_payload; const float* rsc_l = recv_scale;
          unsigned vr_l = vr_s, ex_l = expert_id;
          asm volatile("" : "+s"(pay_l), "+s"(rsc_l), "+s"(vr_l), "+s"(ex_l));
          r2x::unit<1, DUAL_CTA_R2X_4W_SW>(g_v1262_phase_arena, (int)tid, (int)vr_l, (int)(n1 + j), (int)ex_l,
                          pay_l, reinterpret_cast<const uint8_t*>(ck.ck_b), rsc_l,
                          reinterpret_cast<const float*>(ck.ck_b_scale), reinterpret_cast<uint8_t*>(ck.ck_quant_output),
                          reinterpret_cast<float*>(ck.ck_quant_scale), nullptr, ck.ck_hidden, ck.ck_intermediate,
                          ck.ck_route_rows, nullptr, nullptr, nullptr, 0u, 0u);
          if (sp_i == 0u) ++g1inc;
        }
      }
    }
  } else if (valid_rows != 0u) {
#if DUAL_CTA_R2X_COMPACT
    if (cmp) r2x::rtab_fill(tid, stage1_ids, nullptr, (int)valid_rows,
                            [&](int r) { return dual_ctac_pos(expert_id, cidx_t, (int)s1off + r); });
    else
#endif
    r2x::rtab_fill(tid, stage1_ids, nullptr, (int)valid_rows, [&](int r) { return (int)row_start + r; });
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
    #pragma clang loop unroll(disable)
    for (unsigned j = 0u; j < n1g; ++j) {
#if DUAL_CTA_E3_PRIO
      if ((blockIdx.x >= 80u) ^ ((j & 1u) != 0u)) __builtin_amdgcn_s_setprio(2);
      else __builtin_amdgcn_s_setprio(1);
#endif
      const unsigned char* pay_l = recv_payload; const float* rsc_l = recv_scale;
      unsigned vr_l = valid_rows, ex_l = expert_id;
      asm volatile("" : "+s"(pay_l), "+s"(rsc_l), "+s"(vr_l), "+s"(ex_l));
      r2x::unit<1, DUAL_CTA_R2X_4W_SW>(g_v1262_phase_arena, (int)tid, (int)vr_l, (int)(n1 + j), (int)ex_l,
                      pay_l, reinterpret_cast<const uint8_t*>(ck.ck_b), rsc_l,
                      reinterpret_cast<const float*>(ck.ck_b_scale), reinterpret_cast<uint8_t*>(ck.ck_quant_output),
                      reinterpret_cast<float*>(ck.ck_quant_scale), nullptr, ck.ck_hidden, ck.ck_intermediate,
                      ck.ck_route_rows, nullptr, nullptr, nullptr, 0u, 0u);
      ++g1inc;
    }
  }
#if DUAL_CTA_E3_3BAR
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
#else
  __builtin_amdgcn_s_waitcnt(0);
#endif
  r2x::bar<DUAL_CTA_R2X_4W_SW>();
  FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
  if (tid == 0u) {
#if DUAL_CTA_R2X_COMPACT
    const unsigned mts_g1 = (mt & 0xffffu) + (cmp ? __builtin_amdgcn_readfirstlane(dual_ctam_tab()[321u]) : 0u);
#else
    const unsigned mts_g1 = mt & 0xffffu;
#endif
    const unsigned slot = mts_g1 * (V46_NSUB) + s1s;
    const unsigned n1b_all = ck.ck_intermediate / 128u;
    const unsigned done_inc = (valid_rows != 0u) ? g1inc : ((n1 == 0u) ? n1b_all : 0u);
    if (done_inc)
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.stage1_tile_done) + slot, done_inc,
                             (DUAL_CTA_E3_SC1_NOBW) ? __ATOMIC_RELAXED : __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  }
}

__device__ __forceinline__ bool dual_cta_gemm2_item4(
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
#endif

#if DUAL_CTA_R6_GUARD
  {
    const unsigned le_g = dual_cta_claim_le(env, reinterpret_cast<const unsigned*>(o.plan_flags));
    if (expert_id >= le_g || valid_rows > 64u) {
      if (tid == 0u) {
        auto* tr_g = reinterpret_cast<unsigned long long*>(o.trace);
        const unsigned k_g = __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.plan_flags) + 1000u, 1u,
                                                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & 3u;
        if (tr_g) {
          tr_g[3600u + 8u * k_g + 0u] = 2u; tr_g[3600u + 8u * k_g + 1u] = mt;
          tr_g[3600u + 8u * k_g + 2u] = expert_id; tr_g[3600u + 8u * k_g + 3u] = valid_rows;
          tr_g[3600u + 8u * k_g + 4u] = blockIdx.x; tr_g[3600u + 8u * k_g + 5u] = le_g;
          tr_g[3600u + 8u * k_g + 6u] = reinterpret_cast<const unsigned*>(o.plan_flags)[357];
          tr_g[3600u + 8u * k_g + 7u] = __builtin_amdgcn_s_memrealtime();
        }
        v983_error(reinterpret_cast<unsigned*>(e.error), 990u);
      }
      return false;
    }
  }
#endif
#if !(DUAL_CTA_E3_3BAR && DUAL_CTA_E3_SC1_NOBW)
  FI_BG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
  const unsigned last_acq_mt = __builtin_amdgcn_readfirstlane(sh_lam[0]);
  const unsigned lam_key = (mt & DUAL_CTAC_FLAG) ? (DUAL_CTAC_FLAG | mts) : mt;
  if (lam_key != last_acq_mt) {
    volatile WeaveBk64LocalU32* sh_w = dual_cta_8w_sh(DUAL_CTA_8W_SH_W);
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
    if (tid == 0u) {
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
      sh_w[0] = ok;
    }
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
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
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
  }
  FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
#endif
  const unsigned g2_aux = ((n2g & 0x7u) << 28u) | ((bm & 0xfffu) << 16u) | (valid_rows & 0xffffu);
  FI_BG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
  uint16_t* c_out = reinterpret_cast<uint16_t*>(o.gemm2_output);
  const unsigned nk2 = (int)(ck.ck_intermediate >> 7);
  const unsigned nch = n2g >> 1u;
  const unsigned c_base = (cidx * n2g) >> 1u;
  if ((n2g & 1u) && tid == 0u) v983_error(reinterpret_cast<unsigned*>(e.error), 977u);
  if (valid_rows != 0u) {
#if DUAL_CTA_R2X_COMPACT
    if (cmp) r2x::rtab_fill(tid, stage2_ids, weights, (int)valid_rows,
                            [&](int r) { return dual_ctac_pos(expert_id, cidx_t, r); });
    else
#endif
    r2x::rtab_fill(tid, stage2_ids, weights, (int)valid_rows, [&](int r) { return (int)row_start + r; });
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
    #pragma clang loop unroll(disable)
    for (unsigned c = 0u; c < nch; ++c) {
#if DUAL_CTA_E3_PRIO
      if ((blockIdx.x >= 80u) ^ ((c & 1u) != 0u)) __builtin_amdgcn_s_setprio(2);
      else __builtin_amdgcn_s_setprio(1);
#endif
      const unsigned* row_dir = (DUAL_CTA_S1F_EN) ? reinterpret_cast<const unsigned*>(e.sorted_weights) : nullptr;
      const uint64_t* peer_tab = reinterpret_cast<const uint64_t*>(o.peer_return_payload_table);
      const uint64_t* node_tab = reinterpret_cast<const uint64_t*>(x.node_partial_table);
      unsigned node_row_base = (e.rank & 7u) * x.node_tokens;
      unsigned my_node = e.rank >> 3u;
      const float* wts_l = weights;
      unsigned vr_l = valid_rows, ex_l = expert_id;
      asm volatile("" : "+s"(wts_l), "+s"(vr_l), "+s"(ex_l), "+s"(row_dir),
                        "+s"(peer_tab), "+s"(node_tab), "+s"(node_row_base), "+s"(my_node));
      r2x::unit<0, DUAL_CTA_R2X_4W_SW>(g_v1262_phase_arena, (int)tid, (int)vr_l, (int)(c_base + c), (int)ex_l,
                      reinterpret_cast<const uint8_t*>(ck.ck_quant_output), reinterpret_cast<const uint8_t*>(o.ck_w2),
                      reinterpret_cast<const float*>(ck.ck_quant_scale), reinterpret_cast<const float*>(o.ck_w2_scale),
                      c_out, nullptr, wts_l, ck.ck_intermediate, o.hidden, run,
                      row_dir, peer_tab, node_tab, node_row_base, my_node);
    }
  }
#if DUAL_CTA_E3_3BAR
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
#else
  __builtin_amdgcn_s_waitcnt(0);
#endif
  r2x::bar<DUAL_CTA_R2X_4W_SW>();
  const unsigned* s1f_row_dir = (DUAL_CTA_S1F_EN)
      ? reinterpret_cast<const unsigned*>(e.sorted_weights) : nullptr;
  FI_EG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
  if (tid == 0u) {
    sh_done[0] = __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.row_n_done) + mts, n2g,
                                        (DUAL_CTA_E3_SC1_NOBW) ? __ATOMIC_RELAXED : __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + n2g;
  }
  r2x::bar<DUAL_CTA_R2X_4W_SW>();
  const unsigned completed = __builtin_amdgcn_readfirstlane(sh_done[0]);
  if (completed == n2_blocks) {
#if V46_R1 >= 2
    __threadfence();
#endif
#if V46_R1 >= 1 && !(DUAL_CTA_R6_NOACQ_G2DONE)
    v42_acq_agent();
#endif
    for (unsigned r = tid; r < valid_rows; r += 256u) {
      const unsigned row = (unsigned)r2x::rtab()[r].x;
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
                             (DUAL_CTA_E3_SC1_NOBW) ? __ATOMIC_RELAXED : V46_BD_ORDER, __HIP_MEMORY_SCOPE_AGENT);
    }
    r2x::bar<DUAL_CTA_R2X_4W_SW>();
#if DUAL_CTA_R8_CNT
    if (tid == 0u) __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.plan_flags) + DUAL_CTAR8_RREL, valid_rows,
                                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#endif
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

