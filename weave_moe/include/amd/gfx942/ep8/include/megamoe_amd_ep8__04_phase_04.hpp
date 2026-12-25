  const bool use_bn256 = (!use_bn64) && ((n2_blocks & 1u) == 0u) && (WEAVE_BN2_MODE != 128);
  // Pair 2 consecutive BN2=256 tiles (512 N-cols) per claim when >= 320 claims exist (>=2 waves/group);
  // halves row_n_done buffer_wbl2 L2 flushes while preventing tail stragglers on smaller hidden dims (35B).
  const unsigned s2_bn256_pair = (use_bn256 && ((n2_blocks & 3u) == 0u) &&
                                  (init_m_tiles * (n2_blocks >> 2u) >= 320u)) ? 2u : 1u;
  const unsigned n2_claims_per_mt = use_bn64 ? (n2_blocks * 2u)
                                             : (use_bn256 ? ((n2_blocks >> 1u) / s2_bn256_pair) : n2_blocks);
  const unsigned n2_blocks_eff = n2_claims_per_mt;
  uint16_t* const c_out_base = reinterpret_cast<uint16_t*>(o.gemm2_output);

  // Drain any prior caller's broadcast read (e.g. weave_v4_group_no_error at 65476)
  // before tid==0 writes sh_mt/sh_nb/sh_ok.
  weave_r2x_group_bar();

  const unsigned max_s2_iters = init_m_tiles * n2_claims_per_mt + 1u;
  for (unsigned _s2_it = 0u; _s2_it < max_s2_iters; ++_s2_it) {
    if (tid == 0u) {
      unsigned c_mt = 0xffffffffu, c_nb = 0u, c_ok = 1u;
      // chunk_mt=1 (mt-outer, n2-inner within each XCD's experts): every M-tile finishes all n2
      // blocks in one wave and publishes bucket_done immediately for full GEMM2->Combine overlap!
      if (weave_xcd_claim_work(xcd_plan, xcd_plan->s2_cur, my_xcd, n2_claims_per_mt, 1u, c_mt, c_nb)) {
        auto* xcd_s2_rdy = reinterpret_cast<unsigned*>(o.a_tile_rows_done) + c_mt;
        const unsigned mask = __hip_atomic_load(xcd_s2_rdy, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if ((mask & my_xcd_bit) == 0u) {
          // Wait at AGENT scope for all Stage-1 n1_blocks of this M-tile, invalidate this XCD's L2 once,
          // then cache my_xcd_bit so all subsequent n2 tiles on this XCD skip wait & buffer_inv.
          c_ok = weave_v4_wait_ge_agent_lane0(
              reinterpret_cast<const unsigned*>(o.stage1_tile_done) + c_mt, n1_blocks,
              trace + 16u + cta * 16u + 14u, reinterpret_cast<unsigned*>(e.error), 207u) ? 1u : 0u;
          if (c_ok != 0u) {
            asm volatile("" ::: "memory");
            __hip_atomic_fetch_or(xcd_s2_rdy, my_xcd_bit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          }
        }
      }
      *sh_mt = c_mt;
      *sh_nb = c_nb;
      *sh_ok = c_ok;
    }
    weave_r2x_group_bar();
    const unsigned mt = __builtin_amdgcn_readfirstlane(*sh_mt);
    if (mt == 0xffffffffu) break;
    if (__builtin_amdgcn_readfirstlane(*sh_ok) == 0u) return;
    const unsigned nb_claim = __builtin_amdgcn_readfirstlane(*sh_nb);
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);


    const unsigned g2_aux = ((use_bn64 && d.bm <= 64u) ? 0x80000000u : 0u) |
                            ((use_bn256 ? 2u : 1u) << 28u) |
                            (((unsigned)d.bm & 0xfffu) << 16u) |
                            ((unsigned)d.valid_rows & 0xffffu);
    FI_BG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
    const int32_t* ids = stage2_ids + d.row_start;
    if (use_bn64 && d.bm <= 64u) {
#if (WEAVE_BLOCK_M_L2) == 16 || (WEAVE_BLOCK_M_L2) == 32
      if (d.bm > (WEAVE_BLOCK_M_L2)) {
        #pragma clang loop unroll(disable)
        for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += (WEAVE_BLOCK_M_L2)) {
          if (r_off > 0u) weave_r2x_group_bar();
          const unsigned r_rem = d.valid_rows - r_off;
          const unsigned chunk = (r_rem > (WEAVE_BLOCK_M_L2)) ? (WEAVE_BLOCK_M_L2) : r_rem;
          const unsigned rs_c = d.row_start + r_off;
          weave_ep8_s2_agpr_bn64<(WEAVE_BLOCK_M_L2)>(ids + r_off, (int32_t)d.expert_id,
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale), weights + rs_c,
              c_out_base, rs_c, chunk, nb_claim, run,
              o.hidden, ck.ck_intermediate, arena);
        }
      } else
#endif
      if (d.bm == 16u) {
        weave_s2_small_1x4_bn64<16u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            c_out_base, d.row_start, d.valid_rows, nb_claim, run,
            o.hidden, ck.ck_intermediate, arena);
      } else if (d.bm == 32u) {
        weave_ep8_s2_agpr_bn64<32u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            c_out_base, d.row_start, d.valid_rows, nb_claim, run,
            o.hidden, ck.ck_intermediate, arena);
      } else {
        weave_ep8_s2_agpr_bn64<64u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            c_out_base, d.row_start, d.valid_rows, nb_claim, run,
            o.hidden, ck.ck_intermediate, arena);
      }
    } else if (use_bn256) {
      #pragma clang loop unroll(disable)
      for (unsigned p = 0u; p < s2_bn256_pair; ++p) {
        if (p > 0u) weave_r2x_group_bar();
        const unsigned nb256 = nb_claim * s2_bn256_pair + p;
#if (WEAVE_BLOCK_M_L2) == 16 || (WEAVE_BLOCK_M_L2) == 32
        if (d.valid_rows > (WEAVE_BLOCK_M_L2)) {
          #pragma clang loop unroll(disable)
          for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += (WEAVE_BLOCK_M_L2)) {
            if (r_off > 0u) weave_r2x_group_bar();
            const unsigned r_rem = d.valid_rows - r_off;
            const unsigned chunk = (r_rem > (WEAVE_BLOCK_M_L2)) ? (WEAVE_BLOCK_M_L2) : r_rem;
            const unsigned rs_c = d.row_start + r_off;
            weave_r2x::body<(WEAVE_BLOCK_M_L2) / 16, 0, 1, 256, 0, 0, 0>(
                lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, weights + rs_c,
                rs_c, static_cast<int>(chunk), static_cast<int>(nb256),
                static_cast<int>(d.expert_id),
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale),
                c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
          }
        } else
#endif
        if (d.valid_rows > 64u) {
          #pragma clang loop unroll(disable)
          for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
            if (r_off > 0u) weave_r2x_group_bar();
            const unsigned r_rem = d.valid_rows - r_off;
            const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
            const unsigned rs_c = d.row_start + r_off;
            weave_r2x::unit<0, 1, 256, 0, 0, 0>(
                lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, weights + rs_c,
                rs_c, static_cast<int>(chunk), static_cast<int>(nb256),
                static_cast<int>(d.expert_id),
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale),
                c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
          }
        } else if (d.bm == 16u) {
          #pragma clang loop unroll(disable)
          for (unsigned h = 0u; h < 2u; ++h) {
            weave_dispatch_stage2_bk64<16u>(ids, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
                c_out_base, d.row_start, d.valid_rows, nb256 * 2u + h, run,
                o.hidden, ck.ck_intermediate, arena);
          }
        } else {
          weave_r2x::unit<0, 1, 256, 0, 0, 0>(
              lds_grp, bar_addr, static_cast<int>(tid), ids, weights + d.row_start,
              d.row_start, static_cast<int>(d.valid_rows), static_cast<int>(nb256),
              static_cast<int>(d.expert_id),
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale),
              c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
        }
      }
    } else {
      // BN2=128 fallback (explicit WEAVE_BN2_MODE=128 or odd hidden/128)
      const unsigned n2 = use_bn64 ? (nb_claim >> 1u) : nb_claim;
      if (!use_bn64 || (nb_claim & 1u) == 0u) {
        #pragma clang loop unroll(disable)
        for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
          if (r_off > 0u) weave_r2x_group_bar();
          const unsigned r_rem = d.valid_rows - r_off;
          const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
          const unsigned rs_c = d.row_start + r_off;
          weave_r2x::unit<0, 1, 128, 0, 0, 0>(
              lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, weights + rs_c,
              rs_c, static_cast<int>(chunk), static_cast<int>(n2),
              static_cast<int>(d.expert_id),
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale),
              c_out_base, nullptr, run, ck.ck_intermediate, o.hidden, run);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    weave_r2x_group_bar();
    FI_EG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
    const unsigned done_mt = mt;
    if (tid == 0u)
      sh_done[0] = __hip_atomic_fetch_add(
          reinterpret_cast<unsigned*>(o.row_n_done) + done_mt, 1u,
          __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    weave_r2x_group_bar();
    const unsigned completed = sh_done[0];
    if (completed == n2_blocks_eff) {
      const WeaveMTileDesc done_desc = tiles[done_mt];
      // Every n2 block of done_mt already flushed gemm2_output to MALL via
      // row_n_done RELEASE (buffer_wbl2) above, and scatter reads gemm2_output directly from
      // MALL with SC0|SC1. Increment bucket_done with RELAXED AGENT scope
      // (zero buffer_wbl2, no post-queue publish).
      for (unsigned r = tid; r < done_desc.valid_rows; r += 256u) {
        const unsigned row = done_desc.row_start + r;
        const unsigned id = row_route_id[row];
        if (id == 0xffffffffu) continue;
        const unsigned g2p = id & 0xffffffu;
        const unsigned long long divmod = v983_divmod_u32(g2p, e.capacity + 1u);
        const unsigned src = (unsigned)(divmod >> 32);
        const unsigned slot = (unsigned)divmod;
        const unsigned bucket_key = src * e.capacity + slot;
        (void)__hip_atomic_fetch_add(
            reinterpret_cast<unsigned*>(o.bucket_done) + bucket_key, 1u,
            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

#if WEAVE_SM0_STREAM_SCHED
// WEAVE_SM0_STREAM_SCHED=1: CTA 0 comm waves (Group 1, waves 4..7) stream the
// ingress side.  In M-tile order they wait until every row of the tile has
// landed in the receive pool and publish the per-launch a_tile_ready bit, so
// the GEMM groups find the cached bit and skip their own system-scope spin.
// This is exactly the producer half of the cached-ready protocol in
// weave_v4_gemm1_direct (validated wait -> agent-scope release of 1); every
// thread of the group always takes the same path, so the 4-wave LDS barrier
// inside weave_wait_tile_payload_ready stays convergent.
__device__ __forceinline__ void v1864_sm0_ingress_stream(
    const WeaveDispatchExt& env, const V983Ov1Ext& o) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  const unsigned total_m_tiles = __builtin_amdgcn_readfirstlane(plan->total_m_tiles);
  const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
  if (total_m_tiles == 0u || run == 0u) return;
  const unsigned pad_gather = __builtin_amdgcn_readfirstlane(plan->pad_gather_slot);
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
  const unsigned* recv_ready = reinterpret_cast<const unsigned*>(o.recv_payload_ready);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  #pragma clang loop unroll(disable)
  for (unsigned mt = 0u; mt < total_m_tiles; ++mt) {
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);
    if (!weave_wait_tile_payload_ready(recv_ready, stage1_ids, d, pad_gather,
                                       trace ? trace + 16u + 14u : nullptr,
                                       reinterpret_cast<unsigned*>(e.error))) {
      return;
    }
    if ((threadIdx.x & 255u) == 0u) {
      const unsigned sm0_xcd_bit = 1u << weave_hw_xcc_raw();
      __hip_atomic_fetch_or(reinterpret_cast<unsigned*>(o.a_tile_ready) + mt,
                            0x80000000u | sm0_xcd_bit,
                            __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}
#endif

extern "C" __global__ void __launch_bounds__(512,1)
v1864_ov1_runtime_roles(V983Envelope envelope) {
  // ABI-preserving on-demand kernarg access: the by-value parameter keeps the
  // frozen 800-byte kernarg layout, but fields are read through the kernarg
  // segment pointer so uniform values lower to s_load (SGPR) on demand instead
  // of being eagerly copied into VGPRs.  This frees VGPRs for the fused GEMM.
  (void)envelope;
  const V983Envelope* envp =
      reinterpret_cast<const V983Envelope*>(__builtin_amdgcn_kernarg_segment_ptr());
  const WeaveDispatchExt& env = envp->base;
  const V983Ov1Ext& o = envp->ov1;
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  auto* phase_arena = g_v1262_phase_arena;
  auto* trace = (unsigned long long*)o.trace;
  // 8-0: CTAs [0, V1864_GEMM_CTAS) are 8-wave compute CUs, the last
  // V1864_8_0_COMM_CTAS CTAs (16 unless WEAVE_DISPATCH_ACTIVE_SMS names the
  // count) are dedicated 8-wave comm CUs.
  const V1864Roles roles = (WEAVE_CU_WAVE_SPLIT == 3)
      ? V1864Roles{V1864_GEMM_CTAS, V1864_GEMM_CTAS, V1864_8_0_COMM_CTAS}
      : V1864Roles{80u, 0u, 80u};
  // Fix K5: strictly enforce 80x512 persistent grid geometry BEFORE any trace access!
  if (gridDim.x != 80u || gridDim.y != 1u || gridDim.z != 1u ||
      blockDim.x != 512u || blockDim.y != 1u || blockDim.z != 1u) {
    if (cta == 0u && tid == 0u && e.error != 0u) v983_error((unsigned*)e.error, 99u);
    return;
  }
  // 6-model generalized entry guard (w5): %128 geometry, E_local<=64, K<=12.
  if(!v1864_validate_envelope_general(env, o, tid)) {
    if(tid == 0u && e.error != 0u) v983_error((unsigned*)e.error, 100u);
    return;
  }
  const unsigned long long t_entry = v983_clock();
  if(tid == 0u && trace != nullptr) trace[16u + cta * 16u + 0u] = t_entry;

  // Reset the 4-wave LDS barrier counters on EVERY CTA: all compute waves
  // (0..3) use them for the GEMM tile rendezvous.  Done while all eight waves
  // are still synchronized at entry, before the single entry s_barrier.
  weave_4wave_barrier_reset_65440(phase_arena);
  if (tid == 0u) {
    if (cta == 0u) weave_comm_st_agent_release(reinterpret_cast<unsigned*>(trace + 15u), 0u);
    v1262_publish_wait_context((unsigned*)e.error, e.rank, 1u);
#if WEAVE_CO_PROFILE
    auto* sc = weave_prof_slot(trace, cta, 0u);
    sc->t_open = t_entry;
    sc->hw_packed = weave_read_hw_packed();
    sc->cta_id = (unsigned short)cta;
    sc->role = 0u;
#endif
  }
#if WEAVE_CO_PROFILE
  if (tid == 256u) {
    auto* sm = weave_prof_slot(trace, cta, 1u);
    sm->t_open = t_entry;
    sm->hw_packed = weave_read_hw_packed();
    sm->cta_id = (unsigned short)cta;
    sm->role = 1u;
  }
#endif
  __syncthreads();  // the ONLY s_barrier in the kernel (entry rendezvous)

  const unsigned fi_wave = wave;
  FI_OPEN(fi_wave);

  // =========================================================================
  // Per-CU wave split (WEAVE_CU_WAVE_SPLIT: 0=auto, 1=0-8, 2=4-4, 3=8-0):
  //   * 0-8: 0 comm + 8 compute waves (waves 4..7 join dual-group GEMM)
  //   * 4-4: 4 comm + 4 compute waves (waves 0..3 Compute, waves 4..7 Comm)
  //   * 8-0: 8 comm + 0 compute waves on dedicated communication CUs
