__device__ __forceinline__ void weave_v4_gemm1_direct(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, bool split_128 FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x & 255u;
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  auto* trace = (unsigned long long*)o.trace;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  if (plan->total_m_tiles == 0u || plan->total_padded_rows == 0u) return;
  const unsigned n1_blocks = ck.ck_intermediate / 128u;
  const unsigned num_tokens = e.world * e.capacity;
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
  const unsigned* recv_ready = reinterpret_cast<const unsigned*>(o.recv_payload_ready);
  volatile WeaveBk64LocalU32* sh_tile = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));
#if defined(WEAVE_OVERLAP_PIPELINE) && (WEAVE_OVERLAP_PIPELINE == 0)
  {
    // Bulk-synchronous stage serialization (-S-T / -S-T-C): all 256 threads wait in
    // parallel on uncached recv_ready (ZERO buffer_inv contention across 80 vs 48 CTAs).
    volatile WeaveBk64LocalU32* sh_disp = reinterpret_cast<volatile WeaveBk64LocalU32*>(
        reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
    if (tid == 0u) sh_disp[0] = 1u;
    weave_4wave_barrier_65440(arena);
    const auto* sbr = reinterpret_cast<const unsigned*>(e.source_bucket_rows);
    for (unsigned src = 0u; src < e.world; ++src) {
      const unsigned nb = sbr[src];
      for (unsigned sl = tid; sl < nb; sl += 256u) {
        const unsigned long long t0 = weave_clock();
        unsigned sp = 0u;
        while (__hip_atomic_load(recv_ready + src * e.capacity + sl, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < 1u) {
          if ((sp & 63u) == 0u && (weave_clock() - t0 >= 20000000ull)) {
            weave_error(reinterpret_cast<unsigned*>(e.error), 208u);
            sh_disp[0] = 0u;
            break;
          }
          if (sp < 256u) asm volatile("s_nop 0\n" ::: "memory");
          else __builtin_amdgcn_s_sleep(1);
          ++sp;
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    weave_4wave_barrier_65440(arena);
    if (sh_disp[0] == 0u) return;
  }
#endif

  for (;;) {
    const unsigned tile = weave_v4_next_tile(trace + 11u, arena);
    const unsigned total_m_tiles = plan->total_m_tiles;
    if (tile >= total_m_tiles * n1_blocks) break;
    const unsigned mt = __builtin_amdgcn_readfirstlane(tile / n1_blocks);
    const unsigned n1 = __builtin_amdgcn_readfirstlane(tile - mt * n1_blocks);
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);
    const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
    const unsigned pad_gather = __builtin_amdgcn_readfirstlane(plan->pad_gather_slot);
    const unsigned char* recv_payload = reinterpret_cast<const unsigned char*>(
        reinterpret_cast<const uint64_t*>(e.peer_payload_table)[e.rank]) -
        static_cast<uint64_t>(e.rank) * e.capacity * e.payload_bytes;
    const float* recv_scale = reinterpret_cast<const float*>(
        reinterpret_cast<const uint64_t*>(e.peer_scale_table)[e.rank]) -
        static_cast<uint64_t>(e.rank) * e.capacity * e.scale_groups;
    // Cache one validated readiness bit per M tile; every launch resets this array.
    auto* cached_ready = reinterpret_cast<unsigned*>(o.a_tile_ready) + mt;
    volatile WeaveBk64LocalU32* cached_sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65488u + grp_sh));
    if (tid == 0u)
      *cached_sh = __hip_atomic_load(cached_ready, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    weave_4wave_barrier_65440(arena);
    if (*cached_sh != 0u) {
      // recv_payload & recv_scale are in hardware-uncached self.arena: ZERO buffer_inv!
    } else {
      FI_BG(V1988_FI_DETAIL, V1988_EV_GEMM1_TILE_WAIT, mt);
      const bool rdy_ok = weave_wait_tile_payload_ready(recv_ready, stage1_ids, d, pad_gather,
                                         trace + 16u + cta * 16u + 14u,
                                         reinterpret_cast<unsigned*>(e.error));
      FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM1_TILE_WAIT, mt);
      if (!rdy_ok) return;
      if (tid == 0u)
        __hip_atomic_store(cached_ready, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    const unsigned g1_aux = ((unsigned)d.bm << 16u) | (unsigned)d.valid_rows;
    FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
    const int32_t* ids = stage1_ids + d.row_start;
#if WEAVE_BLOCK_M_L1 != 0
    // WEAVE_BLOCK_M_L1 = C: Stage-1 execution blockM CAP.  The route-plan tile
    // (d.bm / d.valid_rows) is unchanged; a tile larger than C runs as chunks of
    // at most C rows through the BM=C kernel (same argument convention as the
    // split_128 chunk loop below).  C == 128 is skipped when the dual-group LDS
    // halving is active (no BM128 kernel there), so the 64-row split path runs.
    constexpr unsigned kBmCapL1 = static_cast<unsigned>(WEAVE_BLOCK_M_L1);
    if (static_cast<unsigned>(d.bm) > kBmCapL1 && (kBmCapL1 <= 64u || !split_128)) {
      #pragma clang loop unroll(disable)
      for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += kBmCapL1) {
        const unsigned r_rem = d.valid_rows - r_off;
        const unsigned chunk = (r_rem > kBmCapL1) ? kBmCapL1 : r_rem;
        weave_dispatch_stage1_bk64<kBmCapL1>(ids + r_off, (int32_t)d.expert_id, recv_payload,
            reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
            reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
            reinterpret_cast<uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start + r_off, chunk, n1,
            num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
      }
    } else
#endif
    if (split_128 && (d.bm == 128u || d.bm == 256u)) {
      #pragma clang loop unroll(disable)
      for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
        const unsigned r_rem = d.valid_rows - r_off;
        const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
        if (chunk > 32u) {
          weave_dispatch_stage1_bk64<64u>(ids + r_off, (int32_t)d.expert_id, recv_payload,
              reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
              reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
              reinterpret_cast<uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start + r_off, chunk, n1,
              num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
        } else {
          weave_dispatch_stage1_bk64<32u>(ids + r_off, (int32_t)d.expert_id, recv_payload,
              reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
              reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
              reinterpret_cast<uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start + r_off, chunk, n1,
              num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
        }
      }
    } else if (d.bm == 256u) {
      const unsigned v0 = (d.valid_rows < 128u) ? d.valid_rows : 128u;
      weave_dispatch_stage1_bk64<128u>(ids, (int32_t)d.expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start, v0, n1,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
      if (d.valid_rows > 128u) {
        const unsigned rem = d.valid_rows - 128u;
        const int32_t* ids1 = ids + 128u;
        const unsigned rs1 = d.row_start + 128u;
        if (rem > 64u) {
          weave_dispatch_stage1_bk64<128u>(ids1, (int32_t)d.expert_id, recv_payload,
              reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
              reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
              reinterpret_cast<uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<float*>(ck.ck_quant_scale), rs1, rem, n1,
              num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
        } else if (rem > 32u) {
          weave_dispatch_stage1_bk64<64u>(ids1, (int32_t)d.expert_id, recv_payload,
              reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
              reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
              reinterpret_cast<uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<float*>(ck.ck_quant_scale), rs1, rem, n1,
              num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
        } else {
          weave_dispatch_stage1_bk64<32u>(ids1, (int32_t)d.expert_id, recv_payload,
              reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
              reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
              reinterpret_cast<uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<float*>(ck.ck_quant_scale), rs1, rem, n1,
              num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
        }
      }
    } else if (d.bm == 128u) {
      weave_dispatch_stage1_bk64<128u>(ids, (int32_t)d.expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start, d.valid_rows, n1,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else if (d.bm == 32u) {
      weave_dispatch_stage1_bk64<32u>(ids, (int32_t)d.expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start, d.valid_rows, n1,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else {
      weave_dispatch_stage1_bk64<64u>(ids, (int32_t)d.expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start, d.valid_rows, n1,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    }
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
    if (tid == 0u) {
      // Single AGENT release atomic: LLVM emits buffer_wbl2 sc1 + s_waitcnt + flat_atomic_add (ZERO buffer_inv!)
      const unsigned done_mt = mt;
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.stage1_tile_done) + done_mt,
                             1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

__device__ __forceinline__ void weave_v4_gemm2_direct(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, bool split_128, unsigned* compute_done_ptr FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x & 255u;
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  auto* trace = (unsigned long long*)o.trace;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  if (plan->total_m_tiles == 0u || plan->total_padded_rows == 0u) return;
  const unsigned n1_blocks = ck.ck_intermediate / 128u;
  const unsigned n2_blocks = o.hidden / 128u;
  const int32_t* stage2_ids = reinterpret_cast<const int32_t*>(ck.ck_m64_sorted_ids);
  const float* weights = reinterpret_cast<const float*>(o.stage2_weights);
  const unsigned* row_route_id = reinterpret_cast<const unsigned*>(o.row_route_id);
  const unsigned region_bytes = V809_META_HEADER + e.capacity * V809_META_STRIDE;
  volatile WeaveBk64LocalU32* sh_done = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65480u + grp_sh));
  volatile WeaveBk64LocalU32* sh_tile = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));

  const unsigned init_m_tiles = __builtin_amdgcn_readfirstlane(plan->total_m_tiles);
#if WEAVE_BN2_MODE == 64
  const bool use_bn64 = true;
#elif WEAVE_BN2_MODE == 128
  const bool use_bn64 = false;
#else
  const unsigned n_large_tiles = __builtin_amdgcn_readfirstlane(plan->num_tiles[0] + plan->num_tiles[1]);
  const bool use_bn64 = (n_large_tiles == 0u) && (init_m_tiles >= 16u) && (init_m_tiles * n2_blocks <= 320u);
#endif
#if WEAVE_S2_NGROUP_MODE >= 1
  const unsigned n2_group = (!use_bn64 && ((n2_blocks % WEAVE_S2_NGROUP_MODE) == 0u)) ? WEAVE_S2_NGROUP_MODE : 1u;
#else
  const unsigned ng4_min_work = split_128 ? 256u : 160u;
  const unsigned ng2_min_work = split_128 ? 192u : 128u;
  const unsigned n2_group = (!use_bn64)
      ? ((((n2_blocks & 3u) == 0u) && (init_m_tiles * (n2_blocks >> 2u) >= ng4_min_work)) ? 4u
         : ((((n2_blocks & 1u) == 0u) && (init_m_tiles * (n2_blocks >> 1u) >= ng2_min_work)) ? 2u : 1u))
      : 1u;
#endif
  const unsigned n2_claims_per_mt = use_bn64 ? (n2_blocks * 2u) : (n2_blocks / n2_group);
  const unsigned n2_blocks_eff = use_bn64 ? (n2_blocks * 2u) : n2_blocks;
  unsigned last_acq_mt = 0xffffffffu;
#if WEAVE_BLOCK_M_L2 != 0
  constexpr unsigned kBmCapL2 = static_cast<unsigned>(WEAVE_BLOCK_M_L2);
#endif

  for (;;) {
    const unsigned tile = weave_v4_next_tile(trace + 12u, arena);
    const unsigned total_m_tiles = __builtin_amdgcn_readfirstlane(plan->total_m_tiles);
    if (tile >= total_m_tiles * n2_claims_per_mt) break;
    const unsigned mt = __builtin_amdgcn_readfirstlane(tile / n2_claims_per_mt);
    const unsigned claim_idx = __builtin_amdgcn_readfirstlane(tile - mt * n2_claims_per_mt);
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);
    const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
    FI_BG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
    if (mt != last_acq_mt) {
      volatile WeaveBk64LocalU32* sh_w = reinterpret_cast<volatile WeaveBk64LocalU32*>(
          reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
      weave_4wave_barrier_65440(arena);
      if (tid == 0u) {
        const unsigned* s1p = reinterpret_cast<const unsigned*>(o.stage1_tile_done) + mt;
        unsigned backoff = 1u, spins = 0u, ok = 1u;
        while (__hip_atomic_load(s1p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n1_blocks) {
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
      weave_4wave_barrier_65440(arena);
      if (sh_w[0] == 0u) { FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt); return; }
      // Un-elidable once-per-mt AGENT acquire (L1+L2 inv only; 128MB MALL W2 weights stay 100% hot!)
      asm volatile("buffer_inv sc1\ns_waitcnt vmcnt(0)\n" ::: "memory");
      last_acq_mt = mt;
    }
    FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);

