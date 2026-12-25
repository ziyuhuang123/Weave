// Stage-1 gather IDs live in the unused ck_stage1_output buffer; Stage-2 row
// IDs live in ck_m64_sorted_ids.  Small (<64) greedy tiles are padded to a
// 64-row BM64 launch in a per-CTA scratch carved from the ck_a tail; padding
// rows carry the out-of-bounds sentinel so the GEMM gathers zeros and never
// writes their output.
__device__ __forceinline__ int32_t* weave_v4_small_tile_scratch(
    const WeaveCkExt& ck, unsigned total_m_tiles, unsigned cta) {
  const unsigned desc_bytes = (total_m_tiles * 16u + 255u) & ~255u;
  return reinterpret_cast<int32_t*>(ck.ck_a + 64u + desc_bytes +
                                    static_cast<uint64_t>(cta) * 256u);
}

// Lightweight zero-vmcnt 4-wave LDS barrier reusing g_v1262_phase_arena[65440/65456].
__device__ __forceinline__ void weave_r2x_group_bar() {
  const unsigned raw_tid = threadIdx.x;
  const uint32_t bar_addr = (raw_tid >= 256u) ? 65456u : 65440u;
  const uint32_t wn = (raw_tid >> 6u) & 3u;
  const uint32_t lane = raw_tid & 63u;
  weave_r2x::sw_lds_barrier_4wave(bar_addr, wn, lane);
}

// Hardware physical XCD index (0..15) for per-XCD coherency masks & work queues.
__device__ __forceinline__ unsigned weave_hw_xcc_raw() {
  return __builtin_amdgcn_s_getreg((20 << 0) | (0 << 6) | ((4 - 1) << 11)) & 15u;
}

// Agent-scope relaxed spin for local-GPU producer-consumer handoff (GEMM1 -> GEMM2)
// followed by a single XCD L2 acquire fence (buffer_inv).
__device__ __forceinline__ bool weave_v4_wait_ge_agent_lane0(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code) {
  unsigned backoff = 1u, spins = 0u;
  while (__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
    v983_sleep(backoff);
    if (spin && ((spins & 255u) == 0u)) atomicAdd(spin, 1ull);
    ++spins;
    if (spins >= V1895_WAIT_SPINS) {
      const unsigned observed = __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
      if (spin) spin[0] = V1895_TIMEOUT_TAG | ((unsigned long long)code << 32) |
                          (unsigned long long)observed;
      v983_error(error, code);
      return false;
    }
    if (backoff <= 512u) ++backoff;
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return true;
}

__device__ __forceinline__ void weave_v4_gemm1_direct(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, bool split_128 FI_CTX_PARAM) {
  (void)split_128;
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x & 255u;
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  const uint32_t bar_addr = (threadIdx.x >= 256u) ? 65456u : 65440u;
  weave_r2x::LdsU8* const lds_grp = reinterpret_cast<weave_r2x::LdsU8*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + ((threadIdx.x >= 256u) ? 32768u : 0u)));
  auto* trace = (unsigned long long*)o.trace;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  auto* xcd_plan = reinterpret_cast<WeaveXcdPlan*>(ck.ck_a + WEAVE_XCD_PLAN_OFFSET);
  if (plan->total_m_tiles == 0u || plan->total_padded_rows == 0u) return;
  const unsigned n1_blocks = __builtin_amdgcn_readfirstlane(ck.ck_intermediate / 128u);
  const unsigned num_tokens = __builtin_amdgcn_readfirstlane(e.world * e.capacity);
  const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
  const unsigned pad_gather = __builtin_amdgcn_readfirstlane(plan->pad_gather_slot);
  const unsigned xcc_raw = __builtin_amdgcn_readfirstlane(weave_hw_xcc_raw());
  const unsigned my_xcd = (xcd_plan->num_domains == 1u) ? 0u : (xcc_raw & 3u);
  const unsigned my_xcd_bit = 1u << xcc_raw;
  const int32_t* stage1_ids = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
  const unsigned* recv_ready = reinterpret_cast<const unsigned*>(o.recv_payload_ready);
  const unsigned char* recv_payload = reinterpret_cast<const unsigned char*>(
      reinterpret_cast<const uint64_t*>(e.peer_payload_table)[e.rank]) -
      static_cast<uint64_t>(e.rank) * e.capacity * e.payload_bytes;
  const float* recv_scale = reinterpret_cast<const float*>(
      reinterpret_cast<const uint64_t*>(e.peer_scale_table)[e.rank]) -
      static_cast<uint64_t>(e.rank) * e.capacity * e.scale_groups;
  volatile WeaveBk64LocalU32* sh_mt  = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));
  volatile WeaveBk64LocalU32* sh_n1  = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
  volatile WeaveBk64LocalU32* sh_rdy = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65488u + grp_sh));

  // Drain any prior caller's broadcast read (e.g. weave_v4_group_no_error at 65476)
  // before tid==0 writes sh_mt/sh_n1/sh_rdy.
  weave_r2x_group_bar();

  // Explicit finite induction bound keeps LLVM 22 AMDGPU StructurizeCFG at Depth=1
  // (avoids spurious nested structurized loop around break + early return).
  // BM=128/256 already runs 2-4 consecutive BM=64 chunks per claim on the same CU (4x in-CU B reuse),
  // so chunk_mt=1 (mt-outer, n1-inner) finishes each M-tile immediately for zero GEMM1->GEMM2 stall!
  const unsigned max_s1_iters = __builtin_amdgcn_readfirstlane(plan->total_m_tiles) * n1_blocks + 1u;
  for (unsigned _s1_it = 0u; _s1_it < max_s1_iters; ++_s1_it) {
    if (tid == 0u) {
      unsigned c_mt = 0xffffffffu, c_n1 = 0u, c_rdy = 0u;
      if (weave_xcd_claim_work(xcd_plan, xcd_plan->s1_cur, my_xcd, n1_blocks, 1u, c_mt, c_n1)) {
        c_rdy = __hip_atomic_load(reinterpret_cast<unsigned*>(o.a_tile_ready) + c_mt,
                                  __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      *sh_mt = c_mt;
      *sh_n1 = c_n1;
      *sh_rdy = c_rdy;
    }
    weave_r2x_group_bar();
    const unsigned mt = __builtin_amdgcn_readfirstlane(*sh_mt);
    if (mt == 0xffffffffu) break;
    const unsigned n1 = __builtin_amdgcn_readfirstlane(*sh_n1);
    const unsigned rdy_mask = __builtin_amdgcn_readfirstlane(*sh_rdy);
    const WeaveMTileDesc d_raw = tiles[mt];
    WeaveMTileDesc d;
    d.expert_id  = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
    d.row_start  = __builtin_amdgcn_readfirstlane(d_raw.row_start);
    d.bm         = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.bm));
    d.valid_rows = static_cast<uint16_t>(__builtin_amdgcn_readfirstlane(d_raw.valid_rows));
    d.tile_idx   = __builtin_amdgcn_readfirstlane(d_raw.tile_idx);

    // Per-XCD coherency protocol: each XCD invalidates its L2 at most ONCE per M-tile
    // (after remote payload has landed); A/sa loads use sc0=1 (L1 bypass, L2 cached).
    if ((rdy_mask & my_xcd_bit) == 0u) {
      auto* cached_ready = reinterpret_cast<unsigned*>(o.a_tile_ready) + mt;
      if ((rdy_mask & 0x80000000u) != 0u) {
        // Another XCD or SM0 already confirmed recv_payload_ready; only invalidate this XCD's L2.
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        asm volatile("" ::: "memory");
        if (tid == 0u)
          __hip_atomic_fetch_or(cached_ready, my_xcd_bit, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      } else {
        FI_BG(V1988_FI_DETAIL, V1988_EV_GEMM1_TILE_WAIT, mt);
        const bool rdy_ok = weave_wait_tile_payload_ready(recv_ready, stage1_ids, d, pad_gather,
                                           trace + 16u + cta * 16u + 14u,
                                           reinterpret_cast<unsigned*>(e.error));
        FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM1_TILE_WAIT, mt);
        if (!rdy_ok) return;
        asm volatile("" ::: "memory");
        if (tid == 0u)
          __hip_atomic_fetch_or(cached_ready, 0x80000000u | my_xcd_bit,
                                __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }

    const unsigned g1_aux = ((unsigned)d.bm << 16u) | (unsigned)d.valid_rows;
    FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
    const int32_t* ids = stage1_ids + d.row_start;
#if (WEAVE_BLOCK_M_L1) == 16 || (WEAVE_BLOCK_M_L1) == 32
    if (d.valid_rows > (WEAVE_BLOCK_M_L1)) {
      #pragma clang loop unroll(disable)
      for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += (WEAVE_BLOCK_M_L1)) {
        if (r_off > 0u) weave_r2x_group_bar();
        const unsigned r_rem = d.valid_rows - r_off;
        const unsigned chunk = (r_rem > (WEAVE_BLOCK_M_L1)) ? (WEAVE_BLOCK_M_L1) : r_rem;
        weave_r2x::body<(WEAVE_BLOCK_M_L1) / 16, 1, 1, 256, 0, 0, 1>(
            lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, nullptr,
            d.row_start + r_off, static_cast<int>(chunk), static_cast<int>(n1),
            static_cast<int>(d.expert_id), recv_payload,
            reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
            reinterpret_cast<const float*>(ck.ck_b_scale),
            reinterpret_cast<uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<float*>(ck.ck_quant_scale),
            num_tokens, ck.ck_hidden, ck.ck_intermediate, run);
      }
    } else
#endif
    if (d.valid_rows > 64u) {
      #pragma clang loop unroll(disable)
      for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
        if (r_off > 0u) weave_r2x_group_bar();
        const unsigned r_rem = d.valid_rows - r_off;
        const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
        weave_r2x::unit<1, 1, 256, 0, 0, 1>(
            lds_grp, bar_addr, static_cast<int>(tid), ids + r_off, nullptr,
            d.row_start + r_off, static_cast<int>(chunk), static_cast<int>(n1),
            static_cast<int>(d.expert_id), recv_payload,
            reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
            reinterpret_cast<const float*>(ck.ck_b_scale),
            reinterpret_cast<uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<float*>(ck.ck_quant_scale),
            num_tokens, ck.ck_hidden, ck.ck_intermediate, run);
      }
    } else if (d.bm == 16u) {
      weave_dispatch_stage1_bk64<16u>(ids, (int32_t)d.expert_id, recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale), nullptr,
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale), d.row_start, d.valid_rows, n1,
          num_tokens, run, ck.ck_intermediate, ck.ck_hidden, arena);
    } else {
      weave_r2x::unit<1, 1, 256, 0, 0, 1>(
          lds_grp, bar_addr, static_cast<int>(tid), ids, nullptr,
          d.row_start, static_cast<int>(d.valid_rows), static_cast<int>(n1),
          static_cast<int>(d.expert_id), recv_payload,
          reinterpret_cast<const uint8_t*>(ck.ck_b), recv_scale,
          reinterpret_cast<const float*>(ck.ck_b_scale),
          reinterpret_cast<uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<float*>(ck.ck_quant_scale),
          num_tokens, ck.ck_hidden, ck.ck_intermediate, run);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    weave_r2x_group_bar();
    FI_EG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
    if (tid == 0u) {
      __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.stage1_tile_done) + mt,
                             1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }
}

__device__ __forceinline__ void weave_v4_gemm2_direct(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, bool split_128 FI_CTX_PARAM) {
  (void)split_128;
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x & 255u;
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  const uint32_t bar_addr = (threadIdx.x >= 256u) ? 65456u : 65440u;
  weave_r2x::LdsU8* const lds_grp = reinterpret_cast<weave_r2x::LdsU8*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + ((threadIdx.x >= 256u) ? 32768u : 0u)));
  auto* trace = (unsigned long long*)o.trace;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  auto* xcd_plan = reinterpret_cast<WeaveXcdPlan*>(ck.ck_a + WEAVE_XCD_PLAN_OFFSET);
  if (plan->total_m_tiles == 0u || plan->total_padded_rows == 0u) return;
  const unsigned n1_blocks = __builtin_amdgcn_readfirstlane(ck.ck_intermediate / 128u);
  const unsigned n2_blocks = __builtin_amdgcn_readfirstlane(o.hidden / 128u);
  const unsigned init_m_tiles = __builtin_amdgcn_readfirstlane(plan->total_m_tiles);
  const unsigned run = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
  const unsigned xcc_raw = __builtin_amdgcn_readfirstlane(weave_hw_xcc_raw());
  const unsigned my_xcd = (xcd_plan->num_domains == 1u) ? 0u : (xcc_raw & 3u);
  const unsigned my_xcd_bit = 1u << xcc_raw;
  const int32_t* stage2_ids = reinterpret_cast<const int32_t*>(ck.ck_m64_sorted_ids);
  const float* weights = reinterpret_cast<const float*>(o.stage2_weights);
  const unsigned* row_route_id = reinterpret_cast<const unsigned*>(o.row_route_id);
  (void)e.recv_meta;
  volatile WeaveBk64LocalU32* sh_mt   = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));
  volatile WeaveBk64LocalU32* sh_nb   = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
  volatile WeaveBk64LocalU32* sh_done = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65480u + grp_sh));
  volatile WeaveBk64LocalU32* sh_ok   = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65488u + grp_sh));

