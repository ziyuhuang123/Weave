__device__ __forceinline__ bool v46_gemm2_item(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned mt, unsigned cidx,
    unsigned n2g, unsigned& last_acq_mt, unsigned* compute_done_ptr,
    unsigned v54_q, unsigned v54_x, unsigned v54_T FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned tid = threadIdx.x & 255u;
  const unsigned grp_sh = v46_grp_sh();
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  const unsigned n1_blocks = ck.ck_intermediate / 128u;
  const unsigned n2_blocks = o.hidden / 128u;
  const int32_t* stage2_ids = reinterpret_cast<const int32_t*>(ck.ck_m64_sorted_ids);
  const float* weights = reinterpret_cast<const float*>(o.stage2_weights);
  const unsigned* row_route_id = reinterpret_cast<const unsigned*>(o.row_route_id);
  volatile WeaveBk64LocalU32* sh_done = reinterpret_cast<volatile WeaveBk64LocalU32*>(
      reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65480u + grp_sh));
  const unsigned run = ck.ck_route_rows;
  const WeaveMTileDesc d_raw = tiles[mt];
  const unsigned expert_id = __builtin_amdgcn_readfirstlane(d_raw.expert_id);
  const unsigned row_start = __builtin_amdgcn_readfirstlane(d_raw.row_start);
  const unsigned bm = __builtin_amdgcn_readfirstlane(d_raw.bm);
  const unsigned valid_rows = __builtin_amdgcn_readfirstlane(d_raw.valid_rows);
  FI_BG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
  if (mt != last_acq_mt) {
    volatile WeaveBk64LocalU32* sh_w = reinterpret_cast<volatile WeaveBk64LocalU32*>(
        reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65476u + grp_sh));
    weave_4wave_barrier_65440(arena);
    if (tid == 0u) {
      const unsigned* s1p = reinterpret_cast<const unsigned*>(o.stage1_tile_done) + mt * (V46_NSUB);
      unsigned backoff = 1u, spins = 0u, ok = 1u;
      unsigned s1_all = 0u;
      #pragma unroll
      for (unsigned s1i = 0u; s1i < (V46_NSUB); ++s1i)
        s1_all |= __hip_atomic_load(s1p + s1i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      while (!v46_s1_ready(reinterpret_cast<const unsigned*>(o.stage1_tile_done), mt, n1_blocks)) {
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
      (void)s1_all;
      sh_w[0] = ok;
#if V54_CACHE_S1 && V54_S1_INV == 0
      // v54: piggy-back the narrow-scope predicate on the existing ok broadcast (no extra barrier).  It is
      // evaluated AFTER the done count reached n1_blocks, which is what makes the monotone steal counter a
      // proof that every producer of this tile ran on this XCD.
      if (ok) {
        const unsigned* v54pf = reinterpret_cast<const unsigned*>(o.plan_flags);
        if (v54_same_xcd(v54pf, v54_q, expert_id, mt - v54pf[V46_BASE + v54_q], v54_T, v54_x)) sh_w[0] = 3u;
      }
#endif
    }
    weave_4wave_barrier_65440(arena);
    const unsigned v54_st = __builtin_amdgcn_readfirstlane(sh_w[0]);
    if (v54_st == 0u) { FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt); return false; }
#if V54_S1_BYPASS_MALL
    // v59 L3: every GEMM2 A / sa load is issued with the SC1 policy (stage1_out / stage1_scale are read
    // straight from the MALL), so only the per-CU L1 has to be dropped.  The 4 MB XCD L2 is never wiped and
    // stays 100% dedicated to the read-only MoE B weights.
    asm volatile("buffer_inv sc0\ns_waitcnt vmcnt(0)\n" ::: "memory");
#elif V54_CACHE_S1 && V54_S1_INV == 0
    // same XCD as every producer: the 4 MB L2 already holds the newest line, only the per-CU L1 must go.
    if (v54_st == 3u) asm volatile("buffer_inv sc0\ns_waitcnt vmcnt(0)\n" ::: "memory");
    else
    asm volatile("buffer_inv sc1\ns_waitcnt vmcnt(0)\n" ::: "memory");
#else
    asm volatile("buffer_inv sc1\ns_waitcnt vmcnt(0)\n" ::: "memory");
#endif
    last_acq_mt = mt;
  }
  FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);
  const unsigned g2_aux = ((n2g & 0x7u) << 28u) | ((bm & 0xfffu) << 16u) | (valid_rows & 0xffffu);
  FI_BG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
  const int32_t* ids = stage2_ids + row_start;
  uint16_t* c_out = reinterpret_cast<uint16_t*>(o.gemm2_output);
  // S1F direct epilogue: v46_tok_scatter tags the unique route row of every nexp==1 bucket.
  // INTRA tags are enabled by WEAVE_LOCAL_SCATTER_DEDUP; cross-node tags by WEAVE_DEDUP_MODE 1/3.
  // Only pass row tags when v46_tok_scatter actually wrote them.  DEDUP_MODE alone is insufficient:
  // local dedup may be off and mode 2 deliberately leaves cross-node rows untagged.
#ifndef DUAL_CTA_S1F_EN
#define DUAL_CTA_S1F_EN 0
#endif
  const unsigned* row_dir = (DUAL_CTA_S1F_EN) ? reinterpret_cast<const unsigned*>(e.sorted_weights) : nullptr;
  const uint64_t* peer_tab = reinterpret_cast<const uint64_t*>(o.peer_return_payload_table);
  const uint64_t* node_tab = reinterpret_cast<const uint64_t*>(x.node_partial_table);
  const unsigned node_row_base = (e.rank & 7u) * x.node_tokens;
  const unsigned my_node = e.rank >> 3u;
  #pragma clang loop unroll(disable)
  for (unsigned g = 0u; g < n2g; ++g) {
    const unsigned n2 = cidx * n2g + g;
#if DUAL_CTA_G2_DYN_SELECT
    if (bm == 16u) {
#if GEMM1X4_G2_BN512 && GEMM1X4_BN512_BM16
      if (g + 3u < n2g) {
        weave_s2_1x4_bn512<16u, (GEMM1X4_G2_BN512)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        g += 3u;
      } else
#endif
      if (g + 1u < n2g) {
        weave_s2_1x4_bn256<16u, (GEMM1X4_G2_BN256)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        ++g;
      } else {
        // odd trailing 128-col block (no model has one: n2g is 4 or 8); the BM=32 body masks rows >= valid_rows
        weave_dispatch_stage2_bk64<32u>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
      }
    } else
#endif
#if GEMM1X4_G2_BN512 && (GEMM1X4_BN512_BM48 || DUAL_CTA_G2_DYN_SELECT)
#if GEMM1X4_BN512_BM48
    if (bm == 48u) {
      if (g + 3u < n2g) {
        weave_s2_1x4_bn512<48u, (GEMM1X4_G2_BN512)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        g += 3u;
      } else {
        weave_s2_1x4_bn256<48u, (GEMM1X4_G2_BN256)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
      }
    } else
#endif
    if (bm == 128u) {
      weave_dispatch_stage2_bk64<128u>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
    } else
#endif
    if (bm == 32u) {
#if GEMM1X4_G2_BN512 && GEMM1X4_BN512_BM32
      if (g + 3u < n2g) {
        weave_s2_1x4_bn512<32u, (GEMM1X4_G2_BN512)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        g += 3u;
      } else
#endif
#if GEMM1X4_G2_BN384 && GEMM1X4_BN384_BM32
      if (g + 2u < n2g) {
        weave_s2_1x4_bn384<32u, (GEMM1X4_G2_BN384)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        g += 2u;
      } else
#endif
#if GEMM1X4_G2_BN256 && GEMM1X4_BN256_BM32
      if (g + 1u < n2g) {
        weave_s2_1x4_bn256<32u, (GEMM1X4_G2_BN256)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        ++g;
      } else
#endif
      weave_dispatch_stage2_bk64<32u>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
    } else {
#if GEMM1X4_G2_BN512 && GEMM1X4_BN512_BM64
      // GEMM1X4: four adjacent 128-col blocks per K loop when a full 512-column group remains
      if (g + 3u < n2g) {
        weave_s2_1x4_bn512<64u, (GEMM1X4_G2_BN512)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        g += 3u;
      } else
#endif
#if GEMM1X4_G2_BN384 && GEMM1X4_BN384_BM64
      if (g + 2u < n2g) {
        weave_s2_1x4_bn384<64u, (GEMM1X4_G2_BN384)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        g += 2u;
      } else
#endif
#if GEMM1X4_G2_BN256
      // GEMM1X4: two adjacent 128-col blocks (n2, n2+1) per K loop: one A tile / LDS stage / barrier per 256 cols
      if (g + 1u < n2g) {
        weave_s2_1x4_bn256<64u, (GEMM1X4_G2_BN256)>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
        ++g;
      } else
#endif
#if V61_G2_1X4 == 2
      // V61: GEMM2 1x4 with the distance-2 load pipeline (dual_cta_s2_prefetch.hpp)
      weave_s2_1x4_pf2<64u>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
#elif V61_G2_1X4
      weave_s2_1x4_bk128_zerob<64u>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
#else
      weave_dispatch_stage2_bk64<64u>(ids, (int32_t)expert_id,
          reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
          reinterpret_cast<const uint8_t*>(o.ck_w2),
          reinterpret_cast<const float*>(ck.ck_quant_scale),
          reinterpret_cast<const float*>(o.ck_w2_scale), weights + row_start,
          c_out, row_start, valid_rows, n2, run, o.hidden, ck.ck_intermediate, arena, row_dir, peer_tab, node_tab, node_row_base, my_node);
#endif
    }
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  FI_EG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
  if (tid == 0u) {
    // s13 R1: all 4 waves' GEMM2 stores completed (vmcnt(0) + barrier); release (L2 write-back) + count
#if V46_R1 >= 2
    __threadfence();
#endif
    sh_done[0] = __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(o.row_n_done) + mt, n2g,
                                        V46_RND_ORDER, __HIP_MEMORY_SCOPE_AGENT) + n2g;
  }
  weave_4wave_barrier_65440(arena);
  const unsigned completed = __builtin_amdgcn_readfirstlane(sh_done[0]);
  if (completed == n2_blocks) {
    // s13 R1: the completing group acquires the other groups' released column blocks (every wave), then
    // publishes each token's row count with RELEASE (consumer: the ACQUIRE CAS in v46_sweep_pass)
#if V46_R1 >= 2
    __threadfence();
#endif
#if V46_R1 >= 1
    v42_acq_agent();
#endif
    for (unsigned r = tid; r < valid_rows; r += 256u) {
      const unsigned row = row_start + r;
      const unsigned id = row_route_id[row];
      if (id == 0xffffffffu) continue;
      const unsigned g2p = id & 0xffffffu;
      const unsigned long long divmod = v983_divmod_u32(g2p, e.capacity + 1u);
      const unsigned src = (unsigned)(divmod >> 32);
      const unsigned slot = (unsigned)divmod;
      const unsigned key = src * e.capacity + slot;
      if (row_dir != nullptr && row_dir[row] != 0u) {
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
    weave_4wave_barrier_65440(arena);
    if (tid == 0u && compute_done_ptr)
      __hip_atomic_fetch_add(compute_done_ptr, o.n2_blocks, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  return true;
}

// -------------------------------------------------------------------------------------------------------------
// Atrex loop: unified GEMM1 <-> GEMM2 work loop of one 4-wave compute group.
// Decision word (tid0 -> LDS 65472 -> readfirstlane): act[31:30] pass[29:28] sub[27:20] mt[19:0]
//   act 0 idle, 1 GEMM1 (sub = n1 block), 2 GEMM2 (sub = claim index), 3 exit (pass 0) / error (pass 1)
// Priority: (1) GEMM2 whose M tile already finished GEMM1, passes 1,2,0,3 (frees bucket_done -> scatter early;
//               remote rows first: they feed NodeReduce + the inter-node return RDMA)
//           (2) GEMM1 item: q0, then q1, q2 (once planned + pulled), then q3 (one item per decision = non-blocking
//               steal: a pass that is not ready yet is skipped, never waited for)
//           (3) GEMM2 of an M tile whose GEMM1 items are all claimed (waits for a running group, never for a plan)
//           (4) exit when q1/q2 are planned and every pass's GEMM2 cursor reached T*n2c
// seen bits (tid0-private, LDS): 0 LOCAL_RDY, 1 P1_PLAN, 2+q PULL_RDY[q]
// -------------------------------------------------------------------------------------------------------------
#define V46_ACT_IDLE 0u
#define V46_ACT_G1 1u
#define V46_ACT_G2 2u
#define V46_ACT_END 3u
#define V46_WORD(a, p, s, mt) ((((a) & 3u) << 30u) | (((p) & 3u) << 28u) | (((s) & 0xffu) << 20u) | ((mt) & 0xfffffu))
#define V46_W_EXIT V46_WORD(V46_ACT_END, 0u, 0u, 0u)
#define V46_W_ERR  V46_WORD(V46_ACT_END, 1u, 0u, 0u)
// Idle marker used by compact scheduling once this CTA cannot claim more work.
// The Atrex loop upgrades it to EXIT only after the exact tile-completion count
// reaches the host-staged target.  Keeping that check outside v46_decide avoids
// extending the already saturated MFMA decision live ranges.
#define V46_W_CLAIMED V46_WORD(V46_ACT_IDLE, 2u, 0u, 0u)

// Official WEAVE_READY_QUEUE: the ready-GEMM2 claim order.  Mode 1 is the GEMM1X4 remote-first baseline.
__device__ __forceinline__ unsigned v46_g2_pass(unsigned j) {
#if WEAVE_READY_QUEUE == 0
  return (j == 0u) ? 0u : ((j == 1u) ? 3u : ((j == 2u) ? 1u : 2u));   // local head, local tail, remote
#elif WEAVE_READY_QUEUE == 1
  return (j < 2u) ? (j + 1u) : ((j == 2u) ? 0u : 3u);                // remote first (baseline)
#elif WEAVE_READY_QUEUE == 2
  return (j == 0u) ? 2u : ((j == 1u) ? 1u : ((j == 2u) ? 3u : 0u));
#else
  return (j == 0u) ? 3u : ((j == 1u) ? 0u : ((j == 2u) ? 2u : 1u));
#endif
}
// DUAL_CTA priority contract: q0 claims establish the local head immediately.  Once the
// remote plan is visible AND at least one q0 GEMM1 claim has been made, inter-node
// GEMM1 passes run before the remaining local tiles.  Every group makes one q0
// claim in its first decision, so the local head is not starved by a pre-staged
// remote plan.
__device__ __forceinline__ bool v46_g1_q0_started(unsigned* pf) {
#if V55_COALESCE_SCHED && V55_SWIZZLE && (V46_NSUB == 1)
  unsigned n = 0u;
  #pragma unroll
  for (unsigned x = 0u; x < 4u; ++x)
    n += v42_ld_agent_rlx(pf + V55_G1CX + x);
  return n != 0u;
#else
  return v42_ld_agent_rlx(pf + V46_G1C) != 0u;
#endif
}

__device__ __forceinline__ unsigned v46_g1_pass(unsigned j, bool remote_first) {
  if (!remote_first) return j;                    // q0, q1, q2, q3
  return (j == 0u) ? 1u : ((j == 1u) ? 2u : ((j == 2u) ? 0u : 3u));
}

// A stage-2 tile owns V46_NSUB implicit stage-1 sub-tiles; all of them must have published n1b blocks.
__device__ __forceinline__ bool v46_s1_ready(const unsigned* s1d, unsigned mt, unsigned n1b) {
#if V46_NSUB == 1
  return __hip_atomic_load(s1d + mt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= n1b;
#else
  const unsigned base = mt * (V46_NSUB);
  #pragma unroll
  for (unsigned s = 0u; s < (V46_NSUB); ++s)
    if (__hip_atomic_load(s1d + base + s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n1b) return false;
  return true;
#endif
}
// DUAL_CTA measurement helper: earliest-wins 64-bit stamp used by the head-latency trace slot.  The four
// per-XCC GEMM1 claim queues reach tile 0 concurrently, so a plain store could overwrite the first
// timestamp with a later one.
// R4: opaque wave-uniform copy of a pointer (SGPR pair); a null test on the result is evaluated at the use site.
