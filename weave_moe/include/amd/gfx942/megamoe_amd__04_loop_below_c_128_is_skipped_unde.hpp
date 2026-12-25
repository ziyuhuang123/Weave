    const unsigned g2_aux = ((use_bn64 && d.bm <= 64u) ? 0x80000000u : 0u) |
                            (((n2_group & 0x7u) << 28u)) |
                            (((unsigned)d.bm & 0xfffu) << 16u) |
                            ((unsigned)d.valid_rows & 0xffffu);
    FI_BG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
    const int32_t* ids = stage2_ids + d.row_start;
    #pragma clang loop unroll(disable)
    for (unsigned g = 0u; g < n2_group; ++g) {
      const unsigned n2_eff = claim_idx * n2_group + g;
      const unsigned n2 = use_bn64 ? (n2_eff >> 1u) : n2_eff;
      if (use_bn64 && d.bm <= 64u) {
#if WEAVE_BLOCK_M_L2 == 16 || WEAVE_BLOCK_M_L2 == 32
        // WEAVE_BLOCK_M_L2 cap for the BN64 small-tile path: tiles with
        // d.bm > C (only 32/64 reach here) run as C-row chunks through the
        // BM=C BN64 kernel; arguments copied from the whole-tile calls below
        // with ids/weights/row offset advanced by r_off and rows = chunk.
        if (static_cast<unsigned>(d.bm) > kBmCapL2) {
          #pragma clang loop unroll(disable)
          for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += kBmCapL2) {
            const unsigned r_rem = d.valid_rows - r_off;
            const unsigned chunk = (r_rem > kBmCapL2) ? kBmCapL2 : r_rem;
            const unsigned rs_c = d.row_start + r_off;
            weave_s2_small_1x4_bn64<kBmCapL2>(ids + r_off, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), weights + rs_c,
                reinterpret_cast<uint16_t*>(o.gemm2_output), rs_c, chunk, n2_eff, run,
                o.hidden, ck.ck_intermediate, arena);
          }
        } else
#endif
        if (d.bm == 32u) {
          weave_s2_small_1x4_bn64<32u>(ids, (int32_t)d.expert_id,
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
              reinterpret_cast<uint16_t*>(o.gemm2_output), d.row_start, d.valid_rows, n2_eff, run,
              o.hidden, ck.ck_intermediate, arena);
        } else {
          weave_s2_small_1x4_bn64<64u>(ids, (int32_t)d.expert_id,
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
              reinterpret_cast<uint16_t*>(o.gemm2_output), d.row_start, d.valid_rows, n2_eff, run,
              o.hidden, ck.ck_intermediate, arena);
        }
      } else if (use_bn64 && (n2_eff & 1u) != 0u) {
        // Odd half of >=128 row tile already computed by even half (BN=128)
      }
#if WEAVE_BLOCK_M_L2 != 0
      // WEAVE_BLOCK_M_L2 = C: Stage-2 execution blockM CAP (independent of L1).
      // Placed after the BN64 branches so their semantics are untouched.  The
      // route-plan tile is unchanged; a tile larger than C runs as chunks of at
      // most C rows through the BM=C kernel (same convention as the split_128
      // loop below).  C == 128 is skipped under the dual-group LDS halving.
      else if (static_cast<unsigned>(d.bm) > kBmCapL2 && (kBmCapL2 <= 64u || !split_128)) {
        #pragma clang loop unroll(disable)
        for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += kBmCapL2) {
          const unsigned r_rem = d.valid_rows - r_off;
          const unsigned chunk = (r_rem > kBmCapL2) ? kBmCapL2 : r_rem;
          const unsigned rs_c = d.row_start + r_off;
          weave_dispatch_stage2_bk64<kBmCapL2>(ids + r_off, (int32_t)d.expert_id,
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale), weights + rs_c,
              reinterpret_cast<uint16_t*>(o.gemm2_output), rs_c, chunk, n2, run,
              o.hidden, ck.ck_intermediate, arena);
        }
      }
#endif
      else if (split_128 && (d.bm == 128u || d.bm == 256u)) {
        #pragma clang loop unroll(disable)
        for (unsigned r_off = 0u; r_off < d.valid_rows; r_off += 64u) {
          const unsigned r_rem = d.valid_rows - r_off;
          const unsigned chunk = (r_rem > 64u) ? 64u : r_rem;
          const unsigned rs_c = d.row_start + r_off;
          if (chunk > 32u) {
            weave_dispatch_stage2_bk64<64u>(ids + r_off, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), weights + rs_c,
                reinterpret_cast<uint16_t*>(o.gemm2_output), rs_c, chunk, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          } else {
            weave_dispatch_stage2_bk64<32u>(ids + r_off, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), weights + rs_c,
                reinterpret_cast<uint16_t*>(o.gemm2_output), rs_c, chunk, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          }
        }
      } else if (d.bm == 256u) {
        const unsigned v0 = (d.valid_rows > 128u) ? 128u : d.valid_rows;
        weave_dispatch_stage2_bk64<128u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            reinterpret_cast<uint16_t*>(o.gemm2_output), d.row_start, v0, n2, run,
            o.hidden, ck.ck_intermediate, arena);
        if (d.valid_rows > 128u) {
          const unsigned rem = d.valid_rows - 128u;
          const unsigned rs1 = d.row_start + 128u;
          const int32_t* ids1 = ids + 128u;
          const float* w1 = weights + rs1;
          if (rem > 64u) {
            weave_dispatch_stage2_bk64<128u>(ids1, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), w1,
                reinterpret_cast<uint16_t*>(o.gemm2_output), rs1, rem, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          } else if (rem > 32u) {
            weave_dispatch_stage2_bk64<64u>(ids1, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), w1,
                reinterpret_cast<uint16_t*>(o.gemm2_output), rs1, rem, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          } else {
            weave_dispatch_stage2_bk64<32u>(ids1, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), w1,
                reinterpret_cast<uint16_t*>(o.gemm2_output), rs1, rem, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          }
        }
      } else if (d.bm == 128u) {
        weave_dispatch_stage2_bk64<128u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            reinterpret_cast<uint16_t*>(o.gemm2_output), d.row_start, d.valid_rows, n2, run,
            o.hidden, ck.ck_intermediate, arena);
      } else if (d.bm == 32u) {
        weave_dispatch_stage2_bk64<32u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            reinterpret_cast<uint16_t*>(o.gemm2_output), d.row_start, d.valid_rows, n2, run,
            o.hidden, ck.ck_intermediate, arena);
      } else {
        weave_dispatch_stage2_bk64<64u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            reinterpret_cast<uint16_t*>(o.gemm2_output), d.row_start, d.valid_rows, n2, run,
            o.hidden, ck.ck_intermediate, arena);
      }
    }
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    FI_EG(V1988_FI_CORE, V1988_EV_GEMM2_TILE, g2_aux);
    const unsigned done_mt = mt;
    if (tid == 0u) {
      // Single AGENT release atomic: LLVM emits buffer_wbl2 sc1 + s_waitcnt + flat_atomic_add (ZERO buffer_inv!)
      sh_done[0] = __hip_atomic_fetch_add(
          reinterpret_cast<unsigned*>(o.row_n_done) + done_mt, n2_group,
          __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + n2_group;
    }
    weave_4wave_barrier_65440(arena);
    const unsigned completed = sh_done[0];
    if (completed == n2_blocks_eff) {
      const WeaveMTileDesc done_desc = tiles[done_mt];
      for (unsigned r = tid; r < done_desc.valid_rows; r += 256u) {
        const unsigned row = done_desc.row_start + r;
        const unsigned id = row_route_id[row];
        if (id == 0xffffffffu) continue;
        const unsigned g2p = id & 0xffffffu;
        const unsigned long long divmod = v983_divmod_u32(g2p, e.capacity + 1u);
        const unsigned src = (unsigned)(divmod >> 32);
        const unsigned slot = (unsigned)divmod;
        const unsigned bucket_key = src * e.capacity + slot;
        __hip_atomic_fetch_add(
            reinterpret_cast<unsigned*>(o.bucket_done) + bucket_key, 1u,
            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      weave_4wave_barrier_65440(arena);
      if (tid == 0u && compute_done_ptr) {
        __hip_atomic_fetch_add(compute_done_ptr, o.n2_blocks, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

#include "ep16/ep16_transport.hpp"
#include "ep16/ep16_combine.hpp"

// v20 launch ABI: 800-byte by-value envelope + 8-byte context pointer.
extern "C" __global__ __launch_bounds__(512, 1)
void stage_ep16_turbo_overlap(V983Envelope envelope,
                              const Ep16TurboContext* __restrict__ context) {
  const unsigned cta = blockIdx.x, tid = threadIdx.x, wave = tid >> 6u;
  if (!context) return;
  (void)envelope;
  const V983Envelope* envp = reinterpret_cast<const V983Envelope*>(
      __builtin_amdgcn_kernarg_segment_ptr());
  const auto& env=envp->base; const auto& e=env.base; const auto& o=envp->ov1;
  // K5: validate all grid/block dimensions before accessing per-CTA trace.
  if (gridDim.x!=80u || gridDim.y!=1u || gridDim.z!=1u ||
      blockDim.x!=512u || blockDim.y!=1u || blockDim.z!=1u) {
    if (cta==0u && tid==0u && e.error) v983_error((unsigned*)e.error,99u);
    return;
  }
  const auto& x=*context;
  if (!v1864_validate_envelope_general(env,o,tid) || e.world!=16u ||
      x.magic!=EP16_TURBO_MAGIC || !x.generation || !x.runtime ||
      !x.timeout_ticks || !x.compute_done || !x.gda_state) {
    if(tid==0u && e.error) v983_error((unsigned*)e.error,900u);
    return;
  }
  auto* arena=g_v1262_phase_arena;
  auto* trace=(unsigned long long*)o.trace;
  WeaveWaveRoles roles{80u,0u,80u};
  if(tid==0u) trace[16u+cta*16u]=v983_clock();
  weave_4wave_barrier_reset_65440(arena);
  if(tid==0u) v1262_publish_wait_context((unsigned*)e.error,e.rank,1u);
  __syncthreads(); // The only CTA barrier; both four-wave counters are initialized.
  FI_OPEN(wave);
#if WEAVE_CU_WAVE_SPLIT == 1
  bool dual = true;   // 0-8: 0 comm + 8 compute waves
#elif WEAVE_CU_WAVE_SPLIT == 2
  bool dual = false;  // 4-4 intra-CU overlap
#elif WEAVE_CU_WAVE_SPLIT == 3
  // 8-0 (real): CTAs 0..31 are dedicated communication CUs (waves 4..7 run
  // GDA + combine; waves 0..3 exit right after the mandatory 80-CTA route plan,
  // see below) and CTAs 32..79 are 8-wave compute CUs (waves 4..7 join GEMM as
  // group 1 after local plan + dispatch).
  bool dual = true;
#elif WEAVE_ABLATION_PRESET == 0
  // Spatial cost-model selection: enable dual-group (512 compute waves) for
  // t_local >= 64 (S>=1024) AND wide-expert models like qwen38max at S=128
  // (t_local >= 4 && est_s1_tiles >= 192) where 2x occupancy hides HBM3 latency.
  const unsigned est_s1_tiles = (e.world > 0u) ? ((e.n_experts / e.world) * (env.ck.ck_intermediate >> 7u)) : 0u;
  bool dual = (e.t_local >= WEAVE_DUALGROUP_MIN_TOKENS) || (e.t_local >= 4u && est_s1_tiles >= 192u);
#else
  bool dual = (e.t_local >= WEAVE_DUALGROUP_MIN_TOKENS);
#endif
  if(wave<4u) {
    FI_BG(V1988_FI_PHASE,V1988_EV_ROUTE_PLAN,cta);
    const bool ok=v983_route_plan_parallel_80cta(env,o,arena);
    if(cta==0u && tid==0u) trace[17u]=v983_clock();
    FI_EG(V1988_FI_PHASE,V1988_EV_ROUTE_PLAN,cta);
    if(!ok){FI_CLOSE();return;}
#if WEAVE_ABLATION_PRESET == 3 || WEAVE_CU_WAVE_SPLIT == 3
    // Waves 0..3 of the 32 dedicated comm CTAs carry no GEMM work.  The route
    // plan above REQUIRES all 80 CTAs, so they exit only after it.  Reclaim is
    // an assist only: ep16_combine (CTAs 0..31, waves 5..7) drains every bucket
    // and home/node reduce on its own (same argument as ablation preset 3).
    if(cta<32u){FI_CLOSE();return;}
#endif
  } else if(wave==4u && cta<32u) {
    ep16_gda_wave4(env,x FI_CTX_ARG);
    __syncwarp();
    FI_CLOSE();return;
  } else if(cta<32u) {
    ep16_combine(env,o,x FI_CTX_ARG);
    FI_CLOSE();return;
  } else {
    v983_local_plan_4wave(env,o,roles FI_CTX_ARG);
    v983_dispatch_4wave(env,o,roles FI_CTX_ARG);
    if(!dual){FI_CLOSE();return;}
    if(!weave_v4_group_no_error((const unsigned*)e.error,arena) ||
       !weave_v4_wait_eq1_4wave((const unsigned*)o.plan_flags+1u,
           trace+16u+cta*16u+15u,(unsigned*)e.error,211u,arena)) {
      FI_CLOSE();return;
    }
  }

  if(!weave_v4_group_no_error((const unsigned*)e.error,arena)){FI_CLOSE();return;}
  weave_v4_gemm1_direct(env,o,arena,dual FI_CTX_ARG);
  if(!weave_v4_group_no_error((const unsigned*)e.error,arena)){FI_CLOSE();return;}
  weave_v4_gemm2_direct(env,o,arena,dual,(unsigned*)x.compute_done FI_CTX_ARG);
  if(tid==0u) trace[16u+cta*16u+10u]=v983_clock();
#if (!defined(WEAVE_ALL_WAVE_COMBINE) || (WEAVE_ALL_WAVE_COMBINE != 0)) && (!defined(WEAVE_OVERLAP_PIPELINE) || (WEAVE_OVERLAP_PIPELINE != 0))
  // One-pass zero-poll post-GEMM Scatter_xGMI reclamation (up to 608 waves!)
  if(weave_v4_group_no_error((const unsigned*)e.error,arena)){
    const bool weave_scatter_dual = dual;
    if (wave < 4u || weave_scatter_dual) {
      ep16_scatter_reclaim(env,o,x,weave_scatter_dual FI_CTX_ARG);
    }
  }
#endif
  FI_CLOSE();
}
