    const unsigned g1_aux = ((unsigned)d.bm << 16u) | (unsigned)d.valid_rows;
    FI_BG(V1988_FI_CORE, V1988_EV_GEMM1_TILE, g1_aux);
#if V44_CKA && V44_CKA_READ
    const int32_t* ids = v44_cka_ids(env) + d.row_start;
#else
    const int32_t* ids = stage1_ids + d.row_start;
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
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned char* arena, bool split_128, unsigned* compute_done_ptr,
    unsigned long long* claim_ptr, unsigned g2_base_row FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const WeaveCkExt& ck = env.ck;
  const unsigned cta = blockIdx.x, tid = threadIdx.x & 255u;
  const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
  auto* trace = (unsigned long long*)o.trace;
  const volatile WeaveTilePlanTable* plan =
      reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const auto* tiles = reinterpret_cast<const WeaveMTileDesc*>(ck.ck_a + 64u);
  if (__builtin_amdgcn_readfirstlane(plan->total_m_tiles) == 0u ||
      __builtin_amdgcn_readfirstlane(plan->total_padded_rows) == 0u) return;
  const unsigned n1_blocks = ck.ck_intermediate / 128u;
  const unsigned n2_blocks = o.hidden / 128u;
  const int32_t* stage2_ids = reinterpret_cast<const int32_t*>(ck.ck_m64_sorted_ids);
  const float* weights = reinterpret_cast<const float*>(o.stage2_weights);
  const unsigned* row_route_id = reinterpret_cast<const unsigned*>(o.row_route_id);
  const unsigned region_bytes = V809_META_HEADER + e.capacity * V809_META_STRIDE;
  volatile WeaveBk64LocalU32* sh_done = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65480u + grp_sh));
  volatile WeaveBk64LocalU32* sh_tile = reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u + grp_sh));

  const unsigned init_m_tiles = __builtin_amdgcn_readfirstlane(plan->total_m_tiles);
#if WEAVE_KNOB_BN2_MODE == 64
  const bool use_bn64 = true;
#elif WEAVE_KNOB_BN2_MODE == 128
  const bool use_bn64 = false;
#else
  const unsigned n_large_tiles = __builtin_amdgcn_readfirstlane(plan->num_tiles[0] + plan->num_tiles[1]);
  const bool use_bn64 = (n_large_tiles == 0u) && (init_m_tiles >= 16u) && (init_m_tiles * n2_blocks <= 320u);
#endif
#if WEAVE_KNOB_S2_NGROUP_MODE >= 1
  const unsigned n2_group = (!use_bn64 && ((n2_blocks % WEAVE_KNOB_S2_NGROUP_MODE) == 0u)) ? WEAVE_KNOB_S2_NGROUP_MODE : 1u;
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

  for (;;) {
    const unsigned tile = weave_v4_next_tile(claim_ptr ? claim_ptr : (trace + 12u), arena);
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
      if (__builtin_amdgcn_readfirstlane(sh_w[0]) == 0u) { FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt); return; }
      // Un-elidable once-per-mt AGENT acquire (L1+L2 inv only; 128MB MALL W2 weights stay 100% hot!)
      asm volatile("buffer_inv sc1\ns_waitcnt vmcnt(0)\n" ::: "memory");
      last_acq_mt = mt;
    }
    FI_EG(V1988_FI_DETAIL, V1988_EV_GEMM2_TILE_WAIT, mt);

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
        if (d.bm == 32u) {
          weave_s2_small_1x4_bn64<32u>(ids, (int32_t)d.expert_id,
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
              (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), d.row_start, d.valid_rows, n2_eff, run,
              o.hidden, ck.ck_intermediate, arena);
        } else {
          weave_s2_small_1x4_bn64<64u>(ids, (int32_t)d.expert_id,
              reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
              reinterpret_cast<const uint8_t*>(o.ck_w2),
              reinterpret_cast<const float*>(ck.ck_quant_scale),
              reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
              (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), d.row_start, d.valid_rows, n2_eff, run,
              o.hidden, ck.ck_intermediate, arena);
        }
      } else if (use_bn64 && (n2_eff & 1u) != 0u) {
        // Odd half of >=128 row tile already computed by even half (BN=128)
      } else if (split_128 && (d.bm == 128u || d.bm == 256u)) {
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
                (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), rs_c, chunk, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          } else {
            weave_dispatch_stage2_bk64<32u>(ids + r_off, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), weights + rs_c,
                (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), rs_c, chunk, n2, run,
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
            (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), d.row_start, v0, n2, run,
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
                (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), rs1, rem, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          } else if (rem > 32u) {
            weave_dispatch_stage2_bk64<64u>(ids1, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), w1,
                (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), rs1, rem, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          } else {
            weave_dispatch_stage2_bk64<32u>(ids1, (int32_t)d.expert_id,
                reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
                reinterpret_cast<const uint8_t*>(o.ck_w2),
                reinterpret_cast<const float*>(ck.ck_quant_scale),
                reinterpret_cast<const float*>(o.ck_w2_scale), w1,
                (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), rs1, rem, n2, run,
                o.hidden, ck.ck_intermediate, arena);
          }
        }
      } else if (d.bm == 128u) {
        weave_dispatch_stage2_bk64<128u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), d.row_start, d.valid_rows, n2, run,
            o.hidden, ck.ck_intermediate, arena);
      } else if (d.bm == 32u) {
        weave_dispatch_stage2_bk64<32u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), d.row_start, d.valid_rows, n2, run,
            o.hidden, ck.ck_intermediate, arena);
      } else {
        weave_dispatch_stage2_bk64<64u>(ids, (int32_t)d.expert_id,
            reinterpret_cast<const uint8_t*>(ck.ck_quant_output),
            reinterpret_cast<const uint8_t*>(o.ck_w2),
            reinterpret_cast<const float*>(ck.ck_quant_scale),
            reinterpret_cast<const float*>(o.ck_w2_scale), weights + d.row_start,
            (reinterpret_cast<uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(g2_base_row) * o.hidden), d.row_start, d.valid_rows, n2, run,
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
    const unsigned completed = __builtin_amdgcn_readfirstlane(sh_done[0]);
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

#include "ep16_transport.hpp"
#include "ep16_combine.hpp"

// v20 launch ABI: 800-byte by-value envelope + 8-byte context pointer.
#include "dual_cta_dedup_overlap.hpp"
#include "dual_cta_combine.hpp"
#include "dual_cta_tail.hpp"  // (V45_TAIL; alias only when off)
#include "dual_cta_front.hpp"  // (V45_META/V45_STAGE/V45_PULL; alias only when off)
#include "dual_cta_scheduler.hpp"  // SP (3-mode CU scheduler + single-plan 3-pass overlap)

#if DUAL_CTA_PATHB
extern "C" __global__ __launch_bounds__(256, 2)
#else
extern "C" __global__ __launch_bounds__(512, 1)
#endif
void stage_ep16_turbo_overlap(V983Envelope envelope,
                              const Ep16TurboContext* __restrict__ context) {
  const unsigned cta = blockIdx.x, tid = threadIdx.x,
                 wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
  if (!context) return;
  (void)envelope;
  const V983Envelope* envp = reinterpret_cast<const V983Envelope*>(
      __builtin_amdgcn_kernarg_segment_ptr());
  const auto& env = envp->base; const auto& e = env.base; const auto& o = envp->ov1;
#if DUAL_CTA_PATHB
  if (gridDim.x != 160u || gridDim.y != 1u || gridDim.z != 1u ||
      blockDim.x != 256u || blockDim.y != 1u || blockDim.z != 1u) {
#else
  if (gridDim.x != 80u || gridDim.y != 1u || gridDim.z != 1u ||
      blockDim.x != 512u || blockDim.y != 1u || blockDim.z != 1u) {
#endif
    if (cta == 0u && tid == 0u && e.error) v983_error((unsigned*)e.error, 99u);
    return;
  }
  const auto& x = *context;
  if (!v1864_validate_envelope_general(env, o, tid) || e.world != 16u ||
      x.magic != EP16_TURBO_MAGIC || !x.generation || !x.runtime ||
      !x.timeout_ticks || !x.compute_done || !x.gda_state) {
    if (tid == 0u && e.error) v983_error((unsigned*)e.error, 900u);
    return;
  }
  auto* arena = g_v1262_phase_arena;
  auto* trace = (unsigned long long*)o.trace;
  if (tid == 0u) trace[16u + cta * 16u] = v983_clock();
#if !DUAL_CTA_PATHB
  weave_4wave_barrier_reset_65440(arena);
  if (tid == 0u) v1262_publish_wait_context((unsigned*)e.error, e.rank, 1u);
  __syncthreads();
#endif
  FI_OPEN(wave);

