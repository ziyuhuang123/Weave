  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto* src_rows = reinterpret_cast<const unsigned*>(e.source_bucket_rows);
  const auto* peer_meta_tbl = reinterpret_cast<const uint64_t*>(e.peer_meta_table);
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
  auto* exp_counts = reinterpret_cast<unsigned*>(e.expert_counts);
  auto* exp_cursors = reinterpret_cast<unsigned*>(e.expert_cursors);
  auto* exp_offsets = reinterpret_cast<unsigned*>(e.expert_offsets);
  auto* plan = reinterpret_cast<WeaveTilePlanTable*>(ck.ck_a);
  auto* descs = reinterpret_cast<WeaveMTileDesc*>(ck.ck_a + 64u);

  // Step 1: Zero expert_counts & mb_scatter_rem[b] on grp 0
  if (grp_id == 0u) {
    for (unsigned lid = tid; lid < local_experts; lid += 256u) {
      exp_counts[lid] = 0u;
    }
    if (tid == 0u) pf[80u + b] = 0u;
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    if (tid == 0u) {
      __threadfence();
      v41_st_agent_u32(pf + 340u + b, 1u);
    }
  }
  if (tid == 0u) { while (v42_ld_agent_rlx(pf + 340u + b) == 0u) asm volatile("s_nop 0\n" ::: "memory"); v42_acq_agent(); }
  weave_4wave_barrier_65440(arena);

  // Step 2: All n_comp_groups histogram tokens in MB b + count non-empty buckets!
  const unsigned gtid = grp_id * 256u + tid;
  const unsigned gstr = n_comp_groups * 256u;
  unsigned my_nbuckets = 0u;
  for (unsigned idx = gtid; idx < nkeys; idx += gstr) {
    const unsigned src = idx / nt_b;
    const unsigned t = t_beg + (idx - src * nt_b);
    if (t >= src_rows[src]) continue;
    const unsigned nexp = local_nexp[static_cast<uint64_t>(src) * NT + t];
    if (nexp == 0u) continue;
    ++my_nbuckets;
    const auto* tm = reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[src] + 64ull) + t;
    uint4 v0, v1;
    v41_ld2_sc1_u4(reinterpret_cast<const unsigned char*>(tm) + 0u,
                   reinterpret_cast<const unsigned char*>(tm) + 16u, v0, v1);
    const uint4 vz = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (unsigned k = 0u; k < 12u; ++k) {
      if (k < e.topk) {
        const uint16_t em = v41_pick_u16(v0, v1, vz, k);
        if (em != 0xffffu && (em >> 12u) == m) {
          const unsigned lid = em & 0xfffu;
          if (lid < local_experts) __hip_atomic_fetch_add(exp_counts + lid, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
    }
  }
  if (my_nbuckets) __hip_atomic_fetch_add(pf + 80u + b, my_nbuckets, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    __hip_atomic_fetch_add(pf + 112u + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
  }

  // Step 3: Grp 0 builds expert offsets, expert-major WeaveMTileDesc[], zeroes s1_done/row_n_done
  if (grp_id == 0u) {
    if (tid == 0u) {
      while (v42_ld_agent_rlx(pf + 112u + b) < n_comp_groups) asm volatile("s_nop 0\n" ::: "memory"); v42_acq_agent();
      unsigned cur_row = 0u;
      unsigned total_tiles = 0u;
      unsigned total_valid = 0u;
#if V44_BM128
      // BM=128 tiles, unless that leaves fewer GEMM1 work items than compute groups
      unsigned use128 = 1u;
      {
        unsigned nt128 = 0u;
        for (unsigned lid = 0u; lid < local_experts; ++lid) {
          unsigned rem = exp_counts[lid];
          while (rem > 0u) {
            const unsigned bm = (rem > 96u) ? 128u : ((rem > 32u) ? 64u : 32u);
            rem -= (rem > bm) ? bm : rem;
            ++nt128;
          }
        }
        if (nt128 * (ck.ck_intermediate / 128u) < V44_BM128_MINWORK * n_comp_groups) use128 = 0u;
        pf[620u + b] = use128 + 2u * nt128;  // diagnostic only
      }
#endif
      for (unsigned lid = 0u; lid < local_experts; ++lid) {
        const unsigned cnt = exp_counts[lid];
        exp_offsets[lid] = cur_row;
        exp_cursors[lid] = cur_row;
        total_valid += cnt;
        unsigned rem = cnt;
        while (rem > 0u) {
#if V44_BM128
          unsigned bm = (use128 && rem > 96u) ? 128u : ((rem > 32u) ? 64u : 32u);
#else
          unsigned bm = (rem > 32u) ? 64u : 32u;
#endif
          unsigned vr = (rem > bm) ? bm : rem;
          WeaveMTileDesc d{};
          d.expert_id = lid;
          d.row_start = cur_row;
          d.bm = static_cast<uint16_t>(bm);
          d.valid_rows = static_cast<uint16_t>(vr);
          d.tile_idx = total_tiles;
          descs[total_tiles++] = d;
          cur_row += ((vr + 15u) & ~15u);
          rem -= vr;
        }
      }
      exp_offsets[local_experts] = cur_row;
      plan->total_valid_rows = total_valid;
      plan->total_padded_rows = cur_row;
      plan->total_m_tiles = total_tiles;
      plan->pad_gather_slot = e.world * e.capacity;
      unsigned zero_v = 0u;
      asm volatile("" : "+v"(zero_v));
      for (unsigned bk = 0u; bk < 4u; ++bk) { plan->num_tiles[bk] = zero_v; plan->bucket_offset[bk] = zero_v; }
      const unsigned half_rr = ck.ck_route_rows >> 1u;
      const unsigned g2_base = (M >= 2u && cur_row <= half_rr) ? ((b & 1u) * half_rr) : 0u; // V42 D4
      pf[300u + b] = g2_base;
    }
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    const unsigned nt_m = plan->total_m_tiles;
    auto* s1_done = reinterpret_cast<unsigned*>(o.stage1_tile_done);
    auto* rn_done = reinterpret_cast<unsigned*>(o.row_n_done);
    for (unsigned mt = tid; mt < nt_m; mt += 256u) {
      s1_done[mt] = 0u;
      rn_done[mt] = 0u;
    }
    // Fill padding rows
    const unsigned pad_gather = plan->pad_gather_slot;
    const unsigned padded_rows = plan->total_padded_rows;
    auto* s1_ids = reinterpret_cast<int32_t*>(ck.ck_sorted_token_ids);
    auto* s2_ids = reinterpret_cast<int32_t*>(ck.ck_m64_sorted_ids);
    auto* r_rid = reinterpret_cast<unsigned*>(o.row_route_id);
    auto* r_wt = reinterpret_cast<float*>(o.stage2_weights);
    for (unsigned lid = tid; lid < local_experts; lid += 256u) {
      const unsigned beg = exp_offsets[lid], end = exp_offsets[lid + 1u];
      for (unsigned r = beg + exp_counts[lid]; r < end; ++r) {
        s1_ids[r] = static_cast<int32_t>(pad_gather);
        s2_ids[r] = static_cast<int32_t>(padded_rows);
        r_rid[r] = 0xffffffffu;
        r_wt[r] = 0.0f;
      }
    }
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    if (tid == 0u) {
      __threadfence();
      v41_st_agent_u32(pf + 310u + b, 1u);
    }
  }
  if (tid == 0u) { while (v42_ld_agent_rlx(pf + 310u + b) == 0u) asm volatile("s_nop 0\n" ::: "memory"); v42_acq_agent(); }
  weave_4wave_barrier_65440(arena);

  out_g2_base = pf[300u + b];
  const unsigned g2_base = out_g2_base;

  // Step 4: All n_comp_groups scatter stage1_ids, stage2_ids, stage2_weights, row_route_id, bucket_route_rows!
  auto* s1_ids = reinterpret_cast<int32_t*>(ck.ck_sorted_token_ids);
  auto* s2_ids = reinterpret_cast<int32_t*>(ck.ck_m64_sorted_ids);
  auto* r_rid = reinterpret_cast<unsigned*>(o.row_route_id);
  auto* r_wt = reinterpret_cast<float*>(o.stage2_weights);
  auto* b_rows = reinterpret_cast<unsigned*>(o.bucket_route_rows);

  for (unsigned idx = gtid; idx < nkeys; idx += gstr) {
    const unsigned src = idx / nt_b;
    const unsigned t = t_beg + (idx - src * nt_b);
    if (t >= src_rows[src]) continue;
    if (local_nexp[static_cast<uint64_t>(src) * NT + t] == 0u) continue;
    const auto* tm = reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[src] + 64ull) + t;
    uint4 v0, v1, v2;
    v41_ld3_sc1_u4(reinterpret_cast<const unsigned char*>(tm) + 0u,
                   reinterpret_cast<const unsigned char*>(tm) + 16u,
                   reinterpret_cast<const unsigned char*>(tm) + 32u, v0, v1, v2);

    const unsigned key = src * e.capacity + t;
    unsigned k_loc = 0u;
    #pragma unroll
    for (unsigned k = 0u; k < 12u; ++k) {
      if (k < e.topk) {
        const uint16_t em = v41_pick_u16(v0, v1, v2, k);
        if (em != 0xffffu && (em >> 12u) == m) {
          const unsigned lid = em & 0xfffu;
          if (lid < local_experts) {
            const uint16_t wb = v41_pick_u16(v0, v1, v2, 12u + k);
            const unsigned row = __hip_atomic_fetch_add(exp_cursors + lid, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s1_ids[row] = static_cast<int32_t>(key);
            s2_ids[row] = static_cast<int32_t>(row);
            r_rid[row] = (src * (e.capacity + 1u) + t) | (k_loc << 24u);
            r_wt[row] = weave_weight_value(wb, fp16);
            b_rows[static_cast<uint64_t>(key) * e.topk + k_loc] = g2_base + row;
            ++k_loc;
          }
        }
      }
    }
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    const unsigned done = __hip_atomic_fetch_add(pf + 128u + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (done == n_comp_groups) {
      if (pf[80u + b] == 0u) v41_st_agent_u32(pf + 96u + b, 1u);
      v41_st_agent_u32(pf + 32u + b, 1u);
    }
    while (v42_ld_agent_rlx(pf + 32u + b) == 0u) asm volatile("s_nop 0\n" ::: "memory"); v42_acq_agent();
  }
  weave_4wave_barrier_65440(arena);
  return true;
}
