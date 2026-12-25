  if (lane == 0u) {
    while (v42_ld_agent_rlx(pf + 1u) < 1u) {
      if (ep16_load_relaxed((unsigned*)e.error) ||
          (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks)) {
        v983_error((unsigned*)e.error, 911u);
        break;
      }
      __builtin_amdgcn_s_sleep(1);
    } v42_acq_agent();
  }
  __syncwarp();

  unsigned cb_beg, cb_end, t_beg, t_end;
  v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
  const unsigned ncb = cb_end - cb_beg;
  for (unsigned w = worker; w < 16u * ncb; w += 32u) {
    const unsigned src = w / ncb;
    const unsigned ci = w - src * ncb;
    if (src == m) continue;
    const unsigned t0 = (cb_beg + ci) * K41;
    if (lane == 0u) {
      const auto* rdy_p = reinterpret_cast<const unsigned*>(peer_rdy_tbl[src]) + t0;
      unsigned sp = 0u;
      while (v42_ld_sys_rlx(rdy_p) < 1u) {
        if ((sp & 63u) == 0u && (ep16_load_relaxed((unsigned*)e.error) ||
            (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks))) {
          v983_error((unsigned*)e.error, 912u);
          break;
        }
        if (sp < 64u) asm volatile("s_nop 0\n" ::: "memory");
        else __builtin_amdgcn_s_sleep(1);
        ++sp;
      } v42_acq_sys();
    }
    __syncwarp();
  }
  if (lane == 0u) {
    const unsigned d = __hip_atomic_fetch_add(pf + 400u + b, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d == 32u) v41_st_agent_u32(pf + 420u + b, 1u);
  }
  __syncwarp();
}

__device__ __forceinline__ void v42_pull_copy_mb(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned b, unsigned worker, unsigned nworkers FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned K41 = v41_kdisp(NT);
  const unsigned M = v41_num_mb(NT);
  const unsigned m = e.rank;
  const unsigned partner = m ^ 8u;
  const unsigned PB = e.payload_bytes;
  const unsigned SG = e.scale_groups;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto start = __builtin_amdgcn_s_memrealtime();

  if (lane == 0u) {
    while (v42_ld_agent_rlx(pf + 420u + b) == 0u) {
      if (ep16_load_relaxed((unsigned*)e.error) ||
          (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks)) {
        v983_error((unsigned*)e.error, 913u);
        break;
      }
      __builtin_amdgcn_s_sleep(1);
    } v42_acq_agent();
  }
  __syncwarp();
  if (ep16_load_relaxed((unsigned*)e.error)) return;

  const auto* peer_pay_tbl = reinterpret_cast<const uint64_t*>(e.peer_payload_table);
  const auto* peer_scl_tbl = reinterpret_cast<const uint64_t*>(e.peer_scale_table);
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
  auto* local_pay_base = reinterpret_cast<unsigned char*>(peer_pay_tbl[m]) - static_cast<uint64_t>(m) * e.capacity * PB;
  auto* local_scl_base = reinterpret_cast<float*>(peer_scl_tbl[m]) - static_cast<uint64_t>(m) * e.capacity * SG;

  unsigned cb_beg, cb_end, t_beg, t_end;
  v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
  const unsigned per_src = (cb_end - cb_beg) * K41;
  const unsigned total = 16u * per_src;
  FI_BG(V1988_FI_CORE, 16u, b);
  for (unsigned w = worker; w < total; w += nworkers) {
    const unsigned src = w / per_src;
    if (src == m || src == partner) continue;
    const unsigned t = t_beg + (w - src * per_src);
    if (t >= t_end || t >= NT) continue;
    if (local_nexp[static_cast<uint64_t>(src) * NT + t] == 0u) continue;
    const auto* sx = reinterpret_cast<const unsigned char*>(peer_pay_tbl[src]) + static_cast<uint64_t>(t) * PB;
    auto* dx = local_pay_base + (static_cast<uint64_t>(src) * e.capacity + t) * PB;
    unsigned off = lane * 16u;
    for (; off + 3072u < PB; off += 4096u) {
      uint4 v0, v1, v2, v3;
      v41_ld4_sc1_u4(sx + off, sx + off + 1024u, sx + off + 2048u, sx + off + 3072u, v0, v1, v2, v3);
      *reinterpret_cast<uint4*>(dx + off) = v0;
      *reinterpret_cast<uint4*>(dx + off + 1024u) = v1;
      *reinterpret_cast<uint4*>(dx + off + 2048u) = v2;
      *reinterpret_cast<uint4*>(dx + off + 3072u) = v3;
    }
    for (; off + 1024u < PB; off += 2048u) {
      uint4 v0, v1;
      v41_ld2_sc1_u4(sx + off, sx + off + 1024u, v0, v1);
      *reinterpret_cast<uint4*>(dx + off) = v0;
      *reinterpret_cast<uint4*>(dx + off + 1024u) = v1;
    }
    for (; off < PB; off += 1024u) {
      *reinterpret_cast<uint4*>(dx + off) = v41_ld_sc1_u4(sx + off);
    }
    const auto* ss = reinterpret_cast<const float*>(peer_scl_tbl[src]) + static_cast<uint64_t>(t) * SG;
    auto* ds = local_scl_base + (static_cast<uint64_t>(src) * e.capacity + t) * SG;
    for (unsigned g = lane; g < SG; g += 64u) {
      ds[g] = v41_ld_sc1_f32(ss + g);
    }
  }
  FI_EG(V1988_FI_CORE, 16u, b);
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
  if (lane == 0u) {
    __threadfence(); // publish the locally-cached pulled payload to all 8 XCDs
    const unsigned d = __hip_atomic_fetch_add(pf + 260u + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d == nworkers) {
      v41_st_agent_u32(pf + 16u + b, 1u);
      auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
      if (trace) trace[1304u + b] = __builtin_amdgcn_s_memrealtime();
    }
  }
  __syncwarp();
}

__device__ __forceinline__ void v41_xgmi_pull_loop(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker /* 0..31 */ FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned K41 = v41_kdisp(NT);
  const unsigned M = v41_num_mb(NT);
  const unsigned m = e.rank;
  const unsigned partner = m ^ 8u;
  const unsigned PB = e.payload_bytes;
  const unsigned SG = e.scale_groups;

  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto start = __builtin_amdgcn_s_memrealtime();

  // Wait for all16_meta_scanned (pf[1] == 1)
  if (lane == 0u) {
    while (v42_ld_agent_rlx(pf + 1u) < 1u) {
      if (ep16_load_relaxed((unsigned*)e.error) || (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks)) {
        v983_error((unsigned*)e.error, 911u);
        break;
      }
      __builtin_amdgcn_s_sleep(1);
    } v42_acq_agent();
  }
  __syncwarp();
  if (ep16_load_relaxed((unsigned*)e.error)) return;

  const auto* peer_pay_tbl = reinterpret_cast<const uint64_t*>(e.peer_payload_table);
  const auto* peer_scl_tbl = reinterpret_cast<const uint64_t*>(e.peer_scale_table);
  const auto* peer_rdy_tbl = reinterpret_cast<const uint64_t*>(o.peer_payload_ready_table);
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);

  auto* local_pay_base = reinterpret_cast<unsigned char*>(peer_pay_tbl[m]) - static_cast<uint64_t>(m) * e.capacity * PB;
  auto* local_scl_base = reinterpret_cast<float*>(peer_scl_tbl[m]) - static_cast<uint64_t>(m) * e.capacity * SG;

  for (unsigned b = 0u; b < M; ++b) {
    unsigned cb_beg, cb_end, t_beg, t_end;
    v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
    const unsigned ncb = cb_end - cb_beg;
    // Step A: Local-node neighbor holders FIRST (already ready at t~6us!), then remote-node holders!
    const unsigned my_node = m >> 3u;
    for (unsigned pass = 0u; pass < 2u; ++pass) {
      const unsigned node_sel = (pass == 0u) ? my_node : (my_node ^ 1u);
      for (unsigned ci = 0u; ci < ncb; ++ci) {
        const unsigned cj = cb_beg + ci;
        const unsigned t0 = cj * K41;
        const unsigned ln = (K41 < (NT - t0)) ? K41 : (NT - t0);
        for (unsigned j = 0u; j < 8u; ++j) {
          const unsigned src = node_sel * 8u + j;
          if (src == m) continue; // already staged locally!
          // Wait for holder(src)'s chunk readiness flag
          const auto* rdy_p = reinterpret_cast<const unsigned*>(peer_rdy_tbl[src]) + t0;
          if (lane == 0u) {
            unsigned sp = 0u;
            while (v42_ld_sys_rlx(rdy_p) < 1u) {
              if ((sp & 63u) == 0u && (ep16_load_relaxed((unsigned*)e.error) || (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks))) {
                v983_error((unsigned*)e.error, 912u);
                break;
              }
              if (sp < 64u) asm volatile("s_nop 0\n" ::: "memory");
              else __builtin_amdgcn_s_sleep(1);
              ++sp;
            } v42_acq_sys();
          }
          __syncwarp();
          if (ep16_load_relaxed((unsigned*)e.error)) return;
          if (src == partner) continue; // already RDMA-landed in local RECV_PAYLOAD[partner]!

          // Pull ONLY needed tokens of (src, [t0..t0+ln)) over 346.5 GB/s xGMI (4x pipelined loads = 4KB/wave in flight!)
          FI_BG(V1988_FI_CORE, 16u, (b << 16u) | (src << 8u) | (cj & 0xffu));
          const auto* sp_base = reinterpret_cast<const unsigned char*>(peer_pay_tbl[src]);
          const auto* ss_base = reinterpret_cast<const float*>(peer_scl_tbl[src]);
          auto* dp_base = local_pay_base + static_cast<uint64_t>(src) * e.capacity * PB;
          auto* ds_base = local_scl_base + static_cast<uint64_t>(src) * e.capacity * SG;
          for (unsigned i = worker; i < ln; i += 32u) {
            const unsigned t = t0 + i;
            if (local_nexp[static_cast<uint64_t>(src) * NT + t] == 0u) continue;
            const auto* sx = sp_base + static_cast<uint64_t>(t) * PB;
            auto* dx = dp_base + static_cast<uint64_t>(t) * PB;
            unsigned off = lane * 16u;
            for (; off + 3072u < PB; off += 4096u) {
              uint4 v0, v1, v2, v3;
              v41_ld4_sc1_u4(sx + off, sx + off + 1024u, sx + off + 2048u, sx + off + 3072u, v0, v1, v2, v3);
              *reinterpret_cast<uint4*>(dx + off) = v0;
              *reinterpret_cast<uint4*>(dx + off + 1024u) = v1;
              *reinterpret_cast<uint4*>(dx + off + 2048u) = v2;
              *reinterpret_cast<uint4*>(dx + off + 3072u) = v3;
            }
            for (; off + 1024u < PB; off += 2048u) {
              uint4 v0, v1;
              v41_ld2_sc1_u4(sx + off, sx + off + 1024u, v0, v1);
              *reinterpret_cast<uint4*>(dx + off) = v0;
              *reinterpret_cast<uint4*>(dx + off + 1024u) = v1;
            }
            for (; off < PB; off += 1024u) {
              *reinterpret_cast<uint4*>(dx + off) = v41_ld_sc1_u4(sx + off);
            }
            const auto* ss = ss_base + static_cast<uint64_t>(t) * SG;
            auto* ds = ds_base + static_cast<uint64_t>(t) * SG;
            for (unsigned g = lane; g < SG; g += 64u) {
              ds[g] = v41_ld_sc1_f32(ss + g);
            }
          }
          FI_EG(V1988_FI_CORE, 16u, (b << 16u) | (src << 8u) | (cj & 0xffu));
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncwarp();
    if (lane == 0u) {
      __threadfence(); // flush local L2 pulled data to 256MB MALL for all 8 XCDs!
      const unsigned done = __hip_atomic_fetch_add(pf + 260u + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
      if (done == 32u) {
        v41_st_agent_u32(pf + 16u + b, 1u);
        auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
        if (trace) trace[1304u + b] = __builtin_amdgcn_s_memrealtime(); // t_pull_done[b]
      }
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// 4. V41 Combine Primitives: ep16_bucket_v41 + ep16_home_ready_v41 + ep16_home_v41
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ep16_bucket_v41(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned src, unsigned t, unsigned nexp) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned key = src * e.capacity + t;
  const auto* rows = reinterpret_cast<const unsigned*>(o.bucket_route_rows) + static_cast<uint64_t>(key) * e.topk;
  const unsigned my_node = e.rank >> 3u;
  const bool same_node = ((src >> 3u) == my_node);

  uint16_t* dst_base = nullptr;
  if (same_node) {
    dst_base = reinterpret_cast<uint16_t*>(reinterpret_cast<const uint64_t*>(o.peer_return_payload_table)[src]) +
               static_cast<uint64_t>(t) * o.hidden;
  } else {
    dst_base = reinterpret_cast<uint16_t*>(reinterpret_cast<const uint64_t*>(x.node_partial_table)[src & 7u]) +
               (static_cast<uint64_t>(e.rank & 7u) * x.node_tokens + t) * o.hidden;
  }

  if (nexp == 1u) {
    const uint16_t* src_row = reinterpret_cast<const uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(rows[0]) * o.hidden;
    for (unsigned col = lane * 8u; col < o.hidden; col += 1024u) {
      if (col + 512u < o.hidden) {
        uint4 v0, v1;
        ep16_ld2_agent_u4(src_row + col, src_row + col + 512u, v0, v1);
        v41_st2_sys_u4(dst_base + col, v0, dst_base + col + 512u, v1);
      } else {
        v41_st_sys_u4(dst_base + col, ep16_ld_agent_u4(src_row + col));
      }
    }
  } else {
    for (unsigned col = lane * 8u; col < o.hidden; col += 512u) {
      float sum[8] = {};
      const uint16_t* g2o = reinterpret_cast<const uint16_t*>(o.gemm2_output) + col;
      for (unsigned k = 0u; k < nexp; k += 4u) { // V42H G2: 4 expert rows per s_waitcnt
        const unsigned k1 = (k + 1u < nexp) ? k + 1u : k;
        const unsigned k2 = (k + 2u < nexp) ? k + 2u : k;
        const unsigned k3 = (k + 3u < nexp) ? k + 3u : k;
        uint4 a0, a1, a2, a3;
        v42_ld4_agent_u4(g2o + static_cast<uint64_t>(rows[k]) * o.hidden, g2o + static_cast<uint64_t>(rows[k1]) * o.hidden,
                         g2o + static_cast<uint64_t>(rows[k2]) * o.hidden, g2o + static_cast<uint64_t>(rows[k3]) * o.hidden,
                         a0, a1, a2, a3);
        v42_acc_bf16x8(sum, a0, true);
        v42_acc_bf16x8(sum, a1, k + 1u < nexp);
        v42_acc_bf16x8(sum, a2, k + 2u < nexp);
        v42_acc_bf16x8(sum, a3, k + 3u < nexp);
      }
      uint4 o0;
      auto* p0 = reinterpret_cast<unsigned*>(&o0);
      #pragma unroll
      for (unsigned j = 0u; j < 4u; ++j) {
        p0[j] = weave_comm_bf16(sum[j * 2u]) | (static_cast<unsigned>(weave_comm_bf16(sum[j * 2u + 1u])) << 16u);
      }
      v41_st_sys_u4(dst_base + col, o0);
    }
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
  if (lane == 0u) {
    // V42 D3: the bf16 partial row was stored with sc0|sc1 + s_waitcnt vmcnt(0);
    // a system-scope L2 writeback here runs once PER KEY (~3.3k times per rank).
    if (same_node) {
      auto* ph = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(o.peer_home_arrival_table)[src]);
      v41_st_sys_u32(ph + t, 1u);
    } else {
      auto* na = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(x.node_arrival_table)[src & 7u]);
      __hip_atomic_fetch_add(na + t, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    ep16_st_agent_relaxed(reinterpret_cast<unsigned*>(o.bucket_sent) + key, 1u);
    // Decrement micro-batch remaining scatter counter
    const unsigned M = v41_num_mb(x.node_tokens);
    const unsigned b = v41_mb_of_token(x.node_tokens, t, M);
    auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
    const unsigned prev = __hip_atomic_fetch_sub(pf + 80u + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev == 1u) {
      v41_st_agent_u32(pf + 96u + b, 1u);
      auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
      if (trace) trace[1320u + b] = __builtin_amdgcn_s_memrealtime(); // t_scat_done[b]
    }
  }
  __syncwarp();
}

// V43G MTB: data half of ep16_bucket_v41 (no completion wait, no flags)
__device__ __forceinline__ void ep16_bucket_v41_data(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned src, unsigned t, unsigned nexp) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned key = src * e.capacity + t;
  const auto* rows = reinterpret_cast<const unsigned*>(o.bucket_route_rows) + static_cast<uint64_t>(key) * e.topk;
  const unsigned my_node = e.rank >> 3u;
  const bool same_node = ((src >> 3u) == my_node);

  uint16_t* dst_base = nullptr;
  if (same_node) {
    dst_base = reinterpret_cast<uint16_t*>(reinterpret_cast<const uint64_t*>(o.peer_return_payload_table)[src]) +
               static_cast<uint64_t>(t) * o.hidden;
  } else {
    dst_base = reinterpret_cast<uint16_t*>(reinterpret_cast<const uint64_t*>(x.node_partial_table)[src & 7u]) +
               (static_cast<uint64_t>(e.rank & 7u) * x.node_tokens + t) * o.hidden;
  }

  if (nexp == 1u) {
    const uint16_t* src_row = reinterpret_cast<const uint16_t*>(o.gemm2_output) + static_cast<uint64_t>(rows[0]) * o.hidden;
    for (unsigned col = lane * 8u; col < o.hidden; col += 1024u) {
      if (col + 512u < o.hidden) {
        uint4 v0, v1;
        ep16_ld2_agent_u4(src_row + col, src_row + col + 512u, v0, v1);
        v41_st2_sys_u4(dst_base + col, v0, dst_base + col + 512u, v1);
      } else {
        v41_st_sys_u4(dst_base + col, ep16_ld_agent_u4(src_row + col));
      }
    }
  } else {
    for (unsigned col = lane * 8u; col < o.hidden; col += 512u) {
      float sum[8] = {};
      const uint16_t* g2o = reinterpret_cast<const uint16_t*>(o.gemm2_output) + col;
      for (unsigned k = 0u; k < nexp; k += 4u) { // V42H G2: 4 expert rows per s_waitcnt
        const unsigned k1 = (k + 1u < nexp) ? k + 1u : k;
        const unsigned k2 = (k + 2u < nexp) ? k + 2u : k;
        const unsigned k3 = (k + 3u < nexp) ? k + 3u : k;
        uint4 a0, a1, a2, a3;
        v42_ld4_agent_u4(g2o + static_cast<uint64_t>(rows[k]) * o.hidden, g2o + static_cast<uint64_t>(rows[k1]) * o.hidden,
                         g2o + static_cast<uint64_t>(rows[k2]) * o.hidden, g2o + static_cast<uint64_t>(rows[k3]) * o.hidden,
                         a0, a1, a2, a3);
        v42_acc_bf16x8(sum, a0, true);
        v42_acc_bf16x8(sum, a1, k + 1u < nexp);
        v42_acc_bf16x8(sum, a2, k + 2u < nexp);
        v42_acc_bf16x8(sum, a3, k + 3u < nexp);
      }
      uint4 o0;
      auto* p0 = reinterpret_cast<unsigned*>(&o0);
      #pragma unroll
      for (unsigned j = 0u; j < 4u; ++j) {
        p0[j] = weave_comm_bf16(sum[j * 2u]) | (static_cast<unsigned>(weave_comm_bf16(sum[j * 2u + 1u])) << 16u);
      }
      v41_st_sys_u4(dst_base + col, o0);
    }
  }
}

