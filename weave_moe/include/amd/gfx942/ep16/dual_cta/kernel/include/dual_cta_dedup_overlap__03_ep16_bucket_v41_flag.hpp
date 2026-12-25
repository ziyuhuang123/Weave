// V43G MTB: lane-0 readiness flags of one scattered token. Caller has already issued
// s_waitcnt vmcnt(0) after ALL data stores of the batch.
__device__ __forceinline__ void ep16_bucket_v41_flag(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned src, unsigned t) {
  const auto& e = env.base;
  const unsigned key = src * e.capacity + t;
  if ((src >> 3u) == (e.rank >> 3u)) {
    auto* ph = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(o.peer_home_arrival_table)[src]);
    __hip_atomic_store(ph + t, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  } else {
    auto* na = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(x.node_arrival_table)[src & 7u]);
    __hip_atomic_fetch_add(na + t, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  ep16_st_agent_relaxed(reinterpret_cast<unsigned*>(o.bucket_sent) + key, 1u);
}

__device__ __forceinline__ bool ep16_home_ready_v41(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned t) {
  const auto& e = env.base;
  const unsigned hmask = reinterpret_cast<const unsigned*>(o.home_expected)[t];
  const unsigned node_base = (e.rank >> 3u) * 8u;
  for (unsigned j = 0u; j < 8u; ++j) {
    if (hmask & (1u << j)) {
      const unsigned r = node_base + j;
      if (!v42_ld_sys_nz_acq(reinterpret_cast<const unsigned*>(x.return_ready) + static_cast<uint64_t>(r) * e.capacity + t))
        return false;
    }
  }
  if (hmask & 256u) {
    if (!v42_ld_agent_nz_acq(reinterpret_cast<const unsigned*>(x.node_recv_ready) + t))
      return false;
  }
  return true;
}

__device__ __forceinline__ void ep16_home_v41(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x, unsigned t) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned hmask = reinterpret_cast<const unsigned*>(o.home_expected)[t];
  const unsigned node_base = (e.rank >> 3u) * 8u;
  for (unsigned col = lane * 8u; col < o.hidden; col += 512u) {
    float sum[8] = {};
    { // V42H G2: 4 intra-node return rows per s_waitcnt
      const uint16_t* rb = reinterpret_cast<const uint16_t*>(o.return_recv_payload) +
                           (static_cast<uint64_t>(node_base) * e.capacity + t) * o.hidden + col;
      const uint64_t rs = static_cast<uint64_t>(e.capacity) * o.hidden;
      #pragma unroll
      for (unsigned q = 0u; q < 8u; q += 4u) {
        if (!((hmask >> q) & 15u)) continue;
        uint4 a0, a1, a2, a3;
        v42_ld4_agent_u4(rb + (q + 0u) * rs, rb + (q + 1u) * rs, rb + (q + 2u) * rs, rb + (q + 3u) * rs, a0, a1, a2, a3);
        v42_acc_bf16x8(sum, a0, ((hmask >> (q + 0u)) & 1u) != 0u);
        v42_acc_bf16x8(sum, a1, ((hmask >> (q + 1u)) & 1u) != 0u);
        v42_acc_bf16x8(sum, a2, ((hmask >> (q + 2u)) & 1u) != 0u);
        v42_acc_bf16x8(sum, a3, ((hmask >> (q + 3u)) & 1u) != 0u);
      }
    }
    if (hmask & 256u) {
      const uint4 v = ep16_ld_agent_u4(reinterpret_cast<const uint16_t*>(x.node_recv) +
                                       static_cast<uint64_t>(t) * o.hidden + col);
      const unsigned w[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (unsigned k = 0u; k < 4u; ++k) {
        sum[2u * k]     += weave_comm_bf16_val(static_cast<uint16_t>(w[k] & 65535u));
        sum[2u * k + 1u] += weave_comm_bf16_val(static_cast<uint16_t>(w[k] >> 16u));
      }
    }
    uint4 out_v;
    auto* ow = reinterpret_cast<unsigned*>(&out_v);
    #pragma unroll
    for (unsigned k = 0u; k < 4u; ++k) {
      ow[k] = weave_comm_bf16(sum[2u * k]) | (static_cast<unsigned>(weave_comm_bf16(sum[2u * k + 1u])) << 16u);
    }
    *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(o.final_output) +
                              static_cast<uint64_t>(t) * o.hidden + col) = out_v;
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
  if (lane == 0u) {
    ep16_st_agent_relaxed(reinterpret_cast<unsigned*>(o.home_done) + t, 1u);
  }
  __syncwarp();
}

// ---------------------------------------------------------------------------
// 5. Unified V41 Combine Worker Loop (shared by RX Watcher, Return Overlap waves,
//    post-Pull xGMI waves, AND post-GEMM reclaimed Compute waves!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v41_combine_loop(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker, unsigned stride, bool do_rx, bool do_bucket, bool do_node_red, bool do_home FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned M = v41_num_mb(NT);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto* local_nexp = reinterpret_cast<const unsigned*>(o.home_slots);
  const auto start = __builtin_amdgcn_s_memrealtime();

  for (;;) {
    unsigned did_work = 0u;
    unsigned pending = 0u;

    // A. Inter-Node RX Flag Drain: 64 lanes test 64 jobs per iteration (<1us reaction!)
    if (do_rx) {
      for (unsigned base = 0u; base < x.rx_count; base += 64u) {
        const unsigned i = base + lane;
        unsigned rdy = 0u;
        if (i < x.rx_count) {
          const auto& r = reinterpret_cast<const Ep16RxJob*>(x.rx_jobs)[i];
          const unsigned cnt = (r.reserved & EP16_RXJ_COUNT_MASK) ? (r.reserved & EP16_RXJ_COUNT_MASK) : 1u;
          auto* pub = reinterpret_cast<unsigned*>(r.publish);
          const bool already = ep16_load_relaxed(pub + (cnt - 1u)) >= r.value;
          if (!already) {
            if (__hip_atomic_load(reinterpret_cast<const uint64_t*>(r.flag), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == x.generation) {
              if (cnt == 1u) {
                v41_st_sys_u32(pub, r.value);
              } else {
                for (unsigned k = 0u; k < cnt; ++k) ep16_st_agent_relaxed(pub + k, r.value);
                __threadfence();
              }
              rdy = 1u;
              { // V42 diag: when RX job 0/1 (partner meta flag, first dispatch chunk) land
                auto* _tr = reinterpret_cast<unsigned long long*>(o.trace);
                if (_tr && i < 2u) _tr[1330u + i] = __builtin_amdgcn_s_memrealtime();
              }
            } else {
              rdy = 2u;
            }
          }
        }
        if (v42_ballot_eq(rdy, 1u)) did_work = 1u;
        pending += (unsigned)__builtin_popcountll(v42_ballot_eq(rdy, 2u));
      }
    }

    // B. Intra-Node xGMI Scatter Push & Cross-Node Partial Push (across all ready MBs!)
    if (do_bucket) {
      for (unsigned b = 0u; b < M; ++b) {
        if (v42_ld_agent_nz_acq(pf + 96u + b) != 0u) continue; // MB b scatter complete!
        if (v42_ld_agent_nz_acq(pf + 32u + b) == 0u) { ++pending; continue; } // MB b plan not ready yet
        unsigned cb_beg, cb_end, t_beg, t_end;
        v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
        const unsigned nt_b = t_end - t_beg;
        const unsigned nkeys = 16u * nt_b;
        for (unsigned base = worker * 64u; base < nkeys; base += stride * 64u) {
          const unsigned idx = base + lane;
          unsigned ready = 0u, my_src = 0u, my_t = 0u, my_nexp = 0u;
          if (idx < nkeys) {
            my_src = idx / nt_b;
            my_t = t_beg + (idx - my_src * nt_b);
            my_nexp = local_nexp[static_cast<uint64_t>(my_src) * NT + my_t];
            if (my_nexp != 0u) {
              const unsigned key = my_src * e.capacity + my_t;
              if (!ep16_load_relaxed(reinterpret_cast<unsigned*>(o.bucket_sent) + key)) {
                const unsigned bd = ep16_load_agent_relaxed(reinterpret_cast<unsigned*>(o.bucket_done) + key);
                if (bd == my_nexp) {
                  unsigned exp_bd = my_nexp;
                  if (__hip_atomic_compare_exchange_strong(reinterpret_cast<unsigned*>(o.bucket_done) + key,
                                                           &exp_bd, 0xffffffffu, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                                           __HIP_MEMORY_SCOPE_AGENT)) {
                    ready = 1u;
                  } else {
                    ready = ep16_load_relaxed(reinterpret_cast<unsigned*>(o.bucket_sent) + key) ? 0u : 2u;
                  }
                } else {
                  ready = 2u;
                }
              }
            }
          }
          pending += (unsigned)__builtin_popcountll(v42_ballot_eq(ready, 2u));
          uint64_t mr = v42_ballot_eq(ready, 1u);
          while (mr) {   // V43G MTB: <=4 claimed tokens per vmcnt(0) + one MB-counter atomic
            unsigned gsrc[4] = {0u, 0u, 0u, 0u}, gtt[4] = {0u, 0u, 0u, 0u}, gn = 0u;
            #pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
              if (mr != 0ull) {
                const unsigned l = (unsigned)__builtin_ctzll(mr);
                mr &= (mr - 1ull);
                const unsigned s2 = __shfl(my_src, l), t2 = __shfl(my_t, l), n2 = __shfl(my_nexp, l);
                FI_BG(V1988_FI_CORE, 9u, s2 * e.capacity + t2);
                ep16_bucket_v41_data(env, o, x, s2, t2, n2);
                FI_EG(V1988_FI_CORE, 9u, s2 * e.capacity + t2);
                gsrc[g] = s2; gtt[g] = t2; gn = g + 1u;
              }
            }
            asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            __syncwarp();
            if (lane == 0u) {
              #pragma unroll
              for (unsigned g = 0u; g < 4u; ++g)
                if (g < gn) ep16_bucket_v41_flag(env, o, x, gsrc[g], gtt[g]);
              const unsigned bmb = v41_mb_of_token(NT, gtt[0], M);
              const unsigned prev = __hip_atomic_fetch_sub(pf + 80u + bmb, gn, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
              if (prev == gn) {
                v41_st_agent_u32(pf + 96u + bmb, 1u);
                auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
                if (trace) trace[1320u + bmb] = __builtin_amdgcn_s_memrealtime(); // t_scat_done[b]
              }
            }
            __syncwarp();
            did_work = 1u;
          }
        }
      }
    }

    // C. Node Reduce (Mode-2 cross-node 1.0x dedup -> triggers RDMA Return IMMEDIATELY per MB!)
    if (do_node_red) {
      for (unsigned base = worker * 64u; base < NT; base += stride * 64u) {
        const unsigned t = base + lane;
        unsigned ready = 0u;
        if (t < NT && !ep16_load_relaxed(reinterpret_cast<unsigned*>(x.node_ready) + t)) {
          auto* parts = reinterpret_cast<unsigned*>(x.node_ready) + NT;
          if (v42_ld_sys_ge_acq(reinterpret_cast<const unsigned*>(x.node_arrival) + t,
              reinterpret_cast<const unsigned*>(x.node_expected)[t])) {
            if ((__hip_atomic_fetch_or(parts + t, 0x80000000u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & 0x80000000u) == 0u) {
              ready = 1u;
            } else {
              ready = ep16_load_relaxed(reinterpret_cast<unsigned*>(x.node_ready) + t) ? 0u : 2u;
            }
          } else {
            ready = 2u;
          }
        }
        pending += (unsigned)__builtin_popcountll(v42_ballot_eq(ready, 2u));
        uint64_t mr = v42_ballot_eq(ready, 1u);
        while (mr) {
          const unsigned l = (unsigned)__builtin_ctzll(mr);
          mr &= (mr - 1ull);
          const unsigned t2 = base + l;
          FI_BG(V1988_FI_CORE, 41u, t2);
          ep16_node_reduce(env, o, x, t2, 0u, 1u);
          FI_EG(V1988_FI_CORE, 41u, t2);
          did_work = 1u;
        }
      }
    }

    // D. Home Combine (intra-node returns + remote Mode-2 node_recv -> final_output)
    if (do_home) {
      if (v42_ld_agent_nz_acq(pf + 0u) == 0u) {
        ++pending;
      } else {
        for (unsigned base = worker * 64u; base < e.t_local; base += stride * 64u) {
          const unsigned t = base + lane;
          unsigned ready = 0u;
          if (t < e.t_local && !ep16_load_agent_relaxed(reinterpret_cast<unsigned*>(o.home_done) + t)) {
            auto* parts = reinterpret_cast<unsigned*>(o.home_done) + e.t_local;
            if (ep16_home_ready_v41(env, o, x, t)) {
              if ((__hip_atomic_fetch_or(parts + t, 0x80000000u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & 0x80000000u) == 0u) {
                ready = 1u;
              } else {
                ready = ep16_load_agent_relaxed(reinterpret_cast<unsigned*>(o.home_done) + t) ? 0u : 2u;
              }
            } else {
              ready = 2u;
            }
          }
          pending += (unsigned)__builtin_popcountll(v42_ballot_eq(ready, 2u));
          uint64_t mr = v42_ballot_eq(ready, 1u);
          while (mr) {
            const unsigned l = (unsigned)__builtin_ctzll(mr);
            mr &= (mr - 1ull);
            const unsigned t2 = base + l;
            FI_BG(V1988_FI_CORE, 12u, t2);
            ep16_home_v41(env, o, x, t2);
            FI_EG(V1988_FI_CORE, 12u, t2);
            did_work = 1u;
          }
        }
      }
    }

    if (!pending) return;
    unsigned stop = 0u;
    if (lane == 0u) {
      stop = ep16_load_relaxed(reinterpret_cast<unsigned*>(e.error));
      if (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks) {
        v983_error(reinterpret_cast<unsigned*>(e.error), 914u);
        stop = 1u;
      }
    }
    if (__shfl(stop, 0u)) return;
    if (!did_work) __builtin_amdgcn_s_sleep(1);
  }
}

// ---------------------------------------------------------------------------
// 6. Compute-Side Meta Wait + All-16 Scan (runs ONCE on all n_comp_groups -> ~20us!)
//    Populates local_nexp[src*NT + t] in o.home_slots & source_bucket_rows[src] = src_t_local!
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool v41_meta_wait_and_scan(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned grp_id, unsigned n_comp_groups) {
  const auto& e = env.base;
  unsigned tid = threadIdx.x & 255u;
  asm volatile("" : "+v"(tid));
  const unsigned NT = x.node_tokens;
  const unsigned m = e.rank;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* src_rows = reinterpret_cast<unsigned*>(e.source_bucket_rows);
  const auto* peer_prog_tbl = reinterpret_cast<const uint64_t*>(e.peer_progress_table);
  const auto* peer_meta_tbl = reinterpret_cast<const uint64_t*>(e.peer_meta_table);
  auto* local_nexp = reinterpret_cast<unsigned*>(o.home_slots);
  const auto start = __builtin_amdgcn_s_memrealtime();

  if (grp_id == 0u) {
    if (tid < 16u) {
      const auto* p_rdy = reinterpret_cast<const unsigned*>(peer_prog_tbl[tid]);
      unsigned sp = 0u;
      while (v42_ld_sys_rlx(p_rdy) != V809_PROGRESS_MAGIC) {
        if ((sp & 63u) == 0u && (ep16_load_relaxed((unsigned*)e.error) || (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks))) {
          v983_error((unsigned*)e.error, 915u);
          break;
        }
        if (sp < 128u) asm volatile("s_nop 0\n" ::: "memory");
        else __builtin_amdgcn_s_sleep(1);
        ++sp;
      } v42_acq_sys();
      if (!ep16_load_relaxed((unsigned*)e.error)) {
        const uint64_t tl = v41_ld_sc1_u64(reinterpret_cast<const void*>(peer_meta_tbl[tid]));
        src_rows[tid] = static_cast<unsigned>(tl);
      }
    }
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    if (tid == 0u) {
      auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
      if (trace) trace[1301u] = __builtin_amdgcn_s_memrealtime(); // t_all16_meta_arrived!
      __threadfence();
      v41_st_agent_u32(pf + 5u, ep16_load_relaxed((unsigned*)e.error) ? 2u : 1u);
    }
  }
  // All n_comp_groups wait pf[5]
  if (tid == 0u) {
    while (v42_ld_agent_rlx(pf + 5u) == 0u) {
      if (ep16_load_relaxed((unsigned*)e.error)) break;
      __builtin_amdgcn_s_sleep(1);
    } v42_acq_agent();
  }
  weave_4wave_barrier_65440(arena);
  if (ep16_load_relaxed((unsigned*)e.error) || v41_ld_agent_u32(pf + 5u) != 1u) return false;

  // All n_comp_groups * 256 threads scan 16*NT tokens in ONE pass (~4us!)
  const unsigned total_tok = 16u * NT;
  const unsigned gtid = grp_id * 256u + tid;
  const unsigned gstr = n_comp_groups * 256u;
  for (unsigned idx = gtid; idx < total_tok; idx += gstr) {
    const unsigned src = idx / NT;
    const unsigned t = idx - src * NT;
    unsigned nexp = 0u;
    if (t < src_rows[src]) {
      const auto* tm = reinterpret_cast<const V41TokenMeta*>(peer_meta_tbl[src] + 64ull) + t;
      // Pipelined coherent sc1 read of first 32 bytes (covers all 12 uint16_t eids = 24 bytes!)
      uint4 v0, v1;
      v41_ld2_sc1_u4(reinterpret_cast<const unsigned char*>(tm) + 0u,
                     reinterpret_cast<const unsigned char*>(tm) + 16u, v0, v1);
      const uint4 vz = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (unsigned k = 0u; k < 12u; ++k) {
        if (k < e.topk) {
          const uint16_t em = v41_pick_u16(v0, v1, vz, k);
          if (em != 0xffffu && (em >> 12u) == m) ++nexp;
        }
      }
    }
    local_nexp[idx] = nexp;
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();
    const unsigned done = __hip_atomic_fetch_add(pf + 280u, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (done == n_comp_groups) {
      v41_st_agent_u32(pf + 1u, 1u); // unleashes Intra-Node xGMI Pull immediately!
      auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
      if (trace) { trace[1302u] = __builtin_amdgcn_s_memrealtime(); trace[17u] = trace[1302u]; } // compat rp_tot end!
    }
    while (v42_ld_agent_rlx(pf + 1u) == 0u) { __builtin_amdgcn_s_sleep(1); } v42_acq_agent();
  }
  weave_4wave_barrier_65440(arena);
  return true;
}

// ---------------------------------------------------------------------------
// 7. Ultra-Fast Per-Microbatch Route Plan (runs in ~6us on all n_comp_groups!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool v41_mb_route_plan(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned grp_id, unsigned n_comp_groups,
    unsigned b, unsigned M, unsigned& out_g2_base) {
  const auto& e = env.base;
  const auto& ck = env.ck;
  unsigned tid = threadIdx.x & 255u;
  asm volatile("" : "+v"(tid));
  const unsigned NT = x.node_tokens;
  const unsigned m = e.rank;
  const unsigned local_experts = ck.ck_local_experts;
  const bool fp16 = (e.flags & 2u) != 0u;

  unsigned cb_beg, cb_end, t_beg, t_end;
  v41_mb_range(NT, b, M, cb_beg, cb_end, t_beg, t_end);
  const unsigned nt_b = t_end - t_beg;
  const unsigned nkeys = 16u * nt_b;

