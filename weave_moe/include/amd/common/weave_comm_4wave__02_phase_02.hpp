  FI_BG(V1988_FI_PHASE, V1988_EV_DISPATCH_WAIT_PLAN, comm_worker);
  {
    int ok_p0 = 1;
    if (lane == 0u) {
      const unsigned long long t0_p0 = weave_comm_clock();
      unsigned sp_p0 = 0u;
      while (__hip_atomic_load(flags + 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < 1u) {
        if (sp_p0 < 256u) asm volatile("s_nop 0\n" ::: "memory");
        else __builtin_amdgcn_s_sleep(1);
        ++sp_p0;
        if ((sp_p0 & 63u) == 0u && (weave_comm_clock() - t0_p0 >= 20000000ull)) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 201u);
          ok_p0 = 0;
          break;
        }
      }
    }
    if (!__shfl(ok_p0, 0u)) return;
    asm volatile("buffer_inv sc1\ns_waitcnt vmcnt(0)\n" ::: "memory");
  }
  FI_EG(V1988_FI_PHASE, V1988_EV_DISPATCH_WAIT_PLAN, comm_worker);

  if (tid == 256u && trace) {
    trace[16u + cta * 16u + 1u] = weave_comm_clock();
  }

  const auto* count = reinterpret_cast<const unsigned*>(e.bucket_count);
  const auto* local_meta = reinterpret_cast<const uint64_t*>(e.local_meta_table);
  const auto* peer_meta = reinterpret_cast<const uint64_t*>(e.peer_meta_table);
  const auto* peer_payload = reinterpret_cast<const uint64_t*>(e.peer_payload_table);
  const auto* peer_scale = reinterpret_cast<const uint64_t*>(e.peer_scale_table);
  const auto* peer_ready = reinterpret_cast<const uint64_t*>(o.peer_payload_ready_table);
  const auto* home_slots = reinterpret_cast<const unsigned*>(o.home_slots);

  FI_BG(V1988_FI_PHASE, V1988_EV_DISPATCH_META, comm_worker);
  for (unsigned dst = comm_worker; dst < e.world; dst += kCommWorkers) {
    const unsigned n = __hip_atomic_load(count + dst, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t entry_bytes = static_cast<uint64_t>(n) * V809_META_STRIDE;
    const uint64_t nbytes = 64ull + entry_bytes;
    const auto* src = reinterpret_cast<const unsigned char*>(local_meta[dst]);
    auto* dstp = reinterpret_cast<unsigned char*>(peer_meta[dst]);

    if (lane < 4u) {
      const uint64_t off = lane * 16ull;
      *reinterpret_cast<uint4*>(dstp + off) = *reinterpret_cast<const uint4*>(src + off);
    }
    for (uint64_t off = lane * 16ull; off < entry_bytes; off += 64ull * 16ull) {
      *reinterpret_cast<uint4*>(dstp + V809_META_HEADER + off) =
          *reinterpret_cast<const uint4*>(src + V809_META_HEADER + off);
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncwarp();

    if (lane == 0u) {
      auto* progress = reinterpret_cast<V809SourceProgress*>(
          reinterpret_cast<const uint64_t*>(e.peer_progress_table)[dst]);
      __hip_atomic_store(reinterpret_cast<unsigned*>(&progress->meta_ready), V809_PROGRESS_MAGIC, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
      if (dst != e.rank && bytes) atomicAdd(bytes + 2u, nbytes);
    }
    __syncwarp();
  }
  FI_EG(V1988_FI_PHASE, V1988_EV_DISPATCH_META, comm_worker);

  FI_BG(V1988_FI_PHASE, V1988_EV_DISPATCH_PAYLOAD, comm_worker);

  const bool is_prequantized = (e.payload_bytes == o.hidden);
  const unsigned hidden = o.hidden;
  const unsigned scale_groups = e.scale_groups;
  unsigned long long local_disp_cnt = 0ull;
  unsigned long long local_b0 = 0ull;
  unsigned long long local_b1 = 0ull;

  for (;;) {
    unsigned token = 0u;
    if (lane == 0u) {
      token = __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(e.bucket_cursor), 1u,
                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    token = __shfl(token, 0u);
    if (token >= e.t_local) break;

    uint8_t dst_list[V809_MAX_WORLD];
    uint32_t slot_list[V809_MAX_WORLD];
    unsigned n_dst = 0u;
    unsigned remote_cnt = 0u;

    for (unsigned d = 0u; d < e.world; ++d) {
      const unsigned slot = home_slots[static_cast<uint64_t>(token) * e.world + d];
      if (slot != 0xffffffffu) {
        dst_list[n_dst] = static_cast<uint8_t>(d);
        slot_list[n_dst] = slot;
        if (d != e.rank) ++remote_cnt;
        n_dst++;
      }
    }

    if (n_dst == 0u) continue;

    if (is_prequantized) {
      const auto* src = reinterpret_cast<const unsigned char*>(e.x) +
                        static_cast<uint64_t>(token) * e.payload_bytes;
      for (unsigned off = lane * 16u; off < e.payload_bytes; off += 64u * 16u) {
        const uint4 reg_val = *reinterpret_cast<const uint4*>(src + off);
        #pragma unroll
        for (unsigned i = 0u; i < n_dst; ++i) {
          const unsigned dst = dst_list[i];
          const unsigned slot = slot_list[i];
          auto* dstp = reinterpret_cast<unsigned char*>(peer_payload[dst]) +
                       static_cast<uint64_t>(slot) * e.payload_bytes;
#if defined(WEAVE_SELECTIVE_DEDUP) && (WEAVE_SELECTIVE_DEDUP == 0)
          const auto* lm = reinterpret_cast<const V809Meta*>(
              reinterpret_cast<const uint64_t*>(e.local_meta_table)[dst] +
              V809_META_HEADER + static_cast<uint64_t>(slot) * V809_META_STRIDE);
          for (unsigned dup = 0u; dup < lm->nexp; ++dup) {
            volatile unsigned* vdst = reinterpret_cast<volatile unsigned*>(dstp + off);
            vdst[0] = reg_val.x; vdst[1] = reg_val.y; vdst[2] = reg_val.z; vdst[3] = reg_val.w;
          }
#else
          *reinterpret_cast<uint4*>(dstp + off) = reg_val;
#endif
        }
      }
      if (scale_groups > 0u) {
        const auto* src_scale = reinterpret_cast<const float*>(e.x_scale) +
                                static_cast<uint64_t>(token) * scale_groups;
        for (unsigned g = lane; g < scale_groups; g += 64u) {
          const float reg_scale = src_scale[g];
          #pragma unroll
          for (unsigned i = 0u; i < n_dst; ++i) {
            const unsigned dst = dst_list[i];
            const unsigned slot = slot_list[i];
            auto* dst_scale = reinterpret_cast<float*>(peer_scale[dst]) +
                              static_cast<uint64_t>(slot) * scale_groups;
            dst_scale[g] = reg_scale;
          }
        }
      }
    } else {
      const auto* src_bf16 = reinterpret_cast<const uint4*>(
          reinterpret_cast<const unsigned char*>(e.x) + static_cast<uint64_t>(token) * hidden * 2ull);
      const unsigned total_uint4 = (hidden * 2u) / 16u;
      const unsigned group_id_in_wave = lane >> 4u;
      const unsigned lane_in_group = lane & 15u;

      for (unsigned base_u4 = 0u; base_u4 < total_uint4; base_u4 += 64u) {
        const unsigned u4_idx = base_u4 + lane;
        uint4 raw_bf16 = make_uint4(0u, 0u, 0u, 0u);
        if (u4_idx < total_uint4) {
          raw_bf16 = src_bf16[u4_idx];
        }

        uint2 packed_fp8;
        float group_scale = 0.0f;
        weave_comm_quant_1x128_registers(raw_bf16, packed_fp8, group_scale);

        const unsigned global_group_idx = (base_u4 >> 4u) + group_id_in_wave;
        const unsigned byte_offset = (base_u4 * 8u) + (group_id_in_wave * 128u) + (lane_in_group * 8u);

        #pragma unroll
        for (unsigned i = 0u; i < n_dst; ++i) {
          const unsigned dst = dst_list[i];
          const unsigned slot = slot_list[i];
          if (byte_offset < hidden) {
            auto* dstp = reinterpret_cast<unsigned char*>(peer_payload[dst]) +
                         static_cast<uint64_t>(slot) * hidden + byte_offset;
#if defined(WEAVE_SELECTIVE_DEDUP) && (WEAVE_SELECTIVE_DEDUP == 0)
            // Per-hit traffic emulation (same lm/nexp lookup as the prequantized
            // branch above): repeat the volatile payload store nexp times.
            const auto* lm = reinterpret_cast<const V809Meta*>(
                reinterpret_cast<const uint64_t*>(e.local_meta_table)[dst] +
                V809_META_HEADER + static_cast<uint64_t>(slot) * V809_META_STRIDE);
            for (unsigned dup = 0u; dup < lm->nexp; ++dup) {
              volatile unsigned* vdst = reinterpret_cast<volatile unsigned*>(dstp);
              vdst[0] = packed_fp8.x; vdst[1] = packed_fp8.y;
            }
#else
            *reinterpret_cast<uint2*>(dstp) = packed_fp8;
#endif
          }
          if (lane_in_group == 0u && global_group_idx < scale_groups) {
            auto* dst_scale = reinterpret_cast<float*>(peer_scale[dst]) +
                              static_cast<uint64_t>(slot) * scale_groups;
            dst_scale[global_group_idx] = group_scale;
          }
        }
      }
    }

    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncwarp();

    // Uncached self.arena: vmcnt(0) drained all stores; RELAXED SYSTEM store needs ZERO buffer_wbl2!
    if (lane < n_dst) {
      const unsigned dst = dst_list[lane];
      const unsigned slot = slot_list[lane];
      __hip_atomic_store(reinterpret_cast<unsigned*>(peer_ready[dst]) + slot, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#if WEAVE_CO_PROFILE
      if (o.dispatch_time) {
        reinterpret_cast<unsigned long long*>(o.dispatch_time)[dst * e.capacity + slot] = weave_comm_clock();
      }
#endif
    }
    if (lane == 0u) {
      local_disp_cnt += static_cast<unsigned long long>(n_dst);
      local_b0 += static_cast<unsigned long long>(remote_cnt) * static_cast<unsigned long long>(e.payload_bytes);
      local_b1 += static_cast<unsigned long long>(remote_cnt) * static_cast<unsigned long long>(scale_groups) * 4ull;
    }
    __syncwarp();
  }

  if (lane == 0u) {
    if (trace && local_disp_cnt != 0ull) atomicAdd(trace + 2u, local_disp_cnt);
    if (bytes && local_b0 != 0ull) atomicAdd(bytes + 0u, local_b0);
    if (bytes && local_b1 != 0ull) atomicAdd(bytes + 1u, local_b1);
  }

  FI_EG(V1988_FI_PHASE, V1988_EV_DISPATCH_PAYLOAD, static_cast<unsigned>((local_b0 + local_b1) >> 6u));

  if (lane == 0u && trace) {
    trace[16u + cta * 16u + 2u] = weave_comm_clock();
  }
  (void)roles;
}

__device__ __forceinline__ bool v1988_push_bucket_wave_turbo(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    unsigned key,
    unsigned lane,
    unsigned long long* spin FI_CTX_PARAM) {
  // Flat leaf FI intervals only (max_stack_depth = 1)
  const V964DispatchExt& e = env.base;
  const unsigned src = key / e.capacity;
  const unsigned slot = key - src * e.capacity;
  const unsigned region_bytes = V809_META_HEADER + e.capacity * V809_META_STRIDE;
  const auto* region = reinterpret_cast<const unsigned char*>(e.recv_meta) +
                       static_cast<uint64_t>(src) * region_bytes;
  const auto* m = reinterpret_cast<const V809Meta*>(
      region + V809_META_HEADER + static_cast<uint64_t>(slot) * V809_META_STRIDE);

  uint32_t m_home = 0u;
  uint32_t m_nexp = 0u;
  uint32_t m_expected = 0u;
  if (lane == 0u) {
    m_home = m->home;
    m_nexp = m->nexp;
    m_expected = m->_reserved[0];
  }
  m_home = __shfl(m_home, 0u);
  m_nexp = __shfl(m_nexp, 0u);
  m_expected = __shfl(m_expected, 0u);

  int wait_ok = 1;
  if (lane == 0u) {
    FI_BG(V1988_FI_DETAIL, V1988_EV_SCATTER_READY_WAIT, key);
    if (!weave_comm_wait_ge_lane0(reinterpret_cast<const unsigned*>(o.bucket_done) + key, m_nexp,
                                  spin, reinterpret_cast<unsigned*>(e.error), 209u)) {
      wait_ok = 0;
    }
    FI_EG(V1988_FI_DETAIL, V1988_EV_SCATTER_READY_WAIT, key);
  }
  wait_ok = __shfl(wait_ok, 0u);
  if (!wait_ok) {
    return false;
  }

  __syncwarp();
  const unsigned scat_aux = ((m_nexp & 0xffu) << 16u) | ((src != e.rank) ? 1u : 0u);
  FI_BG(V1988_FI_DETAIL, V1988_EV_SCATTER_COPY, scat_aux);

  const auto* rows = reinterpret_cast<const unsigned*>(o.bucket_route_rows) +
                     static_cast<uint64_t>(key) * e.topk;
  const auto* out = reinterpret_cast<const uint16_t*>(o.gemm2_output);
  auto* remote = reinterpret_cast<uint16_t*>(
      reinterpret_cast<const uint64_t*>(o.peer_return_payload_table)[src]) +
      static_cast<uint64_t>(slot) * o.hidden;

  if (m_nexp == 1u) {
    // Fast direct-copy path (80%-95% of buckets on E=256/512!)
    const unsigned row0 = rows[0];
    if (row0 == 0xffffffffu) {
      weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
    } else {
      const auto* src_row = out + static_cast<uint64_t>(row0) * o.hidden;
      if ((o.hidden & 2047u) == 0u) {
        for (unsigned col = lane * 8u; col < o.hidden; col += 2048u) {
          const uint4 v0 = *reinterpret_cast<const uint4*>(src_row + col);
          const uint4 v1 = *reinterpret_cast<const uint4*>(src_row + col + 512u);
          const uint4 v2 = *reinterpret_cast<const uint4*>(src_row + col + 1024u);
          const uint4 v3 = *reinterpret_cast<const uint4*>(src_row + col + 1536u);
          *reinterpret_cast<uint4*>(remote + col) = v0;
          *reinterpret_cast<uint4*>(remote + col + 512u) = v1;
          *reinterpret_cast<uint4*>(remote + col + 1024u) = v2;
          *reinterpret_cast<uint4*>(remote + col + 1536u) = v3;
        }
      } else if ((o.hidden & 1023u) == 0u) {
        for (unsigned col = lane * 8u; col < o.hidden; col += 1024u) {
          const uint4 v0 = *reinterpret_cast<const uint4*>(src_row + col);
          const uint4 v1 = *reinterpret_cast<const uint4*>(src_row + col + 512u);
          *reinterpret_cast<uint4*>(remote + col) = v0;
          *reinterpret_cast<uint4*>(remote + col + 512u) = v1;
        }
      } else {
        for (unsigned col = lane * 8u; col < o.hidden; col += 64u * 8u) {
          *reinterpret_cast<uint4*>(remote + col) = *reinterpret_cast<const uint4*>(src_row + col);
        }
      }
    }
  } else {
    for (unsigned col = lane * 8u; col < o.hidden; col += 64u * 8u) {
      float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (unsigned k = 0u; k < m_nexp && k < V809_MAX_TOPK; ++k) {
        const unsigned row = rows[k];
        if (row == 0xffffffffu) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
          continue;
        }
        const uint4 value = *reinterpret_cast<const uint4*>(out + static_cast<uint64_t>(row) * o.hidden + col);
        const unsigned words[4] = {value.x, value.y, value.z, value.w};
        #pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) {
          sum[j * 2u]      += weave_comm_bf16_val(static_cast<uint16_t>(words[j] & 0xffffu));
          sum[j * 2u + 1u] += weave_comm_bf16_val(static_cast<uint16_t>(words[j] >> 16u));
        }
      }
      uint4 packed;
      unsigned* dstw = &packed.x;
      #pragma unroll
      for (unsigned j = 0u; j < 4u; ++j) {
        dstw[j] = static_cast<unsigned>(weave_comm_bf16(sum[j * 2u])) |
                  (static_cast<unsigned>(weave_comm_bf16(sum[j * 2u + 1u])) << 16u);
      }
      *reinterpret_cast<uint4*>(remote + col) = packed;
    }
  }

  __builtin_amdgcn_s_waitcnt(0x0f70);
  __syncwarp();
  FI_EG(V1988_FI_DETAIL, V1988_EV_SCATTER_COPY, scat_aux);

  if (lane == 0u) {
    auto* arrival = reinterpret_cast<unsigned*>(
        reinterpret_cast<const uint64_t*>(o.peer_home_arrival_table)[src]);
    (void)__hip_atomic_fetch_add(arrival + m_home, 1u,
                                 __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

#if WEAVE_CO_PROFILE
    if (o.scatter_time) {
      reinterpret_cast<unsigned long long*>(o.scatter_time)[key] = weave_comm_clock();
    }
#endif
  }

  return true;
}

__device__ __forceinline__ bool v1988_home_sum_wave_turbo(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    unsigned token,
    unsigned lane,
    unsigned long long* spin FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const unsigned needed = reinterpret_cast<const unsigned*>(o.home_expected)[token];

  int wait_ok = 1;
  if (lane == 0u) {
    FI_BG(V1988_FI_DETAIL, V1988_EV_HOME_READY_WAIT, token);
    if (!weave_comm_wait_ge_lane0(reinterpret_cast<const unsigned*>(o.home_arrival) + token, needed,
                            spin, reinterpret_cast<unsigned*>(e.error), 210u)) {
      wait_ok = 0;
    }
    FI_EG(V1988_FI_DETAIL, V1988_EV_HOME_READY_WAIT, token);
  }
  wait_ok = __shfl(wait_ok, 0u);
  if (!wait_ok) {
    return false;
  }

  __syncwarp();
  FI_BG(V1988_FI_DETAIL, V1988_EV_HOME_COMPUTE, needed);

  const auto* base_return = reinterpret_cast<const unsigned char*>(o.return_recv_payload);
  const auto* home_slots = reinterpret_cast<const unsigned*>(o.home_slots);
  auto* final_out = reinterpret_cast<uint16_t*>(o.final_output) +
                    static_cast<uint64_t>(token) * o.hidden;

  uint8_t active_d[V809_MAX_WORLD];
  uint32_t active_s[V809_MAX_WORLD];
  unsigned active_ranks = 0u;

  for (unsigned d = 0u; d < e.world; ++d) {
    const unsigned slot = home_slots[static_cast<uint64_t>(token) * e.world + d];
    if (slot != 0xffffffffu) {
      active_d[active_ranks] = static_cast<uint8_t>(d);
      active_s[active_ranks] = slot;
      active_ranks++;
    }
  }

