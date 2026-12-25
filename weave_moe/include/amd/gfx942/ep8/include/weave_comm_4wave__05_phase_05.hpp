  (void)roles;
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  auto* bytes = reinterpret_cast<unsigned long long*>(o.byte_counters);
  auto* flags = reinterpret_cast<unsigned*>(o.plan_flags);

  FI_BG(V1988_FI_PHASE, V1988_EV_DISPATCH_WAIT_PLAN, comm_worker);
  if (!weave_comm_wave_wait_ge_agent(flags + 0u, 1u, trace ? trace + 16u + cta * 16u + 14u : nullptr,
                                     reinterpret_cast<unsigned*>(e.error), 201u)) {
    return;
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

  // 2A. Metadata dispatch: SC0|SC1 write-through rotated by e.rank.
  // At small S (t_local <= 128), 1 wave per dst avoids cross-CTA atomic rendezvous.
  FI_BG(V1988_FI_PHASE, V1988_EV_DISPATCH_META, comm_worker);
#if !(defined(WEAVE_SM0_STREAM_SCHED) && (WEAVE_SM0_STREAM_SCHED != 0)) && (WEAVE_CU_WAVE_SPLIT != 3)
  if (e.world <= 8u && kCommWorkers >= e.world * 4u) {
    const unsigned m_waves = (e.t_local <= 128u) ? 1u : ((kCommWorkers >= e.world * 8u) ? 8u : 4u);
    if (comm_worker < e.world * m_waves) {
      const unsigned d_idx = comm_worker % e.world;
      const unsigned dst = (e.rank + d_idx) % e.world;
      const unsigned w_in_dst = comm_worker / e.world;
      const unsigned n = weave_comm_ld_agent_relaxed(count + dst);
      const uint64_t entry_bytes = static_cast<uint64_t>(n) * V809_META_STRIDE;
      const uint64_t nbytes = 64ull + entry_bytes;
      const auto* src = reinterpret_cast<const unsigned char*>(local_meta[dst]);
      auto* dstp = reinterpret_cast<unsigned char*>(peer_meta[dst]);
      const WeaveEp8ABuf rdst = weave_ep8_make_abuf(dstp, static_cast<uint32_t>(V809_META_HEADER + entry_bytes));

      if (w_in_dst == 0u && lane < 4u) {
        const uint32_t off = lane * 16u;
        weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(rdst, off, *reinterpret_cast<const uint4*>(src + off));
      }
      #pragma clang loop unroll(disable)
      for (uint64_t off = (static_cast<uint64_t>(w_in_dst) * 64ull + lane) * 16ull;
           off < entry_bytes;
           off += static_cast<uint64_t>(m_waves) * 64ull * 16ull) {
        const uint4 v = *reinterpret_cast<const uint4*>(src + V809_META_HEADER + off);
        weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(rdst, static_cast<uint32_t>(V809_META_HEADER + off), v);
      }
      asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
      __syncwarp();
      if (lane == 0u) {
        const unsigned done = (m_waves == 1u) ? 1u : (__hip_atomic_fetch_add(
            flags + 8u + dst, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u);
        if (done == m_waves) {
          if (dst != e.rank) {
            const uint64_t tail_off = (entry_bytes > 0ull) ? (V809_META_HEADER + entry_bytes - 16ull) : 0ull;
            (void)*reinterpret_cast<volatile const uint4*>(dstp + tail_off);
            if (bytes) atomicAdd(bytes + 2u, nbytes);
          }
          auto* progress = reinterpret_cast<V809SourceProgress*>(
              reinterpret_cast<const uint64_t*>(e.peer_progress_table)[dst]);
          weave_comm_st_sys_relaxed(reinterpret_cast<unsigned*>(&progress->meta_ready), V809_PROGRESS_MAGIC);
          if (trace) trace[16u + cta * 16u + 3u] = weave_comm_clock();
        }
      }
      __syncwarp();
    }
  } else
#endif
  {
#if defined(WEAVE_SM0_STREAM_SCHED) && (WEAVE_SM0_STREAM_SCHED != 0)
    for (unsigned dst = (cta == 0u) ? (wave - 4u) : e.world; dst < e.world; dst += 4u) {
#elif WEAVE_CU_WAVE_SPLIT == 3
    for (unsigned dst = (wave >= 4u) ? meta_worker : e.world; dst < e.world; dst += kMetaWorkers) {
#else
    for (unsigned dst = comm_worker; dst < e.world; dst += kCommWorkers) {
#endif
      const unsigned n = weave_comm_ld_agent_relaxed(count + dst);
      const uint64_t entry_bytes = static_cast<uint64_t>(n) * V809_META_STRIDE;
      const uint64_t nbytes = 64ull + entry_bytes;
      const auto* src = reinterpret_cast<const unsigned char*>(local_meta[dst]);
      auto* dstp = reinterpret_cast<unsigned char*>(peer_meta[dst]);
      const WeaveEp8ABuf rdst = weave_ep8_make_abuf(dstp, static_cast<uint32_t>(V809_META_HEADER + entry_bytes));
      if (lane < 4u) {
        const uint32_t off = lane * 16u;
        weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(rdst, off, *reinterpret_cast<const uint4*>(src + off));
      }
      for (uint64_t off = lane * 16ull; off < entry_bytes; off += 64ull * 16ull) {
        const uint4 v = *reinterpret_cast<const uint4*>(src + V809_META_HEADER + off);
        weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(rdst, static_cast<uint32_t>(V809_META_HEADER + off), v);
      }
      asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
      __syncwarp();
      if (lane == 0u) {
        if (dst != e.rank) {
          const uint64_t tail_off = (entry_bytes > 0ull) ? (V809_META_HEADER + entry_bytes - 16ull) : 0ull;
          (void)*reinterpret_cast<volatile const uint4*>(dstp + tail_off);
          if (bytes) atomicAdd(bytes + 2u, nbytes);
        }
        auto* progress = reinterpret_cast<V809SourceProgress*>(
            reinterpret_cast<const uint64_t*>(e.peer_progress_table)[dst]);
        weave_comm_st_sys_relaxed(reinterpret_cast<unsigned*>(&progress->meta_ready), V809_PROGRESS_MAGIC);
      }
      __syncwarp();
    }
  }
  FI_EG(V1988_FI_PHASE, V1988_EV_DISPATCH_META, comm_worker);

  // 2B. Payload dispatch: link-parallel SC0|SC1 write-through (zero buffer_wbl2).
  FI_BG(V1988_FI_PHASE, V1988_EV_DISPATCH_PAYLOAD, comm_worker);

  const bool is_prequantized = (e.payload_bytes == o.hidden);
  const unsigned hidden = o.hidden;
  const unsigned scale_groups = e.scale_groups;
  unsigned long long local_disp_cnt = 0ull;
  unsigned long long local_b0 = 0ull;
  unsigned long long local_b1 = 0ull;

#if defined(WEAVE_SM0_STREAM_SCHED) && (WEAVE_SM0_STREAM_SCHED != 0)
  if (cta == 0u) {
  } else
#endif
#if !(defined(WEAVE_SELECTIVE_DEDUP) && (WEAVE_SELECTIVE_DEDUP == 0)) && (!defined(WEAVE_OVERLAP_PIPELINE) || (WEAVE_OVERLAP_PIPELINE != 0))
  if (is_prequantized && e.world <= 8u) {
#if defined(WEAVE_SM0_STREAM_SCHED) && (WEAVE_SM0_STREAM_SCHED != 0)
    const unsigned p_worker = comm_worker - 4u;
    const unsigned p_workers = kCommWorkers - 4u;
#else
    const unsigned p_worker = comm_worker;
    const unsigned p_workers = kCommWorkers;
#endif
    // Unified 8-link SC0|SC1 write-through dispatch (one shared copy loop):
    // - Small S (t_local * world <= p_workers): zero-atomic 1-slot direct dispatch.
    // - Medium/large S: rotated work-stealing with non-atomic pre-check and
    //   streaming chunk size (2 for t_local<=256 to preserve GEMM1 overlap, 8 for large S).
    const bool direct_small = (e.t_local * e.world <= p_workers);
    const unsigned disp_chunk = (e.t_local <= 256u) ? 2u : 8u;
    const unsigned start_d = (e.rank + (p_worker % e.world)) % e.world;
    auto* cursor = reinterpret_cast<unsigned*>(e.bucket_cursor);
    const unsigned n_steps = direct_small ? 1u : e.world;

    #pragma clang loop unroll(disable)
    for (unsigned step = 0u; step < n_steps; ++step) {
      unsigned dst = start_d + step;
      if (dst >= e.world) dst -= e.world;
      const unsigned n_dst_slots = weave_comm_ld_agent_relaxed(count + dst);
      if (n_dst_slots == 0u) continue;
      if (!direct_small && weave_comm_ld_agent_relaxed(cursor + dst) >= n_dst_slots) continue;

      const auto* lm_base = reinterpret_cast<const unsigned char*>(local_meta[dst]) + V809_META_HEADER;
      const WeaveEp8ABuf rpay = weave_ep8_make_abuf(
          reinterpret_cast<void*>(peer_payload[dst]), e.capacity * e.payload_bytes);
      const WeaveEp8ABuf rsc = weave_ep8_make_abuf(
          reinterpret_cast<void*>(peer_scale[dst]), e.capacity * scale_groups * 4u);
      auto* prdy = reinterpret_cast<unsigned*>(peer_ready[dst]);
      const bool is_remote = (dst != e.rank);

      #pragma clang loop unroll(disable)
      for (;;) {
        unsigned s0 = 0u;
        if (direct_small) {
          s0 = p_worker / e.world;
          if (s0 >= n_dst_slots) break;
        } else {
          if (weave_comm_ld_agent_relaxed(cursor + dst) >= n_dst_slots) break;
          if (lane == 0u) {
            s0 = __hip_atomic_fetch_add(cursor + dst, disp_chunk,
                                        __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          }
          s0 = __shfl(s0, 0u);
          if (s0 >= n_dst_slots) break;
        }

        const unsigned cnt = direct_small ? 1u : min(disp_chunk, n_dst_slots - s0);
        unsigned my_tok = 0u;
        if (lane < cnt) {
          my_tok = reinterpret_cast<const V809Meta*>(
              lm_base + static_cast<uint64_t>(s0 + lane) * V809_META_STRIDE)->home;
        }

        #pragma clang loop unroll(disable)
        for (unsigned j = 0u; j < cnt; ++j) {
          const unsigned tok = __shfl(my_tok, j);
          const unsigned slot = s0 + j;
          const auto* src = reinterpret_cast<const unsigned char*>(e.x) +
                            static_cast<uint64_t>(tok) * e.payload_bytes;
          const uint32_t dst_row_off = slot * e.payload_bytes;
#if WEAVE_REG_PULL_BYTES == 1024 || WEAVE_REG_PULL_BYTES == 2048 || WEAVE_REG_PULL_BYTES == 4096
          // WEAVE_REG_PULL_BYTES: bytes one wavefront moves per round in the
          // register-direct remote pull.  Each of the 64 lanes copies
          // WEAVE_REG_PULL_BYTES/64 contiguous bytes per round, so 1024 is one
          // uint4 per lane, 2048 two, 4096 four.  Coverage of the row is the
          // same as the default strided loop, only the intra-round order
          // changes (contiguous per lane instead of 1024 B-strided).
          {
            constexpr unsigned kLaneBytes = (unsigned)WEAVE_REG_PULL_BYTES / 64u;
            constexpr unsigned kRoundBytes = (unsigned)WEAVE_REG_PULL_BYTES;
            const unsigned lane_off = lane * kLaneBytes;
            unsigned base = 0u;
            #pragma clang loop unroll(disable)
            for (; base + kRoundBytes <= e.payload_bytes; base += kRoundBytes) {
              #pragma unroll
              for (unsigned q = 0u; q < kLaneBytes; q += 16u) {
                const unsigned at = base + lane_off + q;
                weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(
                    rpay, dst_row_off + at, *reinterpret_cast<const uint4*>(src + at));
              }
            }
            // final partial round: every lane still guards its own 16 B chunk
            #pragma unroll
            for (unsigned q = 0u; q < kLaneBytes; q += 16u) {
              const unsigned at = base + lane_off + q;
              if (at + 16u <= e.payload_bytes) {
                weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(
                    rpay, dst_row_off + at, *reinterpret_cast<const uint4*>(src + at));
              }
            }
          }
#else
          unsigned off = lane * 16u;
          #pragma clang loop unroll(disable)
          for (; off + 1024u < e.payload_bytes; off += 2048u) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(src + off);
            const uint4 v1 = *reinterpret_cast<const uint4*>(src + off + 1024u);
            weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(rpay, dst_row_off + off, v0);
            weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(rpay, dst_row_off + off + 1024u, v1);
          }
          for (; off < e.payload_bytes; off += 1024u) {
            weave_comm_buf_st_u4<kWeaveCommCpolSc0Sc1>(rpay, dst_row_off + off,
                                                       *reinterpret_cast<const uint4*>(src + off));
          }
#endif
          if (scale_groups > 0u) {
            const auto* src_scale = reinterpret_cast<const float*>(e.x_scale) +
                                    static_cast<uint64_t>(tok) * scale_groups;
            const uint32_t sc_row_off = slot * scale_groups * 4u;
            for (unsigned g = lane; g < scale_groups; g += 64u) {
              weave_comm_buf_st_f32<kWeaveCommCpolSc0Sc1>(rsc, sc_row_off + g * 4u, src_scale[g]);
            }
          }
        }

        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __syncwarp();
        if (lane < cnt) {
          weave_comm_st_sys_relaxed(prdy + s0 + lane, 1u);
#if WEAVE_CO_PROFILE
          if (o.dispatch_time) {
            reinterpret_cast<unsigned long long*>(o.dispatch_time)[dst * e.capacity + s0 + lane] = weave_comm_clock();
          }
#endif
        }
        if (lane == 0u) {
          local_disp_cnt += static_cast<unsigned long long>(cnt);
          if (is_remote) {
            local_b0 += static_cast<unsigned long long>(cnt) * static_cast<unsigned long long>(e.payload_bytes);
            local_b1 += static_cast<unsigned long long>(cnt) * static_cast<unsigned long long>(scale_groups) * 4ull;
          }
        }
        __syncwarp();
        if (direct_small) break;
      }
    }
  } else
#endif
  {
    const unsigned disp_batch = (e.t_local >= 512u && e.world <= 8u) ? 4u : 1u;
    for (;;) {
      unsigned tok_base = 0u;
      if (lane == 0u) {
        tok_base = __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(e.bucket_cursor), disp_batch,
                                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      tok_base = __shfl(tok_base, 0u);
      if (tok_base >= e.t_local) break;
      const unsigned tok_cnt = min(disp_batch, e.t_local - tok_base);

      unsigned my_rdy_dst = 0xffffffffu;
      unsigned my_rdy_slot = 0u;
      unsigned total_pairs = 0u;

      for (unsigned bi = 0u; bi < tok_cnt; ++bi) {
        const unsigned token = tok_base + bi;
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
                // WEAVE_DEDUP_MODE=0 (per-hit): same per-expert-hit store traffic
                // as the prequantized branch above (one store per hit expert).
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

        if (lane >= total_pairs && lane < total_pairs + n_dst) {
          const unsigned j = lane - total_pairs;
          my_rdy_dst = dst_list[j];
          my_rdy_slot = slot_list[j];
        }
        total_pairs += n_dst;
        if (lane == 0u) {
          local_disp_cnt += static_cast<unsigned long long>(n_dst);
          local_b0 += static_cast<unsigned long long>(remote_cnt) * static_cast<unsigned long long>(e.payload_bytes);
          local_b1 += static_cast<unsigned long long>(remote_cnt) * static_cast<unsigned long long>(scale_groups) * 4ull;
        }
      }

