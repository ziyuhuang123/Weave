    const unsigned remote_start = (n_remote > 0u) ? (worker_id % n_remote) : 0u;

    #pragma clang loop unroll(disable)
    for (unsigned step = 0u; step < e.world; ++step) {
      unsigned src = e.rank;
      if (step < n_remote) {
        unsigned r_off = remote_start + step;
        if (r_off >= n_remote) r_off -= n_remote;
        src = e.rank + 1u + r_off;
        if (src >= e.world) src -= e.world;
      }
      const unsigned n_src = weave_comm_ld_agent_relaxed(rows + src);
      if (n_src == 0u) {
        if (lane == 0u && weave_comm_ld_agent_relaxed(scat_cur + src) == 0u) {
          unsigned expected_zero = 0u;
          if (__hip_atomic_compare_exchange_strong(
                  scat_cur + src, &expected_zero, 1u,
                  __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            auto* progress = reinterpret_cast<V809SourceProgress*>(
                reinterpret_cast<const uint64_t*>(e.peer_progress_table)[src]);
            weave_comm_st_sys_relaxed(&progress->chunk_done[0], 1u);
          }
        }
        __syncwarp();
        continue;
      }

      const unsigned max_sc = (o.hidden <= 4096u) ? 8u : 4u;
#if (WEAVE_READY_GROUP_SIZE) != 0
      // WEAVE_READY_GROUP_SIZE on gfx942 EP8: number of return slots one
      // wave claims from a source cursor before the single vmcnt wait.  A
      // larger batch keeps several 16 KB pushes in flight instead of
      // serialising one wait per slot.
      const unsigned scat_chunk = static_cast<unsigned>(WEAVE_READY_GROUP_SIZE);
#else
      const unsigned scat_chunk = (n_src <= 16u) ? 1u : ((n_src <= 128u) ? 2u : max_sc);
#endif
      const auto* region = reinterpret_cast<const unsigned char*>(e.recv_meta) +
                           static_cast<uint64_t>(src) * region_bytes + V809_META_HEADER;
      const auto* bdone_src = reinterpret_cast<const unsigned*>(o.bucket_done) +
                              static_cast<uint64_t>(src) * e.capacity;

      #pragma clang loop unroll(disable)
      for (;;) {
        if (weave_comm_ld_agent_relaxed(scat_cur + src) >= n_src) break;
        unsigned s0 = 0u;
        if (lane == 0u) {
          s0 = __hip_atomic_fetch_add(scat_cur + src, scat_chunk,
                                      __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        s0 = __shfl(s0, 0u);
        if (s0 >= n_src) break;

        const unsigned cnt = min(scat_chunk, n_src - s0);
        unsigned my_nexp = 0u;
        int wait_ok = 1;
        if (lane < cnt) {
          const unsigned slot = s0 + lane;
          my_nexp = reinterpret_cast<const V809Meta*>(
              region + static_cast<uint64_t>(slot) * V809_META_STRIDE)->nexp;
          const unsigned* bdp = bdone_src + slot;
          if (weave_comm_ld_agent_relaxed(bdp) < my_nexp) {
            const unsigned long long t0 = weave_comm_clock();
            unsigned spins = 0u, bko = 2u;
            while (weave_comm_ld_agent_relaxed(bdp) < my_nexp) {
              weave_comm_sleep(bko);
              if (bko < 8u) bko <<= 1;
              ++spins;
              if ((spins & 63u) == 0u) {
                if (weave_comm_load_relaxed_sys(reinterpret_cast<const unsigned*>(e.error)) != 0u ||
                    (weave_comm_clock() - t0 >= WEAVE_POST_QUEUE_BUDGET(e))) {
                  weave_comm_error(reinterpret_cast<unsigned*>(e.error), 209u);
                  wait_ok = 0;
                  break;
                }
              }
            }
          }
        }
        if (__ballot(wait_ok == 0) != 0ull) return false;
        __syncwarp();

        #pragma clang loop unroll(disable)
        for (unsigned j = 0u; j < cnt; ++j) {
          const unsigned nexp_j = __shfl(my_nexp, j);
          v1988_push_bucket_fast_body(env, o, src, s0 + j, nexp_j, lane);
        }
        asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
        __syncwarp();

        if (lane == 0u) {
          const unsigned done = __hip_atomic_fetch_add(
              scat_done + src, cnt, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + cnt;
          if (done == n_src) {
            auto* progress = reinterpret_cast<V809SourceProgress*>(
                reinterpret_cast<const uint64_t*>(e.peer_progress_table)[src]);
            weave_comm_st_sys_relaxed(&progress->chunk_done[0], 1u);
          }
        }
        __syncwarp();
      }
    }
  }

  // Compute home_sum assignment BEFORE waiting on peers so excess waves at
  // small S exit immediately instead of polling on top of active compute waves.
#if defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)
  const unsigned home_wid = cta * 4u + ((tid >> 6u) - 4u);
  const bool has_home_work = (home_wid < e.t_local);
#else
  const unsigned nworkers = gridDim.x * 8u;
  const unsigned full_blocks = ((o.hidden & 511u) == 0u) ? (o.hidden / 512u) : 1u;
  unsigned blocks = 1u;
  if (e.t_local != 0u) {
    for (unsigned b = 1u; b <= full_blocks; ++b) {
      if ((full_blocks % b) == 0u) {
        blocks = b;
        if (e.t_local * b >= nworkers) break;
      }
    }
  }
  const unsigned items = e.t_local * blocks;
  const unsigned chunk_cols = o.hidden / blocks;
  const bool has_home_work = (worker_id < items);
#endif
  if (!has_home_work) {
    return true;
  }

  // Wait once for all peers to finish pushing their return rows.
  const auto* local_recv_prog = reinterpret_cast<const V809SourceProgress*>(
      reinterpret_cast<const unsigned char*>(
          reinterpret_cast<const uint64_t*>(e.peer_progress_table)[e.rank]) -
      static_cast<uint64_t>(e.rank) * sizeof(V809SourceProgress));
  {
    int ok = 1;
    if (lane < e.world) {
      const unsigned* p = &local_recv_prog[lane].chunk_done[0];
      if (weave_comm_load_relaxed_sys(p) < 1u) {
        const unsigned long long t0 = weave_comm_clock();
        unsigned spins = 0u, bko = 2u;
        while (weave_comm_load_relaxed_sys(p) < 1u) {
          weave_comm_sleep(bko);
          if (bko < 8u) bko <<= 1;
          ++spins;
          if ((spins & 63u) == 0u) {
            if (weave_comm_load_relaxed_sys(reinterpret_cast<const unsigned*>(e.error)) != 0u ||
                (weave_comm_clock() - t0 >= WEAVE_POST_QUEUE_BUDGET(e))) {
              weave_comm_error(reinterpret_cast<unsigned*>(e.error), 210u);
              ok = 0;
              break;
            }
          }
        }
      }
    }
    if (__ballot(ok == 0) != 0ull) return false;
    __syncwarp();
  }
  if (tid == 0u && trace) {
    trace[16u + cta * 16u + 7u] = weave_comm_clock();
  }

#if defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)
  for (unsigned tok = home_wid; tok < e.t_local; tok += gridDim.x * 4u) {
    v1988_home_sum_fast(env, o, tok, lane, 0u, o.hidden);
  }
#else
  #pragma clang loop unroll(disable)
  for (unsigned item = worker_id; item < items; item += nworkers) {
    const unsigned tok = item / blocks;
    const unsigned c0 = (item - tok * blocks) * chunk_cols;
    v1988_home_sum_fast(env, o, tok, lane, c0, c0 + chunk_cols);
  }
#endif
  return true;
}
