  for (unsigned col = lane * 8u; col < o.hidden; col += 64u * 8u) {
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned i = 0u; i < active_ranks; ++i) {
      const unsigned d = active_d[i];
      const unsigned slot = active_s[i];
      const auto* src = reinterpret_cast<const uint16_t*>(
          base_return + (static_cast<uint64_t>(d) * e.capacity + slot) * o.hidden * 2ull);
      const uint4 value = *reinterpret_cast<const uint4*>(src + col);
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
    *reinterpret_cast<uint4*>(final_out + col) = packed;
  }

  __syncwarp();
  FI_EG(V1988_FI_DETAIL, V1988_EV_HOME_COMPUTE, active_ranks);

  if (lane == 0u) {
    weave_comm_store_sys(reinterpret_cast<unsigned*>(o.home_done) + token, 1u);
  }

  return true;
}

__device__ __forceinline__ bool v1988_epilogue_finish_4wave(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    void* arena FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const unsigned cta = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 63u;
  const unsigned worker_id = cta * 8u + (tid >> 6u);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);

#if defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)
  if ((tid >> 6u) < 4u) return true;
#endif
  FI_BG(V1988_FI_CORE, V1988_EV_POST_PLAN_WAIT, worker_id);
  if (!weave_comm_wave_wait_eq1(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                trace ? trace + 16u + cta * 16u + 14u : nullptr,
                                reinterpret_cast<unsigned*>(e.error), 211u)) {
    FI_EG(V1988_FI_CORE, V1988_EV_POST_PLAN_WAIT, worker_id);
    return false;
  }
  FI_EG(V1988_FI_CORE, V1988_EV_POST_PLAN_WAIT, worker_id);

  const auto* rows = reinterpret_cast<const unsigned*>(e.source_bucket_rows);
  unsigned total_buckets = 0u;
  if (lane == 0u) {
    for (unsigned src = 0u; src < e.world; ++src) {
      total_buckets += weave_comm_load_relaxed_sys(rows + src);
    }
  }
  total_buckets = __shfl(total_buckets, 0u);
  const unsigned total = total_buckets;

  // Zero-inbound & zero-local ranks are legally allowed (Fix K4)

  auto* control = reinterpret_cast<V1988PostControl*>(o.post_control);
  auto* queue = reinterpret_cast<unsigned*>(control + 1);

  const unsigned batch_size = (total > 1280u) ? 2u : 1u;
  unsigned backoff = 1u;
  unsigned long long local_post_spins = 0ull;


  for (;;) {
    unsigned base = 0u;
    if (lane == 0u) {
      base = static_cast<unsigned>(
          __hip_atomic_fetch_add(&control->claimed, batch_size,
                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    }
    base = __shfl(base, 0u);
    if (base >= total) break;

    const unsigned claim_count = min(batch_size, total - base);
    const unsigned valid_mask = (1u << claim_count) - 1u;
    unsigned pending = valid_mask;
    unsigned item0 = 0u, item1 = 0u;
    unsigned long long wait_started = 0ull;
    bool wait_active = false;
    unsigned fast_spins = 0u;
    backoff = 1u;

    while (pending != 0u) {
      unsigned ready = 0u;
      if (lane == 0u) {
        if (pending & 1u) {
          item0 = weave_comm_load_relaxed_sys(queue + base + 0u);
          if (item0 != 0u) ready |= 1u;
        }
        if (pending & 2u) {
          item1 = weave_comm_load_relaxed_sys(queue + base + 1u);
          if (item1 != 0u) ready |= 2u;
        }
        if (ready != 0u) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
      }
      ready = __shfl(ready, 0u);
      item0 = __shfl(item0, 0u);
      item1 = __shfl(item1, 0u);

      if (ready == 0u) {
        int wait_ok = 1;
        if (lane == 0u) {
          if (!wait_active) {
            wait_started = weave_comm_clock();
            wait_active = true;
          }
          if ((fast_spins & 63u) == 63u && (weave_comm_clock() - wait_started >= WEAVE_POST_QUEUE_BUDGET(e))) {
            weave_comm_error(reinterpret_cast<unsigned*>(e.error), 213u);
            wait_ok = 0;
          } else if (fast_spins < 1024u) {
            asm volatile("s_nop 0\n" ::: "memory");
          } else {
            weave_comm_sleep(backoff);
            if (backoff < 4u) backoff <<= 1;
          }
          ++fast_spins;
          ++local_post_spins;
        }
        wait_ok = __shfl(wait_ok, 0u);
        if (!wait_ok) {
          return false;
        }
        continue;
      }

      wait_active = false;
      fast_spins = 0u;
      backoff = 1u;

      for (unsigned j = 0u; j < claim_count; ++j) {
        const unsigned bit = 1u << j;
        if (!(ready & bit)) continue;

        const unsigned item = (j == 0u ? item0 : item1);
        const unsigned index = item & V1988_POST_INDEX_MASK;
        bool item_ok = false;

        if (item & V1988_POST_TOKEN_TAG) {
          item_ok = v1988_home_sum_wave_turbo(env, o, index, lane,
                                              trace ? trace + 16u + cta * 16u + 14u : nullptr FI_CTX_ARG);
        } else {
          item_ok = v1988_push_bucket_wave_turbo(env, o, index, lane,
                                                 trace ? trace + 16u + cta * 16u + 14u : nullptr FI_CTX_ARG);
        }

        if (!item_ok) {
          return false;
        }
        pending &= ~bit;
      }
    }
    __syncwarp();
  }

#if defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)
  const unsigned home_wid = cta * 4u + ((tid >> 6u) - 4u);
  for (unsigned tok = home_wid; tok < e.t_local; tok += gridDim.x * 4u) {
#else
  for (unsigned tok = worker_id; tok < e.t_local; tok += gridDim.x * 8u) {
#endif
    if (!v1988_home_sum_wave_turbo(env, o, tok, lane,
                                   trace ? trace + 16u + cta * 16u + 14u : nullptr FI_CTX_ARG)) {
          return false;
    }
  }

  if (lane == 0u && local_post_spins != 0ull && trace) {
    atomicAdd(trace + 4u, local_post_spins);
  }

  (void)arena;
  return true;
}

