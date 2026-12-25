
#include <hip/hip_runtime.h>
#include <stdint.h>

// ============================================================================
// WEAVE v11 Turbo 4-Wave (tid >= 256, waves 4..7, 0 B LDS) Communication Engine
// - Parallel per-destination XGMI readback + peer_ready release across lanes!
// - Piggybacks expected_ranks in V809Meta::_reserved[0] -> 0 remote XGMI reads
//   on peer_expected during Combine!
// - Fast direct-copy path when m_nexp == 1 in push_bucket!
// - Low-latency spin-then-sleep wakeup in post_control scheduler!
// ============================================================================

#ifndef V809_MAX_WORLD
#define V809_MAX_WORLD 16u
#endif

#ifndef V809_MAX_TOPK
#define V809_MAX_TOPK 12u
#endif

#ifndef V809_META_STRIDE
#define V809_META_STRIDE 64u
#endif

#ifndef V809_META_HEADER
#define V809_META_HEADER 4096u
#endif

#ifndef V809_PROGRESS_MAGIC
#define V809_PROGRESS_MAGIC 0x44385052u /* "D8PR" */
#endif

#ifndef V1864_CTAS
#define V1864_CTAS 80u
#endif

#ifndef V1988_POST_TOKEN_TAG
#define V1988_POST_TOKEN_TAG 0x80000000u
#endif

#ifndef V1988_POST_BUCKET_TAG
#define V1988_POST_BUCKET_TAG 0x40000000u
#endif

#ifndef V1988_POST_INDEX_MASK
#define V1988_POST_INDEX_MASK 0x3fffffffu
#endif

#ifndef V1988_POST_BATCH
#define V1988_POST_BATCH 4u
#endif

#ifndef WEAVE_POST_QUEUE_BUDGET
#define WEAVE_POST_QUEUE_BUDGET(e) 20000000ull
#endif

#ifndef FI_CTX_PARAM
#define FI_CTX_PARAM
#define FI_CTX_ARG
#define FI_BG(phase, ev, aux)
#define FI_EG(phase, ev, aux)
#define FI_MG(phase, ev, aux)
#define FI_OPEN(wave)
#define FI_CLOSE()
#endif

__device__ __forceinline__ unsigned long long weave_comm_clock() {
  return static_cast<unsigned long long>(__builtin_amdgcn_s_memrealtime());
}

__device__ __forceinline__ void weave_comm_error(unsigned int* error, unsigned code) {
  if (error) atomicCAS(error, 0u, code);
}

__device__ __forceinline__ unsigned weave_comm_load_sys(const unsigned* p) {
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ unsigned weave_comm_load_relaxed_sys(const unsigned* p) {
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ unsigned weave_comm_load_agent(const unsigned* p) {
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void weave_comm_store_sys(unsigned* p, unsigned value) {
  __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void weave_comm_sleep(unsigned backoff) {
  switch(backoff) {
    case 1u: __builtin_amdgcn_s_sleep(1); break;
    case 2u: __builtin_amdgcn_s_sleep(2); break;
    case 4u: __builtin_amdgcn_s_sleep(4); break;
    case 8u: __builtin_amdgcn_s_sleep(8); break;
    default: __builtin_amdgcn_s_sleep(16); break;
  }
}

__device__ __forceinline__ uint16_t weave_comm_bf16(float value) {
  union { float f; uint32_t u; } pun;
  pun.f = value;
  const uint32_t rounding = ((pun.u >> 16) & 1u) + 0x7fffu;
  return static_cast<uint16_t>((pun.u + rounding) >> 16);
}

__device__ __forceinline__ float weave_comm_bf16_val(uint16_t bits) {
  union { uint32_t u; float f; } pun;
  pun.u = static_cast<uint32_t>(bits) << 16;
  return pun.f;
}

__device__ __forceinline__ uint16_t weave_comm_weight_bits(float value, bool fp16) {
  if (fp16) {
    __half h = __float2half(value);
    return *reinterpret_cast<const uint16_t*>(&h);
  }
  return weave_comm_bf16(value);
}

__device__ __forceinline__ bool weave_comm_wait_ge_lane0(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code) {
  if (weave_comm_load_relaxed_sys(p) >= target) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    return true;
  }
  const unsigned long long start = weave_comm_clock();
  unsigned spins = 0u, backoff = 1u;
  while (weave_comm_load_relaxed_sys(p) < target) {
    if (spins < 256u) {
      asm volatile("s_nop 0\n" ::: "memory");
    } else {
      weave_comm_sleep(backoff);
      if (backoff < 8u) backoff <<= 1;
    }
    ++spins;
    if ((spins & 63u) == 0u && (weave_comm_clock() - start >= 20000000ull)) {
      if (spin) atomicAdd(spin, 1ull);
      weave_comm_error(error, code);
      return false;
    }
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
  return true;
}

__device__ __forceinline__ bool weave_comm_wave_wait_ge(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code) {
  int ok = 1;
  if ((threadIdx.x & 63u) == 0u) {
    ok = weave_comm_wait_ge_lane0(p, target, spin, error, code) ? 1 : 0;
  }
  ok = __shfl(ok, 0u);
  __syncwarp();
  return ok != 0;
}

__device__ __forceinline__ bool weave_comm_wave_wait_eq1(
    const unsigned* p, unsigned long long* spin,
    unsigned* error, unsigned code) {
  int ok = 1;
  if ((threadIdx.x & 63u) == 0u) {
    if (!weave_comm_wait_ge_lane0(p, 1u, spin, error, code)) {
      ok = 0;
    } else if (weave_comm_load_relaxed_sys(p) != 1u) {
      ok = 0;
    }
  }
  ok = __shfl(ok, 0u);
  __syncwarp();
  return ok != 0;
}

__device__ __forceinline__ void weave_comm_quant_1x128_registers(
    const uint4 bf16_data,
    uint2& fp8_packed_out,
    float& group_scale_out,
    const float fp8_max_val = 240.0f,
    const float inv_fp8_max = 1.0f / 240.0f) {
  const uint16_t* raw = reinterpret_cast<const uint16_t*>(&bf16_data);
  float abs_max = 1.0e-10f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    abs_max = fmaxf(abs_max, fabsf(weave_comm_bf16_val(raw[i])));
  }
  #pragma unroll
  for (int delta = 1; delta < 16; delta <<= 1) {
    abs_max = fmaxf(abs_max, __shfl_xor(abs_max, delta, 16));
  }
  const float scale = abs_max * inv_fp8_max;
  group_scale_out = scale;
  const float inv_scale = 1.0f / scale;

  auto quant_pair = [&](uint16_t a, uint16_t b) -> uint16_t {
    const float sa = __builtin_amdgcn_fmed3f(weave_comm_bf16_val(a) * inv_scale, fp8_max_val, -fp8_max_val);
    const float sb = __builtin_amdgcn_fmed3f(weave_comm_bf16_val(b) * inv_scale, fp8_max_val, -fp8_max_val);
    return static_cast<uint16_t>(__builtin_amdgcn_cvt_pk_fp8_f32(sa, sb, 0, 0));
  };

  const uint16_t p0 = quant_pair(raw[0], raw[1]);
  const uint16_t p1 = quant_pair(raw[2], raw[3]);
  const uint16_t p2 = quant_pair(raw[4], raw[5]);
  const uint16_t p3 = quant_pair(raw[6], raw[7]);

  fp8_packed_out.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  fp8_packed_out.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
}

__device__ __forceinline__ void v983_local_plan_4wave(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    const V1864Roles roles FI_CTX_PARAM) {
  FI_BG(V1988_FI_PHASE, V1988_EV_LOCAL_PLAN, (blockIdx.x << 3u) | (threadIdx.x >> 6u));
  const V964DispatchExt& e = env.base;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  const unsigned lane = tid & 63u;

  if (wave < 4u || blockIdx.x < 32u) return;

  auto* flags = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* count = reinterpret_cast<unsigned*>(e.bucket_count);
  auto* cursor = reinterpret_cast<unsigned*>(e.bucket_cursor);
  const auto* ids = reinterpret_cast<const int32_t*>(e.topk_ids);
  const auto* weights = reinterpret_cast<const float*>(e.topk_weights);
  const auto* expert_map = reinterpret_cast<const uint32_t*>(e.expert_map);
  const auto* local_meta = reinterpret_cast<const uint64_t*>(e.local_meta_table);
  auto* expected = reinterpret_cast<unsigned*>(o.home_expected);
  auto* home_slots = reinterpret_cast<unsigned*>(o.home_slots);

  const bool include_self = (e.flags & 1u) != 0u;
  const bool fp16 = (e.flags & 2u) != 0u;

  // bucket_count, bucket_cursor, and plan_flags are host-prezeroed before launch
  // (ep16_turbo_layout.hpp marks all three zero_on_reset=1, and the runner calls
  // ep16_turbo_reset() every generation): ZERO 85us startup barrier!
  const unsigned kBatchBase = (e.t_local <= 32u) ? 2u : ((e.t_local <= 128u) ? 4u : ((e.t_local <= 512u) ? 16u : 64u));
#if defined(WEAVE_V_HEAD) && (WEAVE_V_HEAD != 0u) && (WEAVE_V_HEAD != 0xffffffffu)
  // Compile-time WEAVE_V_HEAD override (MI308X EP16, shrink-only; kBatch <= kBatchBase <= 64 lanes).
  const unsigned kBatch = (static_cast<unsigned>(WEAVE_V_HEAD) < kBatchBase)
      ? static_cast<unsigned>(WEAVE_V_HEAD) : kBatchBase;
#else
  const unsigned kBatch = kBatchBase;
#endif

  for (;;) {
    unsigned first = 0u;
    if (lane == 0u) {
      first = __hip_atomic_fetch_add(flags + 2u, kBatch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    first = __shfl(first, 0u);
    if (first >= e.t_local) break;

    const unsigned active = min(kBatch, e.t_local - first);
    const unsigned token = first + lane;

    uint16_t lids[V809_MAX_TOPK];
    uint16_t wbits[V809_MAX_TOPK];
    uint8_t dsts[V809_MAX_TOPK];
    unsigned topk_valid = 0u;
    unsigned dst_mask = 0u;
    unsigned exp_ranks = 0u;

    if (lane < active) {
      if (e.world == 8u) {
        uint4* hs4 = reinterpret_cast<uint4*>(home_slots + static_cast<uint64_t>(token) * 8ull);
        const uint4 ff = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        hs4[0] = ff; hs4[1] = ff;
      } else if (e.world == 16u) {
        uint4* hs4 = reinterpret_cast<uint4*>(home_slots + static_cast<uint64_t>(token) * 16ull);
        const uint4 ff = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        hs4[0] = ff; hs4[1] = ff; hs4[2] = ff; hs4[3] = ff;
      } else {
        for (unsigned d = 0u; d < e.world; ++d) {
          home_slots[static_cast<uint64_t>(token) * e.world + d] = 0xffffffffu;
        }
      }

      for (unsigned k = 0u; k < e.topk && k < V809_MAX_TOPK; ++k) {
        const int expert = ids[static_cast<uint64_t>(token) * e.topk + k];
        if (expert < 0 || static_cast<unsigned>(expert) >= e.n_experts) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 101u);
          continue;
        }
        const unsigned mapped = expert_map[expert];
        const unsigned dst = mapped >> 16u;
        if (dst >= e.world) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 102u);
          continue;
        }
        if (!include_self && dst == e.rank) continue;

        lids[topk_valid] = static_cast<uint16_t>(mapped & 0xffffu);
        wbits[topk_valid] = weave_comm_weight_bits(weights[static_cast<uint64_t>(token) * e.topk + k], fp16);
        dsts[topk_valid] = static_cast<uint8_t>(dst);
        dst_mask |= (1u << dst);
        topk_valid++;
      }

      exp_ranks = __popc(dst_mask);
      expected[token] = exp_ranks;
    }

    for (unsigned d = 0u; d < e.world; ++d) {
      const bool wants_d = (lane < active) && ((dst_mask & (1u << d)) != 0u);
      const uint64_t ballot_d = __ballot(wants_d);
      const unsigned count_d = __popcll(ballot_d);

      if (count_d > 0u) {
        unsigned base_slot = 0u;
        const unsigned leader = __builtin_ctzll(ballot_d);
        if (lane == leader) {
          base_slot = __hip_atomic_fetch_add(count + d, count_d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        base_slot = __shfl(base_slot, leader);

        if (wants_d) {
          const unsigned rank_in_wave = __popcll(ballot_d & ((1ull << lane) - 1ull));
          const unsigned slot = base_slot + rank_in_wave;

          if (slot < e.capacity) {
            home_slots[static_cast<uint64_t>(token) * e.world + d] = slot;
            auto* m = reinterpret_cast<V809Meta*>(
                local_meta[d] + V809_META_HEADER + static_cast<uint64_t>(slot) * V809_META_STRIDE);

            m->home = token;
            unsigned nexp = 0u;
            for (unsigned i = 0u; i < topk_valid; ++i) {
              if (dsts[i] == d) {
                if (nexp < V809_MAX_TOPK) {
                  m->lid[nexp] = lids[i];
                  m->wbits[nexp] = wbits[i];
                  nexp++;
                } else {
                  weave_comm_error(reinterpret_cast<unsigned*>(e.error), 104u);
                  break;
                }
              }
            }
            m->nexp = nexp;
            m->_reserved[0] = static_cast<uint8_t>(exp_ranks);
          } else {
            weave_comm_error(reinterpret_cast<unsigned*>(e.error), 103u);
          }
        }
      }
    }

    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncwarp();

    if (lane == 0u) {
      const unsigned done = __hip_atomic_fetch_add(flags + 3u, active, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      if (done + active == e.t_local) {
        unsigned prefix = 0u;
        for (unsigned d = 0u; d < e.world; ++d) {
          const unsigned n = __hip_atomic_load(count + d, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          reinterpret_cast<uint64_t*>(local_meta[d])[0] = n;
          reinterpret_cast<uint64_t*>(local_meta[d])[1] = e.capacity;
          reinterpret_cast<unsigned*>(e.bucket_prefix)[d] = prefix;
          prefix += n;
        }
        reinterpret_cast<unsigned*>(e.bucket_prefix)[e.world] = prefix;
        __hip_atomic_store(flags + 0u, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    __syncwarp();
  }

  FI_EG(V1988_FI_PHASE, V1988_EV_LOCAL_PLAN, e.t_local);
  (void)roles;
}

__device__ __forceinline__ void v983_dispatch_4wave(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    const V1864Roles roles FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const unsigned cta = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  const unsigned lane = tid & 63u;

#if defined(WEAVE_DISPATCH_ACTIVE_SMS) && (WEAVE_DISPATCH_ACTIVE_SMS > 0) && (WEAVE_DISPATCH_ACTIVE_SMS < 48)
  // WEAVE_DISPATCH_ACTIVE_SMS = D (0 < D < 48): only dispatch-capable CTAs
  // 32..32+D-1 pull/push payload; the other CTAs (still running the local plan)
  // skip dispatch.  Nothing waits for a dispatch-worker arrival count: payload
  // rows are claimed from the bucket_cursor atomic (until token >= t_local),
  // the meta loop below strides over all `world` destinations with
  // kCommWorkers = 4*D, and readiness is per-slot/per-destination words.
  constexpr unsigned kDispatchCtas = static_cast<unsigned>(WEAVE_DISPATCH_ACTIVE_SMS);
  if (wave < 4u || cta < 32u || cta >= 32u + kDispatchCtas) return;

  const unsigned comm_worker = (cta - 32u) * 4u + (wave - 4u);
  constexpr unsigned kCommWorkers = kDispatchCtas * 4u;
#else
  if (wave < 4u || cta < 32u || cta >= V1864_CTAS) return;

  const unsigned comm_worker = (cta - 32u) * 4u + (wave - 4u);
  constexpr unsigned kCommWorkers = 192u;
#endif
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  auto* bytes = reinterpret_cast<unsigned long long*>(o.byte_counters);
  auto* flags = reinterpret_cast<unsigned*>(o.plan_flags);

