
// MI308X EP8 4-wave communication & all-wave combine header.
// Single unified fast path combining:
// - Lock-free static local_plan with AGENT-scope flags (zero buffer_wbl2).
// - Link-rotated SC0|SC1 metadata dispatch (1-wave zero-rendezvous for small S,
//   multi-wave parallel write-through for large S).
// - Zero-atomic small-S and 8-link chunked SC0|SC1 write-through payload dispatch
//   (zero buffer_wbl2, single vmcnt(0) per chunk, parallel relaxed peer_ready).
// - Source-striped 7-remote-first SC0|SC1 scatter directly from MALL with per-peer
//   single chunk_done[0] completion (replaces post-queue and per-token arrival atomics).
// - Full-CU all-wave SC0|SC1 home reduction with >=512-col full-wave chunks,
//   full-row threshold (t_local * blocks >= nworkers), and idle-wave early exit.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#ifndef WEAVE_CO_PROFILE
#define WEAVE_CO_PROFILE 0
#endif

#ifndef WEAVE_DISPATCH_ACTIVE_SMS
#define WEAVE_DISPATCH_ACTIVE_SMS 0
#endif
#ifndef WEAVE_SCATTER_ACTIVE_SMS
#define WEAVE_SCATTER_ACTIVE_SMS 0
#endif
#ifndef WEAVE_SCATTER_OWNER
#define WEAVE_SCATTER_OWNER 0u
#endif
#ifndef WEAVE_SCATTER_OWNER_EXPLICIT
#define WEAVE_SCATTER_OWNER_EXPLICIT 0
#endif
#ifndef WEAVE_CU_WAVE_SPLIT
#define WEAVE_CU_WAVE_SPLIT 0
#endif

#ifndef WEAVE_POST_QUEUE_BUDGET
#define WEAVE_POST_QUEUE_BUDGET(e) 20000000ull
#endif

#ifndef FI_CTX_PARAM
#define FI_CTX_PARAM
#define FI_CTX_ARG
#define FI_BG(lv, ev, aux) ((void)0)
#define FI_EG(lv, ev, aux) ((void)0)
#endif

// gfx942 buffer cache policy SC0|SC1 (17): bypass L1 + L2, stream straight
// between registers and shared MALL / xGMI without polluting or flushing L2.
constexpr int32_t kWeaveCommCpolSc0Sc1 = 17;

// WEAVE_SCATTER_STAGING selects the FC2 return-store cache policy on gfx942
// EP8, mirroring the EP16 3-path dataflow (0 = the validated SC0|SC1
// write-through, 1 = SC0-only streaming, 2 = SC1-only).  Every path writes the
// same bytes to the same peer buffer; only the cache behaviour differs.
#ifndef WEAVE_SCATTER_STAGING
#define WEAVE_SCATTER_STAGING 0
#endif
#if (WEAVE_SCATTER_STAGING) == 1
constexpr int32_t kWeaveScatterStoreCpol = 16;  // SC0
#elif (WEAVE_SCATTER_STAGING) == 2
constexpr int32_t kWeaveScatterStoreCpol = 1;   // SC1
#else
constexpr int32_t kWeaveScatterStoreCpol = kWeaveCommCpolSc0Sc1;
#endif

__device__ __forceinline__ unsigned long long weave_comm_clock() {
  return static_cast<unsigned long long>(__builtin_amdgcn_s_memrealtime());
}

__device__ __forceinline__ void weave_comm_error(unsigned* error, unsigned code) {
  if (error) atomicCAS(error, 0u, code);
}

__device__ __forceinline__ unsigned weave_comm_load_relaxed_sys(const unsigned* p) {
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void weave_comm_st_sys_relaxed(unsigned* p, unsigned value) {
  __hip_atomic_store(p, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void weave_comm_st_agent_release(unsigned* p, unsigned value) {
  __hip_atomic_store(p, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ unsigned weave_comm_ld_agent_relaxed(const unsigned* p) {
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void weave_comm_sleep(unsigned backoff) {
  switch (backoff) {
    case 1u: __builtin_amdgcn_s_sleep(1); break;
    case 2u: __builtin_amdgcn_s_sleep(2); break;
    case 4u: __builtin_amdgcn_s_sleep(4); break;
    default: __builtin_amdgcn_s_sleep(8); break;
  }
}

__device__ __forceinline__ uint16_t weave_comm_bf16(float value) {
  const unsigned u = __float_as_uint(value);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

__device__ __forceinline__ float weave_comm_bf16_val(uint16_t bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16u);
}

__device__ __forceinline__ uint16_t weave_comm_weight_bits(float value, bool fp16) {
  if (fp16) return __half_as_ushort(__float2half_rn(value));
  return weave_comm_bf16(value);
}

template <int32_t CPOL>
__device__ __forceinline__ uint4 weave_comm_buf_ld_u4(WeaveEp8ABuf r, uint32_t voff) {
  const WeaveAgprI32x4 d = {r.w0, r.w1, r.w2, 0x00020000};
  const WeaveAgprI32x4 v = weave_agpr_raw_buf_load_v4i32(d, static_cast<int32_t>(voff), 0, CPOL);
  return make_uint4(static_cast<unsigned>(v[0]), static_cast<unsigned>(v[1]),
                    static_cast<unsigned>(v[2]), static_cast<unsigned>(v[3]));
}

template <int32_t CPOL>
__device__ __forceinline__ void weave_comm_buf_st_u4(WeaveEp8ABuf r, uint32_t voff, uint4 v) {
  const WeaveAgprI32x4 d = {r.w0, r.w1, r.w2, 0x00020000};
  const WeaveAgprI32x4 iv = {static_cast<int32_t>(v.x), static_cast<int32_t>(v.y),
                             static_cast<int32_t>(v.z), static_cast<int32_t>(v.w)};
  weave_agpr_raw_buf_store_v4i32(iv, d, static_cast<int32_t>(voff), 0, CPOL);
}

template <int32_t CPOL>
__device__ __forceinline__ void weave_comm_buf_st_f32(WeaveEp8ABuf r, uint32_t voff, float v) {
  const WeaveAgprI32x4 d = {r.w0, r.w1, r.w2, 0x00020000};
  weave_agpr_raw_buf_store_f32(v, d, static_cast<int32_t>(voff), 0, CPOL);
}

__device__ __forceinline__ void weave_comm_acc_bf16x8(float* sum, uint4 value) {
  const unsigned words[4] = {value.x, value.y, value.z, value.w};
  #pragma unroll
  for (unsigned j = 0u; j < 4u; ++j) {
    sum[j * 2u]      += weave_comm_bf16_val(static_cast<uint16_t>(words[j] & 0xffffu));
    sum[j * 2u + 1u] += weave_comm_bf16_val(static_cast<uint16_t>(words[j] >> 16u));
  }
}

__device__ __forceinline__ uint4 weave_comm_pack_bf16x8(const float* sum) {
  uint4 packed;
  packed.x = static_cast<unsigned>(weave_comm_bf16(sum[0])) |
             (static_cast<unsigned>(weave_comm_bf16(sum[1])) << 16u);
  packed.y = static_cast<unsigned>(weave_comm_bf16(sum[2])) |
             (static_cast<unsigned>(weave_comm_bf16(sum[3])) << 16u);
  packed.z = static_cast<unsigned>(weave_comm_bf16(sum[4])) |
             (static_cast<unsigned>(weave_comm_bf16(sum[5])) << 16u);
  packed.w = static_cast<unsigned>(weave_comm_bf16(sum[6])) |
             (static_cast<unsigned>(weave_comm_bf16(sum[7])) << 16u);
  return packed;
}

__device__ __forceinline__ bool weave_comm_wait_ge_agent_lane0(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code) {
  if (weave_comm_ld_agent_relaxed(p) >= target) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return true;
  }
  const unsigned long long start = weave_comm_clock();
  unsigned spins = 0u, backoff = 1u;
  while (weave_comm_ld_agent_relaxed(p) < target) {
    if (spins < 32u) {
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
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  return true;
}

__device__ __forceinline__ bool weave_comm_wave_wait_ge_agent(
    const unsigned* p, unsigned target, unsigned long long* spin,
    unsigned* error, unsigned code) {
  int ok = 1;
  if ((threadIdx.x & 63u) == 0u) {
    ok = weave_comm_wait_ge_agent_lane0(p, target, spin, error, code) ? 1 : 0;
  }
  ok = __shfl(ok, 0u);
  __syncwarp();
  return ok != 0;
}

__device__ __forceinline__ bool weave_comm_wave_wait_eq1_agent(
    const unsigned* p, unsigned long long* spin,
    unsigned* error, unsigned code) {
  int ok = 1;
  if ((threadIdx.x & 63u) == 0u) {
    if (!weave_comm_wait_ge_agent_lane0(p, 1u, spin, error, code)) {
      ok = 0;
    } else if (weave_comm_ld_agent_relaxed(p) != 1u) {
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

// ---------------------------------------------------------------------------
// Phase 1: Ballot-aggregated local_plan across all comm waves (waves 4..7).
// Lock-free static striping, AGENT-scope flags (zero buffer_wbl2).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v983_local_plan_4wave(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    const V1864Roles& roles FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const unsigned cta = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  const unsigned lane = tid & 63u;
  if (wave < 4u) return;

  FI_BG(V1988_FI_PHASE, V1988_EV_LOCAL_PLAN, cta);

  const bool include_self = (e.flags & 1u) != 0u;
  const bool fp16 = (e.flags & 2u) != 0u;
  auto* flags = reinterpret_cast<unsigned*>(o.plan_flags);
  auto* count = reinterpret_cast<unsigned*>(e.bucket_count);
  auto* cursor = reinterpret_cast<unsigned*>(e.bucket_cursor);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  const auto* ids = reinterpret_cast<const int32_t*>(e.topk_ids);
  const auto* weights = reinterpret_cast<const float*>(e.topk_weights);
  const auto* expert_map = reinterpret_cast<const uint32_t*>(e.expert_map);
  const auto* local_meta = reinterpret_cast<const uint64_t*>(e.local_meta_table);
  auto* home_slots = reinterpret_cast<unsigned*>(o.home_slots);
  auto* expected = reinterpret_cast<unsigned*>(o.home_expected);

  if (cta == 0u && wave == 4u && lane == 0u) {
    for (unsigned d = 0u; d < e.world; ++d) {
      count[d] = 0u;
      cursor[d] = 0u;
      if (d < 8u) flags[8u + d] = 0u;
    }
    flags[2] = 0u;
    flags[3] = 0u;
    if (e.t_local == 0u) {
      for (unsigned d = 0u; d < e.world; ++d) {
        reinterpret_cast<uint64_t*>(local_meta[d])[0] = 0ull;
        reinterpret_cast<uint64_t*>(local_meta[d])[1] = e.capacity;
        reinterpret_cast<unsigned*>(e.bucket_prefix)[d] = 0u;
      }
      reinterpret_cast<unsigned*>(e.bucket_prefix)[e.world] = 0u;
      weave_comm_st_agent_release(flags + 0u, 1u);
    }
    weave_comm_st_agent_release(flags + 4u, 1u);
  }

#if defined(WEAVE_V_HEAD) && ((WEAVE_V_HEAD) != 0u) && ((WEAVE_V_HEAD) < 64u)
  constexpr unsigned kBatch = static_cast<unsigned>(WEAVE_V_HEAD);
#else
  constexpr unsigned kBatch = 64u;
#endif

  const unsigned lp_worker = blockIdx.x * 4u + (wave - 4u);
  const unsigned n_lp_workers = gridDim.x * 4u;
  if (e.t_local == 0u || lp_worker * kBatch >= e.t_local) {
    FI_EG(V1988_FI_PHASE, V1988_EV_LOCAL_PLAN, e.t_local);
    (void)roles;
    return;
  }

  if (!weave_comm_wave_wait_ge_agent(flags + 4u, 1u, nullptr, reinterpret_cast<unsigned*>(e.error), 201u)) {
    FI_EG(V1988_FI_PHASE, V1988_EV_LOCAL_PLAN, 0u);
    return;
  }

  for (unsigned first = lp_worker * kBatch; first < e.t_local; first += n_lp_workers * kBatch) {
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
        hs4[0] = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        hs4[1] = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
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

