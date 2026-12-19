#pragma once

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

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncwarp();

    if (lane == 0u) {
      const unsigned done = __hip_atomic_fetch_add(
          flags + 3u, active, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + active;
      if (done == e.t_local) {
        unsigned prefix = 0u;
        for (unsigned d = 0u; d < e.world; ++d) {
          const unsigned n = count[d];
          reinterpret_cast<uint64_t*>(local_meta[d])[0] = n;
          reinterpret_cast<uint64_t*>(local_meta[d])[1] = e.capacity;
          reinterpret_cast<unsigned*>(e.bucket_prefix)[d] = prefix;
          prefix += n;
        }
        reinterpret_cast<unsigned*>(e.bucket_prefix)[e.world] = prefix;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        weave_comm_st_agent_release(flags + 0u, 1u);
      }
    }
    __syncwarp();
  }

  if (lane == 0u && trace) {
    trace[16u + cta * 16u + 1u] = weave_comm_clock();
  }
  FI_EG(V1988_FI_PHASE, V1988_EV_LOCAL_PLAN, e.t_local);
}

// ---------------------------------------------------------------------------
// Phase 2: Link-parallel SC0|SC1 metadata & payload dispatch.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v983_dispatch_4wave(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    const V1864Roles& roles FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const unsigned cta = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  const unsigned lane = tid & 63u;
#if WEAVE_CU_WAVE_SPLIT != 3
  if (wave < 4u) return;
#endif
#if WEAVE_CU_WAVE_SPLIT == 3
  if (cta < roles.compute_ctas) return;
#if (WEAVE_DISPATCH_WARPS) == 4
  // 4 communication waves per CU: waves 0..3 keep the route-plan role and do
  // not join the payload stream.  Claiming is a per-dst atomic cursor, so any
  // non-empty worker subset drains the queue.
  if (wave < 4u) return;
  const unsigned comm_worker = (cta - roles.compute_ctas) * 4u + (wave - 4u);
  const unsigned kCommWorkers = roles.comm_ctas * 4u;
#else
  const unsigned comm_worker = (cta - roles.compute_ctas) * 8u + wave;
  const unsigned kCommWorkers = roles.comm_ctas * 8u;
#endif
  const unsigned meta_worker = (cta - roles.compute_ctas) * 4u + (wave - 4u);
  const unsigned kMetaWorkers = roles.comm_ctas * 4u;
#else
#if (WEAVE_DISPATCH_ACTIVE_SMS > 0) && (WEAVE_DISPATCH_ACTIVE_SMS < 80)
  if (cta >= static_cast<unsigned>(WEAVE_DISPATCH_ACTIVE_SMS)) return;
  const unsigned kCommWorkers = static_cast<unsigned>(WEAVE_DISPATCH_ACTIVE_SMS) * 4u;
#else
  const unsigned kCommWorkers = gridDim.x * 4u;
#endif
  const unsigned comm_worker = cta * 4u + (wave - 4u);
#endif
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

      if (total_pairs > 0u) {
        __syncwarp();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");

        // Parallelize peer_ready release across lanes 0..total_pairs-1
        // (relaxed system-scope store: release fence above already flushed L2).
        if (lane < total_pairs) {
          __hip_atomic_store(reinterpret_cast<unsigned*>(peer_ready[my_rdy_dst]) + my_rdy_slot, 1u,
                             __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#if WEAVE_CO_PROFILE
          if (o.dispatch_time) {
            reinterpret_cast<unsigned long long*>(o.dispatch_time)[my_rdy_dst * e.capacity + my_rdy_slot] = weave_comm_clock();
          }
#endif
        }
        __syncwarp();
      }
    }
  }

  if (lane == 0u) {
    if (trace && local_disp_cnt != 0ull) atomicAdd(trace + 2u, local_disp_cnt);
    if (bytes) {
      if (local_b0 != 0ull) atomicAdd(bytes + 0u, local_b0);
      if (local_b1 != 0ull) atomicAdd(bytes + 1u, local_b1);
    }
    if (trace) trace[16u + cta * 16u + 2u] = weave_comm_clock();
  }
  FI_EG(V1988_FI_PHASE, V1988_EV_DISPATCH_PAYLOAD, comm_worker);
}

// ---------------------------------------------------------------------------
// Phase 3A: Scatter transfer body for one (src, slot) bucket.
// Reads gemm2_output directly from MALL via SC0|SC1 (zero buffer_inv), locally
// merges multi-expert hits in FP32 with 2x column MLP, and writes one BF16 row
// to remote return_recv_payload via SC0|SC1 (zero buffer_wbl2).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v1988_push_bucket_fast_body(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    unsigned src,
    unsigned slot,
    unsigned nexp,
    unsigned lane) {
  const V964DispatchExt& e = env.base;
  const unsigned H = o.hidden;
  const unsigned key = src * e.capacity + slot;
  const auto* rows = reinterpret_cast<const unsigned*>(o.bucket_route_rows) +
                     static_cast<uint64_t>(key) * e.topk;
  const auto* out = reinterpret_cast<const uint16_t*>(o.gemm2_output);
  auto* remote = reinterpret_cast<uint16_t*>(
      reinterpret_cast<const uint64_t*>(o.peer_return_payload_table)[src]) +
      static_cast<uint64_t>(slot) * H;
  const WeaveEp8ABuf rdst = weave_ep8_make_abuf(remote, H * 2u);

  if (nexp == 1u) {
    const unsigned row0 = __builtin_amdgcn_readfirstlane(rows[0]);
    if (row0 == 0xffffffffu) {
      weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
      return;
    }
    const WeaveEp8ABuf rg = weave_ep8_make_abuf(out + static_cast<uint64_t>(row0) * H, H * 2u);
    unsigned col = lane * 8u;
    #pragma clang loop unroll(disable)
    for (; col + 1536u < H; col += 2048u) {
      const uint4 v0 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
      const uint4 v1 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 512u) * 2u);
      const uint4 v2 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 1024u) * 2u);
      const uint4 v3 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 1536u) * 2u);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, v0);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 512u) * 2u, v1);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 1024u) * 2u, v2);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 1536u) * 2u, v3);
    }
    for (; col + 512u < H; col += 1024u) {
      const uint4 v0 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
      const uint4 v1 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 512u) * 2u);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, v0);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 512u) * 2u, v1);
    }
    for (; col < H; col += 512u) {
      const uint4 v0 = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, v0);
    }
  } else {
    unsigned col = lane * 8u;
    #pragma clang loop unroll(disable)
    for (; col + 512u < H; col += 1024u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float sb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma clang loop unroll(disable)
      for (unsigned k = 0u; k < nexp && k < V809_MAX_TOPK; ++k) {
        const unsigned rk = __builtin_amdgcn_readfirstlane(rows[k]);
        if (rk == 0xffffffffu) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
          continue;
        }
        const WeaveEp8ABuf rg = weave_ep8_make_abuf(out + static_cast<uint64_t>(rk) * H, H * 2u);
        const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
        const uint4 vb = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, (col + 512u) * 2u);
        weave_comm_acc_bf16x8(sa, va);
        weave_comm_acc_bf16x8(sb, vb);
      }
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, weave_comm_pack_bf16x8(sa));
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, (col + 512u) * 2u, weave_comm_pack_bf16x8(sb));
    }
    for (; col < H; col += 512u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma clang loop unroll(disable)
      for (unsigned k = 0u; k < nexp && k < V809_MAX_TOPK; ++k) {
        const unsigned rk = __builtin_amdgcn_readfirstlane(rows[k]);
        if (rk == 0xffffffffu) {
          weave_comm_error(reinterpret_cast<unsigned*>(e.error), 141u);
          continue;
        }
        const WeaveEp8ABuf rg = weave_ep8_make_abuf(out + static_cast<uint64_t>(rk) * H, H * 2u);
        const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rg, col * 2u);
        weave_comm_acc_bf16x8(sa, va);
      }
      weave_comm_buf_st_u4<kWeaveScatterStoreCpol>(rdst, col * 2u, weave_comm_pack_bf16x8(sa));
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 3B: All-wave SC0|SC1 home reduction (zero buffer_inv, zero home_done).
// Caller has already confirmed all peers' chunk_done[0] == 1.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v1988_home_sum_fast(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    unsigned token,
    unsigned lane,
    unsigned col_begin,
    unsigned col_end) {
  const V964DispatchExt& e = env.base;
  const unsigned H = o.hidden;
  const auto* base_return = reinterpret_cast<const uint16_t*>(o.return_recv_payload);
  const auto* home_slots = reinterpret_cast<const unsigned*>(o.home_slots);
  auto* final_out = reinterpret_cast<uint16_t*>(o.final_output) +
                    static_cast<uint64_t>(token) * H;

  if (e.world == 8u) {
    const uint4 hs0 = *reinterpret_cast<const uint4*>(home_slots + static_cast<uint64_t>(token) * 8ull);
    const uint4 hs1 = *reinterpret_cast<const uint4*>(home_slots + static_cast<uint64_t>(token) * 8ull + 4ull);
    const unsigned slots8[8] = {
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.x)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.y)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.z)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs0.w)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.x)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.y)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.z)),
        static_cast<unsigned>(__builtin_amdgcn_readfirstlane(hs1.w))};

    unsigned active_cnt = 0u;
    unsigned only_d = 0u, only_s = 0u;
    #pragma unroll
    for (unsigned d = 0u; d < 8u; ++d) {
      if (slots8[d] != 0xffffffffu) {
        ++active_cnt;
        only_d = d;
        only_s = slots8[d];
      }
    }

    if (active_cnt == 0u) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      for (unsigned col = col_begin + lane * 8u; col < col_end; col += 512u) {
        *reinterpret_cast<uint4*>(final_out + col) = z;
      }
      return;
    }

    if (active_cnt == 1u) {
      const uint16_t* src_row = base_return + (static_cast<uint64_t>(only_d) * e.capacity + only_s) * H;
      const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
      unsigned col = col_begin + lane * 8u;
      #pragma clang loop unroll(disable)
      for (; col + 512u < col_end; col += 1024u) {
        const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
        const uint4 vb = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, (col + 512u) * 2u);
        *reinterpret_cast<uint4*>(final_out + col) = va;
        *reinterpret_cast<uint4*>(final_out + col + 512u) = vb;
      }
      for (; col < col_end; col += 512u) {
        *reinterpret_cast<uint4*>(final_out + col) =
            weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
      }
      return;
    }

    unsigned col = col_begin + lane * 8u;
    #pragma clang loop unroll(disable)
    for (; col + 512u < col_end; col += 1024u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float sb[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (unsigned d = 0u; d < 8u; ++d) {
        if (slots8[d] != 0xffffffffu) {
          const uint16_t* src_row = base_return + (static_cast<uint64_t>(d) * e.capacity + slots8[d]) * H;
          const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
          const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
          const uint4 vb = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, (col + 512u) * 2u);
          weave_comm_acc_bf16x8(sa, va);
          weave_comm_acc_bf16x8(sb, vb);
        }
      }
      *reinterpret_cast<uint4*>(final_out + col) = weave_comm_pack_bf16x8(sa);
      *reinterpret_cast<uint4*>(final_out + col + 512u) = weave_comm_pack_bf16x8(sb);
    }
    for (; col < col_end; col += 512u) {
      float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (unsigned d = 0u; d < 8u; ++d) {
        if (slots8[d] != 0xffffffffu) {
          const uint16_t* src_row = base_return + (static_cast<uint64_t>(d) * e.capacity + slots8[d]) * H;
          const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
          const uint4 va = weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u);
          weave_comm_acc_bf16x8(sa, va);
        }
      }
      *reinterpret_cast<uint4*>(final_out + col) = weave_comm_pack_bf16x8(sa);
    }
    return;
  }

  // Generic world != 8 path
  for (unsigned col = col_begin + lane * 8u; col < col_end; col += 512u) {
    float sa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned d = 0u; d < e.world; ++d) {
      const unsigned slot = home_slots[static_cast<uint64_t>(token) * e.world + d];
      if (slot != 0xffffffffu) {
        const uint16_t* src_row = base_return + (static_cast<uint64_t>(d) * e.capacity + slot) * H;
        const WeaveEp8ABuf rsrc = weave_ep8_make_abuf(src_row, H * 2u);
        weave_comm_acc_bf16x8(sa, weave_comm_buf_ld_u4<kWeaveCommCpolSc0Sc1>(rsrc, col * 2u));
      }
    }
    *reinterpret_cast<uint4*>(final_out + col) = weave_comm_pack_bf16x8(sa);
  }
}

// ---------------------------------------------------------------------------
// Phase 3: Unified link-parallel source-striped Scatter + all-wave Home Sum.
// Works for any e.world <= 16 using the two 64B cache lines of V1988PostControl.
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool v1988_epilogue_finish_4wave(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    unsigned char* arena FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const unsigned cta = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 63u;
  const unsigned worker_id = cta * 8u + (tid >> 6u);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  (void)arena;

#if defined(WEAVE_ALL_WAVE_COMBINE) && (WEAVE_ALL_WAVE_COMBINE == 0)
  if ((tid >> 6u) < 4u) return true;
#endif

  FI_BG(V1988_FI_CORE, V1988_EV_POST_PLAN_WAIT, worker_id);
  if (!weave_comm_wave_wait_eq1_agent(reinterpret_cast<const unsigned*>(o.plan_flags) + 1u,
                                      trace ? trace + 16u + cta * 16u + 14u : nullptr,
                                      reinterpret_cast<unsigned*>(e.error), 211u)) {
    FI_EG(V1988_FI_CORE, V1988_EV_POST_PLAN_WAIT, worker_id);
    return false;
  }
  FI_EG(V1988_FI_CORE, V1988_EV_POST_PLAN_WAIT, worker_id);

  const auto* rows = reinterpret_cast<const unsigned*>(e.source_bucket_rows);
  auto* control = reinterpret_cast<V1988PostControl*>(o.post_control);
  // Two pre-zeroed 64B cache lines inside the 128B V1988PostControl header (16 u32 each).
  auto* scat_cur = reinterpret_cast<unsigned*>(control);
  auto* scat_done = reinterpret_cast<unsigned*>(control) + 16u;

#if defined(V1988_DRAIN_GATED) && V1988_DRAIN_GATED
  const unsigned drain_wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
  const bool v1988_drain = (cta < V1988_SCATTER_CTAS) &&
#if (WEAVE_SCATTER_WARPS) != 0
      ((unsigned)(drain_wave) < (unsigned)(WEAVE_SCATTER_WARPS)) &&
#endif
      ((WEAVE_SCATTER_OWNER_EXPLICIT == 0) ||
       (((WEAVE_SCATTER_OWNER) == 0u) ? (drain_wave < 4u) : (drain_wave >= 4u)));
  if (v1988_drain)
#endif
  {
    const unsigned region_bytes = V809_META_HEADER + e.capacity * V809_META_STRIDE;
    const unsigned n_remote = (e.world > 1u) ? (e.world - 1u) : 0u;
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
