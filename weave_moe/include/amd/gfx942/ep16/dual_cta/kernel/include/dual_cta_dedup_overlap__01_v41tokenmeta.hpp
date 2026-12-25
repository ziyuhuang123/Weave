#include "dual_cta_safe_st.hpp"
#ifndef V44_BM128
#define V44_BM128 0
#endif
#ifndef V44_BM128_MINWORK
#define V44_BM128_MINWORK 1u
#endif
#include <hip/hip_runtime.h>
#include <stdint.h>

struct V41TokenMeta {
  uint16_t eid[12];    // ((dst & 0xfu) << 12u) | (lid & 0xfffu), or 0xffffu if unused
  uint16_t wbits[12];
};
static_assert(sizeof(V41TokenMeta) == 48, "V41TokenMeta size");

__device__ __forceinline__ unsigned v41_kdisp(unsigned nt) {
  if (nt >= 1024u) return 64u;
  if (nt >= 256u)  return 32u;
  if (nt >= 64u)   return 16u;
  const unsigned k = (nt + 3u) >> 2u;
  return k ? k : 1u;
}
__device__ __forceinline__ unsigned v41_num_mb(unsigned nt) {
  // V42 D4: M=2 instead of 4 -> expert weights are re-read from HBM 2x not 4x,
  // M-tiles stay at BM=128 instead of collapsing to BM=64, and MB0/MB1 write
  // DISJOINT halves of gemm2_output so the ping-pong wait disappears entirely.
  const unsigned k = v41_kdisp(nt);
  const unsigned nch = (nt + k - 1u) / k;
  if (nch >= 4u) return 2u;
  return 1u;
}
__device__ __forceinline__ void v41_mb_range(unsigned nt, unsigned b, unsigned M,
                                             unsigned& cb_beg, unsigned& cb_end,
                                             unsigned& t_beg, unsigned& t_end) {
  const unsigned k = v41_kdisp(nt);
  const unsigned nch = (nt + k - 1u) / k;
  cb_beg = (b * nch) / M;
  cb_end = ((b + 1u) * nch) / M;
  t_beg = cb_beg * k;
  t_end = cb_end * k;
  if (t_end > nt) t_end = nt;
}
__device__ __forceinline__ unsigned v41_mb_of_token(unsigned nt, unsigned t, unsigned M) {
  const unsigned k = v41_kdisp(nt);
  const unsigned nch = (nt + k - 1u) / k;
  const unsigned cj = t / k;
  unsigned b = (cj * M) / nch;
  if (b >= M) b = M - 1u;
  return b;
}

__device__ __forceinline__ uint64_t v42_ballot_eq(unsigned v, unsigned cmp) {
  return __builtin_amdgcn_uicmp(v, cmp, 32u); // 32 == ICMP_EQ
}

using v41_u32x4 = unsigned __attribute__((ext_vector_type(4)));
// CRITICAL CDNA3 (gfx942) SAFETY: LLVM SIInsertWaitcnts cannot see VGPR reads inside inline
// asm global_store_*! Without s_waitcnt vmcnt(0), an immediately following VALU overwriting
// the store-data VGPR corrupts lanes (lane&15) in {12..15} of wave64!
// Always pair single stores with s_waitcnt vmcnt(0), and batch 2/3/4 stores into ONE asm block!
__device__ __forceinline__ void v41_st_sys_u4(void* ptr, uint4 v) {
  v41_u32x4 r{v.x, v.y, v.z, v.w};
#if V44_SAFE_ST == 1
  (void)r; v44_st_sys_u4(ptr, v.x, v.y, v.z, v.w);
#else
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n" V44_ASM_TAIL :: "v"(ptr), "v"(r) : "memory");
#endif
}
__device__ __forceinline__ void v41_st2_sys_u4(void* p0, uint4 v0, void* p1, uint4 v1) {
  v41_u32x4 r0{v0.x, v0.y, v0.z, v0.w}, r1{v1.x, v1.y, v1.z, v1.w};
#if V44_SAFE_ST == 1
  (void)r0; (void)r1; v44_st_sys_u4(p0, v0.x, v0.y, v0.z, v0.w); v44_st_sys_u4(p1, v1.x, v1.y, v1.z, v1.w);
#else
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n"
               "global_store_dwordx4 %2, %3, off sc0 sc1\n"
               V44_ASM_TAIL
               :: "v"(p0), "v"(r0), "v"(p1), "v"(r1) : "memory");
#endif
}
__device__ __forceinline__ void v41_st3_sys_u4(void* p0, uint4 v0, void* p1, uint4 v1, void* p2, uint4 v2) {
  v41_u32x4 r0{v0.x, v0.y, v0.z, v0.w}, r1{v1.x, v1.y, v1.z, v1.w}, r2{v2.x, v2.y, v2.z, v2.w};
#if V44_SAFE_ST == 1
  (void)r0; (void)r1; (void)r2; v44_st_sys_u4(p0, v0.x, v0.y, v0.z, v0.w); v44_st_sys_u4(p1, v1.x, v1.y, v1.z, v1.w);
  v44_st_sys_u4(p2, v2.x, v2.y, v2.z, v2.w);
#else
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n"
               "global_store_dwordx4 %2, %3, off sc0 sc1\n"
               "global_store_dwordx4 %4, %5, off sc0 sc1\n"
               V44_ASM_TAIL
               :: "v"(p0), "v"(r0), "v"(p1), "v"(r1), "v"(p2), "v"(r2) : "memory");
#endif
}
__device__ __forceinline__ void v41_st4_sys_u4(void* p0, uint4 v0, void* p1, uint4 v1, void* p2, uint4 v2, void* p3, uint4 v3) {
  v41_u32x4 r0{v0.x, v0.y, v0.z, v0.w}, r1{v1.x, v1.y, v1.z, v1.w};
  v41_u32x4 r2{v2.x, v2.y, v2.z, v2.w}, r3{v3.x, v3.y, v3.z, v3.w};
#if V44_SAFE_ST == 1
  (void)r0; (void)r1; (void)r2; (void)r3; v44_st_sys_u4(p0, v0.x, v0.y, v0.z, v0.w); v44_st_sys_u4(p1, v1.x, v1.y, v1.z, v1.w);
  v44_st_sys_u4(p2, v2.x, v2.y, v2.z, v2.w); v44_st_sys_u4(p3, v3.x, v3.y, v3.z, v3.w);
#else
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n"
               "global_store_dwordx4 %2, %3, off sc0 sc1\n"
               "global_store_dwordx4 %4, %5, off sc0 sc1\n"
               "global_store_dwordx4 %6, %7, off sc0 sc1\n"
               V44_ASM_TAIL
               :: "v"(p0), "v"(r0), "v"(p1), "v"(r1), "v"(p2), "v"(r2), "v"(p3), "v"(r3) : "memory");
#endif
}
__device__ __forceinline__ void v41_st_sys_f32(void* ptr, float v) {
#if V44_SAFE_ST == 1
  v44_st_sys_f32(ptr, v);
#else
  asm volatile("global_store_dword %0, %1, off sc0 sc1\n" V44_ASM_TAIL :: "v"(ptr), "v"(v) : "memory");
#endif
}
__device__ __forceinline__ void v41_st_sys_u64(void* ptr, uint64_t v) {
#if V44_SAFE_ST == 1
  v44_st_sys_u64(ptr, v);
#else
  asm volatile("global_store_dwordx2 %0, %1, off sc0 sc1\n" V44_ASM_TAIL :: "v"(ptr), "v"(v) : "memory");
#endif
}
__device__ __forceinline__ uint4 v41_ld_sc1_u4(const void* ptr) {
  v41_u32x4 r;
  asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)\n"
               : "=&v"(r) : "v"(ptr) : "memory");
  return make_uint4(r[0], r[1], r[2], r[3]);
}
__device__ __forceinline__ void v41_ld2_sc1_u4(const void* p0, const void* p1, uint4& o0, uint4& o1) {
  v41_u32x4 r0, r1;
  asm volatile("global_load_dwordx4 %0, %2, off sc0 sc1\n"
               "global_load_dwordx4 %1, %3, off sc0 sc1\n"
               "s_waitcnt vmcnt(0)\n"
               : "=&v"(r0), "=&v"(r1) : "v"(p0), "v"(p1) : "memory");
  o0 = make_uint4(r0[0], r0[1], r0[2], r0[3]);
  o1 = make_uint4(r1[0], r1[1], r1[2], r1[3]);
}
__device__ __forceinline__ void v41_ld3_sc1_u4(const void* p0, const void* p1, const void* p2, uint4& o0, uint4& o1, uint4& o2) {
  v41_u32x4 r0, r1, r2;
  asm volatile("global_load_dwordx4 %0, %3, off sc0 sc1\n"
               "global_load_dwordx4 %1, %4, off sc0 sc1\n"
               "global_load_dwordx4 %2, %5, off sc0 sc1\n"
               "s_waitcnt vmcnt(0)\n"
               : "=&v"(r0), "=&v"(r1), "=&v"(r2) : "v"(p0), "v"(p1), "v"(p2) : "memory");
  o0 = make_uint4(r0[0], r0[1], r0[2], r0[3]);
  o1 = make_uint4(r1[0], r1[1], r1[2], r1[3]);
  o2 = make_uint4(r2[0], r2[1], r2[2], r2[3]);
}
__device__ __forceinline__ void v41_ld4_sc1_u4(const void* p0, const void* p1, const void* p2, const void* p3,
                                               uint4& o0, uint4& o1, uint4& o2, uint4& o3) {
  v41_u32x4 r0, r1, r2, r3;
  asm volatile("global_load_dwordx4 %0, %4, off sc0 sc1\n"
               "global_load_dwordx4 %1, %5, off sc0 sc1\n"
               "global_load_dwordx4 %2, %6, off sc0 sc1\n"
               "global_load_dwordx4 %3, %7, off sc0 sc1\n"
               "s_waitcnt vmcnt(0)\n"
               : "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
               : "v"(p0), "v"(p1), "v"(p2), "v"(p3) : "memory");
  o0 = make_uint4(r0[0], r0[1], r0[2], r0[3]);
  o1 = make_uint4(r1[0], r1[1], r1[2], r1[3]);
  o2 = make_uint4(r2[0], r2[1], r2[2], r2[3]);
  o3 = make_uint4(r3[0], r3[1], r3[2], r3[3]);
}
__device__ __forceinline__ float v41_ld_sc1_f32(const void* ptr) {
  float r;
  asm volatile("global_load_dword %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)\n"
               : "=&v"(r) : "v"(ptr) : "memory");
  return r;
}
__device__ __forceinline__ uint64_t v41_ld_sc1_u64(const void* ptr) {
  uint64_t r;
  asm volatile("global_load_dwordx2 %0, %1, off sc0 sc1\ns_waitcnt vmcnt(0)\n"
               : "=&v"(r) : "v"(ptr) : "memory");
  return r;
}
__device__ __forceinline__ unsigned v41_ld_agent_u32(const unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ unsigned v41_ld_sys_u32(const unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void v41_st_agent_u32(unsigned* p, unsigned v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void v41_st_sys_u32(unsigned* p, unsigned v) {
  // V42F F1: every caller already stored its data with sc0|sc1 + s_waitcnt vmcnt(0);
  // a relaxed system store (global_store sc0 sc1) needs no buffer_wbl2 sc0 sc1.
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory"); // V42G safety net
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
// ---- V42F: relaxed polling + fence-based acquire (no cache maintenance per spin) ----
__device__ __forceinline__ unsigned v42_ld_sys_rlx(const unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);   // global_load sc0 sc1
}
__device__ __forceinline__ unsigned v42_ld_agent_rlx(const unsigned* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);    // global_load sc1
}
__device__ __forceinline__ void v42_acq_sys() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); }
__device__ __forceinline__ void v42_acq_agent() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
__device__ __forceinline__ unsigned v42_ld_sys_nz_acq(const unsigned* p) {
  const unsigned v = v42_ld_sys_rlx(p);
  if (v != 0u) v42_acq_sys();
  return v;
}
__device__ __forceinline__ bool v42_ld_sys_ge_acq(const unsigned* p, unsigned target) {
  const bool ok = v42_ld_sys_rlx(p) >= target;
  if (ok) v42_acq_sys();
  return ok;
}
__device__ __forceinline__ unsigned v42_ld_agent_nz_acq(const unsigned* p) {
  const unsigned v = v42_ld_agent_rlx(p);
  if (v != 0u) v42_acq_agent();
  return v;
}


__device__ __forceinline__ uint16_t v41_pick_u16(uint4 v0, uint4 v1, uint4 v2, unsigned idx) {
  // Compile-time constant idx in 0..23 -> zero stack / scratch!
  switch (idx) {
    case 0u:  return v0.x & 0xffffu; case 1u:  return v0.x >> 16u;
    case 2u:  return v0.y & 0xffffu; case 3u:  return v0.y >> 16u;
    case 4u:  return v0.z & 0xffffu; case 5u:  return v0.z >> 16u;
    case 6u:  return v0.w & 0xffffu; case 7u:  return v0.w >> 16u;
    case 8u:  return v1.x & 0xffffu; case 9u:  return v1.x >> 16u;
    case 10u: return v1.y & 0xffffu; case 11u: return v1.y >> 16u;
    case 12u: return v1.z & 0xffffu; case 13u: return v1.z >> 16u;
    case 14u: return v1.w & 0xffffu; case 15u: return v1.w >> 16u;
    case 16u: return v2.x & 0xffffu; case 17u: return v2.x >> 16u;
    case 18u: return v2.y & 0xffffu; case 19u: return v2.y >> 16u;
    case 20u: return v2.z & 0xffffu; case 21u: return v2.z >> 16u;
    case 22u: return v2.w & 0xffffu; default:  return v2.w >> 16u;
  }
}

// ---------------------------------------------------------------------------
// 1. Local Meta Stage (CTAs 0..3, w5 = 4 waves = 256 threads -> ~1.5 us!)
//    Stages rank m's own 48B/tok V41TokenMeta into RECV_META[m] (sc0 sc1),
//    populates 9-bit home_expected[t] mask, releases RECV_PROGRESS[m].meta_ready!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v41_stage_local_meta(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x) {
  const auto& e = env.base;
  const unsigned w_id = blockIdx.x; // 0..3
  const unsigned lane = threadIdx.x & 63u;
  const unsigned gtid = w_id * 64u + lane;
  const unsigned NT = x.node_tokens;
  const unsigned m = e.rank;
  const unsigned my_node = m >> 3u;
  const bool include_self = (e.flags & 1u) != 0u;
  const bool fp16 = (e.flags & 2u) != 0u;

  const auto* ids = reinterpret_cast<const int32_t*>(e.topk_ids);
  const auto* weights = reinterpret_cast<const float*>(e.topk_weights);
  const auto* expert_map = reinterpret_cast<const uint32_t*>(e.expert_map);
  auto* home_mask = reinterpret_cast<unsigned*>(o.home_expected);

  const uint64_t MR = static_cast<uint64_t>(V809_META_HEADER) + static_cast<uint64_t>(e.capacity) * V809_META_STRIDE;
  auto* dst_region = reinterpret_cast<unsigned char*>(e.recv_meta) + static_cast<uint64_t>(m) * MR;
  auto* dst_meta = reinterpret_cast<V41TokenMeta*>(dst_region + 64u);

  if (gtid == 0u) {
    v41_st_sys_u64(dst_region, static_cast<uint64_t>(e.t_local));
  }
  for (unsigned t = gtid; t < NT; t += 256u) {
    uint32_t ep0 = 0xffffffffu, ep1 = 0xffffffffu, ep2 = 0xffffffffu;
    uint32_t ep3 = 0xffffffffu, ep4 = 0xffffffffu, ep5 = 0xffffffffu;
    uint32_t wp0 = 0u, wp1 = 0u, wp2 = 0u, wp3 = 0u, wp4 = 0u, wp5 = 0u;
    unsigned hmask = 0u;
    if (t < e.t_local) {
      #pragma unroll
      for (unsigned k = 0u; k < 12u; ++k) {
        if (k < e.topk) {
          const int exp_id = ids[static_cast<uint64_t>(t) * e.topk + k];
          if (exp_id >= 0 && static_cast<unsigned>(exp_id) < e.n_experts) {
            const unsigned mapped = expert_map[exp_id];
            const unsigned dst = mapped >> 16u;
            const unsigned lid = mapped & 0xffffu;
            if (dst < 16u && (include_self || dst != m)) {
              const uint32_t ev = ((dst & 0xfu) << 12u) | (lid & 0xfffu);
              const uint32_t wv = weave_comm_weight_bits(weights[static_cast<uint64_t>(t) * e.topk + k], fp16);
              if ((dst >> 3u) == my_node) hmask |= (1u << (dst & 7u));
              else hmask |= 256u;
              if (k == 0u)  { ep0 = (ep0 & 0xffff0000u) | ev; wp0 = (wp0 & 0xffff0000u) | wv; }
              else if (k == 1u)  { ep0 = (ep0 & 0x0000ffffu) | (ev << 16u); wp0 = (wp0 & 0x0000ffffu) | (wv << 16u); }
              else if (k == 2u)  { ep1 = (ep1 & 0xffff0000u) | ev; wp1 = (wp1 & 0xffff0000u) | wv; }
              else if (k == 3u)  { ep1 = (ep1 & 0x0000ffffu) | (ev << 16u); wp1 = (wp1 & 0x0000ffffu) | (wv << 16u); }
              else if (k == 4u)  { ep2 = (ep2 & 0xffff0000u) | ev; wp2 = (wp2 & 0xffff0000u) | wv; }
              else if (k == 5u)  { ep2 = (ep2 & 0x0000ffffu) | (ev << 16u); wp2 = (wp2 & 0x0000ffffu) | (wv << 16u); }
              else if (k == 6u)  { ep3 = (ep3 & 0xffff0000u) | ev; wp3 = (wp3 & 0xffff0000u) | wv; }
              else if (k == 7u)  { ep3 = (ep3 & 0x0000ffffu) | (ev << 16u); wp3 = (wp3 & 0x0000ffffu) | (wv << 16u); }
              else if (k == 8u)  { ep4 = (ep4 & 0xffff0000u) | ev; wp4 = (wp4 & 0xffff0000u) | wv; }
              else if (k == 9u)  { ep4 = (ep4 & 0x0000ffffu) | (ev << 16u); wp4 = (wp4 & 0x0000ffffu) | (wv << 16u); }
              else if (k == 10u) { ep5 = (ep5 & 0xffff0000u) | ev; wp5 = (wp5 & 0xffff0000u) | wv; }
              else               { ep5 = (ep5 & 0x0000ffffu) | (ev << 16u); wp5 = (wp5 & 0x0000ffffu) | (wv << 16u); }
            }
          }
        }
      }
      home_mask[t] = hmask;
    }
    auto* d4 = reinterpret_cast<uint4*>(dst_meta + t);
    v41_st3_sys_u4(d4 + 0, make_uint4(ep0, ep1, ep2, ep3),
                   d4 + 1, make_uint4(ep4, ep5, wp0, wp1),
                   d4 + 2, make_uint4(wp2, wp3, wp4, wp5));
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  if (lane == 0u) {
    // V42 D3: 48B/token meta was written with sc0|sc1 + s_waitcnt vmcnt(0).
    const unsigned done = __hip_atomic_fetch_add(pf + 250u, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (done == 4u) {
      auto* my_prog = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(e.peer_progress_table)[m]);
      v41_st_sys_u32(my_prog, V809_PROGRESS_MAGIC);
      v41_st_agent_u32(pf + 0u, 1u);
      auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
      if (trace) trace[1300u] = __builtin_amdgcn_s_memrealtime(); // t_local_meta_ready
    }
  }
  __syncwarp();
}

// ---------------------------------------------------------------------------
// 2. Local Payload Stage (CTAs 4..11, w4..w7 = 32 waves = 2048 threads -> ~6 us!)
//    Stages rank m's own x & x_scale chunk-by-chunk into RECV_PAYLOAD/SCALE[m] (sc0 sc1),
//    releasing RECV_PAYLOAD_READY[m][t0] = 1 after each chunk so RDMA fires at t~3us!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v41_stage_local_payload(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker /* 0..31 */) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned K41 = v41_kdisp(NT);
  const unsigned nch = (NT + K41 - 1u) / K41;
  const unsigned m = e.rank;
  const unsigned PB = e.payload_bytes;
  const unsigned SG = e.scale_groups;

  const auto* src_x = reinterpret_cast<const unsigned char*>(e.x);
  const auto* src_s = reinterpret_cast<const float*>(e.x_scale);
  auto* dst_x = reinterpret_cast<unsigned char*>(reinterpret_cast<const uint64_t*>(e.peer_payload_table)[m]);
  auto* dst_s = reinterpret_cast<float*>(reinterpret_cast<const uint64_t*>(e.peer_scale_table)[m]);
  auto* my_rdy = reinterpret_cast<unsigned*>(reinterpret_cast<const uint64_t*>(o.peer_payload_ready_table)[m]);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);

  for (unsigned cj = 0u; cj < nch; ++cj) {
    const unsigned t0 = cj * K41;
    const unsigned ln = (K41 < (NT - t0)) ? K41 : (NT - t0);
    for (unsigned i = worker; i < ln; i += 32u) {
      const unsigned t = t0 + i;
      if (t < e.t_local) {
        const auto* sx = src_x + static_cast<uint64_t>(t) * PB;
        auto* dx = dst_x + static_cast<uint64_t>(t) * PB;
        unsigned off = lane * 16u;
        for (; off + 3072u < PB; off += 4096u) {
          const uint4 v0 = *reinterpret_cast<const uint4*>(sx + off);
          const uint4 v1 = *reinterpret_cast<const uint4*>(sx + off + 1024u);
          const uint4 v2 = *reinterpret_cast<const uint4*>(sx + off + 2048u);
          const uint4 v3 = *reinterpret_cast<const uint4*>(sx + off + 3072u);
          v41_st4_sys_u4(dx + off, v0, dx + off + 1024u, v1, dx + off + 2048u, v2, dx + off + 3072u, v3);
        }
        for (; off + 1024u < PB; off += 2048u) {
          const uint4 v0 = *reinterpret_cast<const uint4*>(sx + off);
          const uint4 v1 = *reinterpret_cast<const uint4*>(sx + off + 1024u);
          v41_st2_sys_u4(dx + off, v0, dx + off + 1024u, v1);
        }
        for (; off < PB; off += 1024u) {
          v41_st_sys_u4(dx + off, *reinterpret_cast<const uint4*>(sx + off));
        }
        const auto* ss = src_s + static_cast<uint64_t>(t) * SG;
        auto* ds = dst_s + static_cast<uint64_t>(t) * SG;
        for (unsigned g = lane; g < SG; g += 64u) {
          v41_st_sys_f32(ds + g, ss[g]);
        }
      }
    }
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __syncwarp();
    if (lane == 0u) {
      // V42 D3: sc0|sc1 stores + s_waitcnt vmcnt(0) above already published the chunk.
      const unsigned d = __hip_atomic_fetch_add(pf + 200u + cj, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
      if (d == 32u) {
        v41_st_sys_u32(my_rdy + t0, 1u);
      }
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// 3. Intra-Node xGMI Pull (CTAs 4..11, w4..w7 = 32 waves)
//    Pulls ONLY needed tokens (local_nexp[src*NT+t] > 0) for MB b=0..M-1 from the
//    7 intra-node neighbor holders into local CACHED RECV_PAYLOAD/SCALE[src][t]!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v42_pull_wait_mb(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned b, unsigned worker) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned K41 = v41_kdisp(NT);
  const unsigned M = v41_num_mb(NT);
  const unsigned m = e.rank;
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto* peer_rdy_tbl = reinterpret_cast<const uint64_t*>(o.peer_payload_ready_table);
  const auto start = __builtin_amdgcn_s_memrealtime();

