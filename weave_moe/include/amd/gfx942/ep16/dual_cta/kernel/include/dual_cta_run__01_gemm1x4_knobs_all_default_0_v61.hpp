// GEMM1X4 knobs (all default 0 = V61 code)
#ifndef GEMM1X4_G2_SWZ
#define GEMM1X4_G2_SWZ 0
#endif
// DUAL_CTA Iron Rule 4: two-level cache schedule inside the megakernel.  This is an
// architectural internal constant (not a public WEAVE_* knob).
//   GEMM1: expert-local GROUP_SIZE_M=8 2D snake over (M tile, N group)
//   GEMM2: expert -> M tile -> all N groups (N-inner)
// Both flatten into four queues, each owning 20 contiguous slots of every
// 80-slot schedule block.  A CTA drains its physical XCD queue first and then
// steals from the other XCD queues, so one short XCD tail cannot idle the GPU.
#ifndef DUAL_CTA_TWO_LEVEL
#define DUAL_CTA_TWO_LEVEL 1
#endif
#define DUAL_CTA_XCD_N 4u
#ifndef DUAL_CTA_XCD_CHUNK
#define DUAL_CTA_XCD_CHUNK 20u
#endif
#ifndef DUAL_CTA_SWZ_GROUP_M
#define DUAL_CTA_SWZ_GROUP_M 8u
#endif
#define GEMM1X4_G2CX 432u   // [4 passes][4 xcc] per-XCC GEMM2 claim cursors (pf 432..447, free unless V54_XCD_PART)
#define DUAL_CTAM_G2D 381u   // compact: completed M tiles (one publication per M tile)
#define DUAL_CTAM_G2T 382u   // compact: target completed M tiles (host-staged plan size)
#if GEMM1X4_G2_SWZ && (V54_XCD_PART || !V55_COALESCE_SCHED || !V55_NOSPEC_G2)
#error "GEMM1X4_G2_SWZ needs the C68 scheduler (V55_COALESCE_SCHED, V55_NOSPEC_G2, no V54_XCD_PART)"
#endif
#ifndef GEMM1X4_NT0
#define GEMM1X4_NT0 0
#endif
#if GEMM1X4_NT0
// c in [0, T*cnt) -> tile mtl (return) and column group j, blocked M-inner order with block size GEMM1X4_NT0
__device__ __forceinline__ unsigned gemm1x4_nt0_map(unsigned c, unsigned cnt, unsigned T, unsigned& j) {
  const unsigned per = (GEMM1X4_NT0) * cnt;
  const unsigned blk = c / per;
  const unsigned r = c - blk * per;
  const unsigned rem = T - blk * (GEMM1X4_NT0);
  const unsigned gb = (rem < (GEMM1X4_NT0)) ? rem : (GEMM1X4_NT0);
  j = r / gb;
  return blk * (GEMM1X4_NT0) + (r - j * gb);
}
#endif
#ifndef GEMM1X4_G1_STEAL
#define GEMM1X4_G1_STEAL 0
#endif
#ifndef GEMM1X4_G1_BODY
#define GEMM1X4_G1_BODY 0
#endif
#ifndef GEMM1X4_G1_BM32
#define GEMM1X4_G1_BM32 0
#endif
#ifndef GEMM1X4_DYN_BM
#define GEMM1X4_DYN_BM (WEAVE_ADAPT_BM)
#endif
// Stage-2 runtime body selection is needed whenever the fixed BM2 is not 64 or adapt is on.
#define DUAL_CTA_G2_DYN_SELECT ((WEAVE_ADAPT_BM) || ((WEAVE_BLOCK_M_L2) != 64))
#ifndef GEMM1X4_G1_SMALL
#define GEMM1X4_G1_SMALL 1
#endif

// ---- official WEAVE_PRECISION_MODE / WEAVE_REG_BALANCE: body schedule selection ----------------------
// 0 keeps the GEMM1X4 delivered schedule.  1 selects the lean kD3 / single-B-set stage-1 schedule.  2 forces
// the generic BK64 body for both stages (lowest register pressure, no BN512/BK128 fast body).
#if (WEAVE_PRECISION_MODE) == 2
  #undef GEMM1X4_G2_BN256
  #define GEMM1X4_G2_BN256 0
  #undef GEMM1X4_G2_BN512
  #define GEMM1X4_G2_BN512 0
  #undef GEMM1X4_G2_BN384
  #define GEMM1X4_G2_BN384 0
  #undef GEMM1X4_G1_BODY
  #define GEMM1X4_G1_BODY 0
  #undef V61_G1_1X4
  #define V61_G1_1X4 0
#elif (WEAVE_REG_BALANCE) == 2
  #undef GEMM1X4_G2_BN256
  #define GEMM1X4_G2_BN256 2
  #undef GEMM1X4_G1_BODY
  #define GEMM1X4_G1_BODY 1
#elif (WEAVE_REG_BALANCE) == 1 || (WEAVE_PRECISION_MODE) == 1
  #undef GEMM1X4_G2_BN256
  #define GEMM1X4_G2_BN256 3
  #undef GEMM1X4_G1_BODY
  #define GEMM1X4_G1_BODY 1
#endif
#ifndef GEMM1X4_G2_BN256
#define GEMM1X4_G2_BN256 0
#endif
#ifndef GEMM1X4_BN256_BM32
#define GEMM1X4_BN256_BM32 0
#endif
#ifndef GEMM1X4_G2_BN512
#define GEMM1X4_G2_BN512 0
#endif
#ifndef GEMM1X4_BN512_BM32
#define GEMM1X4_BN512_BM32 0
#endif
#ifndef GEMM1X4_BN512_BM64
#define GEMM1X4_BN512_BM64 0
#endif
#ifndef GEMM1X4_G2_BN384
#define GEMM1X4_G2_BN384 0
#endif
#ifndef GEMM1X4_BN384_BM32
#define GEMM1X4_BN384_BM32 0
#endif
#ifndef GEMM1X4_BN384_BM64
#define GEMM1X4_BN384_BM64 0
#endif
#ifndef GEMM1X4_G1_BM48
#define GEMM1X4_G1_BM48 0
#endif
#ifndef GEMM1X4_BN512_BM16
#define GEMM1X4_BN512_BM16 0
#endif
#ifndef GEMM1X4_BN512_BM48
#define GEMM1X4_BN512_BM48 0
#endif
#ifndef GEMM1X4_BM48
#define GEMM1X4_BM48 0
#endif
#if GEMM1X4_DYN_BM && !GEMM1X4_G2_BN256
#error "GEMM1X4_DYN_BM needs GEMM1X4_G2_BN256 (BM=16 GEMM2 tiles only exist as the bn256 body)"
#endif
// Forward declaration: GEMM2 readiness tests every implicit stage-1 sub-tile.
__device__ __forceinline__ bool v46_s1_ready(const unsigned* s1d, unsigned mt, unsigned n1b);

// V61: GEMM body selection for the BM=64 descriptors (both default 0 = V58 2x2 bodies)
#ifndef V61_G1_1X4
#define V61_G1_1X4 0
#endif
#ifndef V61_G2_1X4
#define V61_G2_1X4 0
#endif
// SP part 2 (included at the end of dual_cta_scheduler.hpp inside #if V46_SP):
//   v46_pull_pass, v46_gemm1_item / v46_gemm2_item, Atrex loop, 4-pass streaming scatter, combine loop, v46_main.

// -------------------------------------------------------------------------------------------------------------
// DUAL_CTA Iron Rule 1: all eight compute waves participate in one bounded remote-head pull.
//
// Each compute wave receives a dense worker id 0..4*ncg-1 (two four-wave groups per pure-compute CTA),
// so W00..W07 of every CTA issue this helper and every wave owns a disjoint subset of one-token jobs.
// The bound is exactly WEAVE_V_HEAD percent of the remote pass, clamped to the q1 split.  This helper
// deliberately bypasses the q1 histogram: it copies the initial remote payload so q1 GEMM1 can consume
// it immediately, while the q1 tail remains the pull pool's job.  The q1 full-pass copy starts at this
// same bound, so no token is copied twice by the head protocol.
// -------------------------------------------------------------------------------------------------------------
#ifndef DUAL_CTA_XSHADOW
#define DUAL_CTA_XSHADOW 1
#endif
__device__ __forceinline__ unsigned char* dual_cta_xshadow_pay(const WeaveDispatchExt& env) {
  const unsigned lo = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(env.ck.ck_a_scale)));
  const unsigned hi = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(env.ck.ck_a_scale >> 32u)));
  const uint64_t base = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
  const uint64_t rr = static_cast<uint64_t>(__builtin_amdgcn_readfirstlane(env.ck.ck_route_rows));
  return reinterpret_cast<unsigned char*>(base + (((rr + 64ull) * 4ull + 4095ull) & ~4095ull));
}
__device__ __forceinline__ float* dual_cta_xshadow_scl(const WeaveDispatchExt& env) {
  const uint64_t cap = static_cast<uint64_t>(__builtin_amdgcn_readfirstlane(env.base.capacity));
  const uint64_t pb = static_cast<uint64_t>(__builtin_amdgcn_readfirstlane(env.base.payload_bytes));
  return reinterpret_cast<float*>(dual_cta_xshadow_pay(env) + (((16ull * cap + 16ull) * pb + 4095ull) & ~4095ull));
}
#ifndef DUAL_CTA_R6_HEAD_MLP
#define DUAL_CTA_R6_HEAD_MLP 0
#endif
#ifndef DUAL_CTA_R6_HEAD_ACQ
#define DUAL_CTA_R6_HEAD_ACQ 0
#endif
__device__ __forceinline__ void dual_cta_remote_head_copy(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned job0, unsigned stride, unsigned byte_limit FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  const unsigned NT = x.node_tokens;
  const unsigned tsh_raw = v46_tsplit_pct(NT, (WEAVE_V_HEAD));
  const unsigned tsh = (tsh_raw < v46_tsr(NT)) ? tsh_raw : v46_tsr(NT);
  if (tsh != 0u && stride != 0u) {
    const unsigned m = e.rank, partner = m ^ 8u;
    const unsigned node = (m >> 3u) ^ 1u;
    const unsigned skip = m & 7u;
    const unsigned K41 = v41_kdisp(NT);
    const unsigned PB = e.payload_bytes, SG = e.scale_groups;
    const unsigned maxb = (byte_limit < PB) ? byte_limit : PB;
    const unsigned nb = 7u * tsh;
    const auto* peer_rdy_tbl = reinterpret_cast<const uint64_t*>(o.peer_payload_ready_table);
    const auto* peer_pay_tbl = reinterpret_cast<const uint64_t*>(e.peer_payload_table);
    const auto* peer_scl_tbl = reinterpret_cast<const uint64_t*>(e.peer_scale_table);
    auto* local_pay_base = reinterpret_cast<unsigned char*>(peer_pay_tbl[m]) -
                           static_cast<uint64_t>(m) * e.capacity * PB;
    auto* local_scl_base = reinterpret_cast<float*>(peer_scl_tbl[m]) -
                           static_cast<uint64_t>(m) * e.capacity * SG;
    const uint32_t pay_rng = e.capacity * PB, scl_rng = e.capacity * SG * 4u;
    const auto start = __builtin_amdgcn_s_memrealtime();
#if DUAL_CTA_R6_HEAD_ACQ
    {
      bool bad = false;
      for (unsigned jb = job0; jb < nb && !bad; jb += 64u * stride) {
        const unsigned myjob = jb + lane * stride;
        const unsigned* fp = nullptr;
        if (myjob < nb) {
          const unsigned r = myjob / tsh, t = myjob - r * tsh;
          const unsigned src = node * 8u + r + ((r >= skip) ? 1u : 0u);
          fp = reinterpret_cast<const unsigned*>(peer_rdy_tbl[src]) + (t / K41) * K41;
        }
        unsigned sp = 0u;
        for (;;) {
          const bool ok = (fp == nullptr) || (v42_ld_sys_rlx(fp) >= 1u);
          if (__ballot(ok ? 0 : 1) == 0ull) break;
          if ((sp & 63u) == 0u && (ep16_load_relaxed((unsigned*)e.error) ||
              (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks))) {
            if (lane == 0u) v983_error((unsigned*)e.error, 969u);
            bad = true; break;
          }
          ++sp;
          __builtin_amdgcn_s_sleep(1);
        }
      }
#if (DUAL_CTA_R6_HEAD_ACQ) != 2   // 2 = ablation only: no acquire at all
      v42_acq_sys();
#endif
    }
#endif
#if DUAL_CTA_R6_HEAD_MLP
    static_assert(DUAL_CTA_R6_HEAD_ACQ, "DUAL_CTA_R6_HEAD_MLP needs DUAL_CTA_R6_HEAD_ACQ");
    for (unsigned jb = job0; jb < nb; jb += 4u * stride) {
      if (ep16_load_relaxed((unsigned*)e.error)) break;
      WeaveI32x4 v[4][8];
      unsigned srcs[4], ts[4];
      #pragma unroll
      for (unsigned q = 0u; q < 4u; ++q) {
        const unsigned job = jb + q * stride;
        const bool live = job < nb;
        const unsigned r = live ? job / tsh : 0u;
        const unsigned t = live ? job - r * tsh : 0u;
        const unsigned src = __builtin_amdgcn_readfirstlane(node * 8u + r + ((r >= skip) ? 1u : 0u));
        srcs[q] = src; ts[q] = t;
        const WeaveI32x4 rsx = weave_make_buf_rsrc(reinterpret_cast<const void*>(peer_pay_tbl[src]), pay_rng);
        #pragma unroll
        for (unsigned k = 0u; k < 8u; ++k) {
          const unsigned off = k * 1024u + lane * 16u;
          const int32_t o = (live && off < maxb) ? static_cast<int32_t>(t * PB + off) : static_cast<int32_t>(V45_OOB);
          v[q][k] = weave_raw_buf_load_i32x4(rsx, o, 0, V44_SC1);
        }
      }
      #pragma unroll
      for (unsigned q = 0u; q < 4u; ++q) {
        const unsigned job = jb + q * stride;
        const bool live = job < nb;
        const unsigned src = srcs[q], t = ts[q];
        const WeaveI32x4 rdx = weave_make_buf_rsrc(local_pay_base + static_cast<uint64_t>(src) * e.capacity * PB, pay_rng);
        #pragma unroll
        for (unsigned k = 0u; k < 8u; ++k) {
          const unsigned off = k * 1024u + lane * 16u;
          const int32_t o = (live && off < maxb) ? static_cast<int32_t>(t * PB + off) : static_cast<int32_t>(V45_OOB);
          v45_raw_buf_store_i32x4(v[q][k], rdx, o, 0, (DUAL_CTA_E3_QUIET_HT) ? 16 : 0);
        }
        if (live && byte_limit >= PB) {
          const WeaveI32x4 rss = weave_make_buf_rsrc(reinterpret_cast<const void*>(peer_scl_tbl[src]), scl_rng);
          const WeaveI32x4 rds = weave_make_buf_rsrc(local_scl_base + static_cast<uint64_t>(src) * e.capacity * SG, scl_rng);
          for (unsigned g = lane; g < SG; g += 64u) {
            const int32_t off = static_cast<int32_t>((t * SG + g) * 4u);
            const float sf = weave_raw_buf_load_f32(rss, off, 0, V44_SC1);
            v45f_buf_store_f32(sf, rds, off, 0, (DUAL_CTA_E3_QUIET_HT) ? 16 : 0);
          }
        }
      }
    }
#else
    for (unsigned job = job0; job < nb; job += stride) {
      const unsigned r = job / tsh;
      const unsigned t = job - r * tsh;
      const unsigned src = __builtin_amdgcn_readfirstlane(node * 8u + r + ((r >= skip) ? 1u : 0u));
#if !DUAL_CTA_R6_HEAD_ACQ
      if (lane == 0u) {
        const auto* rdy_p = reinterpret_cast<const unsigned*>(peer_rdy_tbl[src]) + (t / K41) * K41;
        v45_spin_rdy(rdy_p, env, x, start, 969u);
      }
#endif
      __syncwarp();
      if (ep16_load_relaxed((unsigned*)e.error)) break;
      const WeaveI32x4 rsx = weave_make_buf_rsrc(reinterpret_cast<const void*>(peer_pay_tbl[src]), pay_rng);
      const WeaveI32x4 rdx = weave_make_buf_rsrc(local_pay_base + static_cast<uint64_t>(src) * e.capacity * PB, pay_rng);
      int32_t vo[8];
      #pragma unroll
      for (unsigned k = 0u; k < 8u; ++k) {
        const unsigned off = k * 1024u + lane * 16u;
        vo[k] = (off < maxb) ? static_cast<int32_t>(t * PB + off) : static_cast<int32_t>(V45_OOB);
      }
      WeaveI32x4 v[8];
      #pragma unroll
      for (unsigned k = 0u; k < 8u; ++k) v[k] = weave_raw_buf_load_i32x4(rsx, vo[k], 0, V44_SC1);
      #pragma unroll
      for (unsigned k = 0u; k < 8u; ++k) v45_raw_buf_store_i32x4(v[k], rdx, vo[k], 0, 0);
      if (byte_limit >= PB) {
        const WeaveI32x4 rss = weave_make_buf_rsrc(reinterpret_cast<const void*>(peer_scl_tbl[src]), scl_rng);
        const WeaveI32x4 rds = weave_make_buf_rsrc(local_scl_base + static_cast<uint64_t>(src) * e.capacity * SG, scl_rng);
        for (unsigned g = lane; g < SG; g += 64u) {
          const int32_t off = static_cast<int32_t>((t * SG + g) * 4u);
          const float sf = weave_raw_buf_load_f32(rss, off, 0, V44_SC1);
          v45f_buf_store_f32(sf, rds, off, 0, 0);
        }
      }
    }
#endif  // DUAL_CTA_R6_HEAD_MLP
  }
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
  __syncwarp();
}

// Publish exactly one head completion per compute worker.  Group 0 does its
// accounting immediately after its voluntary first job; group 1 does it after
// draining the remaining head jobs.  The last contributor alone releases q1.
#ifndef DUAL_CTA_R6_HEAD_PUB
#define DUAL_CTA_R6_HEAD_PUB 0
#endif
__device__ __forceinline__ void dual_cta_remote_head_publish_n(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned nworkers, unsigned n FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  if (ep16_load_relaxed((unsigned*)e.error) == 0u && lane == 0u) {
    auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
#if DUAL_CTA_E3_QUIET_HT
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    const unsigned d = __hip_atomic_fetch_add(pf + DUAL_CTA_HEAD_RCNT, n, __ATOMIC_RELAXED,
                                               __HIP_MEMORY_SCOPE_AGENT) + n;
#else
    __threadfence();
    const unsigned d = __hip_atomic_fetch_add(pf + DUAL_CTA_HEAD_RCNT, n, __ATOMIC_ACQ_REL,
                                               __HIP_MEMORY_SCOPE_AGENT) + n;
#endif
    if (d == nworkers) {
      v41_st_agent_u32(pf + DUAL_CTA_HEAD_READY, 1u);
      if (v42_ld_agent_rlx(pf + V46_PULL_CNT + 1u) >= (V46_NPULL)) {
        v41_st_agent_u32(pf + V46_PULL_RDY + 1u, 1u);
        auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
        if (trace) trace[1305u] = __builtin_amdgcn_s_memrealtime();
      }
    }
  }
  __syncwarp();
}
__device__ __forceinline__ void dual_cta_remote_head_publish(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned nworkers FI_CTX_PARAM) {
  const auto& e = env.base;
  const unsigned lane = threadIdx.x & 63u;
  if (ep16_load_relaxed((unsigned*)e.error) == 0u && lane == 0u) {
    auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
    __threadfence();
    const unsigned d = __hip_atomic_fetch_add(pf + DUAL_CTA_HEAD_RCNT, 1u, __ATOMIC_ACQ_REL,
                                               __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d == nworkers) {
      v41_st_agent_u32(pf + DUAL_CTA_HEAD_READY, 1u);
      if (v42_ld_agent_rlx(pf + V46_PULL_CNT + 1u) >= (V46_NPULL)) {
        v41_st_agent_u32(pf + V46_PULL_RDY + 1u, 1u);
        auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
        if (trace) trace[1305u] = __builtin_amdgcn_s_memrealtime();
      }
    }
  }
  __syncwarp();
}

// Iron Rule 1, first half: all eight waves issue the bounded remote pull at
// kernel entry.  Each wave copies the first 256 B of a disjoint head token; this
// is a genuine prefix pull, but it is short enough that W00..W03 can account it
// and immediately enter the q0 GEMM1 prelude.  W04..W07 later complete every
// token, including the prefix bytes already fetched, before publishing
// DUAL_CTA_HEAD_READY.  The 256 B touch keeps all eight waves active at t=0 without
// serialising the local-head GEMM behind a full 2 KiB remote copy.
__device__ __forceinline__ void dual_cta_remote_head_begin(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker, unsigned nworkers, bool account_here FI_CTX_PARAM) {
  FI_BG(V1988_FI_CORE, 46u, worker);
  dual_cta_remote_head_copy(env, o, x, worker, nworkers, 256u FI_CTX_ARG);
  if (account_here) dual_cta_remote_head_publish(env, o, nworkers FI_CTX_ARG);
  FI_EG(V1988_FI_CORE, 46u, worker);
}

// Iron Rule 1, second half: W04..W07 complete all 7*tsh head tokens.  The dense
// second-half worker id starts at zero so this pass covers token jobs 0..895,
// not only the suffix left over from the all-wave prefix pass.
__device__ __forceinline__ void dual_cta_remote_head_finish(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned worker, unsigned second_worker, unsigned nworkers, unsigned nsecond FI_CTX_PARAM) {
  FI_BG(V1988_FI_CORE, 46u, worker);
  dual_cta_remote_head_copy(env, o, x, second_worker, nsecond, env.base.payload_bytes FI_CTX_ARG);
  dual_cta_remote_head_publish(env, o, nworkers FI_CTX_ARG);
  FI_EG(V1988_FI_CORE, 46u, worker);
}

// -------------------------------------------------------------------------------------------------------------
// v46_pull_pass: intra-node xGMI pull of pass p (wave-level; v45_pull_copy_mb V45_PULL=2 body, 7 sources).
//   p=0/3 : the 7 local-node sources != m,  t in [tb,te), gate LBUILD
//   p=1/2 : the 7 remote-node sources != partner (staged at their local intermediaries), t in [tb,te), gate
//           P1_BUILD; the partner's chunks of [tb,te) arrive by RDMA directly into this rank's arena and are
//           only waited for.
