template <class T>
__device__ __forceinline__ T* dual_cta_fresh_sptr(T* p) {
  const uint64_t u = reinterpret_cast<uint64_t>(p);
  uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)u), hi = __builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
  asm volatile("" : "+s"(lo), "+s"(hi));
  return reinterpret_cast<T*>((static_cast<uint64_t>(hi) << 32) | lo);
}
__device__ __forceinline__ void dual_cta_trace_min(unsigned long long* slot, unsigned long long v) {
  auto* p = reinterpret_cast<unsigned long long*>(slot);
  unsigned long long old = *p;
  while ((old == 0ull || v < old) && !__hip_atomic_compare_exchange_weak(
             p, &old, v, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {}
}
// Latest-wins companion for a 64-bit device timestamp.  Only lane 0 writes these
// diagnostic slots, but several hundred waves can race, so a plain store could
// regress the latest-production timestamp.
__device__ __forceinline__ void dual_cta_trace_max(unsigned long long* slot, unsigned long long v) {
  auto* p = reinterpret_cast<unsigned long long*>(slot);
  unsigned long long old = *p;
  while ((old == 0ull || v > old) && !__hip_atomic_compare_exchange_weak(
             p, &old, v, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {}
}

// ---- DUAL_CTA two-level work-order helpers ---------------------------------------------------------------
// Local queue index -> global swizzled index.  A hardware XCD owns one
// contiguous DUAL_CTA_XCD_CHUNK=20 slice of every conceptual 80-slot wave.
__device__ __forceinline__ unsigned dual_cta_xcd_slots(unsigned N, unsigned x) {
  const unsigned off = x * DUAL_CTA_XCD_CHUNK;
  if (N <= off) return 0u;
  const unsigned rem = N - off;
  return ((rem + DUAL_CTA_XCD_N * DUAL_CTA_XCD_CHUNK - 1u) / (DUAL_CTA_XCD_N * DUAL_CTA_XCD_CHUNK)) * DUAL_CTA_XCD_CHUNK;
}
__device__ __forceinline__ unsigned dual_cta_xcd_work(unsigned l, unsigned x) {
  const unsigned block = l / DUAL_CTA_XCD_CHUNK;
  return block * (DUAL_CTA_XCD_N * DUAL_CTA_XCD_CHUNK) + x * DUAL_CTA_XCD_CHUNK + (l % DUAL_CTA_XCD_CHUNK);
}
// Map one global GEMM1 slot to (descriptor, n1 block).  The descriptor ranges
// come from OFF[p]+lid..OFF[p]+lid+1 written by v46_build_pass.
__device__ __forceinline__ void dual_cta_map_g1(const unsigned* off, unsigned LE, unsigned dend,
                                           unsigned n1b, unsigned g, unsigned& mt, unsigned& n1) {
  const unsigned nn = n1b / (V55_N1G);
  unsigned lid = 0u;
  for (; lid + 1u < LE; ++lid) {
    const unsigned d0 = off[lid], d1 = off[lid + 1u];
    const unsigned wc = (d1 > d0) ? (d1 - d0) * nn : 0u;
    if (g < wc) break;
    g -= wc;
  }
  const unsigned d0 = off[lid], d1 = (lid + 1u < LE) ? off[lid + 1u] : dend;
  const unsigned mc = d1 - d0;
  const unsigned gm = (mc < DUAL_CTA_SWZ_GROUP_M) ? mc : DUAL_CTA_SWZ_GROUP_M;
  const unsigned per_group = gm * nn;
  const unsigned gi = (per_group != 0u) ? (g / per_group) : 0u;
  const unsigned rem = g - gi * per_group;
  const unsigned gb = ((gi + 1u) * DUAL_CTA_SWZ_GROUP_M < mc) ? DUAL_CTA_SWZ_GROUP_M
                                                          : (mc - gi * DUAL_CTA_SWZ_GROUP_M);
  unsigned j = (gb != 0u) ? (rem / gb) : 0u;
  const unsigned k = rem - j * gb;
  if (gi & 1u) j = (nn - 1u) - j;
  mt = d0 + gi * DUAL_CTA_SWZ_GROUP_M + k;
  n1 = j * (V55_N1G);
}
// GEMM2 "ni": expert, M tile, then every N group in increasing order.
__device__ __forceinline__ void dual_cta_map_g2(const unsigned* off, unsigned LE, unsigned dend,
                                           unsigned n2c, unsigned g, unsigned& mt, unsigned& cidx) {
  unsigned lid = 0u;
  for (; lid + 1u < LE; ++lid) {
    const unsigned d0 = off[lid], d1 = off[lid + 1u];
    const unsigned wc = (d1 > d0) ? (d1 - d0) * n2c : 0u;
    if (g < wc) break;
    g -= wc;
  }
  const unsigned d0 = off[lid], d1 = (lid + 1u < LE) ? off[lid + 1u] : dend;
  const unsigned mtl = (n2c != 0u) ? (g / n2c) : 0u;
  cidx = g - mtl * n2c;
  mt = d0 + ((mtl < d1 - d0) ? mtl : 0u);
}

__device__ __forceinline__ bool dual_cta_claim_work_xcd(unsigned* cur, unsigned bound, unsigned x,
                                                    unsigned N, unsigned& g) {
  unsigned l = __hip_atomic_load(cur, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  while (l < bound) {
    g = dual_cta_xcd_work(l, x);
    if (g >= N) {
      unsigned e = bound;
      __hip_atomic_compare_exchange_strong(cur, &l, e, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                           __HIP_MEMORY_SCOPE_AGENT);
      return false;
    }
    if (__hip_atomic_compare_exchange_strong(cur, &l, l + 1u, __ATOMIC_RELAXED, __ATOMIC_RELAXED,
                                             __HIP_MEMORY_SCOPE_AGENT)) return true;
  }
  return false;
}

// Local-expert count for the claim maps.  Production always carries it in ck_local_experts; the single-GPU
// in-situ harness leaves that envelope field 0 (its synthetic combine tail depends on it) and passes the
// count in the otherwise-unused plan slot 359 instead.  Production never writes slot 359 (host-zeroed).
#define DUAL_CTA_LE_HOST 359u
__device__ __forceinline__ unsigned dual_cta_claim_le(const WeaveDispatchExt& env, const unsigned* pf) {
  const unsigned le = env.ck.ck_local_experts;
  return le ? le : pf[DUAL_CTA_LE_HOST];
}

// ---- DUAL_CTA MEGA80 : pass-merged expert-major claim order (internal macro, no env knob) --------------
// Per-pass order streams every local expert's weight block once per pass (4 passes, ~1.6 BM64 tiles per expert
// per pass on 2.4T rank0).  When ALL passes are plan-visible and pulled, the four per-pass queues are replaced
// by ONE expert-major queue: expert lid -> GROUP_M swizzle over that expert's tiles of ALL passes -> n-block
// snake, so the ~6.6 tiles sharing one (expert, n-block) weight block are claimed back to back inside one
// 20-slot XCD chunk.  The mode is fixed ONCE per launch by a CAS on pf[DUAL_CTAM_MODE] (1 = per-pass, 2 = merged),
// so no item can be claimed from both orders.  If the passes are not all ready within DUAL_CTAM_WAIT ticks of the
// first decision, the launch permanently falls back to the per-pass order.  Completion accounting
// (stage1_tile_done, G1D/G2D per pass) is unchanged; the decision word carries the real pass q.
#ifndef DUAL_CTA_R2X_MERGE
#define DUAL_CTA_R2X_MERGE 0
#endif
#ifndef DUAL_CTA_R2X_NOPRE
#define DUAL_CTA_R2X_NOPRE 0
#endif
// Harness scheduler ablation: number of consecutive GEMM1 claims before one
// GEMM2 claim.  1 is the production alternating schedule; 255 drains GEMM1.
#ifndef DUAL_CTA_SCHED_DRAIN_G1
#define DUAL_CTA_SCHED_DRAIN_G1 0
#endif
#ifndef DUAL_CTA_SCHED_G1_RUN
#define DUAL_CTA_SCHED_G1_RUN (DUAL_CTA_SCHED_DRAIN_G1 ? 255u : 1u)
#endif
// Passes that join the merged queue.  q0 (local, plan-visible first) always stays on its per-pass cursor, so the
// head phase (prelude and the first Atrex decisions) can run q0 while the remote passes are still arriving,
// without any item being claimable from two orders.
// Two merged flavours, chosen once per launch from the GEMM1 work size (no host knob):
//   mode 2: all four passes merged.  Large launches: the prelude claims nothing, the first Atrex decisions idle
//           until every pass is pulled (head <= ~3% of the run on 2.4T), then one expert-major queue.
//   mode 3: q0 stays on its per-pass cursor (the PRE4 prelude consumes q0 while W04..W07 drain the head),
//           q1..q3 merged.  Small launches, where the head copy is a large fraction of the run.
// DUAL_CTAM_SMALL_WORK: sum_q T_q * n1_blocks * (K / 128) below which a launch is "small" (2.4T r0 ~2.2e5, 35B r0 ~1.1e4).
#ifndef DUAL_CTAM_SMALL_WORK
#define DUAL_CTAM_SMALL_WORK 100000u
#endif
#if DUAL_CTA_R2X_MERGE && !(DUAL_CTA_R2X_PRE4 || DUAL_CTA_R2X_NOPRE)
#error "DUAL_CTA_R2X_MERGE needs DUAL_CTA_R2X_PRE4 or DUAL_CTA_R2X_NOPRE (the old prelude does not take part in the mode CAS)"
#endif
// Exit the Atrex once every GEMM2 item is CLAIMED (not completed): the CTA moves straight into the combine
// tail, whose NodeReduce/Home visits already wait for row completion themselves.
#ifndef DUAL_CTA_R2X_EARLY_EXIT
#define DUAL_CTA_R2X_EARLY_EXIT 0
#endif
// Head prelude on the R2X group-0 body with a four-wave software barrier; W00..W03 keep claiming q0 GEMM1
// items until this CTA's W04..W07 have drained the remote head.
#ifndef DUAL_CTA_R2X_PRE4
#define DUAL_CTA_R2X_PRE4 0
#endif
#define DUAL_CTA_PRE4_FLAG 54784u    // LDS: number of W04..W07 waves that finished the head (reset at kernel entry)
#if DUAL_CTA_R2X_MERGE
#define DUAL_CTAM_MODE 357u          // launch-wide order mode: 0 undecided, 1 per-pass, 2 merged q0..q3, 3 merged q1..q3
#define DUAL_CTAM_T0   358u          // low 32 bits of s_memrealtime at the first decision (| 1)
#define DUAL_CTAM_G1C  360u          // [4] merged GEMM1 per-XCD cursors
#define DUAL_CTAM_G2C  364u          // [4] merged GEMM2 per-XCD cursors
#ifndef DUAL_CTAM_LDS
#define DUAL_CTAM_LDS  53248u        // LDS table: [0..64] tile prefix per expert, [65 + q*64 + lid] = (d0 << 10) | m
#endif
#ifndef DUAL_CTAM_WAIT
#define DUAL_CTAM_WAIT 30000u        // 300 us at 100 MHz
#endif
// ---- DUAL_CTA_R2X_COMPACT : cross-pass expert row compaction ------------------------------------------
// Merged mode 4 = mode 2 (all four passes merged) + compacted tiles: the rows of one local expert lid of ALL
// passes are concatenated (q0 | q1 | q2 | q3 segments, each contiguous in the stage row space) and cut into
// 64-row tiles, so an expert pays ONE partial tail tile instead of up to four (2.4T rank0: 211 -> 161 tiles).
// A compacted tile is named by c = expert tile prefix + k and travels in the decision word as DUAL_CTAC_FLAG | c;
// its stage1_tile_done / row_n_done slot is c (host-zeroed like every descriptor slot, c < sum_q T_q).  The
// GEMM body reads its rows from the LDS row table R2X_RTAB (filled per tile), no new buffer, no ABI change.
// LDS table (same 53248 base): [0..64] compacted tile prefix per expert, [65 + q*64 + lid] = (rs >> 4) << 17 | cnt.
#ifndef DUAL_CTA_R2X_COMPACT
#define DUAL_CTA_R2X_COMPACT 0
#endif
#if DUAL_CTA_R2X_COMPACT && !(DUAL_CTA_R2X_EARLY_EXIT)
#error "DUAL_CTA_R2X_COMPACT needs DUAL_CTA_R2X_EARLY_EXIT=1"
#endif
#define DUAL_CTAC_FLAG 0x10000u
__device__ __forceinline__ unsigned dual_ctam_mask(unsigned md) { return (md == 2u || md == 4u) ? 0xFu : 0xEu; }
// launch-wide size class (identical in every CTA)
__device__ __forceinline__ bool dual_ctam_small(const WeaveDispatchExt& env, const unsigned* pf) {
  const unsigned T = pf[V46_T] + pf[V46_T + 1u] + pf[V46_T + 2u] + pf[V46_T + 3u];
  const unsigned long long w = static_cast<unsigned long long>(T) * (env.ck.ck_intermediate / 128u) *
                               (env.ck.ck_hidden / 128u);
  return w < (DUAL_CTAM_SMALL_WORK);
}
// R4: explicit LDS address space -> ds_read/ds_write with a 32-bit offset.  The generic volatile pointer used
// before was lowered to flat_* accesses with a 64-bit (src_shared_base:offset) VGPR pair that the production
// stage kernel spilled to scratch (2 x 8-byte slots, 12 VGPR spills, private 20).
__device__ __forceinline__ volatile WeaveBk64LocalU32* dual_ctam_tab() {
  return reinterpret_cast<volatile WeaveBk64LocalU32*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + DUAL_CTAM_LDS));
}
// One full wave (64 lanes) builds the table; lane = local expert id.
__device__ __forceinline__ void dual_ctam_build(const unsigned* pf, unsigned LE, unsigned mask) {
  const unsigned lane = threadIdx.x & 63u;
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  v42_acq_agent();
  unsigned M = 0u;
  #pragma unroll
  for (unsigned q = 0u; q < V46_NP; ++q) {
    unsigned d0 = 0u, m = 0u;
    if ((mask >> q) & 1u) if (lane < LE) {
      d0 = pf[V46_OFF(q) + lane];
      const unsigned d1 = (lane + 1u < LE) ? pf[V46_OFF(q) + lane + 1u] : (pf[V46_BASE + q] + pf[V46_T + q]);
      m = (d1 > d0) ? (d1 - d0) : 0u;
      if (m > 1023u) m = 1023u;
    }
    tb[65u + q * 64u + lane] = (d0 << 10u) | m;
    M += m;
  }
  unsigned sc = M;
  #pragma unroll
  for (unsigned d = 1u; d < 64u; d <<= 1u) {
    const unsigned t = __shfl_up(sc, d);
    if (lane >= d) sc += t;
  }
  tb[lane + 1u] = sc;
  if (lane == 0u) { tb[0] = 0u; tb[321u] = 0u; }
}
#ifndef DUAL_CTA_R8_2WAVE
#define DUAL_CTA_R8_2WAVE 0
#endif
#if DUAL_CTA_R2X_COMPACT
__device__ __forceinline__ unsigned dual_ctac_pass_tiles(
    const WeaveMTileDesc* descs, const unsigned* pf, unsigned LE, unsigned q, unsigned lane) {
  if (lane >= LE) return 0u;
  const unsigned d0 = pf[V46_OFF(q) + lane];
  const unsigned d1 = (lane + 1u < LE) ? pf[V46_OFF(q) + lane + 1u] : (pf[V46_BASE + q] + pf[V46_T + q]);
  if (d1 <= d0) return 0u;
  const unsigned rs = descs[d0].row_start;
  const WeaveMTileDesc dl = descs[d1 - 1u];
  const unsigned cnt = (dl.row_start - rs) + dl.valid_rows;
  return (cnt + ((DUAL_CTAC_BM) - 1u)) >> (DUAL_CTAC_SH);
}
__device__ __forceinline__ void dual_ctac_build_3g(
    const WeaveDispatchExt& env, const unsigned* pf, unsigned LE, unsigned rg) {
  const unsigned lane = threadIdx.x & 63u;
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  const auto* descs = reinterpret_cast<const WeaveMTileDesc*>(env.ck.ck_a + 64u);
  const unsigned mask = (rg == 0u) ? 0x1u : ((rg == 1u) ? 0x6u : 0x8u);
  unsigned prior_sc = 0u;
  if (rg >= 1u) prior_sc += dual_ctac_pass_tiles(descs, pf, LE, 0u, lane);
  if (rg == 1u) prior_sc += dual_ctac_pass_tiles(descs, pf, LE, 3u, lane);
  const unsigned slot_base = (rg == 0u) ? 0u : v46_wave_sum(prior_sc);
  unsigned n = 0u, bad = 0u;
  #pragma unroll
  for (unsigned q = 0u; q < V46_NP; ++q) {
    unsigned pk = 0u;
    if (((mask >> q) & 1u) && lane < LE) {
      const unsigned d0 = pf[V46_OFF(q) + lane];
      const unsigned d1 = (lane + 1u < LE) ? pf[V46_OFF(q) + lane + 1u] : (pf[V46_BASE + q] + pf[V46_T + q]);
      if (d1 > d0) {
        const unsigned rs = descs[d0].row_start;
        const WeaveMTileDesc dl = descs[d1 - 1u];
        const unsigned cnt = (dl.row_start - rs) + dl.valid_rows;
        if ((rs & 15u) != 0u || (rs >> 4u) >= (1u << 15u) || cnt >= (1u << 17u)) bad = 1u;
        pk = ((rs >> 4u) << 17u) | (cnt & 0x1ffffu);
        n += cnt;
      }
    }
    tb[65u + q * 64u + lane] = pk;
  }
  if (bad) v983_error(reinterpret_cast<unsigned*>(env.base.error), 976u);
  unsigned sc = (n + ((DUAL_CTAC_BM) - 1u)) >> (DUAL_CTAC_SH);
  #pragma unroll
  for (unsigned d = 1u; d < 64u; d <<= 1u) {
    const unsigned t = __shfl_up(sc, d);
    if (lane >= d) sc += t;
  }
  tb[lane + 1u] = sc;
  if (lane == 0u) { tb[0] = 0u; tb[321u] = slot_base; }
}
// One full wave builds the compacted table; lane = local expert id.  Per-pass segment = [rs, rs + cnt) with
// rs = row_start of the expert's first descriptor of that pass and cnt = (last.row_start - rs) + last.valid_rows
// (every non-last descriptor of an expert is full, so its rows are contiguous).
__device__ __forceinline__ void dual_ctac_build(const WeaveDispatchExt& env, const unsigned* pf, unsigned LE) {
  const unsigned lane = threadIdx.x & 63u;
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  const auto* descs = reinterpret_cast<const WeaveMTileDesc*>(env.ck.ck_a + 64u);
  v42_acq_agent();
  unsigned n = 0u, bad = 0u;
  #pragma unroll
  for (unsigned q = 0u; q < V46_NP; ++q) {
    unsigned pk = 0u;
    if (lane < LE) {
      const unsigned d0 = pf[V46_OFF(q) + lane];
      const unsigned d1 = (lane + 1u < LE) ? pf[V46_OFF(q) + lane + 1u] : (pf[V46_BASE + q] + pf[V46_T + q]);
      if (d1 > d0) {
        const unsigned rs = descs[d0].row_start;
        const WeaveMTileDesc dl = descs[d1 - 1u];
        const unsigned cnt = (dl.row_start - rs) + dl.valid_rows;
        if ((rs & 15u) != 0u || (rs >> 4u) >= (1u << 15u) || cnt >= (1u << 17u)) bad = 1u;
        pk = ((rs >> 4u) << 17u) | (cnt & 0x1ffffu);
        n += cnt;
      }
    }
    tb[65u + q * 64u + lane] = pk;
  }
  if (bad) v983_error(reinterpret_cast<unsigned*>(env.base.error), 976u);
  unsigned sc = (n + ((DUAL_CTAC_BM) - 1u)) >> (DUAL_CTAC_SH);
  #pragma unroll
  for (unsigned d = 1u; d < 64u; d <<= 1u) {
    const unsigned t = __shfl_up(sc, d);
    if (lane >= d) sc += t;
  }
  tb[lane + 1u] = sc;
  if (lane == 0u) { tb[0] = 0u; tb[321u] = 0u; }
}
// compacted slot g -> (compacted tile c, n-block group j): expert -> GROUP_M swizzle over its tiles -> n snake
__device__ __forceinline__ void dual_ctac_map(unsigned LE, unsigned nn, unsigned g, unsigned& c, unsigned& j) {
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  unsigned lo = 0u, hi = LE;
  while (hi - lo > 1u) {
    const unsigned mid = (lo + hi) >> 1u;
    if (tb[mid] * nn <= g) lo = mid; else hi = mid;
  }
  const unsigned lid = lo;
  const unsigned M = tb[lid + 1u] - tb[lid];
  g -= tb[lid] * nn;
  const unsigned gm = (M < DUAL_CTA_SWZ_GROUP_M) ? M : DUAL_CTA_SWZ_GROUP_M;
  const unsigned per_group = gm * nn;
  const unsigned gi = (per_group != 0u) ? (g / per_group) : 0u;
  const unsigned rem = g - gi * per_group;
  const unsigned gb = ((gi + 1u) * DUAL_CTA_SWZ_GROUP_M < M) ? DUAL_CTA_SWZ_GROUP_M : (M - gi * DUAL_CTA_SWZ_GROUP_M);
  j = (gb != 0u) ? (rem / gb) : 0u;
  const unsigned k = gi * DUAL_CTA_SWZ_GROUP_M + (rem - j * gb);
  if ((gi + lid) & 1u) j = (nn - 1u) - j;
  c = tb[lid] + k;
}
#endif
// merged slot g -> (pass q, descriptor mt, n-block group j)
__device__ __forceinline__ void dual_ctam_map(unsigned LE, unsigned nn, unsigned g, unsigned& q, unsigned& mt,
                                         unsigned& j, unsigned mask) {
  volatile WeaveBk64LocalU32* tb = dual_ctam_tab();
  unsigned lo = 0u, hi = LE;
  while (hi - lo > 1u) {
    const unsigned mid = (lo + hi) >> 1u;
    if (tb[mid] * nn <= g) lo = mid; else hi = mid;
  }
  const unsigned lid = lo;
  const unsigned M = tb[lid + 1u] - tb[lid];
  g -= tb[lid] * nn;
  const unsigned gm = (M < DUAL_CTA_SWZ_GROUP_M) ? M : DUAL_CTA_SWZ_GROUP_M;
  const unsigned per_group = gm * nn;
  const unsigned gi = (per_group != 0u) ? (g / per_group) : 0u;
  const unsigned rem = g - gi * per_group;
  const unsigned gb = ((gi + 1u) * DUAL_CTA_SWZ_GROUP_M < M) ? DUAL_CTA_SWZ_GROUP_M : (M - gi * DUAL_CTA_SWZ_GROUP_M);
  j = (gb != 0u) ? (rem / gb) : 0u;
  unsigned k = gi * DUAL_CTA_SWZ_GROUP_M + (rem - j * gb);
  if ((gi + lid) & 1u) j = (nn - 1u) - j;
  q = 0u; mt = 0u;
  #pragma unroll
  for (unsigned qq = 0u; qq < V46_NP; ++qq) {
    if (!((mask >> qq) & 1u)) continue;
    const unsigned pk = tb[65u + qq * 64u + lid];
    const unsigned m = pk & 1023u;
    if (k < m) { q = qq; mt = (pk >> 10u) + k; break; }
    k -= m;
  }
}
#endif  // DUAL_CTA_R2X_MERGE
// every GEMM2 item of a claim sequence with per-XCD cursors cur[0..3] over N slots has been claimed
__device__ __forceinline__ bool dual_cta_xcd_all_claimed(const unsigned* cur, unsigned N) {
  #pragma unroll
  for (unsigned xx = 0u; xx < DUAL_CTA_XCD_N; ++xx) {
    const unsigned l = __hip_atomic_load(cur + xx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (l < dual_cta_xcd_slots(N, xx) && dual_cta_xcd_work(l, xx) < N) return false;
  }
  return true;
}

__device__ __forceinline__ unsigned v46_decide(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, unsigned& seen, unsigned n1b_in, unsigned n2c_in,
    unsigned v54_x = 0u) {
  unsigned n1b = __builtin_amdgcn_readfirstlane(n1b_in), n2c = __builtin_amdgcn_readfirstlane(n2c_in);
  asm volatile("" : "+s"(n1b), "+s"(n2c));  // re-defined per decision -> no hoisted reciprocal
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const unsigned* s1d = reinterpret_cast<const unsigned*>(o.stage1_tile_done);
  auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
  if (ep16_load_relaxed((unsigned*)env.base.error)) return V46_W_ERR;
  // HEAD FAST PATH: q0 becomes runnable as soon as its own descriptors, padding and id scatter are
  // published (V46_Q0_RDY), without waiting for q3 or the full local plan.
  if ((seen & 0x100u) == 0u) {
    if (v42_ld_agent_rlx(pf + V46_Q0_RDY) != 0u) {
      v42_acq_agent();
      seen |= 0x100u;
      if (trace) trace[1384u] = __builtin_amdgcn_s_memrealtime();
    }
  }
  if ((seen & 1u) == 0u) {
    if (v42_ld_agent_rlx(pf + V46_LOCAL_RDY) != 0u) { v42_acq_agent(); seen |= 1u; }
  }
  const bool local_full = (seen & 1u) != 0u;
  const bool q0_ready = (seen & 0x100u) != 0u;
  if (!local_full && !q0_ready) return V46_WORD(V46_ACT_IDLE, 0u, 0u, 0u);
  if ((seen & 2u) == 0u && v42_ld_agent_rlx(pf + V46_P1_PLAN) != 0u) { v42_acq_agent(); seen |= 2u; }
  #pragma unroll
  for (unsigned q = 0u; q < V46_NP; ++q)
    if ((seen & (4u << q)) == 0u && v42_ld_agent_rlx(pf + V46_PULL_RDY + q) != 0u) { v42_acq_agent(); seen |= 4u << q; }
  const bool remote_g1_first = ((seen & 2u) != 0u) && v46_g1_q0_started(pf);
