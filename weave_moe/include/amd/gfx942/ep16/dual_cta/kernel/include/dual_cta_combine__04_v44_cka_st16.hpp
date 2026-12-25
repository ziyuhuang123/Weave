
// ---------------------------------------------------------------------------------------------
// per-MB gather of A into the cached row-sorted shadow (all compute groups).
// One release (L2 writeback) + one agent acquire (buffer_inv sc1) per group per MB.
// ---------------------------------------------------------------------------------------------
#include "dual_cta_cka.hpp"
#if V44_CKA
__device__ __forceinline__ void v44_cka_st16(void* p, WeaveI32x4 v) {
  auto* q = (__attribute__((address_space(1))) uint64_t*)(p);
  __hip_atomic_store(q, static_cast<uint64_t>(static_cast<uint32_t>(v[0])) | (static_cast<uint64_t>(static_cast<uint32_t>(v[1])) << 32u),
                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  __hip_atomic_store(q + 1, static_cast<uint64_t>(static_cast<uint32_t>(v[2])) | (static_cast<uint64_t>(static_cast<uint32_t>(v[3])) << 32u),
                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void v44_cka_st4(void* p, unsigned v) {
  __hip_atomic_store((__attribute__((address_space(1))) unsigned*)(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
#define V44_PF_CKA_CNT 640u   // pf[640+b]: groups done with the MB b gather
#define V44_PF_CKA_RDY 648u   // pf[648+b]: MB b shadow published
__device__ __forceinline__ bool v44_cka_gather(
    const WeaveDispatchExt& env, const V983Ov1Ext& o, const Ep16TurboContext& x,
    unsigned char* arena, unsigned grp_id, unsigned n_comp_groups, unsigned b) {
  const auto& e = env.base;
  const auto& ck = env.ck;
  unsigned tid = threadIdx.x & 255u;
  asm volatile("" : "+v"(tid));
  const unsigned lane = tid & 63u;
  const unsigned wv = __builtin_amdgcn_readfirstlane(tid >> 6u);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
  const auto* plan = reinterpret_cast<const volatile WeaveTilePlanTable*>(ck.ck_a);
  const unsigned rows = __builtin_amdgcn_readfirstlane(plan->total_padded_rows);
  const unsigned pad = __builtin_amdgcn_readfirstlane(plan->pad_gather_slot);
  const unsigned RR = ck.ck_route_rows, PB = e.payload_bytes, SG = e.scale_groups;
  if (PB != o.hidden || SG * 128u != o.hidden || rows > RR || (PB & 1023u) != 0u) {
    if (tid == 0u) v983_error(reinterpret_cast<unsigned*>(e.error), 946u);
    return false;
  }
  const int32_t* s1 = reinterpret_cast<const int32_t*>(ck.ck_sorted_token_ids);
  const unsigned char* rp = reinterpret_cast<const unsigned char*>(
      reinterpret_cast<const uint64_t*>(e.peer_payload_table)[e.rank]) - static_cast<uint64_t>(e.rank) * e.capacity * PB;
  const float* rsc = reinterpret_cast<const float*>(
      reinterpret_cast<const uint64_t*>(e.peer_scale_table)[e.rank]) - static_cast<uint64_t>(e.rank) * e.capacity * SG;
  const WeaveI32x4 ra = weave_make_buf_rsrc(rp, e.world * e.capacity * PB);
  const WeaveI32x4 rs = weave_make_buf_rsrc(rsc, e.world * e.capacity * SG * 4u);
  unsigned char* da = v44_cka_a(env);
  float* ds = v44_cka_s(env);
  int32_t* di = v44_cka_ids(env);
  const unsigned nw = n_comp_groups * 4u;
  for (unsigned r = grp_id * 4u + wv; r < rows; r += nw) {
    const unsigned key = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(s1[r]));
    const bool ok = key < pad;
    if (lane == 0u) v44_cka_st4(di + r, ok ? r : RR);
    if (!ok) continue;
    unsigned char* dst = da + static_cast<uint64_t>(r) * PB;
    const uint32_t sb = key * PB;
    unsigned off = lane * 16u;
    // r83 fix (K2): system-scope write-through stores (global_store_dwordx2 sc0 sc1), mirroring the
    // GEMM1->GEMM2 hand-off (writer bypasses its XCD L2, reader issues buffer_inv sc1); r82 used plain
    // write-back stores + one __threadfence per group and failed FP64 on all 16 ranks.
    for (; off + 3072u < PB; off += 4096u) {
      const WeaveI32x4 v0 = weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(sb + off), 0, 16);
      const WeaveI32x4 v1 = weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(sb + off + 1024u), 0, 16);
      const WeaveI32x4 v2 = weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(sb + off + 2048u), 0, 16);
      const WeaveI32x4 v3 = weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(sb + off + 3072u), 0, 16);
      v44_cka_st16(dst + off, v0);
      v44_cka_st16(dst + off + 1024u, v1);
      v44_cka_st16(dst + off + 2048u, v2);
      v44_cka_st16(dst + off + 3072u, v3);
    }
    for (; off < PB; off += 1024u) {
      v44_cka_st16(dst + off, weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(sb + off), 0, 16));
    }
    for (unsigned g = lane; g < SG; g += 64u) {
      v44_cka_st4(ds + static_cast<uint64_t>(r) * SG + g,
                  __builtin_bit_cast(unsigned, weave_raw_buf_load_f32(rs, static_cast<int32_t>((key * SG + g) * 4u), 0, 16)));
    }
  }
  __builtin_amdgcn_s_waitcnt(0);
  weave_4wave_barrier_65440(arena);
  if (tid == 0u) {
    __threadfence();  // release this XCD's L2 (shadow rows + ids) once per group
    const unsigned d = __hip_atomic_fetch_add(pf + V44_PF_CKA_CNT + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (d == n_comp_groups) v41_st_agent_u32(pf + V44_PF_CKA_RDY + b, 1u);
    const auto start = __builtin_amdgcn_s_memrealtime();
    while (v42_ld_agent_rlx(pf + V44_PF_CKA_RDY + b) == 0u) {
      if (ep16_load_relaxed(reinterpret_cast<unsigned*>(e.error))) break;
      if (__builtin_amdgcn_s_memrealtime() - start > x.timeout_ticks) { v983_error(reinterpret_cast<unsigned*>(e.error), 947u); break; }
      __builtin_amdgcn_s_sleep(1);
    }
    v42_acq_agent();  // ONE agent acquire (buffer_inv sc1) per group per MB
  }
  weave_4wave_barrier_65440(arena);
#if V44_CKA_VERIFY == 2
  // r87 diagnostic (mechanism of the r85 961 ids mismatch).  Counters land in pf[960..991], which the runner
  // prints for every rank on a device error (V43C_DIAG scan_last = pf[960:976] hex, scan_sp = pf[976:992]).
  //   pf[960+8b+0..5] first mismatch {r+1, got(plain), want, got(system-coherent sc0 sc1 load), key, own?}
  //   pf[976+4b+0..3] ids: cross mismatches (plain), of which coherent load == want, of which got == 0, own mismatches
  //   pf[984+4b+0..3] data: cross rows checked, cross mismatches (plain), cross mismatches (coherent), own mismatches
  {
    using AS1U = __attribute__((address_space(1))) unsigned;
    const WeaveI32x4 sa_ = weave_make_buf_rsrc(da, RR * PB);
    const unsigned vg = (grp_id + (n_comp_groups >> 1u)) % n_comp_groups;
    unsigned c_x = 0u, c_coh = 0u, c_zero = 0u, c_own = 0u, d_n = 0u, d_x = 0u, d_xc = 0u, d_own = 0u;
    for (unsigned pass = 0u; pass < 2u; ++pass) {
      const unsigned gsel = pass ? grp_id : vg;
      for (unsigned r = gsel * 4u + wv; r < rows; r += nw) {
        const unsigned key = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(s1[r]));
        const unsigned want = (key < pad) ? r : RR;
        unsigned rv = r;
        asm volatile("" : "+v"(rv));
        const unsigned got = ((const AS1U*)(di))[rv];
        if (got != want) {
          const unsigned coh = __hip_atomic_load(((AS1U*)(di)) + rv, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
          if (pass) { ++c_own; } else { ++c_x; if (coh == want) ++c_coh; if (got == 0u) ++c_zero; }
          if (lane == 0u && atomicCAS(pf + 960u + b * 8u, 0u, r + 1u) == 0u) {
            pf[960u + b * 8u + 1u] = got; pf[960u + b * 8u + 2u] = want; pf[960u + b * 8u + 3u] = coh;
            pf[960u + b * 8u + 4u] = key; pf[960u + b * 8u + 5u] = pass;
          }
        }
        if (key >= pad) continue;
        const unsigned o0 = lane * 16u;
        const WeaveI32x4 a0 = weave_raw_buf_load_i32x4(sa_, static_cast<int32_t>(r * PB + o0), 0, 0);
        const WeaveI32x4 s0 = weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(key * PB + o0), 0, 16);
        const WeaveI32x4 c0 = weave_raw_buf_load_i32x4(sa_, static_cast<int32_t>(r * PB + o0), 0, 17);  // sc0 sc1
        const bool bad_p = a0[0] != s0[0] || a0[1] != s0[1] || a0[2] != s0[2] || a0[3] != s0[3];
        const bool bad_c = c0[0] != s0[0] || c0[1] != s0[1] || c0[2] != s0[2] || c0[3] != s0[3];
        const bool any_p = __ballot(bad_p) != 0ull, any_c = __ballot(bad_c) != 0ull;
        if (pass) { if (any_p) ++d_own; } else { ++d_n; if (any_p) ++d_x; if (any_c) ++d_xc; }
      }
    }
    if (lane == 0u) {
      if (c_x)   atomicAdd(pf + 976u + b * 4u + 0u, c_x);
      if (c_coh) atomicAdd(pf + 976u + b * 4u + 1u, c_coh);
      if (c_zero) atomicAdd(pf + 976u + b * 4u + 2u, c_zero);
      if (c_own) atomicAdd(pf + 976u + b * 4u + 3u, c_own);
      if (d_n)   atomicAdd(pf + 984u + b * 4u + 0u, d_n);
      if (d_x)   atomicAdd(pf + 984u + b * 4u + 1u, d_x);
      if (d_xc)  atomicAdd(pf + 984u + b * 4u + 2u, d_xc);
      if (d_own) atomicAdd(pf + 984u + b * 4u + 3u, d_own);
    }
    __builtin_amdgcn_s_waitcnt(0);
    weave_4wave_barrier_65440(arena);
    if (tid == 0u) {
      __threadfence();
      const unsigned d = __hip_atomic_fetch_add(pf + 704u + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
      if (d == n_comp_groups) {
        const unsigned bad = __hip_atomic_load(pf + 976u + b * 4u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) |
                             __hip_atomic_load(pf + 976u + b * 4u + 3u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) |
                             __hip_atomic_load(pf + 984u + b * 4u + 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) |
                             __hip_atomic_load(pf + 984u + b * 4u + 3u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (bad) v983_error(reinterpret_cast<unsigned*>(e.error), 965u + b);
      }
    }
    weave_4wave_barrier_65440(arena);
  }
#elif V44_CKA_VERIFY
  // r85 diagnostic: every group re-reads rows gathered by ANOTHER group (other XCD with high probability)
  // through the same cached buffer path GEMM1 uses (aux=0) and compares them with the UC source.
  //   961 = ids mismatch, 962 = A-row bytes mismatch (first + last 1 KB of the row), 963 = scale mismatch.
  {
    const WeaveI32x4 sa_ = weave_make_buf_rsrc(da, RR * PB);
    const WeaveI32x4 ss_ = weave_make_buf_rsrc(ds, RR * SG * 4u);
    const unsigned vg = (grp_id + (n_comp_groups >> 1u)) % n_comp_groups;
    unsigned bad = 0u;
    for (unsigned r = vg * 4u + wv; r < rows; r += nw) {
      const unsigned key = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(s1[r]));
      const bool ok = key < pad;
      unsigned rv = r;
      asm volatile("" : "+v"(rv));
      const unsigned got = static_cast<unsigned>(((const __attribute__((address_space(1))) int32_t*)(di))[rv]);
      if (got != (ok ? r : RR)) bad |= 1u;
      if (!ok) continue;
      const unsigned o0 = lane * 16u, o1 = PB - 1024u + lane * 16u;
      const WeaveI32x4 a0 = weave_raw_buf_load_i32x4(sa_, static_cast<int32_t>(r * PB + o0), 0, 0);
      const WeaveI32x4 b0 = weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(key * PB + o0), 0, 16);
      const WeaveI32x4 a1 = weave_raw_buf_load_i32x4(sa_, static_cast<int32_t>(r * PB + o1), 0, 0);
      const WeaveI32x4 b1 = weave_raw_buf_load_i32x4(ra, static_cast<int32_t>(key * PB + o1), 0, 16);
      if (a0[0] != b0[0] || a0[1] != b0[1] || a0[2] != b0[2] || a0[3] != b0[3] ||
          a1[0] != b1[0] || a1[1] != b1[1] || a1[2] != b1[2] || a1[3] != b1[3]) bad |= 2u;
      if (lane < SG) {
        const float sv = weave_raw_buf_load_f32(ss_, static_cast<int32_t>((r * SG + lane) * 4u), 0, 0);
        const float sr = weave_raw_buf_load_f32(rs, static_cast<int32_t>((key * SG + lane) * 4u), 0, 16);
        if (__builtin_bit_cast(unsigned, sv) != __builtin_bit_cast(unsigned, sr)) bad |= 4u;
      }
    }
    const bool e1 = __ballot((bad & 1u) != 0u) != 0ull;
    const bool e2 = __ballot((bad & 2u) != 0u) != 0ull;
    const bool e4 = __ballot((bad & 4u) != 0u) != 0ull;
    if (lane == 0u && (e1 || e2 || e4))
      v983_error(reinterpret_cast<unsigned*>(e.error), e1 ? 961u : (e2 ? 962u : 963u));
    weave_4wave_barrier_65440(arena);
  }
#endif
  return true;
}
#endif  // V44_CKA
