#pragma once
// ============================================================================
// Weave EP8 R2X High-Throughput Compute Engine (MI308X / gfx942 / CDNA3)
//
// 100% LLVM-tracked memory ops (raw.buffer.load/store + address_space(4) s_load
// + address_space(3) LDS) and native __builtin_elementwise_fma (v_pk_fma_f32)
// so GCNHazardRecognizer & SIInsertWaitcnts track every dependency cleanly
// (0 VGPR spills, 0 scratch, s_barrier == 1).
//
// Key improvements over weave_ep8_agpr_gemm.hpp:
//   1. Native address_space(4) scalar `s_load_dword` for per-K128 B scales
//   2. 3-stage A-LDS ring buffer (26,368 B/group -> 2 groups = 52,736 B < 65,440 B)
//   3. MFMA-interleaved B-weight prefetch in BOTH GEMM1 & GEMM2 (BN=256 & BN=128),
//      with BPOS=0 early prefetch for MB<=2 to eliminate small-M HBM stalls
//   4. Zero-16KB-LDS-roundtrip GEMM1 epilogue (1 KB lrm + 1 lightweight barrier)
//      and ZERO-LDS / ZERO-barrier GEMM2 epilogue (direct register BF16 store)
//   5. L2 write-combining epilogue stores (SC1_STORE=0), L1+L2 cached A loads
//      (A_AUX=0 for full 4-lane coalescing), and sc0=1 on GEMM1 recv_scale only
//      (SA_AUX=G1?1:0) for 100% CU-L1 coherency on non-128B-aligned scale strides
//   6. Zero-vmcnt inline-asm 4-wave LDS barrier (SW=1) sharing the exact
//      65440/65456 monotone counters of g_v1262_phase_arena
// ============================================================================
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace weave_r2x {

typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f2 __attribute__((ext_vector_type(2)));
typedef uint32_t u4 __attribute__((ext_vector_type(4)));
typedef uint32_t u2 __attribute__((ext_vector_type(2)));
typedef int32_t i4 __attribute__((ext_vector_type(4)));
typedef int32_t i2 __attribute__((ext_vector_type(2)));
using ConstAs4F32 = const float __attribute__((address_space(4)));
using LdsU8  = uint8_t  __attribute__((address_space(3)));
using LdsU32 = uint32_t __attribute__((address_space(3)));
using LdsF32 = float    __attribute__((address_space(3)));
using LdsU4  = u4       __attribute__((address_space(3)));

#define WR2X_DEV static __device__ __forceinline__

__device__ i4 raw_buf_load_i32x4(i4 srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ float raw_buf_load_f32(i4 srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.load.f32");
__device__ void raw_buf_store_i32(int32_t vdata, i4 srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.store.i32");
__device__ void raw_buf_store_i32x2(i2 vdata, i4 srsrc, int32_t voffset, int32_t soffset, int32_t aux)
    __asm("llvm.amdgcn.raw.buffer.store.v2i32");

// Component-wise 3-SGPR buffer descriptor avoids LLVM 22 16B SReg_128 stack slots.
struct Buf3 {
    int32_t w0;
    int32_t w1;
    int32_t w2;
};

WR2X_DEV Buf3 make_buf3(const void* ptr, uint32_t lim_bytes) {
    const uint64_t a = reinterpret_cast<uint64_t>(ptr);
    Buf3 r;
    r.w0 = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a)));
    r.w1 = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32u)));
    r.w2 = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(lim_bytes));
    return r;
}

WR2X_DEV i4 make_srsrc(const void* ptr, uint32_t lim_bytes) {
    const uint64_t a = reinterpret_cast<uint64_t>(ptr);
    i4 r;
    r[0] = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a)));
    r[1] = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(a >> 32u)));
    r[2] = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(lim_bytes));
    r[3] = 0x00020000;
    return r;
}

template <int AUX = 0>
WR2X_DEV u4 buf_ld_u4(const Buf3& b, uint32_t voff, uint32_t soff) {
    const i4 d = {b.w0, b.w1, b.w2, 0x00020000};
    const i4 v = raw_buf_load_i32x4(d, static_cast<int32_t>(voff), static_cast<int32_t>(soff), AUX);
    return __builtin_bit_cast(u4, v);
}

template <int AUX = 0>
WR2X_DEV float buf_ld_f32(const Buf3& b, uint32_t voff, uint32_t soff) {
    const i4 d = {b.w0, b.w1, b.w2, 0x00020000};
    return raw_buf_load_f32(d, static_cast<int32_t>(voff), static_cast<int32_t>(soff), AUX);
}

WR2X_DEV ConstAs4F32* make_as4_f32(const float* p) {
    const uint64_t a = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32u));
    return reinterpret_cast<ConstAs4F32*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u));
}

WR2X_DEV long lo8(const u4& v) { return (long)(((uint64_t)v.y << 32) | (uint64_t)v.x); }
WR2X_DEV long hi8(const u4& v) { return (long)(((uint64_t)v.w << 32) | (uint64_t)v.z); }
WR2X_DEV f4 mma(long a, long b, f4 c) {
    return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
}

// Native LLVM packed FMA -> exact 2x v_pk_fma_f32 with both lanes scaled by sc.
WR2X_DEV void fold4(f4& c, const f4& t, float sc) {
    const f2 s2 = {sc, sc};
    f2 c01 = {c[0], c[1]}, c23 = {c[2], c[3]};
    const f2 t01 = {t[0], t[1]}, t23 = {t[2], t[3]};
    c01 = __builtin_elementwise_fma(t01, s2, c01);
    c23 = __builtin_elementwise_fma(t23, s2, c23);
    asm volatile("" : "+v"(c01), "+v"(c23));
    c[0] = c01[0]; c[1] = c01[1]; c[2] = c23[0]; c[3] = c23[1];
}

WR2X_DEV int lane_fresh() {
    int l;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(l));
    return l;
}
WR2X_DEV float xor_fresh(const float v, const int m) {
    const int a = (lane_fresh() ^ m) << 2;
    return __int_as_float(__builtin_amdgcn_ds_bpermute(a, __float_as_int(v)));
}
WR2X_DEV float bf16r(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}
WR2X_DEV uint32_t bf16bits(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

// ============================================================================
// Zero-VMCNT 4-wave LDS monotone barrier (shares 65440/65456 with carrier)
// ============================================================================
WR2X_DEV void sw_lds_barrier_4wave(uint32_t bar_addr, uint32_t wn, uint32_t lane) {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    if (lane == 0u) {
        const uint32_t my_off = bar_addr + (wn << 2u);
        uint32_t nxt = 0u;
        asm volatile(
            "ds_read_b32 %0, %1\n\t"
            "s_waitcnt lgkmcnt(0)\n\t"
            "v_add_u32 %0, 1, %0\n\t"
            "ds_write_b32 %1, %0\n\t"
            "s_waitcnt lgkmcnt(0)"
            : "=&v"(nxt) : "v"(my_off) : "memory");
        for (;;) {
            u4 c;
            asm volatile(
                "ds_read_b128 %0, %1\n\t"
                "s_waitcnt lgkmcnt(0)"
                : "=v"(c) : "v"(bar_addr) : "memory");
            const uint32_t m01 = (c.x < c.y) ? c.x : c.y;
            const uint32_t m23 = (c.z < c.w) ? c.z : c.w;
            if (((m01 < m23) ? m01 : m23) >= nxt) break;
            asm volatile("s_nop 2" ::: "memory");
        }
    }
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

template <int SW>
WR2X_DEV void bar(uint32_t bar_addr, uint32_t wn, uint32_t lane) {
    if constexpr (SW) {
        sw_lds_barrier_4wave(bar_addr, wn, lane);
    } else {
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
}

// Per-group LDS layout (total = 26,368 bytes < 32,672 bytes):
//   [0,      24576): 3 x (64 * 128) bytes A-LDS ring buffer
//   [24576,  25344): 3 x 64 floats A-scale ring buffer
//   [25344,  26368): 4 x 64 floats lrm row-amax reduction buffer (GEMM1)
static constexpr uint32_t kSTA      = 64u * 128u;
static constexpr uint32_t kLsaOff   = 3u * kSTA;
static constexpr uint32_t kLrmOff   = kLsaOff + 3u * 64u * 4u;
static constexpr uint32_t kGroupLds = kLrmOff + 4u * 64u * 4u;  // 26,368 bytes

// ============================================================================
// Core 4-wave R2X Body
//   G1=1: GEMM1 (gate+up fused SwiGLU + 1x128 FP8 requant), BN=128
//   G1=0: GEMM2 (BN2=256 or BN2=128) with per-row routing weight + BF16 store
//   A_AUX=0: L1+L2 cached A loads; SA_AUX=G1?1:0 (sc0=1 on GEMM1 recv_scale only)
// ============================================================================
template <int MB, int G1, int SW = 1, int BN2 = 256, int SC1_STORE = 0, int A_AUX = 0, int SA_AUX = (G1 ? 1 : 0)>
WR2X_DEV void body(
    LdsU8* __restrict__ lds, uint32_t bar_addr, const int gtid,
    const int32_t* __restrict__ ids_slice, const float* __restrict__ wts_slice,
    const uint32_t row_start, const int valid, const int nbk, const int e,
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb,
    void* __restrict__ out, float* __restrict__ oscale,
    const unsigned a_rows, const unsigned K, const unsigned NO, const unsigned route_rows)
{
    static_assert(MB >= 1 && MB <= 4);
    static_assert(G1 == 1 || BN2 == 256 || BN2 == 128);
    constexpr int BM = 16 * MB;
    constexpr int NB = (G1 || BN2 == 256) ? 4 : 2;
    constexpr int IL_S = G1 ? 5 : (BN2 == 256 ? 5 : 3);
    constexpr int IL_B = G1 ? 24 : 2;

    LdsF32* lsa = reinterpret_cast<LdsF32*>(lds + kLsaOff);
    LdsF32* lrm = reinterpret_cast<LdsF32*>(lds + kLrmOff);

    const int tid = gtid;
    const uint32_t lane = static_cast<uint32_t>(tid & 63);
    const uint32_t wn = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(tid >> 6) & 3);
    const int e_u = __builtin_amdgcn_readfirstlane(e);
    const int nbk_u = __builtin_amdgcn_readfirstlane(nbk);
    const unsigned a_rows_u = __builtin_amdgcn_readfirstlane(a_rows);
    const unsigned K_u = __builtin_amdgcn_readfirstlane(K);
    const unsigned NO_u = __builtin_amdgcn_readfirstlane(NO);
    const unsigned route_u = __builtin_amdgcn_readfirstlane(route_rows);
    const unsigned kb = K_u >> 7;
    const int nk = static_cast<int>(kb);

    const int lr = tid >> 2, lp = tid & 3;
    const uint32_t aw0_off = static_cast<uint32_t>(lr * 128 + (((2 * lp) ^ (lr & 7)) << 4));
    const uint32_t aw1_off = static_cast<uint32_t>(lr * 128 + (((2 * lp + 1) ^ (lr & 7)) << 4));
    LdsU8* aW0 = lds + aw0_off;
    LdsU8* aW1 = lds + aw1_off;

    // Hardware raw.buffer.load OOB clamping returns 0 for any out-of-bounds sentinel row.
    const Buf3 rA  = make_buf3(A, a_rows_u * K_u);
    const Buf3 rSa = make_buf3(sa, a_rows_u * kb * 4u);
    const size_t exp_b_bytes = static_cast<size_t>(G1 ? (2u * NO_u) : NO_u) * K_u;
    const Buf3 rB = make_buf3(B + static_cast<size_t>(e_u) * exp_b_bytes,
                              static_cast<uint32_t>(exp_b_bytes));

    uint32_t b_soff[NB];
    ConstAs4F32* sbp0;
    ConstAs4F32* sbp1;
    if constexpr (G1) {
        const uint32_t mat_bytes = NO_u * K_u;
        const uint32_t row16_bytes = K_u * 16u;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t n16 = static_cast<uint32_t>(nbk_u * 8 + wn * 2 + j);
            b_soff[j]     = n16 * row16_bytes;
            b_soff[2 + j] = mat_bytes + b_soff[j];
        }
        sbp0 = make_as4_f32(sb + (static_cast<size_t>(e_u * 2 + 0) * (NO_u >> 7) + nbk_u) * kb);
        sbp1 = make_as4_f32(sb + (static_cast<size_t>(e_u * 2 + 1) * (NO_u >> 7) + nbk_u) * kb);
    } else if constexpr (BN2 == 256) {
        const uint32_t row16_bytes = K_u * 16u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t n16 = static_cast<uint32_t>(nbk_u * 16 + wn * 4 + j);
            b_soff[j] = n16 * row16_bytes;
        }
        sbp0 = make_as4_f32(sb + (static_cast<size_t>(e_u) * (NO_u >> 7) + nbk_u * 2 + (wn >> 1)) * kb);
        sbp1 = sbp0;
    } else {
        const uint32_t row16_bytes = K_u * 16u;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t n16 = static_cast<uint32_t>(nbk_u * 8 + wn * 2 + j);
            b_soff[j] = n16 * row16_bytes;
        }
        sbp0 = make_as4_f32(sb + (static_cast<size_t>(e_u) * (NO_u >> 7) + nbk_u) * kb);
        sbp1 = sbp0;
    }

    // Direct gather token indices without extra LDS rtab barrier.
    const int lr_safe = (lr < valid) ? lr : 0;
    const int s_safe  = (static_cast<int>(lane) < valid) ? static_cast<int>(lane) : 0;
    const uint32_t tok_a = static_cast<uint32_t>(ids_slice[lr_safe]) & 0xffffffu;
    const uint32_t tok_s = static_cast<uint32_t>(ids_slice[s_safe]) & 0xffffffu;

    const uint32_t bvo0 = lane * 16u;
    const uint32_t bvo1 = bvo0 + 1024u;
    const uint32_t avo0 = tok_a * K_u + static_cast<uint32_t>(lp) * 32u;
    const uint32_t avo1 = avo0 + 16u;
    const uint32_t svo  = tok_s * kb * 4u;
    const int ard00 = static_cast<int>((lane & 15u) * 128u + (((lane >> 4u) ^ (lane & 7u)) << 4u));
    const int ard01 = static_cast<int>((lane & 15u) * 128u + (((4u + (lane >> 4u)) ^ (lane & 7u)) << 4u));
    const int srd = static_cast<int>(lane & 15u);
    int ard[MB][2];
    #pragma unroll
    for (int mb = 0; mb < MB; ++mb) {
        ard[mb][0] = ard00 + mb * 2048;
        ard[mb][1] = ard01 + mb * 2048;
    }

    f4 acc[NB][MB];
    #pragma unroll
    for (int i = 0; i < NB; ++i)
        #pragma unroll
        for (int j = 0; j < MB; ++j) acc[i][j] = f4{0.f, 0.f, 0.f, 0.f};

    // Prologue: pre-stage A(0) & A(1) into LDS slots 0 & 1, issue B(0) + sb(0)
    {
        u4 v0 = buf_ld_u4<A_AUX>(rA, avo0, 0u);
        u4 v1 = buf_ld_u4<A_AUX>(rA, avo1, 0u);
        float s0 = buf_ld_f32<SA_AUX>(rSa, svo, 0u);
        if (lr < BM) { *reinterpret_cast<LdsU4*>(aW0) = v0; *reinterpret_cast<LdsU4*>(aW1) = v1; }
        if (tid < BM) lsa[tid] = s0;
        if (nk > 1) {
            u4 w0 = buf_ld_u4<A_AUX>(rA, avo0, 128u);
            u4 w1 = buf_ld_u4<A_AUX>(rA, avo1, 128u);
            float s1 = buf_ld_f32<SA_AUX>(rSa, svo, 4u);
            if (lr < BM) {
                *reinterpret_cast<LdsU4*>(aW0 + kSTA) = w0;
                *reinterpret_cast<LdsU4*>(aW1 + kSTA) = w1;
            }
            if (tid < BM) lsa[64 + tid] = s1;
        }
    }
    u4 bA[NB][2], bB[NB][2];
    #pragma unroll
    for (int j = 0; j < NB; ++j) {
        bA[j][0] = buf_ld_u4<0>(rB, bvo0, b_soff[j]);
        bA[j][1] = buf_ld_u4<0>(rB, bvo1, b_soff[j]);
    }
    float sbn0 = sbp0[0];
    float sbn1 = G1 ? sbp1[0] : sbn0;
    bar<SW>(bar_addr, wn, lane);

    int slot = 0;
    auto step = [&](int k, u4 (&bc)[NB][2], u4 (&bn)[NB][2]) {
        const int kb1 = (k + 1) < nk ? (k + 1) : (nk - 1);
        const int ka2 = (k + 2) < nk ? (k + 2) : (nk - 1);
        const uint32_t a_soff = static_cast<uint32_t>(ka2) * 128u;
        const uint32_t s_soff = static_cast<uint32_t>(ka2) * 4u;
        const uint32_t oI     = static_cast<uint32_t>(kb1) * 2048u;

        u4 v0 = buf_ld_u4<A_AUX>(rA, avo0, a_soff);
        u4 v1 = buf_ld_u4<A_AUX>(rA, avo1, a_soff);
        float s2 = buf_ld_f32<SA_AUX>(rSa, svo, s_soff);

        const float sb0 = sbn0, sb1 = sbn1;
        sbn0 = sbp0[kb1];
        if constexpr (G1) sbn1 = sbp1[kb1];

        const LdsU8* ls = lds + slot * kSTA;
        u4 af[MB][2];
        float st[MB];
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb)
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) af[mb][kk] = *reinterpret_cast<const LdsU4*>(ls + ard[mb][kk]);
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) st[mb] = lsa[slot * 64 + srd + mb * 16];
        float sm0[MB], sm1[MB];
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            sm0[mb] = st[mb] * sb0;
            sm1[mb] = G1 ? (st[mb] * sb1) : sm0[mb];
        }
        __builtin_amdgcn_sched_barrier(0);

        // For MB==1 (16 MFMAs/step = 256 cycles), issue all B(k+1) loads before MFMA 0
        // for full HBM latency hiding instead of staggering inside the short MFMA loop.
        if constexpr (MB == 1) {
            #pragma unroll
            for (int j = 0; j < NB; ++j) {
                bn[j][0] = buf_ld_u4<0>(rB, bvo0, b_soff[j] + oI);
                bn[j][1] = buf_ld_u4<0>(rB, bvo1, b_soff[j] + oI);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        f4 tq[2][MB];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            f4 (&tmp)[MB] = tq[nb & 1];
            f4 (&tp)[MB]  = tq[(nb + 1) & 1];
            int slotm = 0;
            #pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                const int kk = k32 >> 1;
                const long bv = (k32 & 1) ? hi8(bc[nb][kk]) : lo8(bc[nb][kk]);
                #pragma unroll
                for (int mb = 0; mb < MB; ++mb) {
                    const long av = (k32 & 1) ? hi8(af[mb][kk]) : lo8(af[mb][kk]);
                    tmp[mb] = mma(bv, av, k32 == 0 ? f4{0.f, 0.f, 0.f, 0.f} : tmp[mb]);
                    if constexpr (MB > 1) {
                        constexpr int NUM_BLOADS = NB * 2;
                        // MB==2 has 32 MFMAs/step: start B prefetch at MFMA 0 for maximum HBM hiding.
                        constexpr int STRIDE = (MB == 2) ? 2 : ((IL_S * MB / 4) > 0 ? (IL_S * MB / 4) : 1);
                        constexpr int BPOS_RAW = (MB == 2) ? 0 : ((IL_B * MB / 4) > 0 ? (IL_B * MB / 4) : 1);
                        constexpr int TOTAL_MFMAS = NB * 4 * MB;
                        constexpr int BPOS = (BPOS_RAW + (NUM_BLOADS - 1) * STRIDE < TOTAL_MFMAS)
                            ? BPOS_RAW : 0;
                        const int g = nb * 4 * MB + k32 * MB + mb;
                        #pragma unroll
                        for (int i = 0; i < NUM_BLOADS; ++i) {
                            if (g == BPOS + i * STRIDE) {
                                __builtin_amdgcn_sched_barrier(0);
                                if (i & 1) bn[i >> 1][1] = buf_ld_u4<0>(rB, bvo1, b_soff[i >> 1] + oI);
                                else       bn[i >> 1][0] = buf_ld_u4<0>(rB, bvo0, b_soff[i >> 1] + oI);
                            }
                        }
                    }
                    ++slotm;
                    if (nb > 0 && (slotm & 1) == 0 && (slotm >> 1) <= MB) {
                        const int j = (slotm >> 1) - 1;
                        const float* smp = (G1 && (nb - 1) >= 2) ? sm1 : sm0;
                        fold4(acc[nb - 1][j], tp[j], smp[j]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        {
            const float* smp = G1 ? sm1 : sm0;
            #pragma unroll
            for (int mb = 0; mb < MB; ++mb) fold4(acc[NB - 1][mb], tq[(NB - 1) & 1][mb], smp[mb]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const int ws = (slot + 2) >= 3 ? (slot - 1) : (slot + 2);
            if (lr < BM) {
                *reinterpret_cast<LdsU4*>(aW0 + ws * kSTA) = v0;
                *reinterpret_cast<LdsU4*>(aW1 + ws * kSTA) = v1;
            }
            if (tid < BM) lsa[ws * 64 + tid] = s2;
            bar<SW>(bar_addr, wn, lane);
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    };

    #pragma clang loop unroll(disable)
    for (int k = 0; k < nk; k += 2) {
        step(k, bA, bB);
        if (k + 1 < nk) step(k + 1, bB, bA);
    }

    if constexpr (G1) {
        const int le = lane_fresh();
        float h[2][MB][4];
        float am[MB];
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            float m = 0.f;
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float g = acc[j][mb][v], u = acc[2 + j][mb][v];
                    const float x = bf16r(g * u * __builtin_amdgcn_rcpf(1.f + __expf(-g)));
                    h[j][mb][v] = x;
                    m = fmaxf(m, fabsf(x));
                }
            m = fmaxf(m, xor_fresh(m, 16));
            m = fmaxf(m, xor_fresh(m, 32));
            am[mb] = m;
        }
        if (le < 16)
            #pragma unroll
            for (int mb = 0; mb < MB; ++mb) lrm[wn * 64 + mb * 16 + le] = am[mb];
        bar<SW>(bar_addr, wn, lane);

        uint8_t* q = reinterpret_cast<uint8_t*>(out);
        const unsigned NS = NO_u >> 7;
        const i4 rq = make_srsrc(q, route_u * NO_u);
        const i4 rs = make_srsrc(oscale, route_u * NS * 4u);
        const int32_t aux = SC1_STORE ? 16 : 0;

        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int row = mb * 16 + (le & 15);
            const float a = fmaxf(fmaxf(lrm[row], lrm[64 + row]), fmaxf(lrm[128 + row], lrm[192 + row]));
            const float sc = fmaxf(a, 1e-10f) * (1.f / 240.f);
            const float inv = 1.f / sc;
            const uint32_t prow = row_start + static_cast<uint32_t>(row);
            if (row < valid && prow < route_u) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float y[4];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) y[v] = __builtin_amdgcn_fmed3f(h[j][mb][v] * inv, 240.f, -240.f);
                    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(y[0], y[1], 0, false);
                    pk     = __builtin_amdgcn_cvt_pk_fp8_f32(y[2], y[3], pk, true);
                    const int32_t qoff = static_cast<int32_t>(
                        static_cast<size_t>(prow) * NO_u + nbk_u * 128 + wn * 32 + j * 16 + (le >> 4) * 4);
                    raw_buf_store_i32(pk, rq, qoff, 0, aux);
                }
                if (wn == 0u && le < 16) {
                    raw_buf_store_i32(__float_as_int(sc), rs,
                                      static_cast<int32_t>((static_cast<size_t>(prow) * NS + nbk_u) * 4u), 0, aux);
                }
            }
        }
    } else {
        asm volatile("" ::: "memory");
        uint16_t* o = reinterpret_cast<uint16_t*>(out);
        const i4 ro = make_srsrc(o, route_u * NO_u * 2u);
        const int32_t aux = SC1_STORE ? 16 : 0;
        const int le = lane_fresh();
        constexpr int W_COLS = (BN2 == 256) ? 64 : 32;
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int row = mb * 16 + (le & 15);
            const uint32_t prow = row_start + static_cast<uint32_t>(row);
            if (row < valid && prow < route_u) {
                const uint32_t tok = static_cast<uint32_t>(ids_slice[row]) & 0xffffffu;
                if (tok < route_u) {
                    const float w = wts_slice[row];
                    const size_t base_el = static_cast<size_t>(tok) * NO_u + nbk_u * BN2 + wn * W_COLS + (le >> 4) * 4;
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        const f4 c = acc[nb][mb] * w;
                        i2 pk;
                        pk[0] = static_cast<int32_t>(bf16bits(c[0]) | (bf16bits(c[1]) << 16));
                        pk[1] = static_cast<int32_t>(bf16bits(c[2]) | (bf16bits(c[3]) << 16));
                        raw_buf_store_i32x2(pk, ro, static_cast<int32_t>((base_el + nb * 16) * 2u), 0, aux);
                    }
                }
            }
        }
    }
}

template <int G1, int SW = 1, int BN2 = 256, int SC1_STORE = 0, int A_AUX = 0, int SA_AUX = (G1 ? 1 : 0)>
WR2X_DEV void unit(
    LdsU8* __restrict__ lds, uint32_t bar_addr, const int gtid,
    const int32_t* __restrict__ ids_slice, const float* __restrict__ wts_slice,
    const uint32_t row_start, const int valid, const int nbk, const int e,
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb,
    void* __restrict__ out, float* __restrict__ oscale,
    const unsigned a_rows, const unsigned K, const unsigned NO, const unsigned route_rows)
{
    const int mbsel = __builtin_amdgcn_readfirstlane((valid + 15) >> 4);
    if (mbsel <= 1)      body<1, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
    else if (mbsel == 2) body<2, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
    else if (mbsel == 3) body<3, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
    else                 body<4, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
}

}  // namespace weave_r2x
