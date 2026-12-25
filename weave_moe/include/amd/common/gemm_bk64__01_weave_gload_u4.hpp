
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "ck/utility/type_convert.hpp"
#include "ck/tensor_operation/gpu/element/unary_element_wise_operation.hpp"

#ifndef WEAVE_BK64_ARENA_DECLARED
#define WEAVE_BK64_ARENA_DECLARED
__shared__ __align__(16) unsigned char g_v1262_phase_arena[65536];
#endif

using WeaveBk64LocalU32 = unsigned __attribute__((address_space(3)));
using WeaveLdsU8  = unsigned char __attribute__((address_space(3)));
using WeaveLdsU16 = uint16_t      __attribute__((address_space(3)));
using WeaveLdsU32 = uint32_t      __attribute__((address_space(3)));
using WeaveLdsF32 = float         __attribute__((address_space(3)));
using WeaveLdsU2  = uint2         __attribute__((address_space(3)));
using WeaveLdsU4  = uint4         __attribute__((address_space(3)));

using WeaveRawU4 = uint32_t __attribute__((ext_vector_type(4)));
using WeaveRawU2 = uint32_t __attribute__((ext_vector_type(2)));
using WeaveI64x2 = int64_t  __attribute__((ext_vector_type(2)));
using WeaveLdsI64x2     = const WeaveI64x2 __attribute__((address_space(3)));
using WeaveGlobRawU4    = const WeaveRawU4 __attribute__((address_space(1)));
using WeaveGlobI64x2    = const WeaveI64x2 __attribute__((address_space(1)));
using WeaveGlobOutRawU4 = WeaveRawU4       __attribute__((address_space(1)));
using WeaveGlobOutRawU2 = WeaveRawU2       __attribute__((address_space(1)));

__device__ __forceinline__ uint4 weave_gload_u4(const void* p) {
    const WeaveRawU4 r = *reinterpret_cast<WeaveGlobRawU4*>(reinterpret_cast<uintptr_t>(p));
    return make_uint4(r.x, r.y, r.z, r.w);
}
__device__ __forceinline__ WeaveI64x2 weave_gload_i64x2(const void* p) {
    return *reinterpret_cast<WeaveGlobI64x2*>(reinterpret_cast<uintptr_t>(p));
}
__device__ __forceinline__ WeaveI64x2 weave_lds_load_i64x2(const WeaveLdsU8* p) {
    return *reinterpret_cast<WeaveLdsI64x2*>(p);
}
__device__ __forceinline__ void weave_gstore_u4(void* p, uint4 v) {
    *reinterpret_cast<WeaveGlobOutRawU4*>(reinterpret_cast<uintptr_t>(p)) = WeaveRawU4{v.x, v.y, v.z, v.w};
}
__device__ __forceinline__ void weave_gstore_u2(void* p, uint2 v) {
    *reinterpret_cast<WeaveGlobOutRawU2*>(reinterpret_cast<uintptr_t>(p)) = WeaveRawU2{v.x, v.y};
}
template <typename T>
__device__ __forceinline__ const T __attribute__((address_space(1)))* weave_as1_arr(const T* p) {
    return reinterpret_cast<const T __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(p));
}
template <typename T>
__device__ __forceinline__ T __attribute__((address_space(1)))* weave_as1_arr_mut(T* p) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(reinterpret_cast<uintptr_t>(p));
}

__device__ __forceinline__ WeaveLdsU8* weave_lds_ptr(unsigned char* arena)
{
    (void)arena;
    const unsigned grp_off = (threadIdx.x >= 256u) ? 32768u : 0u;
    WeaveLdsU8* p = reinterpret_cast<WeaveLdsU8*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena + grp_off));
    asm volatile("" : "+v"(p));
    return p;
}

__device__ __forceinline__ void weave_4wave_lds_barrier_65440(unsigned char* arena)
{
    (void)arena;
    asm volatile("" ::: "memory");
    __builtin_amdgcn_s_waitcnt(0xc07f);
    __builtin_amdgcn_wave_barrier();
    const unsigned raw_tid = threadIdx.x;
    if ((raw_tid & 63u) == 0u) {
        const unsigned wave_idx = (raw_tid >> 6u) & 3u;
        const unsigned bar_off = (raw_tid >= 256u) ? 65456u : 65440u;
        volatile WeaveBk64LocalU32* counters = reinterpret_cast<volatile WeaveBk64LocalU32*>(
            reinterpret_cast<uintptr_t>(g_v1262_phase_arena + bar_off));
        const unsigned next_count = counters[wave_idx] + 1u;
        counters[wave_idx] = next_count;
        __builtin_amdgcn_s_waitcnt(0xc07f);
        for (;;) {
            asm volatile("" ::: "memory");
            const uint4 c = *reinterpret_cast<const WeaveLdsU4*>(
                reinterpret_cast<uintptr_t>(g_v1262_phase_arena + bar_off));
            const unsigned m01 = (c.x < c.y) ? c.x : c.y; const unsigned m23 = (c.z < c.w) ? c.z : c.w; if (((m01 < m23) ? m01 : m23) >= next_count) break;
            asm volatile("s_nop 0" ::: "memory");
        }
    }
    __builtin_amdgcn_s_waitcnt(0xc07f);
    __builtin_amdgcn_wave_barrier();
    asm volatile("" ::: "memory");
}

#ifndef WEAVE_4WAVE_BARRIER_DEFINED
#define WEAVE_4WAVE_BARRIER_DEFINED
__device__ __forceinline__ void weave_4wave_barrier_65440(unsigned char* arena)
{
    (void)arena;
    __builtin_amdgcn_s_waitcnt(0xc07f);
    __builtin_amdgcn_wave_barrier();
    __threadfence_block();
    const unsigned raw_tid = threadIdx.x;
    if ((raw_tid & 63u) == 0u) {
        const unsigned wave_idx = (raw_tid >> 6u) & 3u;
        const unsigned bar_off = (raw_tid >= 256u) ? 65456u : 65440u;
        volatile WeaveBk64LocalU32* counters = reinterpret_cast<volatile WeaveBk64LocalU32*>(
            reinterpret_cast<uintptr_t>(g_v1262_phase_arena + bar_off));
        const unsigned next_count = counters[wave_idx] + 1u;
        counters[wave_idx] = next_count;
        __builtin_amdgcn_s_waitcnt(0xc07f);
        for (;;) {
            asm volatile("" ::: "memory");
            const uint4 c = *reinterpret_cast<const WeaveLdsU4*>(
                reinterpret_cast<uintptr_t>(g_v1262_phase_arena + bar_off));
            const unsigned m01 = (c.x < c.y) ? c.x : c.y; const unsigned m23 = (c.z < c.w) ? c.z : c.w; if (((m01 < m23) ? m01 : m23) >= next_count) break;
            asm volatile("s_nop 0" ::: "memory");
        }
    }
    __builtin_amdgcn_s_waitcnt(0xc07f);
    __builtin_amdgcn_wave_barrier();
    __threadfence_block();
}

__device__ __forceinline__ void weave_4wave_barrier_65440()
{
    weave_4wave_barrier_65440(g_v1262_phase_arena);
}

__device__ __forceinline__ void weave_4wave_barrier_reset_65440(unsigned char* arena)
{
    (void)arena;
    const unsigned raw_tid = threadIdx.x;
    if ((raw_tid & 63u) == 0u) {
        const unsigned bar_off = (raw_tid >= 256u) ? 65456u : 65440u;
        reinterpret_cast<volatile WeaveBk64LocalU32*>(
            reinterpret_cast<uintptr_t>(g_v1262_phase_arena + bar_off))[(raw_tid >> 6u) & 3u] = 0u;
    }
    __threadfence_block();
}
#endif

using WeaveFloat4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float weave_bk64_silu(float value)
{
    float result = 0.0f;
    ck::tensor_operation::element_wise::Silu{}(result, value);
    return result;
}

__device__ __forceinline__ uint16_t weave_bk64_f32_to_bf16_bits(float value)
{
    return ck::bit_cast<uint16_t>(ck::type_convert<ck::bhalf_t>(value));
}

__device__ __forceinline__ float weave_bk64_bf16_bits_to_f32(uint16_t bits)
{
    return ck::type_convert<float>(ck::bit_cast<ck::bhalf_t>(bits));
}

__device__ __forceinline__ int64_t weave_pack_i64(uint32_t lo, uint32_t hi)
{
    return static_cast<int64_t>(lo) | (static_cast<int64_t>(hi) << 32);
}

__device__ __forceinline__ void weave_quant_bf16x8_store(
    uint4 raw,
    bool valid,
    unsigned q_lane,
    uint64_t dense_group,
    uint8_t* __restrict__ quant_out_base,
    float* __restrict__ quant_scale_base)
{
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
    float abs_max = 1.0e-10f;
    if (valid) {
        #pragma unroll
        for (unsigned i = 0u; i < 8u; ++i) {
            abs_max = fmaxf(abs_max, fabsf(weave_bk64_bf16_bits_to_f32(h[i])));
        }
    }
    #pragma unroll
    for (unsigned delta = 1u; delta < 16u; delta <<= 1u) {
        abs_max = fmaxf(abs_max, __shfl_xor_sync(0xffffffffffffffffull, abs_max, static_cast<int>(delta), 16));
    }
    const float fp8_max = 240.0f;
    const float scale = abs_max * (1.0f / 240.0f);
    if (valid && q_lane == 0u) weave_as1_arr_mut(quant_scale_base)[dense_group] = scale;
    if (valid) {
        const float inv_scale = 1.0f / scale;
        uint16_t packed[4];
        #pragma unroll
        for (unsigned pair = 0u; pair < 4u; ++pair) {
            const float f0 = __builtin_amdgcn_fmed3f(weave_bk64_bf16_bits_to_f32(h[pair * 2u]) * inv_scale, fp8_max, -fp8_max);
            const float f1 = __builtin_amdgcn_fmed3f(weave_bk64_bf16_bits_to_f32(h[pair * 2u + 1u]) * inv_scale, fp8_max, -fp8_max);
            packed[pair] = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, 0);
        }
        weave_gstore_u2(quant_out_base + dense_group * 128ull + q_lane * 8u, make_uint2(
            static_cast<uint32_t>(packed[0]) | (static_cast<uint32_t>(packed[1]) << 16u),
            static_cast<uint32_t>(packed[2]) | (static_cast<uint32_t>(packed[3]) << 16u)));
    }
}

// ============================================================================
// Low-VGPR K=64 MFMA Step Reading Both A & B from LDS (0 Bank Conflicts!)
// ============================================================================
template <unsigned kMXBegin, unsigned kMXEnd, unsigned kNXDL>
__device__ __forceinline__ void weave_lds_s1_k64_mfma_range(
    const WeaveLdsU8* lds_a,
    const WeaveLdsU8* lds_bg,
    const WeaveLdsU8* lds_bu,
    const WeaveLdsF32* lds_sa,
    unsigned row_base_w,
    unsigned b_chunk_base,
    unsigned lane,
    unsigned m_lane,
    unsigned k_grp,
    float sb_g,
    float sb_u,
    WeaveFloat4 (*gate_acc)[kNXDL],
    WeaveFloat4 (*up_acc)[kNXDL])
{
    static_assert((kNXDL % 2u) == 0u);
    constexpr unsigned kCountM = kMXEnd - kMXBegin;
    int64_t a0_m[kCountM], a1_m[kCountM];
    float sab_g_m[kCountM], sab_u_m[kCountM];
    #pragma unroll
    for (unsigned i = 0u; i < kCountM; ++i) {
        const unsigned mx = kMXBegin + i;
        const unsigned r = row_base_w + mx * 16u + m_lane;
        const unsigned swz = k_grp ^ ((r >> 1u) & 3u);
        const uint4 av = *reinterpret_cast<const WeaveLdsU4*>(lds_a + r * 64u + swz * 16u);
        const float sa = lds_sa[r];
        a0_m[i] = weave_pack_i64(av.x, av.y);
        a1_m[i] = weave_pack_i64(av.z, av.w);
        sab_g_m[i] = sa * sb_g;
        sab_u_m[i] = sa * sb_u;
    }

    #pragma unroll
    for (unsigned n0 = 0u; n0 < kNXDL; n0 += 2u) {
        const uint4 bgv0 = *reinterpret_cast<const WeaveLdsU4*>(lds_bg + (b_chunk_base + n0 + 0u) * 1024u + lane * 16u);
        const uint4 bgv1 = *reinterpret_cast<const WeaveLdsU4*>(lds_bg + (b_chunk_base + n0 + 1u) * 1024u + lane * 16u);
        const uint4 buv0 = *reinterpret_cast<const WeaveLdsU4*>(lds_bu + (b_chunk_base + n0 + 0u) * 1024u + lane * 16u);
        const uint4 buv1 = *reinterpret_cast<const WeaveLdsU4*>(lds_bu + (b_chunk_base + n0 + 1u) * 1024u + lane * 16u);

        const int64_t bg0_lo = weave_pack_i64(bgv0.x, bgv0.y);
        const int64_t bg0_hi = weave_pack_i64(bgv0.z, bgv0.w);
        const int64_t bg1_lo = weave_pack_i64(bgv1.x, bgv1.y);
        const int64_t bg1_hi = weave_pack_i64(bgv1.z, bgv1.w);
        const int64_t bu0_lo = weave_pack_i64(buv0.x, buv0.y);
        const int64_t bu0_hi = weave_pack_i64(buv0.z, buv0.w);
        const int64_t bu1_lo = weave_pack_i64(buv1.x, buv1.y);
        const int64_t bu1_hi = weave_pack_i64(buv1.z, buv1.w);

        #pragma unroll
        for (unsigned i = 0u; i < kCountM; ++i) {
            const unsigned mx = kMXBegin + i;
            WeaveFloat4 tg0 = {0,0,0,0}, tg1 = {0,0,0,0}, tu0 = {0,0,0,0}, tu1 = {0,0,0,0};
            tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0_lo, a0_m[i], tg0, 0, 0, 0);
            tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1_lo, a0_m[i], tg1, 0, 0, 0);
            tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0_lo, a0_m[i], tu0, 0, 0, 0);
            tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1_lo, a0_m[i], tu1, 0, 0, 0);

            tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0_hi, a1_m[i], tg0, 0, 0, 0);
            tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1_hi, a1_m[i], tg1, 0, 0, 0);
            tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0_hi, a1_m[i], tu0, 0, 0, 0);
            tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1_hi, a1_m[i], tu1, 0, 0, 0);

            gate_acc[mx][n0 + 0u] += tg0 * sab_g_m[i];
            gate_acc[mx][n0 + 1u] += tg1 * sab_g_m[i];
            up_acc[mx][n0 + 0u]   += tu0 * sab_u_m[i];
            up_acc[mx][n0 + 1u]   += tu1 * sab_u_m[i];
        }
    }
}

template <unsigned kMXBegin, unsigned kMXEnd, unsigned kNXDL>
__device__ __forceinline__ void weave_lds_s2_k64_mfma_range(
    const WeaveLdsU8* lds_a,
    const WeaveLdsU8* lds_b,
    const WeaveLdsF32* lds_sa,
    unsigned row_base_w,
    unsigned b_chunk_base,
    unsigned lane,
    unsigned m_lane,
    unsigned k_grp,
    float sb,
    WeaveFloat4 (*acc)[kNXDL])
{
    static_assert((kNXDL % 2u) == 0u);
    #pragma unroll
    for (unsigned n0 = 0u; n0 < kNXDL; n0 += 2u) {
        const uint4 bv0 = *reinterpret_cast<const WeaveLdsU4*>(lds_b + (b_chunk_base + n0 + 0u) * 1024u + lane * 16u);
        const uint4 bv1 = *reinterpret_cast<const WeaveLdsU4*>(lds_b + (b_chunk_base + n0 + 1u) * 1024u + lane * 16u);
        const int64_t b0_lo = weave_pack_i64(bv0.x, bv0.y);
        const int64_t b0_hi = weave_pack_i64(bv0.z, bv0.w);
        const int64_t b1_lo = weave_pack_i64(bv1.x, bv1.y);
        const int64_t b1_hi = weave_pack_i64(bv1.z, bv1.w);

        #pragma unroll
        for (unsigned mx = kMXBegin; mx < kMXEnd; ++mx) {
            const unsigned r = row_base_w + mx * 16u + m_lane;
            const unsigned swz = k_grp ^ ((r >> 1u) & 3u);
            const uint4 av = *reinterpret_cast<const WeaveLdsU4*>(lds_a + r * 64u + swz * 16u);
            const float sa = lds_sa[r];
            const int64_t a0 = weave_pack_i64(av.x, av.y);
            const int64_t a1 = weave_pack_i64(av.z, av.w);

            WeaveFloat4 t0 = {0,0,0,0}, t1 = {0,0,0,0};
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_lo, a0, t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_lo, a0, t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_hi, a1, t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_hi, a1, t1, 0, 0, 0);

            const float sab = sa * sb;
            acc[mx][n0 + 0u] += t0 * sab;
            acc[mx][n0 + 1u] += t1 * sab;
        }
    }
}
// ============================================================================
// TIER 1 & TIER 2: BM = 16 and BM = 32 (1x4 Wave Layout, ZERO K-Loop Barriers!)
// Each wave reads A directly into registers (shared CU L1 TCP hit across 4 waves)
// -> 0 ds_read/ds_write and 0 weave_4wave_lds_barrier_65440 in the entire K-loop!
// ============================================================================
template <unsigned kMXDL>
__device__ __forceinline__ void weave_s1_direct_reg_k128_mfma(
    const uint4 (&av0)[kMXDL],
    const uint4 (&av1)[kMXDL],
    const uint4 (&bg0)[2],
    const uint4 (&bu0)[2],
    const uint4 (&bg1)[2],
    const uint4 (&bu1)[2],
    const float (&sa_m)[kMXDL],
    float sb_g,
    float sb_u,
    WeaveFloat4 (&gate_acc)[kMXDL][2],
    WeaveFloat4 (&up_acc)[kMXDL][2])
{
    const int64_t bg00_lo = weave_pack_i64(bg0[0].x, bg0[0].y);
    const int64_t bg00_hi = weave_pack_i64(bg0[0].z, bg0[0].w);
    const int64_t bg01_lo = weave_pack_i64(bg0[1].x, bg0[1].y);
    const int64_t bg01_hi = weave_pack_i64(bg0[1].z, bg0[1].w);
    const int64_t bu00_lo = weave_pack_i64(bu0[0].x, bu0[0].y);
    const int64_t bu00_hi = weave_pack_i64(bu0[0].z, bu0[0].w);
    const int64_t bu01_lo = weave_pack_i64(bu0[1].x, bu0[1].y);
    const int64_t bu01_hi = weave_pack_i64(bu0[1].z, bu0[1].w);

    const int64_t bg10_lo = weave_pack_i64(bg1[0].x, bg1[0].y);
    const int64_t bg10_hi = weave_pack_i64(bg1[0].z, bg1[0].w);
    const int64_t bg11_lo = weave_pack_i64(bg1[1].x, bg1[1].y);
    const int64_t bg11_hi = weave_pack_i64(bg1[1].z, bg1[1].w);
    const int64_t bu10_lo = weave_pack_i64(bu1[0].x, bu1[0].y);
    const int64_t bu10_hi = weave_pack_i64(bu1[0].z, bu1[0].w);
    const int64_t bu11_lo = weave_pack_i64(bu1[1].x, bu1[1].y);
    const int64_t bu11_hi = weave_pack_i64(bu1[1].z, bu1[1].w);

    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const int64_t a00 = weave_pack_i64(av0[mx].x, av0[mx].y);
        const int64_t a01 = weave_pack_i64(av0[mx].z, av0[mx].w);
        const int64_t a10 = weave_pack_i64(av1[mx].x, av1[mx].y);
        const int64_t a11 = weave_pack_i64(av1[mx].z, av1[mx].w);

        WeaveFloat4 tg0 = {0,0,0,0}, tg1 = {0,0,0,0}, tu0 = {0,0,0,0}, tu1 = {0,0,0,0};
        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg00_lo, a00, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg01_lo, a00, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu00_lo, a00, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu01_lo, a00, tu1, 0, 0, 0);

        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg00_hi, a01, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg01_hi, a01, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu00_hi, a01, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu01_hi, a01, tu1, 0, 0, 0);

        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg10_lo, a10, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg11_lo, a10, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu10_lo, a10, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu11_lo, a10, tu1, 0, 0, 0);

        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg10_hi, a11, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg11_hi, a11, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu10_hi, a11, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu11_hi, a11, tu1, 0, 0, 0);

        const float sab_g = sa_m[mx] * sb_g;
        const float sab_u = sa_m[mx] * sb_u;
        gate_acc[mx][0] += tg0 * sab_g;
        gate_acc[mx][1] += tg1 * sab_g;
        up_acc[mx][0]   += tu0 * sab_u;
        up_acc[mx][1]   += tu1 * sab_u;
    }
}

