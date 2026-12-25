
// ============================================================================
// Weave EP8 1x4 Cooperative-LDS + Full-Prefetch + Native MFMA Champion Engine
// Target: AMD Instinct MI308X (gfx942, CDNA3, 80 CUs, Strict 1 CTA/CU = 80x512)
//
// Architectural pillars:
//   1. Zero-Duplicate-Traffic `1x4` Wave Decomposition across ALL BM tiers
//      (`BM in {16, 32, 64, 128}`, `1.0x` B weight HBM loads, `1.0x` A loads).
//   2. Single-Pass `BM=128 x BN=128` Stage-1 & Stage-2 in `<= 17.5 KB` LDS
//      (`BK=64` ping-pong, `< 32 KB` per 4-wave half-CTA) -> ALL 8 waves/CU
//      execute native `BM=128` tiles with ZERO `split_128` chopping to `BM=64`,
//      halving expert weight HBM traffic at `S >= 1024`!
//   3. Full 512-cycle `B_next + A_next` HBM3 software prefetch BEFORE MFMAs
//      in Stage-1 `BM=64` & `BM=128` and Stage-2 `BM=64` & `BM=128` (eliminating
//      `base_v20`'s unprefetched Stage-1 weight stalls).
//   4. `BN=256` Split-B Stage-2 (`weave_ep8_s2_agpr_bn256` for `BM in {16,32,64}`)
//      computing `(tile_n, tile_n + 1)` in ONE K-loop (`0.5x` A loads & barriers),
//      plus 3-stage (`K=384`) deep-pipelined `BN=64` Stage-2 for `S=16`.
//   5. Unified 4-SGPR `srsrc` (`llvm.amdgcn.raw.buffer.load.v4i32`), hardware
//      `src2 = 0` MFMA zero-init, and unclumped `WeaveAgprAcc4` (`2x v_pk_fma_f32`).
// ============================================================================

#ifndef WEAVE_MFMA_VGPR_DEST
#define WEAVE_MFMA_VGPR_DEST 1
#endif
#include <amd/common/weave_agpr_gemm_gfx942.hpp>

static __device__ __forceinline__ void weave_ep8_lds_st_i64x2(WeaveLdsU8* p, WeaveAgprI64x2 v)
{
    *reinterpret_cast<WeaveAgprI64x2 __attribute__((address_space(3)))*>(p) = v;
}

static __device__ __forceinline__ WeaveAgprI64x2 weave_ep8_lds_ld_i64x2(const WeaveLdsU8* p)
{
    return *reinterpret_cast<const WeaveAgprI64x2 __attribute__((address_space(3)))*>(p);
}

// Component-wise SReg_32 buffer descriptor: zero loop-carried SReg_128 (0 size=16 frame slots in LLVM 22!)
// AND 100% hardware raw.buffer.load OOB clamping (ZERO basic-block branches or vmcnt(0) stalls!)
struct WeaveEp8ABuf {
    int32_t w0;
    int32_t w1;
    int32_t w2;
};

using WeaveEp8BBuf = WeaveEp8ABuf;

static __device__ __forceinline__ WeaveEp8ABuf weave_ep8_make_abuf(const void* ptr, uint32_t lim)
{
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    WeaveEp8ABuf r;
    r.w0 = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(addr)));
    r.w1 = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(static_cast<uint32_t>(addr >> 32u)));
    r.w2 = __builtin_amdgcn_readfirstlane(static_cast<int32_t>(lim));
    return r;
}

static __device__ __forceinline__ WeaveEp8BBuf weave_ep8_make_bbuf(const void* ptr, uint32_t lim)
{
    return weave_ep8_make_abuf(ptr, lim);
}

static __device__ __forceinline__ WeaveAgprI64x2 weave_ep8_ld_i64x2(
    WeaveEp8ABuf r, uint32_t voff, uint32_t soff)
{
    const WeaveAgprI32x4 d = {r.w0, r.w1, r.w2, 0x00020000};
    const WeaveAgprI32x4 v = weave_agpr_raw_buf_load_v4i32(
        d, static_cast<int32_t>(voff), static_cast<int32_t>(soff), 0);
    return __builtin_bit_cast(WeaveAgprI64x2, v);
}

static __device__ __forceinline__ float weave_ep8_ld_f32(
    WeaveEp8ABuf r, uint32_t voff, uint32_t soff)
{
    const WeaveAgprI32x4 d = {r.w0, r.w1, r.w2, 0x00020000};
    return weave_agpr_raw_buf_load_f32(
        d, static_cast<int32_t>(voff), static_cast<int32_t>(soff), 0);
}

static __device__ __forceinline__ void weave_ep8_quant_bf16x8_store(
    uint4 raw,
    bool valid,
    unsigned q_lane,
    uint64_t dense_group,
    uint8_t* __restrict__ quant_out_base,
    float* __restrict__ quant_scale_base)
{
    const float v0 = __uint_as_float(raw.x << 16u);
    const float v1 = __uint_as_float(raw.x & 0xffff0000u);
    const float v2 = __uint_as_float(raw.y << 16u);
    const float v3 = __uint_as_float(raw.y & 0xffff0000u);
    const float v4 = __uint_as_float(raw.z << 16u);
    const float v5 = __uint_as_float(raw.z & 0xffff0000u);
    const float v6 = __uint_as_float(raw.w << 16u);
    const float v7 = __uint_as_float(raw.w & 0xffff0000u);

    float abs_max = 1.0e-10f;
    if (valid) {
        abs_max = fmaxf(abs_max, fmaxf(fabsf(v0), fabsf(v1)));
        abs_max = fmaxf(abs_max, fmaxf(fabsf(v2), fabsf(v3)));
        abs_max = fmaxf(abs_max, fmaxf(fabsf(v4), fabsf(v5)));
        abs_max = fmaxf(abs_max, fmaxf(fabsf(v6), fabsf(v7)));
    }
    #pragma unroll
    for (unsigned delta = 1u; delta < 16u; delta <<= 1u) {
        abs_max = fmaxf(abs_max, __shfl_xor_sync(0xffffffffffffffffull, abs_max, static_cast<int>(delta), 16));
    }
    const float fp8_max = 240.0f;
    const float scale = abs_max * (1.0f / 240.0f);
    if (valid && q_lane == 0u) weave_as1_arr_mut(quant_scale_base)[dense_group] = scale;
    if (valid) {
        const float inv_s = 1.0f / scale;
        const uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(
            __builtin_amdgcn_fmed3f(v0 * inv_s, fp8_max, -fp8_max),
            __builtin_amdgcn_fmed3f(v1 * inv_s, fp8_max, -fp8_max), 0, 0);
        const uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(
            __builtin_amdgcn_fmed3f(v2 * inv_s, fp8_max, -fp8_max),
            __builtin_amdgcn_fmed3f(v3 * inv_s, fp8_max, -fp8_max), 0, 0);
        const uint32_t p2 = __builtin_amdgcn_cvt_pk_fp8_f32(
            __builtin_amdgcn_fmed3f(v4 * inv_s, fp8_max, -fp8_max),
            __builtin_amdgcn_fmed3f(v5 * inv_s, fp8_max, -fp8_max), 0, 0);
        const uint32_t p3 = __builtin_amdgcn_cvt_pk_fp8_f32(
            __builtin_amdgcn_fmed3f(v6 * inv_s, fp8_max, -fp8_max),
            __builtin_amdgcn_fmed3f(v7 * inv_s, fp8_max, -fp8_max), 0, 0);
        weave_gstore_u2(quant_out_base + dense_group * 128ull + q_lane * 8u,
                        make_uint2(p0 | (p1 << 16u), p2 | (p3 << 16u)));
    }
}

// ============================================================================
// 1. STAGE 1 SMALL (BM=16, 32): 2-Stage (K=256, 4 k64 Halves) Deep Pipeline
// ============================================================================
template <unsigned kMXDL>
static __device__ __forceinline__ void weave_ep8_s1_small_half_mfma(
    const WeaveAgprI64x2 (&av)[kMXDL],
    const WeaveAgprI64x2 (&bg)[2],
    const WeaveAgprI64x2 (&bu)[2],
    const float (&sa_m)[kMXDL],
    float sb_g,
    float sb_u,
    WeaveAgprAcc4 (&gate_acc)[kMXDL][2],
    WeaveAgprAcc4 (&up_acc)[kMXDL][2])
{
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const float sab_g = sa_m[mx] * sb_g;
        const float sab_u = sa_m[mx] * sb_u;
        WeaveAgprF32x4 tg0, tg1, tu0, tu1;

        weave_mfma_f8_z(tg0, bg[0][0], av[mx][0]);
        weave_mfma_f8_z(tg1, bg[1][0], av[mx][0]);
        weave_mfma_f8_a(tg0, bg[0][1], av[mx][1]);
        weave_mfma_f8_a(tg1, bg[1][1], av[mx][1]);

        weave_mfma_f8_z(tu0, bu[0][0], av[mx][0]);
        weave_mfma_f8_z(tu1, bu[1][0], av[mx][0]);
        weave_agpr_prom_acc4(gate_acc[mx][0], tg0, sab_g);
        weave_mfma_f8_a(tu0, bu[0][1], av[mx][1]);
        weave_mfma_f8_a(tu1, bu[1][1], av[mx][1]);
        weave_agpr_prom_acc4(gate_acc[mx][1], tg1, sab_g);

        weave_agpr_prom_acc4(up_acc[mx][0], tu0, sab_u);
        weave_agpr_prom_acc4(up_acc[mx][1], tu1, sab_u);
    }
}

template <unsigned kMXDL>
static __device__ __forceinline__ void weave_ep8_s1_small_k128_mfma(
    const WeaveAgprI64x2 (&av0)[kMXDL],
    const WeaveAgprI64x2 (&av1)[kMXDL],
    const WeaveAgprI64x2 (&bg0)[2],
    const WeaveAgprI64x2 (&bu0)[2],
    const WeaveAgprI64x2 (&bg1)[2],
    const WeaveAgprI64x2 (&bu1)[2],
    const float (&sa_m)[kMXDL],
    float sb_g,
    float sb_u,
    WeaveAgprAcc4 (&gate_acc)[kMXDL][2],
    WeaveAgprAcc4 (&up_acc)[kMXDL][2])
{
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const float sab_g = sa_m[mx] * sb_g;
        const float sab_u = sa_m[mx] * sb_u;
        WeaveAgprF32x4 tg0, tg1, tu0, tu1;

        weave_mfma_f8_z(tg0, bg0[0][0], av0[mx][0]);
        weave_mfma_f8_z(tg1, bg0[1][0], av0[mx][0]);
        weave_mfma_f8_a(tg0, bg0[0][1], av0[mx][1]);
        weave_mfma_f8_a(tg1, bg0[1][1], av0[mx][1]);
        weave_mfma_f8_a(tg0, bg1[0][0], av1[mx][0]);
        weave_mfma_f8_a(tg1, bg1[1][0], av1[mx][0]);
        weave_mfma_f8_a(tg0, bg1[0][1], av1[mx][1]);
        weave_mfma_f8_a(tg1, bg1[1][1], av1[mx][1]);

        weave_mfma_f8_z(tu0, bu0[0][0], av0[mx][0]);
        weave_mfma_f8_z(tu1, bu0[1][0], av0[mx][0]);
        weave_mfma_f8_a(tu0, bu0[0][1], av0[mx][1]);
        weave_mfma_f8_a(tu1, bu0[1][1], av0[mx][1]);
        weave_agpr_prom_acc4(gate_acc[mx][0], tg0, sab_g);
        weave_agpr_prom_acc4(gate_acc[mx][1], tg1, sab_g);
        weave_mfma_f8_a(tu0, bu1[0][0], av1[mx][0]);
        weave_mfma_f8_a(tu1, bu1[1][0], av1[mx][0]);
        weave_mfma_f8_a(tu0, bu1[0][1], av1[mx][1]);
        weave_mfma_f8_a(tu1, bu1[1][1], av1[mx][1]);

        weave_agpr_prom_acc4(up_acc[mx][0], tu0, sab_u);
        weave_agpr_prom_acc4(up_acc[mx][1], tu1, sab_u);
    }
}

template <unsigned kBM>
static __device__ __forceinline__ void weave_ep8_s1_small_deep(
    const int32_t* __restrict__ s_ids_tile,
    int32_t expert_id,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base,
    const float* __restrict__ b_scale_base,
    uint8_t* __restrict__ quant_out_base,
    float* __restrict__ quant_scale_base,
    unsigned row_offset,
    unsigned valid_rows,
    unsigned tile_n,
    unsigned num_tokens,
    unsigned route_rows,
    unsigned N,
    unsigned K,
    unsigned char* arena)
{
    static_assert(kBM == 16u || kBM == 32u);
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kMXDL = kBM / 16u;
    constexpr unsigned kTokOff = 16384u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu)
            : num_tokens;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u    = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint32_t nk_bytes = __builtin_amdgcn_readfirstlane(N * K);
    const uint8_t* b_gate_exp = b_base + static_cast<uint64_t>(exp_u) * (static_cast<uint64_t>(nk_bytes) * 2ull);

    const uint64_t expert_bs_stride = static_cast<uint64_t>(n_blocks) * 2ull * num_k128;
    const float* bs_gate_ptr = b_scale_base + static_cast<uint64_t>(exp_u) * expert_bs_stride
        + static_cast<uint64_t>(tile_n) * num_k128;
    const uint32_t bs_up_stride = __builtin_amdgcn_readfirstlane(n_blocks * num_k128);
    WeaveAgprConstAs4* bs_gate_s = weave_agpr_make_as4_f32(bs_gate_ptr);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(num_tokens * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(num_tokens * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(nk_bytes * 2u);
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_gate_exp, b_limit);

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

    WeaveAgprAcc4 gate_acc[kMXDL][2];
    WeaveAgprAcc4 up_acc[kMXDL][2];
    uint32_t a_voff[kMXDL];
    uint32_t sa_voff[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        weave_agpr_acc_zero(gate_acc[mx][0]); weave_agpr_acc_zero(gate_acc[mx][1]);
        weave_agpr_acc_zero(up_acc[mx][0]);   weave_agpr_acc_zero(up_acc[mx][1]);
        const unsigned r = mx * 16u + m_lane;
        const uint32_t tok = lds_tok[r];
        const bool ok = (r < valid_rows) && (tok < num_tokens);
        a_voff[mx]  = ok ? (tok * K + k_grp * 16u) : a_limit;
        sa_voff[mx] = ok ? (tok * num_k128 * 4u) : sa_limit;
    }

    auto load_s1_half = [&](unsigned k64_idx, WeaveAgprI64x2 (&av)[kMXDL],
                            WeaveAgprI64x2 (&bg)[2], WeaveAgprI64x2 (&bu)[2]) {
        const uint32_t ak = k64_idx * 64u;
        const uint32_t bk = k64_idx * 1024u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av[mx] = weave_ep8_ld_i64x2(a_rsrc, a_voff[mx], ak);
        }
        bg[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk);
        bg[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + b_nstride);
        bu[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk);
        bu[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk + b_nstride);
    };

    auto load_s1_scales = [&](unsigned k128_idx, float (&sa)[kMXDL], float& sbg, float& sbu) {
        const uint32_t sak = k128_idx * 4u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            sa[mx] = weave_ep8_ld_f32(sa_rsrc, sa_voff[mx], sak);
        }
        sbg = bs_gate_s[k128_idx];
        sbu = bs_gate_s[bs_up_stride + k128_idx];
    };

    if (num_k128 >= 2u) {
        WeaveAgprI64x2 av0_c[kMXDL], av1_c[kMXDL], bg0_c[2], bu0_c[2], bg1_c[2], bu1_c[2];
        WeaveAgprI64x2 av0_n[kMXDL], av1_n[kMXDL], bg0_n[2], bu0_n[2], bg1_n[2], bu1_n[2];
        float sa_c[kMXDL], sa_n[kMXDL], sbg_c, sbu_c, sbg_n, sbu_n;

        load_s1_half(0u, av0_c, bg0_c, bu0_c);
        load_s1_scales(0u, sa_c, sbg_c, sbu_c);
        load_s1_half(1u, av1_c, bg1_c, bu1_c);
        load_s1_half(2u, av0_n, bg0_n, bu0_n);
        load_s1_scales(1u, sa_n, sbg_n, sbu_n);
        load_s1_half(3u, av1_n, bg1_n, bu1_n);

        #pragma clang loop unroll(disable)
        for (unsigned k128 = 0u; k128 + 2u < num_k128; ++k128) {
            const unsigned nn = k128 + 2u;
            weave_ep8_s1_small_k128_mfma<kMXDL>(av0_c, av1_c, bg0_c, bu0_c, bg1_c, bu1_c, sa_c, sbg_c, sbu_c, gate_acc, up_acc);
            load_s1_half(nn * 2u + 0u, av0_c, bg0_c, bu0_c);
            float sa_nn[kMXDL], sbg_nn, sbu_nn;
            load_s1_scales(nn, sa_nn, sbg_nn, sbu_nn);
            load_s1_half(nn * 2u + 1u, av1_c, bg1_c, bu1_c);

            #pragma unroll
            for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                const WeaveAgprI64x2 t0 = av0_c[mx]; av0_c[mx] = av0_n[mx]; av0_n[mx] = t0;
                const WeaveAgprI64x2 t1 = av1_c[mx]; av1_c[mx] = av1_n[mx]; av1_n[mx] = t1;
                sa_c[mx] = sa_n[mx]; sa_n[mx] = sa_nn[mx];
            }
            #pragma unroll
            for (unsigned nx = 0u; nx < 2u; ++nx) {
                const WeaveAgprI64x2 g0 = bg0_c[nx]; bg0_c[nx] = bg0_n[nx]; bg0_n[nx] = g0;
                const WeaveAgprI64x2 u0 = bu0_c[nx]; bu0_c[nx] = bu0_n[nx]; bu0_n[nx] = u0;
                const WeaveAgprI64x2 g1 = bg1_c[nx]; bg1_c[nx] = bg1_n[nx]; bg1_n[nx] = g1;
                const WeaveAgprI64x2 u1 = bu1_c[nx]; bu1_c[nx] = bu1_n[nx]; bu1_n[nx] = u1;
            }
            sbg_c = sbg_n; sbu_c = sbu_n;
            sbg_n = sbg_nn; sbu_n = sbu_nn;
        }
        weave_ep8_s1_small_k128_mfma<kMXDL>(av0_c, av1_c, bg0_c, bu0_c, bg1_c, bu1_c, sa_c, sbg_c, sbu_c, gate_acc, up_acc);
        weave_ep8_s1_small_k128_mfma<kMXDL>(av0_n, av1_n, bg0_n, bu0_n, bg1_n, bu1_n, sa_n, sbg_n, sbu_n, gate_acc, up_acc);
    } else {
        WeaveAgprI64x2 av0[kMXDL], av1[kMXDL], bg0[2], bu0[2], bg1[2], bu1[2];
        float sa[kMXDL], sbg, sbu;
        load_s1_half(0u, av0, bg0, bu0);
        load_s1_scales(0u, sa, sbg, sbu);
        load_s1_half(1u, av1, bg1, bu1);
        weave_ep8_s1_small_k128_mfma<kMXDL>(av0, av1, bg0, bu0, bg1, bu1, sa, sbg, sbu, gate_acc, up_acc);
    }

    WeaveLdsU16* lds_q = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned q_row = tid >> 4u;
    const unsigned q_lane = tid & 15u;
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const unsigned col = (wave_idx * 2u + nx) * 16u + k_grp * 4u;
            const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].lo[0]) * up_acc[mx][nx].lo[0])) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].lo[1]) * up_acc[mx][nx].lo[1])) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].hi[0]) * up_acc[mx][nx].hi[0])) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].hi[1]) * up_acc[mx][nx].hi[1])) << 16u);
            *reinterpret_cast<WeaveLdsU2*>(lds_q + r * 128u + col) = make_uint2(p0, p1);
        }
    }
    weave_4wave_lds_barrier_65440(arena);

    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (valid) raw = *reinterpret_cast<const WeaveLdsU4*>(lds_q + r * 128u + q_lane * 8u);
        weave_ep8_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

// ============================================================================
// 2. STAGE 1 BM=64 (1x4 Cooperative A-LDS + Full 512-Cycle B_next & A_next Prefetch)
//    LDS = 17,664 B (< 32 KB); 1.0x A load, 1.0x B load, 0 unprefetched stalls!
