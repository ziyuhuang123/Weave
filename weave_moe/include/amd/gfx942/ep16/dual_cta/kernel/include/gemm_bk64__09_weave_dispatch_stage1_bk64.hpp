    weave_4wave_lds_barrier_65440(arena);
    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        #pragma unroll
        for (unsigned nx = 0u; nx < kNXDL; ++nx) {
            const unsigned col = (wave_idx * 2u + nx) * 16u + k_grp * 4u;
            const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][0] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][1] * weight)) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][2] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][3] * weight)) << 16u);
            const unsigned c8 = (col >> 2u) ^ (r & 7u);
            *reinterpret_cast<WeaveLdsU2*>(lds_c + r * 128u + c8 * 4u) = make_uint2(p0, p1);
        }
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned c_row = tid >> 4u;
    const unsigned c_lane = tid & 15u;
    #pragma clang loop unroll(disable)
    for (unsigned r0 = 0u; r0 < kBM; r0 += 16u) {
        const unsigned r = r0 + c_row;
        const uint32_t tok_m = lds_tok[r];
        if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
            const unsigned c8_0 = (c_lane * 2u + 0u) ^ (r & 7u);
            const unsigned c8_1 = (c_lane * 2u + 1u) ^ (r & 7u);
            const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 128u + c8_0 * 4u);
            const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 128u + c8_1 * 4u);
            weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n * 128u + c_lane * 8u, make_uint4(u0.x, u0.y, u1.x, u1.y));
        }
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

#include "gemm_stage1_1x4.hpp"  // GEMM1X4 GEMM1 1x4 BM 16/32/64 body (GEMM1X4_G1_BODY / GEMM1X4_G1_BM32 / GEMM1X4_DYN_BM)
#include "gemm_s2_bn256.hpp"  // GEMM1X4 GEMM2 1x4 BN=256 body (used only when GEMM1X4_G2_BN256 != 0)
#include "gemm_s2_bn512.hpp"  // GEMM1X4 GEMM2 1x4 BN=512 body (used only when GEMM1X4_G2_BN512 != 0)
#include "gemm_s2_bn384.hpp"  // GEMM1X4 GEMM2 1x4 BN=384 body (used only when GEMM1X4_G2_BN384 != 0)
#include "dual_cta_s2_prefetch.hpp"  // V61 GEMM2 1x4 distance-2 pipeline (used only when V61_G2_1X4 == 2)
#include "weave_gemm_400t.hpp"

template <unsigned kBM>
__device__ __forceinline__ void weave_dispatch_stage1_bk64(
    const int32_t* __restrict__ s_ids,
    int32_t expert_id,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base,
    const float* __restrict__ b_scale_base,
    uint16_t* __restrict__ stage1_tmp_bf16,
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
    if constexpr (kBM == 16u || kBM == 32u) {
        (void)stage1_tmp_bf16;
        weave_s1_small_dispatch<kBM>(s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n, num_tokens, route_rows, N, K, arena);
    } else if constexpr (kBM == 64u || kBM == 128u) {
        (void)stage1_tmp_bf16;
        weave_s1_400t_2x2<kBM>(s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n, num_tokens, route_rows, N, K, arena);
    } else {
        static_assert(kBM == 256u);
        weave_s1_true_bm256(s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            stage1_tmp_bf16, quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n, num_tokens, route_rows, N, K, arena);
    }
}

template <unsigned kBM>
__device__ __forceinline__ void weave_dispatch_stage2_bk64(
    const int32_t* __restrict__ s2_ids,
    int32_t expert_id,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base,
    const float* __restrict__ b_scale_base,
    const float* __restrict__ weights,
    uint16_t* __restrict__ c_out_base,
    unsigned row_offset,
    unsigned valid_rows,
    unsigned tile_n,
    unsigned route_rows,
    unsigned N,
    unsigned K,
    unsigned char* arena,
    const unsigned* row_dir = nullptr,
    const uint64_t* peer_tab = nullptr,
    const uint64_t* node_tab = nullptr,
    unsigned node_row_base = 0u,
    unsigned my_node = 0u)
{
    if constexpr (kBM == 16u || kBM == 32u) {
        weave_s2_small_dispatch<kBM>(s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            weights, c_out_base, row_offset, valid_rows, tile_n, route_rows, N, K, arena);
    } else if constexpr (kBM == 64u || kBM == 128u) {
        weave_s2_400t_2x2<kBM>(s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            weights, c_out_base, row_offset, valid_rows, tile_n, route_rows, N, K, arena,
            row_dir, peer_tab, node_tab, node_row_base, my_node);
    } else {
        static_assert(kBM == 256u);
        weave_s2_true_bm256(s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            weights, c_out_base, row_offset, valid_rows, tile_n, route_rows, N, K, arena);
    }
}

// ============================================================================
// Barrier-Free BN=64 Stage-2 Kernel for BM in {16, 32, 64} (1x4 Waves, kNXDL=1!)
// Doubles CTA parallelism across 80 CUs at S<=1024 AND makes BM=64 S2 100% barrier-free!
// ============================================================================
template <unsigned kBM>
__device__ __forceinline__ void weave_s2_small_1x4_bn64(
    const int32_t* __restrict__ s2_ids_tile,
    int32_t expert_id,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base,
    const float* __restrict__ b_scale_base,
    const float* __restrict__ weights_tile,
    uint16_t* __restrict__ c_out_base,
    unsigned row_offset,
    unsigned valid_rows,
    unsigned tile_n64,
    unsigned route_rows,
    unsigned N,
    unsigned K,
    unsigned char* arena)
{
    static_assert(kBM == 16u || kBM == 32u || kBM == 64u);
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kMXDL = kBM / 16u;
    constexpr unsigned kTokenCacheOffset = 16384u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokenCacheOffset);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows) ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu) : route_rows;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = K >> 7u;
    const unsigned num_k64 = K >> 6u;
    const unsigned n_blocks128 = N >> 7u;
    const unsigned tile_n128 = tile_n64 >> 1u;
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * N * K;
    const float* bs_row = b_scale_base + (static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * n_blocks128 + tile_n128) * num_k128;

    const unsigned n16_col = tile_n64 * 4u + wave_idx;

    WeaveFloat4 acc[kMXDL];
    uint32_t a_m_off[kMXDL];
    uint32_t sa_m_off[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        acc[mx] = {0,0,0,0};
        const unsigned r = mx * 16u + m_lane;
        const uint32_t tok = lds_tok[r];
        const bool ok = (r < valid_rows) && (tok < route_rows);
        a_m_off[mx]  = ok ? (tok * K + k_grp * 16u) : 0xffffffffu;
        sa_m_off[mx] = ok ? (tok * num_k128) : 0xffffffffu;
    }

    auto s2_bn64_half = [&](const uint4 (&av)[kMXDL], const uint4& bc, const float (&sam)[kMXDL], float sbc) {
        const int64_t b_lo = weave_pack_i64(bc.x, bc.y);
        const int64_t b_hi = weave_pack_i64(bc.z, bc.w);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const int64_t a0 = weave_pack_i64(av[mx].x, av[mx].y);
            const int64_t a1 = weave_pack_i64(av[mx].z, av[mx].w);
            WeaveFloat4 t0 = {0,0,0,0};
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b_lo, a0, t0, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b_hi, a1, t0, 0, 0, 0);
            acc[mx] += t0 * (sam[mx] * sbc);
        }
    };

    auto load_half = [&](unsigned k64_idx, uint4 (&av)[kMXDL], uint4& bc) {
        const uint32_t ak = k64_idx * 64u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak) : make_uint4(0,0,0,0);
        }
        const uint64_t boff = ((static_cast<uint64_t>(n16_col) * num_k64 + k64_idx) * 64ull + lane) * 16ull;
        bc = weave_gload_u4(b_exp + boff);
    };

    auto load_scales = [&](unsigned k128_idx, float (&sa)[kMXDL], float& sb) {
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            sa[mx] = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx] + k128_idx] : 0.0f;
        }
        sb = weave_as1_arr(bs_row)[k128_idx];
    };

    auto s2_bn64_k128 = [&](const uint4 (&av0)[kMXDL], const uint4 (&av1)[kMXDL],
                            const uint4& b0, const uint4& b1, const float (&sam)[kMXDL], float sbc) {
        const int64_t b0_lo = weave_pack_i64(b0.x, b0.y), b0_hi = weave_pack_i64(b0.z, b0.w);
        const int64_t b1_lo = weave_pack_i64(b1.x, b1.y), b1_hi = weave_pack_i64(b1.z, b1.w);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const int64_t a00 = weave_pack_i64(av0[mx].x, av0[mx].y), a01 = weave_pack_i64(av0[mx].z, av0[mx].w);
            const int64_t a10 = weave_pack_i64(av1[mx].x, av1[mx].y), a11 = weave_pack_i64(av1[mx].z, av1[mx].w);
            WeaveFloat4 t0 = {0,0,0,0};
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_lo, a00, t0, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_hi, a01, t0, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_lo, a10, t0, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_hi, a11, t0, 0, 0, 0);
            acc[mx] += t0 * (sam[mx] * sbc);
        }
    };
    if ((num_k128 >= 2u) && ((num_k128 & 1u) == 0u)) {
        uint4 av0_a[kMXDL], av1_a[kMXDL], b0_a, b1_a; float sa_a[kMXDL], sb_a;
        uint4 av0_b[kMXDL], av1_b[kMXDL], b0_b, b1_b; float sa_b[kMXDL], sb_b;
        load_half(0u, av0_a, b0_a); load_scales(0u, sa_a, sb_a); load_half(1u, av1_a, b1_a);
        load_half(2u, av0_b, b0_b); load_scales(1u, sa_b, sb_b); load_half(3u, av1_b, b1_b);

        #pragma clang loop unroll(disable)
        for (unsigned kb = 0u; kb + 2u < num_k128; kb += 2u) {
            s2_bn64_k128(av0_a, av1_a, b0_a, b1_a, sa_a, sb_a);
            load_half((kb + 2u) * 2u + 0u, av0_a, b0_a); load_scales(kb + 2u, sa_a, sb_a); load_half((kb + 2u) * 2u + 1u, av1_a, b1_a);

            s2_bn64_k128(av0_b, av1_b, b0_b, b1_b, sa_b, sb_b);
            load_half((kb + 3u) * 2u + 0u, av0_b, b0_b); load_scales(kb + 3u, sa_b, sb_b); load_half((kb + 3u) * 2u + 1u, av1_b, b1_b);
        }
        s2_bn64_k128(av0_a, av1_a, b0_a, b1_a, sa_a, sb_a);
        s2_bn64_k128(av0_b, av1_b, b0_b, b1_b, sa_b, sb_b);
    } else {
        #pragma clang loop unroll(disable)
        for (unsigned kb = 0u; kb < num_k128; ++kb) {
            uint4 av0[kMXDL], av1[kMXDL], b0, b1;
            float sa[kMXDL], sb;
            load_half(kb * 2u + 0u, av0, b0); load_scales(kb, sa, sb); load_half(kb * 2u + 1u, av1, b1);
            s2_bn64_k128(av0, av1, b0, b1, sa, sb);
        }
    }

    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned h_row = tid >> 3u;
    const unsigned h_lane = tid & 7u;
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        const unsigned col = wave_idx * 16u + k_grp * 4u;
        const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][0] * weight)) |
            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][1] * weight)) << 16u);
        const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][2] * weight)) |
            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][3] * weight)) << 16u);
        const unsigned c8 = (col >> 2u) ^ (r & 7u);
        *reinterpret_cast<WeaveLdsU2*>(lds_c + r * 64u + c8 * 4u) = make_uint2(p0, p1);
    }
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned r0 = 0u; r0 < kBM; r0 += 32u) {
        const unsigned r = r0 + h_row;
        if (r < kBM) {
            const uint32_t tok_m = lds_tok[r];
            if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
                const unsigned c8_0 = (h_lane * 2u + 0u) ^ (r & 7u);
                const unsigned c8_1 = (h_lane * 2u + 1u) ^ (r & 7u);
                const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 64u + c8_0 * 4u);
                const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 64u + c8_1 * 4u);
                weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n64 * 64u + h_lane * 8u, make_uint4(u0.x, u0.y, u1.x, u1.y));
            }
        }
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}
