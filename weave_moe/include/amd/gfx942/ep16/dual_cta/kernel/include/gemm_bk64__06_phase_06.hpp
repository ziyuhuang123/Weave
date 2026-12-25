    auto load_k128 = [&](unsigned kb, uint4 (&av0)[kMXDL], uint4 (&av1)[kMXDL],
                         uint4 (&b0)[2], uint4 (&b1)[2], float (&sa)[kMXDL], float& sb) {
        const uint32_t ak = kb * 128u;
        const uint64_t bk = static_cast<uint64_t>(kb) * 2048ull;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
#if V60_L3_SMALL_RAW_SC1   // OFF: the raw flat `global_load ... sc1` below page-faults on silicon
            av0[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4_sc1(a_base + a_m_off[mx] + ak) : make_uint4(0,0,0,0);
            av1[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4_sc1(a_base + a_m_off[mx] + ak + 64u) : make_uint4(0,0,0,0);
            sa[mx]  = (sa_m_off[mx] != 0xffffffffu) ? weave_gload_f32_sc1(a_scale_base + sa_m_off[mx] + kb) : 0.0f;
#else
            av0[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak) : make_uint4(0,0,0,0);
            av1[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak + 64u) : make_uint4(0,0,0,0);
            sa[mx]  = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx] + kb] : 0.0f;
#endif
        }
        b0[0] = weave_gload_u4(b_exp + b_col_off[0] + bk);
        b0[1] = weave_gload_u4(b_exp + b_col_off[1] + bk);
        b1[0] = weave_gload_u4(b_exp + b_col_off[0] + bk + 1024ull);
        b1[1] = weave_gload_u4(b_exp + b_col_off[1] + bk + 1024ull);
        sb = weave_as1_arr(bs_row)[kb];
    };

    if constexpr (kBM == 16u) {
        // 4-Stage Zero-Copy Unrolled K=512 Pipeline (104 VGPRs total, 18 global_load_dwordx4/wave in flight!)
        if ((num_k128 >= 4u) && ((num_k128 & 3u) == 0u)) {
            uint4 av0_0[1], av1_0[1], b0_0[2], b1_0[2]; float sa_0[1], sb_0;
            uint4 av0_1[1], av1_1[1], b0_1[2], b1_1[2]; float sa_1[1], sb_1;
            uint4 av0_2[1], av1_2[1], b0_2[2], b1_2[2]; float sa_2[1], sb_2;
            uint4 av0_3[1], av1_3[1], b0_3[2], b1_3[2]; float sa_3[1], sb_3;

            load_k128(0u, av0_0, av1_0, b0_0, b1_0, sa_0, sb_0);
            load_k128(1u, av0_1, av1_1, b0_1, b1_1, sa_1, sb_1);
            load_k128(2u, av0_2, av1_2, b0_2, b1_2, sa_2, sb_2);
            load_k128(3u, av0_3, av1_3, b0_3, b1_3, sa_3, sb_3);

            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb + 4u < num_k128; kb += 4u) {
                weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_0, av1_0, b0_0, b1_0, sa_0, sb_0, acc);
                load_k128(kb + 4u, av0_0, av1_0, b0_0, b1_0, sa_0, sb_0);

                weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_1, av1_1, b0_1, b1_1, sa_1, sb_1, acc);
                load_k128(kb + 5u, av0_1, av1_1, b0_1, b1_1, sa_1, sb_1);

                weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_2, av1_2, b0_2, b1_2, sa_2, sb_2, acc);
                load_k128(kb + 6u, av0_2, av1_2, b0_2, b1_2, sa_2, sb_2);

                weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_3, av1_3, b0_3, b1_3, sa_3, sb_3, acc);
                load_k128(kb + 7u, av0_3, av1_3, b0_3, b1_3, sa_3, sb_3);
            }
            weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_0, av1_0, b0_0, b1_0, sa_0, sb_0, acc);
            weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_1, av1_1, b0_1, b1_1, sa_1, sb_1, acc);
            weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_2, av1_2, b0_2, b1_2, sa_2, sb_2, acc);
            weave_s2_direct_reg_k128_mfma<1u, 2u>(av0_3, av1_3, b0_3, b1_3, sa_3, sb_3, acc);
        } else {
            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb < num_k128; ++kb) {
                uint4 av0[1], av1[1], b0[2], b1[2]; float sa[1], sb;
                load_k128(kb, av0, av1, b0, b1, sa, sb);
                weave_s2_direct_reg_k128_mfma<1u, 2u>(av0, av1, b0, b1, sa, sb, acc);
            }
        }
    } else {
        // 2-Stage Zero-Copy Unrolled K=256 Pipeline for BM=32 (80 VGPRs total!)
        if ((num_k128 >= 2u) && ((num_k128 & 1u) == 0u)) {
            uint4 av0_a[2], av1_a[2], b0_a[2], b1_a[2]; float sa_a[2], sb_a;
            uint4 av0_b[2], av1_b[2], b0_b[2], b1_b[2]; float sa_b[2], sb_b;
            load_k128(0u, av0_a, av1_a, b0_a, b1_a, sa_a, sb_a);
            load_k128(1u, av0_b, av1_b, b0_b, b1_b, sa_b, sb_b);

            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb + 2u < num_k128; kb += 2u) {
                weave_s2_direct_reg_k128_mfma<2u, 2u>(av0_a, av1_a, b0_a, b1_a, sa_a, sb_a, acc);
                load_k128(kb + 2u, av0_a, av1_a, b0_a, b1_a, sa_a, sb_a);

                weave_s2_direct_reg_k128_mfma<2u, 2u>(av0_b, av1_b, b0_b, b1_b, sa_b, sb_b, acc);
                load_k128(kb + 3u, av0_b, av1_b, b0_b, b1_b, sa_b, sb_b);
            }
            weave_s2_direct_reg_k128_mfma<2u, 2u>(av0_a, av1_a, b0_a, b1_a, sa_a, sb_a, acc);
            weave_s2_direct_reg_k128_mfma<2u, 2u>(av0_b, av1_b, b0_b, b1_b, sa_b, sb_b, acc);
        } else {
            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb < num_k128; ++kb) {
                uint4 av0[2], av1[2], b0[2], b1[2]; float sa[2], sb;
                load_k128(kb, av0, av1, b0, b1, sa, sb);
                weave_s2_direct_reg_k128_mfma<2u, 2u>(av0, av1, b0, b1, sa, sb, acc);
            }
        }
    }

    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned c_row = tid >> 4u;
    const unsigned c_lane = tid & 15u;
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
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
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + c_row;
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

template <unsigned kBM>
__device__ __forceinline__ void weave_s1_small_dispatch(
    const int32_t* __restrict__ s_ids, int32_t expert_id,
    const uint8_t* __restrict__ a_base, const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base, const float* __restrict__ b_scale_base,
    uint8_t* __restrict__ quant_out_base, float* __restrict__ quant_scale_base,
    unsigned row_offset, unsigned valid_rows, unsigned tile_n,
    unsigned num_tokens, unsigned route_rows, unsigned N, unsigned K, unsigned char* arena)
{
    weave_s1_small_1x4_zc2<kBM>(s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
        quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n, num_tokens, route_rows, N, K, arena);
}

template <unsigned kBM>
__device__ __forceinline__ void weave_s2_small_dispatch(
    const int32_t* __restrict__ s2_ids, int32_t expert_id,
    const uint8_t* __restrict__ a_base, const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base, const float* __restrict__ b_scale_base,
    const float* __restrict__ weights, uint16_t* __restrict__ c_out_base,
    unsigned row_offset, unsigned valid_rows, unsigned tile_n,
    unsigned route_rows, unsigned N, unsigned K, unsigned char* arena)
{
    weave_s2_small_1x4_zc<kBM>(s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
        weights, c_out_base, row_offset, valid_rows, tile_n, route_rows, N, K, arena);
}

template <unsigned kBM>
__device__ __forceinline__ void weave_s1_true_bm64_dispatch(
    const int32_t* __restrict__ s_ids, int32_t expert_id,
    const uint8_t* __restrict__ a_base, const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base, const float* __restrict__ b_scale_base,
    uint8_t* __restrict__ quant_out_base, float* __restrict__ quant_scale_base,
    unsigned row_offset, unsigned valid_rows, unsigned tile_n,
    unsigned num_tokens, unsigned route_rows, unsigned N, unsigned K, unsigned char* arena)
{
    if constexpr (kBM == 64u) {
        weave_s1_true_bm64_singlepass(s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n, num_tokens, route_rows, N, K, arena);
    } else {
        weave_s1_true_bm64_bm128<128u>(s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n, num_tokens, route_rows, N, K, arena);
    }
}
template <unsigned kBM>
__device__ __forceinline__ void weave_s2_true_bm64_bm128(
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
    unsigned tile_n,
    unsigned route_rows,
    unsigned N,
    unsigned K,
    unsigned char* arena)
{
    static_assert(kBM == 64u || kBM == 128u);
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kMXDL = kBM / 32u;
    constexpr unsigned kNXDL = 4u;
    constexpr unsigned kAPasses = kBM / 64u;
    constexpr unsigned kAStageBytes = kBM * 64u;
    constexpr unsigned kBStageBytes = 8192u;
    constexpr unsigned kBBaseOff = 2u * kAStageBytes;
    constexpr unsigned kSaBaseOff = (kBM == 64u) ? 16384u : 32768u;
    constexpr unsigned kTokOff = (kBM == 64u) ? 17408u : 33792u;

    const unsigned mw = wave_idx >> 1u;
    const unsigned nw = wave_idx & 1u;
    const unsigned row_base_w = mw * (kBM / 2u);
    const unsigned b_chunk_w  = nw * 4u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows) ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu) : route_rows;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = K >> 7u;
    const unsigned num_k64 = K >> 6u;
    const unsigned n_blocks = N >> 7u;
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * N * K;
    const float* bs_row = b_scale_base + (static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * n_blocks + tile_n) * num_k128;

    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_roff[kAPasses];
    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_roff[ap] = ((r < valid_rows) && (tok < route_rows)) ? (tok * K + a_c16 * 16u) : 0xffffffffu;
    }
    const bool sa_active = (tid < kBM);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : route_rows;
    const uint32_t sa_roff = ((tid < valid_rows) && sa_active && (tok_sa < route_rows)) ? (tok_sa * num_k128) : 0xffffffffu;

    WeaveFloat4 acc[kMXDL][kNXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        #pragma unroll
        for (unsigned nx = 0u; nx < kNXDL; ++nx) acc[mx][nx] = {0,0,0,0};
    }

    const unsigned n16_b0 = tile_n * 8u + wave_idx;
    const unsigned n16_b1 = tile_n * 8u + 4u + wave_idx;

    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint4 av = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap]) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<WeaveLdsU4*>(lds + r * 64u + (a_c16 ^ ((r >> 1u) & 3u)) * 16u) = av;
    }
    *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + wave_idx * 1024u + lane * 16u) =
        weave_gload_u4(b_exp + (static_cast<uint64_t>(n16_b0) * num_k64 * 64ull + lane) * 16ull);
    *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + (4u + wave_idx) * 1024u + lane * 16u) =
        weave_gload_u4(b_exp + (static_cast<uint64_t>(n16_b1) * num_k64 * 64ull + lane) * 16ull);
    if (sa_active) {
        reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff] : 0.0f;
    }
    float sb_cur = weave_as1_arr(bs_row)[0];
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned k64 = 0u; k64 + 1u < num_k64; ++k64) {
        const unsigned next_k64 = k64 + 1u;
        const unsigned next_sidx = next_k64 >> 1u;

        uint4 a_next[kAPasses];
        const uint32_t ak_off = next_k64 * 64u;
        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            a_next[ap] = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap] + ak_off) : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint4 b0_next = weave_gload_u4(
            b_exp + ((static_cast<uint64_t>(n16_b0) * num_k64 + next_k64) * 64ull + lane) * 16ull);
        const uint4 b1_next = weave_gload_u4(
            b_exp + ((static_cast<uint64_t>(n16_b1) * num_k64 + next_k64) * 64ull + lane) * 16ull);
        const float sa_next = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff + next_sidx] : 0.0f;
        const float sb_next = weave_as1_arr(bs_row)[next_sidx];

        const unsigned cur_st = k64 & 1u;
        weave_lds_s2_k64_mfma_range<0u, kMXDL, kNXDL>(
            lds + cur_st * kAStageBytes,
            lds + kBBaseOff + cur_st * kBStageBytes,
            reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u),
            row_base_w, b_chunk_w, lane, m_lane, k_grp, sb_cur, acc);

        const unsigned nxt_st = next_k64 & 1u;
        WeaveLdsU8* lds_a_nxt = lds + nxt_st * kAStageBytes;
        WeaveLdsU8* lds_b_nxt = lds + kBBaseOff + nxt_st * kBStageBytes;
        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            const unsigned r = ap * 64u + a_r64;
            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + r * 64u + (a_c16 ^ ((r >> 1u) & 3u)) * 16u) = a_next[ap];
        }
        *reinterpret_cast<WeaveLdsU4*>(lds_b_nxt + wave_idx * 1024u + lane * 16u) = b0_next;
        *reinterpret_cast<WeaveLdsU4*>(lds_b_nxt + (4u + wave_idx) * 1024u + lane * 16u) = b1_next;
        if (sa_active) {
            reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + nxt_st * 512u)[tid] = sa_next;
        }
        sb_cur = sb_next;
        weave_4wave_lds_barrier_65440(arena);
    }

    {
        const unsigned cur_st = (num_k64 - 1u) & 1u;
        weave_lds_s2_k64_mfma_range<0u, kMXDL, kNXDL>(
            lds + cur_st * kAStageBytes,
            lds + kBBaseOff + cur_st * kBStageBytes,
            reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u),
            row_base_w, b_chunk_w, lane, m_lane, k_grp, sb_cur, acc);
    }

    weave_4wave_lds_barrier_65440(arena);
    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = row_base_w + mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        #pragma unroll
        for (unsigned nx = 0u; nx < kNXDL; ++nx) {
            const unsigned col = (b_chunk_w + nx) * 16u + k_grp * 4u;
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

// ============================================================================
// TIER 5: TRUE BM = 256 (4x1 M-Stacked Wave Layout: Wave w=0..3 owns 64 rows!)
// Split-A prefetch reuses 8 VGPRs across mx=0..1 and mx=2..3 -> ZERO VGPR SPILL!
// ============================================================================
__device__ __forceinline__ void weave_s1_true_bm256(
    const int32_t* __restrict__ s_ids_tile,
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
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kMXDL = 4u;
    constexpr unsigned kNXDL = 2u;
    constexpr unsigned kAStageBytes = 16384u;
    constexpr unsigned kBBaseOff = 32768u;
    constexpr unsigned kBStageBytes = 4096u;
    constexpr unsigned kSaBaseOff = 40960u;
    constexpr unsigned kTokOff = 43008u;

    const unsigned row_base_w = wave_idx * 64u;
    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    lds_tok[tid] = (tid < valid_rows) ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu) : num_tokens;
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = K >> 7u;
    const unsigned num_k64 = K >> 6u;
    const unsigned n_blocks = N >> 7u;
    const uint64_t expert_b_bytes = static_cast<uint64_t>(N) * K * 2ull;
    const uint8_t* b_gate_exp = b_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * expert_b_bytes;
    const uint8_t* b_up_exp = b_gate_exp + static_cast<uint64_t>(N) * K;
    const uint64_t expert_bs_stride = static_cast<uint64_t>(n_blocks) * 2ull * num_k128;
    const float* bs_gate_row = b_scale_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * expert_bs_stride + static_cast<uint64_t>(tile_n) * num_k128;
    const float* bs_up_row = bs_gate_row + static_cast<uint64_t>(n_blocks) * num_k128;

