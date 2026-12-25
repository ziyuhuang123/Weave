    if (num_k128 >= 3u) {
        WeaveAgprI64x2 av0_0[kMXDL], av1_0[kMXDL], b0_0[2], b1_0[2];
        WeaveAgprI64x2 av0_1[kMXDL], av1_1[kMXDL], b0_1[2], b1_1[2];
        WeaveAgprI64x2 av0_2[kMXDL], av1_2[kMXDL], b0_2[2], b1_2[2];
        float sa_0[kMXDL], sa_1[kMXDL], sa_2[kMXDL], sb_0, sb_1, sb_2;

        load_half(0u, av0_0, b0_0); load_scales(0u, sa_0, sb_0); load_half(1u, av1_0, b1_0);
        load_half(2u, av0_1, b0_1); load_scales(1u, sa_1, sb_1); load_half(3u, av1_1, b1_1);
        load_half(4u, av0_2, b0_2); load_scales(2u, sa_2, sb_2); load_half(5u, av1_2, b1_2);

        #pragma clang loop unroll(disable)
        for (unsigned kb = 0u; kb + 3u < num_k128; ++kb) {
            const unsigned nn = kb + 3u;
            mfma_k128(av0_0, av1_0, b0_0, b1_0, sa_0, sb_0);
            load_half(nn * 2u + 0u, av0_0, b0_0);
            float sa_nn[kMXDL], sb_nn;
            load_scales(nn, sa_nn, sb_nn);
            load_half(nn * 2u + 1u, av1_0, b1_0);

            #pragma unroll
            for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                const WeaveAgprI64x2 t0 = av0_0[mx]; av0_0[mx] = av0_1[mx]; av0_1[mx] = av0_2[mx]; av0_2[mx] = t0;
                const WeaveAgprI64x2 t1 = av1_0[mx]; av1_0[mx] = av1_1[mx]; av1_1[mx] = av1_2[mx]; av1_2[mx] = t1;
                sa_0[mx] = sa_1[mx]; sa_1[mx] = sa_2[mx]; sa_2[mx] = sa_nn[mx];
            }
            #pragma unroll
            for (unsigned nx = 0u; nx < 2u; ++nx) {
                const WeaveAgprI64x2 q0 = b0_0[nx]; b0_0[nx] = b0_1[nx]; b0_1[nx] = b0_2[nx]; b0_2[nx] = q0;
                const WeaveAgprI64x2 q1 = b1_0[nx]; b1_0[nx] = b1_1[nx]; b1_1[nx] = b1_2[nx]; b1_2[nx] = q1;
            }
            sb_0 = sb_1; sb_1 = sb_2; sb_2 = sb_nn;
        }
        mfma_k128(av0_0, av1_0, b0_0, b1_0, sa_0, sb_0);
        mfma_k128(av0_1, av1_1, b0_1, b1_1, sa_1, sb_1);
        mfma_k128(av0_2, av1_2, b0_2, b1_2, sa_2, sb_2);
    } else {
        #pragma clang loop unroll(disable)
        for (unsigned kb = 0u; kb < num_k128; ++kb) {
            WeaveAgprI64x2 av0[kMXDL], av1[kMXDL], b0[2], b1[2];
            float sa[kMXDL], sb;
            load_half(kb * 2u + 0u, av0, b0); load_scales(kb, sa, sb); load_half(kb * 2u + 1u, av1, b1);
            mfma_k128(av0, av1, b0, b1, sa, sb);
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
            const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[0] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[1] * weight)) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[0] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[1] * weight)) << 16u);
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
            weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n * 128u + c_lane * 8u,
                            make_uint4(u0.x, u0.y, u1.x, u1.y));
        }
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

// ============================================================================
// 7. STAGE 2 BM=64 & BM=128 (1x4 Cooperative A-LDS, <= 17.9 KB LDS -> 0 split_128!)
// ============================================================================
static __device__ __forceinline__ void weave_ep8_s2_1x4_bm64(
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
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kStageBytes = 8192u;
    constexpr unsigned kSaBaseOff  = 16384u;
    constexpr unsigned kTokOff     = 17408u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < 64u) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu)
            : route_rows;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint64_t nk_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(exp_u) * nk_bytes;
    const float* bs_row = b_scale_base + (static_cast<uint64_t>(exp_u) * n_blocks + tile_n) * num_k128;
    WeaveAgprConstAs4* bs_s = weave_agpr_make_as4_f32(bs_row);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(route_rows * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(route_rows * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(nk_bytes));
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_exp, b_limit);

    const unsigned a_r32 = tid >> 3u;
    const unsigned a_c16 = tid & 7u;
    uint32_t a_voff[2];
    #pragma unroll
    for (unsigned ap = 0u; ap < 2u; ++ap) {
        const unsigned r = ap * 32u + a_r32;
        const uint32_t tok = lds_tok[r];
        a_voff[ap] = ((r < valid_rows) && (tok < route_rows)) ? (tok * K + a_c16 * 16u) : a_limit;
    }
    const bool sa_active = (tid < 64u);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : route_rows;
    const uint32_t sa_voff = (sa_active && (tid < valid_rows) && (tok_sa < route_rows))
        ? (tok_sa * num_k128 * 4u) : sa_limit;

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

    WeaveAgprAcc4 acc[4][2];
    #pragma unroll
    for (unsigned mx = 0u; mx < 4u; ++mx) {
        weave_agpr_acc_zero(acc[mx][0]); weave_agpr_acc_zero(acc[mx][1]);
    }

    {
        const WeaveAgprI64x2 a0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], 0u);
        const WeaveAgprI64x2 a1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], 0u);
        const float sa0 = weave_ep8_ld_f32(sa_rsrc, sa_voff, 0u);
        const unsigned r0 = a_r32, r1 = 32u + a_r32;
        weave_ep8_lds_st_i64x2(lds + r0 * 128u + (a_c16 ^ (r0 & 7u)) * 16u, a0);
        weave_ep8_lds_st_i64x2(lds + r1 * 128u + (a_c16 ^ (r1 & 7u)) * 16u, a1);
        if (sa_active) reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = sa0;
    }
    WeaveAgprI64x2 bw0[2], bw1[2];
    bw0[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 0u);
    bw0[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, b_nstride);
    bw1[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 1024u);
    bw1[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 1024u + b_nstride);
    float sb_cur = bs_s[0];
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
        const unsigned nxt_kb = kb + 1u;
        const uint32_t ak_off = nxt_kb * 128u;
        const uint32_t bk_off = nxt_kb * 2048u;
        const WeaveLdsU8* lds_a_cur = lds + (kb & 1u) * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + (kb & 1u) * 512u);
        WeaveLdsU8* lds_a_nxt = lds + (nxt_kb & 1u) * kStageBytes;

        const WeaveAgprI64x2 a_n0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], ak_off);
        const WeaveAgprI64x2 a_n1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], ak_off);
        const float sa_nxt = weave_ep8_ld_f32(sa_rsrc, sa_voff, nxt_kb * 4u);
        const WeaveAgprI64x2 bw0_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off);
        const WeaveAgprI64x2 bw0_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off + b_nstride);
        const WeaveAgprI64x2 bw1_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off + 1024u);
        const WeaveAgprI64x2 bw1_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off + 1024u + b_nstride);
        const float sb_nxt = bs_s[nxt_kb];

        {
            WeaveAgprF32x4 t0a, t1a, t0b, t1b;
            float sab_a = 0.0f, sab_b = 0.0f;
            #pragma unroll
            for (unsigned m2 = 0u; m2 < 4u; m2 += 2u) {
                {
                    const unsigned rm = m2 * 16u + m_lane;
                    const WeaveAgprI64x2 av0 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
                    const WeaveAgprI64x2 av1 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
                    sab_a = lds_sa_cur[rm] * sb_cur;
                    weave_mfma_f8_z(t0a, bw0[0][0], av0[0]);
                    weave_mfma_f8_z(t1a, bw0[1][0], av0[0]);
                    weave_mfma_f8_a(t0a, bw0[0][1], av0[1]);
                    weave_mfma_f8_a(t1a, bw0[1][1], av0[1]);
                    if (m2 > 0u) {
                        weave_agpr_prom_acc4(acc[m2 - 1u][0], t0b, sab_b);
                        weave_agpr_prom_acc4(acc[m2 - 1u][1], t1b, sab_b);
                    }
                    weave_mfma_f8_a(t0a, bw1[0][0], av1[0]);
                    weave_mfma_f8_a(t1a, bw1[1][0], av1[0]);
                    weave_mfma_f8_a(t0a, bw1[0][1], av1[1]);
                    weave_mfma_f8_a(t1a, bw1[1][1], av1[1]);
                }
                {
                    const unsigned rm = (m2 + 1u) * 16u + m_lane;
                    const WeaveAgprI64x2 av0 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
                    const WeaveAgprI64x2 av1 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
                    sab_b = lds_sa_cur[rm] * sb_cur;
                    weave_mfma_f8_z(t0b, bw0[0][0], av0[0]);
                    weave_mfma_f8_z(t1b, bw0[1][0], av0[0]);
                    weave_mfma_f8_a(t0b, bw0[0][1], av0[1]);
                    weave_mfma_f8_a(t1b, bw0[1][1], av0[1]);
                    weave_agpr_prom_acc4(acc[m2][0], t0a, sab_a);
                    weave_agpr_prom_acc4(acc[m2][1], t1a, sab_a);
                    weave_mfma_f8_a(t0b, bw1[0][0], av1[0]);
                    weave_mfma_f8_a(t1b, bw1[1][0], av1[0]);
                    weave_mfma_f8_a(t0b, bw1[0][1], av1[1]);
                    weave_mfma_f8_a(t1b, bw1[1][1], av1[1]);
                }
            }
            weave_agpr_prom_acc4(acc[3][0], t0b, sab_b);
            weave_agpr_prom_acc4(acc[3][1], t1b, sab_b);
        }

        bw0[0] = bw0_n0; bw0[1] = bw0_n1;
        bw1[0] = bw1_n0; bw1[1] = bw1_n1;
        const unsigned r0 = a_r32, r1 = 32u + a_r32;
        weave_ep8_lds_st_i64x2(lds_a_nxt + r0 * 128u + (a_c16 ^ (r0 & 7u)) * 16u, a_n0);
        weave_ep8_lds_st_i64x2(lds_a_nxt + r1 * 128u + (a_c16 ^ (r1 & 7u)) * 16u, a_n1);
        if (sa_active) reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + (nxt_kb & 1u) * 512u)[tid] = sa_nxt;
        sb_cur = sb_nxt;
        weave_4wave_lds_barrier_65440(arena);
    }

    {
        const unsigned cur_st = (num_k128 - 1u) & 1u;
        const WeaveLdsU8* lds_a_cur = lds + cur_st * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u);
        WeaveAgprF32x4 t0a, t1a, t0b, t1b;
        float sab_a = 0.0f, sab_b = 0.0f;
        #pragma unroll
        for (unsigned m2 = 0u; m2 < 4u; m2 += 2u) {
            {
                const unsigned rm = m2 * 16u + m_lane;
                const WeaveAgprI64x2 av0 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
                const WeaveAgprI64x2 av1 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
                sab_a = lds_sa_cur[rm] * sb_cur;
                weave_mfma_f8_z(t0a, bw0[0][0], av0[0]);
                weave_mfma_f8_z(t1a, bw0[1][0], av0[0]);
                weave_mfma_f8_a(t0a, bw0[0][1], av0[1]);
                weave_mfma_f8_a(t1a, bw0[1][1], av0[1]);
                if (m2 > 0u) {
                    weave_agpr_prom_acc4(acc[m2 - 1u][0], t0b, sab_b);
                    weave_agpr_prom_acc4(acc[m2 - 1u][1], t1b, sab_b);
                }
                weave_mfma_f8_a(t0a, bw1[0][0], av1[0]);
                weave_mfma_f8_a(t1a, bw1[1][0], av1[0]);
                weave_mfma_f8_a(t0a, bw1[0][1], av1[1]);
                weave_mfma_f8_a(t1a, bw1[1][1], av1[1]);
            }
            {
                const unsigned rm = (m2 + 1u) * 16u + m_lane;
                const WeaveAgprI64x2 av0 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
                const WeaveAgprI64x2 av1 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
                sab_b = lds_sa_cur[rm] * sb_cur;
                weave_mfma_f8_z(t0b, bw0[0][0], av0[0]);
                weave_mfma_f8_z(t1b, bw0[1][0], av0[0]);
                weave_mfma_f8_a(t0b, bw0[0][1], av0[1]);
                weave_mfma_f8_a(t1b, bw0[1][1], av0[1]);
                weave_agpr_prom_acc4(acc[m2][0], t0a, sab_a);
                weave_agpr_prom_acc4(acc[m2][1], t1a, sab_a);
                weave_mfma_f8_a(t0b, bw1[0][0], av1[0]);
                weave_mfma_f8_a(t1b, bw1[1][0], av1[0]);
                weave_mfma_f8_a(t0b, bw1[0][1], av1[1]);
                weave_mfma_f8_a(t1b, bw1[1][1], av1[1]);
            }
        }
        weave_agpr_prom_acc4(acc[3][0], t0b, sab_b);
        weave_agpr_prom_acc4(acc[3][1], t1b, sab_b);
    }
    weave_4wave_lds_barrier_65440(arena);

    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    #pragma unroll
    for (unsigned mx = 0u; mx < 4u; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const unsigned col = (wave_idx * 2u + nx) * 16u + k_grp * 4u;
            const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[0] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[1] * weight)) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[0] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[1] * weight)) << 16u);
            const unsigned c8 = (col >> 2u) ^ (r & 7u);
            *reinterpret_cast<WeaveLdsU2*>(lds_c + r * 128u + c8 * 4u) = make_uint2(p0, p1);
        }
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned c_row = tid >> 4u;
    const unsigned c_lane = tid & 15u;
    #pragma clang loop unroll(disable)
    for (unsigned r0 = 0u; r0 < 64u; r0 += 16u) {
        const unsigned r = r0 + c_row;
        const uint32_t tok_m = lds_tok[r];
        if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
            const unsigned c8_0 = (c_lane * 2u + 0u) ^ (r & 7u);
            const unsigned c8_1 = (c_lane * 2u + 1u) ^ (r & 7u);
            const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 128u + c8_0 * 4u);
            const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 128u + c8_1 * 4u);
            weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n * 128u + c_lane * 8u,
                            make_uint4(u0.x, u0.y, u1.x, u1.y));
        }
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

static __device__ __forceinline__ void weave_ep8_s2_1x4_bm128(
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
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kStageBytes = 8192u;  // 128 * 64 B
    constexpr unsigned kSaBaseOff  = 16384u; // 1024 B
    constexpr unsigned kTokOff     = 17408u; // 512 B (total 17,920 B < 32 KB!)

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < 128u) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu)
            : route_rows;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint64_t nk_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(exp_u) * nk_bytes;
    const float* bs_row = b_scale_base + (static_cast<uint64_t>(exp_u) * n_blocks + tile_n) * num_k128;
    WeaveAgprConstAs4* bs_s = weave_agpr_make_as4_f32(bs_row);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(route_rows * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(route_rows * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(nk_bytes));
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_exp, b_limit);

    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_voff[2];
    #pragma unroll
    for (unsigned ap = 0u; ap < 2u; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_voff[ap] = ((r < valid_rows) && (tok < route_rows)) ? (tok * K + a_c16 * 16u) : a_limit;
    }
    const bool sa_active = (tid < 128u);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : route_rows;
    const uint32_t sa_voff = (sa_active && (tid < valid_rows) && (tok_sa < route_rows))
        ? (tok_sa * num_k128 * 4u) : sa_limit;

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

