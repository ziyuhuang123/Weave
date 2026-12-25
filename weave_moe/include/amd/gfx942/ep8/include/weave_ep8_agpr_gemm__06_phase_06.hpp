    WeaveAgprAcc4 acc[8][2];
    #pragma unroll
    for (unsigned mx = 0u; mx < 8u; ++mx) {
        weave_agpr_acc_zero(acc[mx][0]); weave_agpr_acc_zero(acc[mx][1]);
    }

    // 2-step (512-cycle) B prefetch + 1-step A-LDS double buffer!
    {
        const WeaveAgprI64x2 a0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], 0u);
        const WeaveAgprI64x2 a1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], 0u);
        const float sa0 = weave_ep8_ld_f32(sa_rsrc, sa_voff, 0u);
        const unsigned r0 = a_r64, r1 = 64u + a_r64;
        weave_ep8_lds_st_i64x2(lds + r0 * 64u + (a_c16 ^ ((r0 >> 1u) & 3u)) * 16u, a0);
        weave_ep8_lds_st_i64x2(lds + r1 * 64u + (a_c16 ^ ((r1 >> 1u) & 3u)) * 16u, a1);
        if (sa_active) reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = sa0;
    }
    WeaveAgprI64x2 bw_c[2], bw_n[2];
    bw_c[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 0u);
    bw_c[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, b_nstride);
    bw_n[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 1024u);
    bw_n[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 1024u + b_nstride);
    float sb_cur = bs_s[0];
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned k64 = 0u; k64 + 1u < num_k64; ++k64) {
        const unsigned nxt_k64 = k64 + 1u;
        const unsigned nn_k64  = k64 + 2u;
        const bool need_next_scale = ((nxt_k64 & 1u) == 0u);
        const unsigned nxt_k128 = nxt_k64 >> 1u;

        const WeaveLdsU8* lds_a_cur = lds + (k64 & 1u) * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(
            lds + kSaBaseOff + ((k64 >> 1u) & 1u) * 512u);
        WeaveLdsU8* lds_a_nxt = lds + (nxt_k64 & 1u) * kStageBytes;

        const WeaveAgprI64x2 a_n0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], nxt_k64 * 64u);
        const WeaveAgprI64x2 a_n1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], nxt_k64 * 64u);
        WeaveAgprI64x2 bw_nn0 = bw_n[0], bw_nn1 = bw_n[1];
        if (nn_k64 < num_k64) {
            const uint32_t bk2 = nn_k64 * 1024u;
            bw_nn0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk2);
            bw_nn1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk2 + b_nstride);
        }
        float sa_nxt = 0.0f, sb_nxt = sb_cur;
        if (need_next_scale) {
            sa_nxt = weave_ep8_ld_f32(sa_rsrc, sa_voff, nxt_k128 * 4u);
            sb_nxt = bs_s[nxt_k128];
        }

        {
            WeaveAgprF32x4 t0a, t1a, t0b, t1b;
            float sab_a = 0.0f, sab_b = 0.0f;
            #pragma unroll
            for (unsigned m2 = 0u; m2 < 8u; m2 += 2u) {
                {
                    const unsigned rm = m2 * 16u + m_lane;
                    const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                        lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                    sab_a = lds_sa_cur[rm] * sb_cur;
                    weave_mfma_f8_z(t0a, bw_c[0][0], av[0]);
                    weave_mfma_f8_z(t1a, bw_c[1][0], av[0]);
                    weave_mfma_f8_a(t0a, bw_c[0][1], av[1]);
                    weave_mfma_f8_a(t1a, bw_c[1][1], av[1]);
                    if (m2 > 0u) {
                        weave_agpr_prom_acc4(acc[m2 - 1u][0], t0b, sab_b);
                        weave_agpr_prom_acc4(acc[m2 - 1u][1], t1b, sab_b);
                    }
                }
                {
                    const unsigned rm = (m2 + 1u) * 16u + m_lane;
                    const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                        lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                    sab_b = lds_sa_cur[rm] * sb_cur;
                    weave_mfma_f8_z(t0b, bw_c[0][0], av[0]);
                    weave_mfma_f8_z(t1b, bw_c[1][0], av[0]);
                    weave_mfma_f8_a(t0b, bw_c[0][1], av[1]);
                    weave_mfma_f8_a(t1b, bw_c[1][1], av[1]);
                    weave_agpr_prom_acc4(acc[m2][0], t0a, sab_a);
                    weave_agpr_prom_acc4(acc[m2][1], t1a, sab_a);
                }
            }
            weave_agpr_prom_acc4(acc[7][0], t0b, sab_b);
            weave_agpr_prom_acc4(acc[7][1], t1b, sab_b);
        }

        bw_c[0] = bw_n[0]; bw_c[1] = bw_n[1];
        bw_n[0] = bw_nn0;  bw_n[1] = bw_nn1;
        const unsigned r0 = a_r64, r1 = 64u + a_r64;
        weave_ep8_lds_st_i64x2(lds_a_nxt + r0 * 64u + (a_c16 ^ ((r0 >> 1u) & 3u)) * 16u, a_n0);
        weave_ep8_lds_st_i64x2(lds_a_nxt + r1 * 64u + (a_c16 ^ ((r1 >> 1u) & 3u)) * 16u, a_n1);
        if (need_next_scale) {
            if (sa_active) {
                reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + (nxt_k128 & 1u) * 512u)[tid] = sa_nxt;
            }
            sb_cur = sb_nxt;
        }
        weave_4wave_lds_barrier_65440(arena);
    }

    {
        const unsigned last_k64 = num_k64 - 1u;
        const WeaveLdsU8* lds_a_cur = lds + (last_k64 & 1u) * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(
            lds + kSaBaseOff + ((last_k64 >> 1u) & 1u) * 512u);
        WeaveAgprF32x4 t0a, t1a, t0b, t1b;
        float sab_a = 0.0f, sab_b = 0.0f;
        #pragma unroll
        for (unsigned m2 = 0u; m2 < 8u; m2 += 2u) {
            {
                const unsigned rm = m2 * 16u + m_lane;
                const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                    lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                sab_a = lds_sa_cur[rm] * sb_cur;
                weave_mfma_f8_z(t0a, bw_c[0][0], av[0]);
                weave_mfma_f8_z(t1a, bw_c[1][0], av[0]);
                weave_mfma_f8_a(t0a, bw_c[0][1], av[1]);
                weave_mfma_f8_a(t1a, bw_c[1][1], av[1]);
                if (m2 > 0u) {
                    weave_agpr_prom_acc4(acc[m2 - 1u][0], t0b, sab_b);
                    weave_agpr_prom_acc4(acc[m2 - 1u][1], t1b, sab_b);
                }
            }
            {
                const unsigned rm = (m2 + 1u) * 16u + m_lane;
                const WeaveAgprI64x2 av = weave_ep8_lds_ld_i64x2(
                    lds_a_cur + rm * 64u + (k_grp ^ ((rm >> 1u) & 3u)) * 16u);
                sab_b = lds_sa_cur[rm] * sb_cur;
                weave_mfma_f8_z(t0b, bw_c[0][0], av[0]);
                weave_mfma_f8_z(t1b, bw_c[1][0], av[0]);
                weave_mfma_f8_a(t0b, bw_c[0][1], av[1]);
                weave_mfma_f8_a(t1b, bw_c[1][1], av[1]);
                weave_agpr_prom_acc4(acc[m2][0], t0a, sab_a);
                weave_agpr_prom_acc4(acc[m2][1], t1a, sab_a);
            }
        }
        weave_agpr_prom_acc4(acc[7][0], t0b, sab_b);
        weave_agpr_prom_acc4(acc[7][1], t1b, sab_b);
    }
    weave_4wave_lds_barrier_65440(arena);

    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned c_row = tid >> 4u;
    const unsigned c_lane = tid & 15u;
    auto run_ep_s2 = [&]<unsigned kEp>() {
        #pragma unroll
        for (unsigned m_i = 0u; m_i < 4u; ++m_i) {
            constexpr unsigned kMxBase = kEp * 4u;
            const unsigned mx = kMxBase + m_i;
            const unsigned lds_r = m_i * 16u + m_lane;
            const unsigned r = kEp * 64u + lds_r;
            const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
            #pragma unroll
            for (unsigned nx = 0u; nx < 2u; ++nx) {
                const unsigned col = (wave_idx * 2u + nx) * 16u + k_grp * 4u;
                const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[0] * weight)) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[1] * weight)) << 16u);
                const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[0] * weight)) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[1] * weight)) << 16u);
                const unsigned c8 = (col >> 2u) ^ (lds_r & 7u);
                *reinterpret_cast<WeaveLdsU2*>(lds_c + lds_r * 128u + c8 * 4u) = make_uint2(p0, p1);
            }
        }
        weave_4wave_lds_barrier_65440(arena);

        #pragma clang loop unroll(disable)
        for (unsigned r0 = 0u; r0 < 64u; r0 += 16u) {
            const unsigned lds_r = r0 + c_row;
            const unsigned r = kEp * 64u + lds_r;
            const uint32_t tok_m = lds_tok[r];
            if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
                const unsigned c8_0 = (c_lane * 2u + 0u) ^ (lds_r & 7u);
                const unsigned c8_1 = (c_lane * 2u + 1u) ^ (lds_r & 7u);
                const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + lds_r * 128u + c8_0 * 4u);
                const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + lds_r * 128u + c8_1 * 4u);
                weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n * 128u + c_lane * 8u,
                                make_uint4(u0.x, u0.y, u1.x, u1.y));
            }
        }
        weave_4wave_lds_barrier_65440(arena);
    };
    run_ep_s2.template operator()<0u>();
    run_ep_s2.template operator()<1u>();
    asm volatile("" ::: "memory");
}

// Unified Stage-1 & Stage-2 Dispatchers for EP8 Champion (`kBM in {16, 32, 64, 128}`)
template <unsigned kBM>
static __device__ __forceinline__ void weave_ep8_dispatch_stage1_agpr(
    const int32_t* __restrict__ s_ids,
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
    if constexpr (kBM == 16u) {
        weave_dispatch_stage1_bk64<16u>(
            s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            nullptr, quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n,
            num_tokens, route_rows, N, K, arena);
    } else if constexpr (kBM == 32u) {
        weave_ep8_s1_small_deep<32u>(
            s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n,
            num_tokens, route_rows, N, K, arena);
    } else if constexpr (kBM == 64u) {
        weave_ep8_s1_1x4_bm64(
            s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            quant_out_base, quant_scale_base, row_offset, valid_rows, tile_n,
            num_tokens, route_rows, N, K, arena);
    } else {
        static_assert(kBM == 128u);
        const unsigned v0 = (valid_rows < 64u) ? valid_rows : 64u;
        weave_ep8_s1_1x4_bm64(
            s_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            quant_out_base, quant_scale_base, row_offset, v0, tile_n,
            num_tokens, route_rows, N, K, arena);
        if (valid_rows > 64u) {
            const unsigned rem = valid_rows - 64u;
            const int32_t* ids1 = s_ids + 64u;
            const unsigned rs1 = row_offset + 64u;
            if (rem > 32u) {
                weave_ep8_s1_1x4_bm64(
                    ids1, expert_id, a_base, b_base, a_scale_base, b_scale_base,
                    quant_out_base, quant_scale_base, rs1, rem, tile_n,
                    num_tokens, route_rows, N, K, arena);
            } else if (rem > 16u) {
                weave_ep8_s1_small_deep<32u>(
                    ids1, expert_id, a_base, b_base, a_scale_base, b_scale_base,
                    quant_out_base, quant_scale_base, rs1, rem, tile_n,
                    num_tokens, route_rows, N, K, arena);
            } else {
                weave_dispatch_stage1_bk64<16u>(
                    ids1, expert_id, a_base, b_base, a_scale_base, b_scale_base,
                    nullptr, quant_out_base, quant_scale_base, rs1, rem, tile_n,
                    num_tokens, route_rows, N, K, arena);
            }
        }
    }
}

template <unsigned kBM>
static __device__ __forceinline__ void weave_ep8_dispatch_stage2_agpr(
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
    unsigned char* arena)
{
    if constexpr (kBM == 16u) {
        weave_dispatch_stage2_bk64<16u>(
            s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            weights, c_out_base, row_offset, valid_rows, tile_n, route_rows, N, K, arena);
    } else if constexpr (kBM == 32u) {
        weave_ep8_s2_small_deep<32u>(
            s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            weights, c_out_base, row_offset, valid_rows, tile_n, route_rows, N, K, arena);
    } else if constexpr (kBM == 64u) {
        weave_ep8_s2_1x4_bm64(
            s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            weights, c_out_base, row_offset, valid_rows, tile_n, route_rows, N, K, arena);
    } else {
        static_assert(kBM == 128u);
        const unsigned v0 = (valid_rows < 64u) ? valid_rows : 64u;
        weave_ep8_s2_1x4_bm64(
            s2_ids, expert_id, a_base, b_base, a_scale_base, b_scale_base,
            weights, c_out_base, row_offset, v0, tile_n, route_rows, N, K, arena);
        if (valid_rows > 64u) {
            const unsigned rem = valid_rows - 64u;
            const int32_t* ids1 = s2_ids + 64u;
            const unsigned rs1 = row_offset + 64u;
            const float* w1 = weights + 64u;
            if (rem > 32u) {
                weave_ep8_s2_1x4_bm64(
                    ids1, expert_id, a_base, b_base, a_scale_base, b_scale_base,
                    w1, c_out_base, rs1, rem, tile_n, route_rows, N, K, arena);
            } else if (rem > 16u) {
                weave_ep8_s2_small_deep<32u>(
                    ids1, expert_id, a_base, b_base, a_scale_base, b_scale_base,
                    w1, c_out_base, rs1, rem, tile_n, route_rows, N, K, arena);
            } else {
                weave_dispatch_stage2_bk64<16u>(
                    ids1, expert_id, a_base, b_base, a_scale_base, b_scale_base,
                    w1, c_out_base, rs1, rem, tile_n, route_rows, N, K, arena);
            }
        }
    }
}
