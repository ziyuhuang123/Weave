            {
                const WeaveI64x2 am0_0 = weave_buf_load_i64x2(a_rsrc, a_voff[0], 0u);
                const WeaveI64x2 am0_1 = weave_buf_load_i64x2(a_rsrc, a_voff[1], 0u);
                aX[0] = weave_buf_load_i64x2(a_rsrc, a_voff[2], 0u);
                aX[1] = weave_buf_load_i64x2(a_rsrc, a_voff[3], 0u);
                const float sa0 = weave_buf_load_f32(sa_rsrc, sa_voff, 0u);
                bgP[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, 0u);
                bgP[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_nstride);
                buP[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes);
                buP[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_nstride);
                aY[0] = weave_buf_load_i64x2(a_rsrc, a_voff[0], 64u);
                aY[1] = weave_buf_load_i64x2(a_rsrc, a_voff[1], 64u);
                bgQ[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, 1024u);
                bgQ[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, 1024u + b_nstride);
                buQ[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + 1024u);
                buQ[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + 1024u + b_nstride);
                weave_lds_store_i64x2(lds_wr0,         am0_0);
                weave_lds_store_i64x2(lds_wr0 + 1024u, am0_1);
                *lds_sa_wr = sa0;
                __builtin_amdgcn_s_waitcnt(0xc07f);
            }
            float sb_g_cur = bs_gate_s[0];
            float sb_u_cur = bs_gate_s[bs_up_stride];

            // m_half = 1 (rows 2,3) of one kh with B set (bg, bu).  do_wr: write a_src (the r01 rows of
            // the following kh) into this wave's LDS staging slots at the SAME two points as before;
            // load_next_b: reload the SAME B set in place (right after its last use) with chunk next_b_soff.
            auto s1_m1_and_reload_b = [&](WeaveI64x2 (&bg)[2], WeaveI64x2 (&bu)[2],
                                          const WeaveI64x2 (&a_src)[2],
                                          uint32_t next_b_soff, bool do_wr, bool load_next_b) {
                WeaveLdsU8* rd_p = lds_rd0;
                const WeaveLdsF32* sa_p = lds_sa_rd;
                asm volatile("" : "+v"(rd_p), "+v"(sa_p));
                const WeaveI64x2 av0 = weave_lds_load_i64x2(rd_p);
                const float sa0 = sa_p[2u * 16u];
                const float sab_g0 = sa0 * sb_g_cur;
                const float sab_u0 = sa0 * sb_u_cur;

                WeaveFloat4 tA0 = {0, 0, 0, 0}, tA1 = {0, 0, 0, 0};
                WeaveFloat4 tB0 = {0, 0, 0, 0}, tB1 = {0, 0, 0, 0};
                tA0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[0][0], av0[0], tA0, 0, 0, 0);
                tA1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[1][0], av0[0], tA1, 0, 0, 0);
                tA0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[0][1], av0[1], tA0, 0, 0, 0);
                tA1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[1][1], av0[1], tA1, 0, 0, 0);

                const WeaveI64x2 av1 = weave_lds_load_i64x2(rd_p + 1024u);
                const float sa1 = sa_p[3u * 16u];
                const float sab_g1 = sa1 * sb_g_cur;
                const float sab_u1 = sa1 * sb_u_cur;

                tB0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[0][0], av0[0], tB0, 0, 0, 0);
                tB1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[1][0], av0[0], tB1, 0, 0, 0);
                weave_acc_pk_fma4(gate_acc[2][0], tA0, sab_g0);
                weave_acc_pk_fma4(gate_acc[2][1], tA1, sab_g0);
                tB0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[0][1], av0[1], tB0, 0, 0, 0);
                tB1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[1][1], av0[1], tB1, 0, 0, 0);
                if (do_wr) weave_lds_store_i64x2(lds_wr0, a_src[0]);

                tA0 = {0, 0, 0, 0}; tA1 = {0, 0, 0, 0};
                tA0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[0][0], av1[0], tA0, 0, 0, 0);
                tA1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[1][0], av1[0], tA1, 0, 0, 0);
                weave_acc_pk_fma4(up_acc[2][0], tB0, sab_u0);
                weave_acc_pk_fma4(up_acc[2][1], tB1, sab_u0);
                tA0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[0][1], av1[1], tA0, 0, 0, 0);
                tA1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg[1][1], av1[1], tA1, 0, 0, 0);
                // bg is now DEAD -> reload next bg in-place while Row 1 Up runs!
                if (load_next_b) {
                    bg[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, next_b_soff);
                    bg[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, next_b_soff + b_nstride);
                }

                tB0 = {0, 0, 0, 0}; tB1 = {0, 0, 0, 0};
                tB0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[0][0], av1[0], tB0, 0, 0, 0);
                tB1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[1][0], av1[0], tB1, 0, 0, 0);
                weave_acc_pk_fma4(gate_acc[3][0], tA0, sab_g1);
                weave_acc_pk_fma4(gate_acc[3][1], tA1, sab_g1);
                tB0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[0][1], av1[1], tB0, 0, 0, 0);
                tB1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu[1][1], av1[1], tB1, 0, 0, 0);
                if (do_wr) weave_lds_store_i64x2(lds_wr0 + 1024u, a_src[1]);
                if (load_next_b) {
                    bu[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + next_b_soff);
                    bu[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + next_b_soff + b_nstride);
                }
                weave_acc_pk_fma4(up_acc[3][0], tB0, sab_u1);
                weave_acc_pk_fma4(up_acc[3][1], tB1, sab_u1);
            };

            uint32_t a_soff = 0u, b_soff = 0u, sa_soff = 0u;

            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
                const uint32_t nxt_kb = kb + 1u;

                // Q0 (kh0, m_half 0): B=P(kb,kh0); write aX=A(r23,kb,kh0); refill aX <- A(r23,kb,kh1)
                weave_400t_s1_mhalf_k64<0u>(
                    lds_rd0, lds_wr0, lds_sa_rd, bgP, buP, sb_g_cur, sb_u_cur, aX, true, gate_acc, up_acc);
                aX[0] = weave_buf_load_i64x2(a_rsrc, a_voff[2], a_soff + 64u);
                aX[1] = weave_buf_load_i64x2(a_rsrc, a_voff[3], a_soff + 64u);
                const float sa_nxt = weave_buf_load_f32(sa_rsrc, sa_voff, sa_soff + 4u);
                const float sb_g_nxt = bs_gate_s[nxt_kb];
                const float sb_u_nxt = bs_gate_s[bs_up_stride + nxt_kb];
                asm volatile("" ::: "memory");

                // Q1 (kh0, m_half 1): B=P; write aY=A(r01,kb,kh1); P <- B(kb+1,kh0) in place;
                //                     refill aY <- A(r01,kb+1,kh0)
                s1_m1_and_reload_b(bgP, buP, aY, b_soff + 2048u, true, true);
                aY[0] = weave_buf_load_i64x2(a_rsrc, a_voff[0], a_soff + 128u);
                aY[1] = weave_buf_load_i64x2(a_rsrc, a_voff[1], a_soff + 128u);
                asm volatile("" ::: "memory");

                // Q2 (kh1, m_half 0): B=Q(kb,kh1); write aX=A(r23,kb,kh1); refill aX <- A(r23,kb+1,kh0)
                weave_400t_s1_mhalf_k64<0u>(
                    lds_rd0, lds_wr0, lds_sa_rd, bgQ, buQ, sb_g_cur, sb_u_cur, aX, true, gate_acc, up_acc);
                aX[0] = weave_buf_load_i64x2(a_rsrc, a_voff[2], a_soff + 128u);
                aX[1] = weave_buf_load_i64x2(a_rsrc, a_voff[3], a_soff + 128u);
                asm volatile("" ::: "memory");

                // Q3 (kh1, m_half 1): B=Q; write aY=A(r01,kb+1,kh0); Q <- B(kb+1,kh1) in place;
                //                     refill aY <- A(r01,kb+1,kh1)
                s1_m1_and_reload_b(bgQ, buQ, aY, b_soff + 3072u, true, true);
                aY[0] = weave_buf_load_i64x2(a_rsrc, a_voff[0], a_soff + 192u);
                aY[1] = weave_buf_load_i64x2(a_rsrc, a_voff[1], a_soff + 192u);

                a_soff  += 128u;
                b_soff  += 2048u;
                sa_soff += 4u;
                *lds_sa_wr = sa_nxt;
                sb_g_cur = sb_g_nxt;
                sb_u_cur = sb_u_nxt;
                asm volatile("" ::: "memory");
            }

            {
                // last kb: P = B(kh0) and Q = B(kh1) are already resident -> no B reloads;
                // only the A(r23,kh1) refill is still needed (A(r01,kh1) already sits in aY).
                weave_400t_s1_mhalf_k64<0u>(
                    lds_rd0, lds_wr0, lds_sa_rd, bgP, buP, sb_g_cur, sb_u_cur, aX, true, gate_acc, up_acc);
                aX[0] = weave_buf_load_i64x2(a_rsrc, a_voff[2], a_soff + 64u);
                aX[1] = weave_buf_load_i64x2(a_rsrc, a_voff[3], a_soff + 64u);
                asm volatile("" ::: "memory");

                s1_m1_and_reload_b(bgP, buP, aY, 0u, true, false);
                asm volatile("" ::: "memory");

                weave_400t_s1_mhalf_k64<0u>(
                    lds_rd0, lds_wr0, lds_sa_rd, bgQ, buQ, sb_g_cur, sb_u_cur, aX, true, gate_acc, up_acc);
                asm volatile("" ::: "memory");

                s1_m1_and_reload_b(bgQ, buQ, aY, 0u, false, false);
            }

            if (n_half == 0u) {
                #pragma unroll
                for (unsigned mx = 0u; mx < 4u; ++mx) {
                    const unsigned r = wm * 64u + mx * 16u + m_lane;
                    #pragma unroll
                    for (unsigned nx = 0u; nx < 2u; ++nx) {
                        const unsigned col = (wn * 2u + nx) * 16u + k_grp * 4u;
                        const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                            weave_bk64_silu(gate_acc[mx][nx].lo[0]) * up_acc[mx][nx].lo[0])) |
                            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                            weave_bk64_silu(gate_acc[mx][nx].lo[1]) * up_acc[mx][nx].lo[1])) << 16u);
                        const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                            weave_bk64_silu(gate_acc[mx][nx].hi[0]) * up_acc[mx][nx].hi[0])) |
                            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                            weave_bk64_silu(gate_acc[mx][nx].hi[1]) * up_acc[mx][nx].hi[1])) << 16u);
                        *reinterpret_cast<WeaveLdsU2*>(lds_half0 + r * 64u + col) = make_uint2(p0, p1);
                    }
                }
                weave_4wave_lds_barrier_65440(arena);
            } else {
                weave_4wave_lds_barrier_65440(arena);
                WeaveLdsU16* const lds_half1 = reinterpret_cast<WeaveLdsU16*>(lds);
                const unsigned q_row = tid >> 4u;
                const unsigned q_lane = tid & 15u;

                #pragma unroll
                for (unsigned ep = 0u; ep < 2u; ++ep) {
                    const unsigned mx_base = ep * 2u;
                    #pragma unroll
                    for (unsigned m_i = 0u; m_i < 2u; ++m_i) {
                        const unsigned mx = mx_base + m_i;
                        const unsigned lds_r = wm * 32u + m_i * 16u + m_lane;
                        #pragma unroll
                        for (unsigned nx = 0u; nx < 2u; ++nx) {
                            const unsigned col = (wn * 2u + nx) * 16u + k_grp * 4u;
                            const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                                weave_bk64_silu(gate_acc[mx][nx].lo[0]) * up_acc[mx][nx].lo[0])) |
                                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                                weave_bk64_silu(gate_acc[mx][nx].lo[1]) * up_acc[mx][nx].lo[1])) << 16u);
                            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                                weave_bk64_silu(gate_acc[mx][nx].hi[0]) * up_acc[mx][nx].hi[0])) |
                                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                                weave_bk64_silu(gate_acc[mx][nx].hi[1]) * up_acc[mx][nx].hi[1])) << 16u);
                            *reinterpret_cast<WeaveLdsU2*>(lds_half1 + lds_r * 64u + col) = make_uint2(p0, p1);
                        }
                    }
                    weave_4wave_lds_barrier_65440(arena);

                    #pragma clang loop unroll(disable)
                    for (unsigned r0_i = 0u; r0_i < 64u; r0_i += 16u) {
                        const unsigned lds_r = r0_i + q_row;
                        const unsigned r = (lds_r < 32u) ? (ep * 32u + lds_r) : (64u + ep * 32u + (lds_r - 32u));
                        const unsigned dense_row = row_offset + r;
                        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
                        uint4 raw = make_uint4(0, 0, 0, 0);
                        if (valid) {
                            const WeaveLdsU16* src_p = (q_lane < 8u)
                                ? (lds_half0 + r * 64u + q_lane * 8u)
                                : (lds_half1 + lds_r * 64u + (q_lane - 8u) * 8u);
                            raw = *reinterpret_cast<const WeaveLdsU4*>(src_p);
                        }
                        weave_quant_bf16x8_store(
                            raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n,
                            quant_out_base, quant_scale_base);
                    }
                    weave_4wave_lds_barrier_65440(arena);
                }
            }
        }
        asm volatile("" ::: "memory");
        return;
    }

    // BM=64 1-PASS (64x128, 2x2 Waves, Unified b_rsrc, 64 acc VGPRs, 17.5KB LDS, ZERO SPILL!)
    constexpr unsigned kTokOff   = 16384u;
    constexpr unsigned kSaLdsOff = 16896u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < 64u) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu)
            : num_tokens;
    }
    weave_4wave_lds_barrier_65440(arena);

    uint32_t a_voff[2];
    #pragma unroll
    for (unsigned mx = 0u; mx < 2u; ++mx) {
        const unsigned r_ld = wm * 32u + mx * 16u + ld_r;
        const uint32_t tok_ld = lds_tok[r_ld];
        a_voff[mx] = ((r_ld < valid_rows) && (tok_ld < num_tokens))
            ? (tok_ld * K + ld_c16 * 16u) : a_limit;
    }
    const unsigned r_sa = wm * 32u + lane;
    const bool sa_in_m = (lane < 32u);
    const uint32_t tok_sa = sa_in_m ? lds_tok[r_sa] : num_tokens;
    const uint32_t sa_voff = (sa_in_m && (r_sa < valid_rows) && (tok_sa < num_tokens))
        ? (tok_sa * num_k128 * 4u) : sa_limit;

    const uint32_t b_voff0 = ((tile_n * 8u + wn * 4u) * num_k64 * 64u + lane) * 16u;

    WeaveLdsU8* const lds_wr0 = lds + wave_idx * 4096u
        + ld_r * 64u + (ld_c16 ^ ((ld_r >> 1u) & 3u)) * 16u;
    WeaveLdsU8* const lds_rd0 = lds + wave_idx * 4096u
        + m_lane * 64u + (k_grp ^ ((m_lane >> 1u) & 3u)) * 16u;
    WeaveLdsF32* const lds_sa_wr = reinterpret_cast<WeaveLdsF32*>(lds + kSaLdsOff + wave_idx * 256u) + lane;
    const WeaveLdsF32* const lds_sa_rd = reinterpret_cast<const WeaveLdsF32*>(lds + kSaLdsOff + wave_idx * 256u) + m_lane;

    WeaveAcc4 gate_acc[2][4];
    WeaveAcc4 up_acc[2][4];
    #pragma unroll
    for (unsigned mx = 0u; mx < 2u; ++mx) {
        #pragma unroll
        for (unsigned nx = 0u; nx < 4u; ++nx) {
            weave_acc_zero(gate_acc[mx][nx]);
            weave_acc_zero(up_acc[mx][nx]);
        }
    }

    WeaveI64x2 bp0[2], bp1[2], a_pair[2], dummy_a[2];
    a_pair[0] = weave_buf_load_i64x2(a_rsrc, a_voff[0], 0u);
    a_pair[1] = weave_buf_load_i64x2(a_rsrc, a_voff[1], 0u);
    const float sa0 = weave_buf_load_f32(sa_rsrc, sa_voff, 0u);
    bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, 0u);
    bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_nstride);
    float sb_g_cur = bs_gate_s[0];
    float sb_u_cur = bs_gate_s[bs_up_stride];
    weave_lds_store_i64x2(lds_wr0,         a_pair[0]);
    weave_lds_store_i64x2(lds_wr0 + 1024u, a_pair[1]);
    *lds_sa_wr = sa0;
    __builtin_amdgcn_s_waitcnt(0xc07f);

    uint32_t a_soff = 0u, b_soff = 0u, sa_soff = 0u;
    #pragma clang loop unroll(disable)
    for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
        const uint32_t nxt_kb = kb + 1u;
        const uint32_t b_soff_h1 = b_soff + 1024u;

        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride * 3u);
        a_pair[0] = weave_buf_load_i64x2(a_rsrc, a_voff[0], a_soff + 64u);
        a_pair[1] = weave_buf_load_i64x2(a_rsrc, a_voff[1], a_soff + 64u);
        const float sa_nxt = weave_buf_load_f32(sa_rsrc, sa_voff, sa_soff + 4u);
        const float sb_g_nxt = bs_gate_s[nxt_kb];
        const float sb_u_nxt = bs_gate_s[bs_up_stride + nxt_kb];
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_g_cur, dummy_a, gate_acc);

        bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff);
        bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff + b_nstride);
        weave_400t_pair_k64<2u, 2u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_g_cur, dummy_a, gate_acc);

        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff + b_nstride * 3u);
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_u_cur, dummy_a, up_acc);

        bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1);
        bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride);
        weave_400t_pair_k64<2u, 2u, false, 0u, 2u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_u_cur, a_pair, up_acc);
        asm volatile("" ::: "memory");

        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 3u);
        a_pair[0] = weave_buf_load_i64x2(a_rsrc, a_voff[0], a_soff + 128u);
        a_pair[1] = weave_buf_load_i64x2(a_rsrc, a_voff[1], a_soff + 128u);
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_g_cur, dummy_a, gate_acc);

        bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1);
        bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1 + b_nstride);
        weave_400t_pair_k64<2u, 2u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_g_cur, dummy_a, gate_acc);

        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1 + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1 + b_nstride * 3u);
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_u_cur, dummy_a, up_acc);

        a_soff  += 128u;
        b_soff  += 2048u;
        sa_soff += 4u;

        bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff);
        bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride);
        weave_400t_pair_k64<2u, 2u, false, 0u, 2u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_u_cur, a_pair, up_acc);
        *lds_sa_wr = sa_nxt;
        sb_g_cur = sb_g_nxt;
        sb_u_cur = sb_u_nxt;
        asm volatile("" ::: "memory");
    }
    {
        const uint32_t b_soff_h1 = b_soff + 1024u;
        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride * 3u);
        a_pair[0] = weave_buf_load_i64x2(a_rsrc, a_voff[0], a_soff + 64u);
        a_pair[1] = weave_buf_load_i64x2(a_rsrc, a_voff[1], a_soff + 64u);
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_g_cur, dummy_a, gate_acc);

        bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff);
        bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff + b_nstride);
        weave_400t_pair_k64<2u, 2u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_g_cur, dummy_a, gate_acc);

        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff + b_nstride * 3u);
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_u_cur, dummy_a, up_acc);

        bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1);
        bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride);
        weave_400t_pair_k64<2u, 2u, false, 0u, 2u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_u_cur, a_pair, up_acc);
        asm volatile("" ::: "memory");

        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 3u);
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_g_cur, dummy_a, gate_acc);

        bp0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1);
        bp0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1 + b_nstride);
        weave_400t_pair_k64<2u, 2u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_g_cur, dummy_a, gate_acc);

        bp1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1 + b_nstride * 2u);
        bp1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, nk_bytes + b_soff_h1 + b_nstride * 3u);
        weave_400t_pair_k64<2u, 0u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp0[0], bp0[1], sb_u_cur, dummy_a, up_acc);
        weave_400t_pair_k64<2u, 2u, false, 0u, 0u, 2u>(lds_rd0, lds_wr0, lds_sa_rd, bp1[0], bp1[1], sb_u_cur, dummy_a, up_acc);
    }

    weave_4wave_lds_barrier_65440(arena);
    WeaveLdsU16* lds_q = reinterpret_cast<WeaveLdsU16*>(lds);
    #pragma unroll
    for (unsigned mx = 0u; mx < 2u; ++mx) {
        const unsigned r = wm * 32u + mx * 16u + m_lane;
        #pragma unroll
        for (unsigned nx = 0u; nx < 4u; ++nx) {
            const unsigned col = (wn * 4u + nx) * 16u + k_grp * 4u;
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
    const unsigned q_row = tid >> 4u;
    const unsigned q_lane = tid & 15u;
    #pragma clang loop unroll(disable)
    for (unsigned r0_i = 0u; r0_i < 64u; r0_i += 16u) {
        const unsigned r = r0_i + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (valid) raw = *reinterpret_cast<const WeaveLdsU4*>(lds_q + r * 128u + q_lane * 8u);
        weave_quant_bf16x8_store(
            raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n,
            quant_out_base, quant_scale_base);
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

