    #pragma clang loop unroll(disable)
    for (unsigned n_half = 0u; n_half < 2u; ++n_half) {
        WeaveFloat4 gate_acc[kMXDL][kNXDL];
        WeaveFloat4 up_acc[kMXDL][kNXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            #pragma unroll
            for (unsigned nx = 0u; nx < kNXDL; ++nx) {
                gate_acc[mx][nx] = {0,0,0,0};
                up_acc[mx][nx]   = {0,0,0,0};
            }
        }

        const unsigned n16_b = tile_n * 8u + n_half * 4u + wave_idx;

        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            const unsigned r = ap * 64u + a_r64;
            const uint4 av = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap]) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<WeaveLdsU4*>(lds + r * 64u + (a_c16 ^ ((r >> 1u) & 3u)) * 16u) = av;
        }
        {
            const uint64_t boff0 = (static_cast<uint64_t>(n16_b) * num_k64 * 64ull + lane) * 16ull;
            *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + wave_idx * 1024u + lane * 16u) =
                weave_gload_u4(b_gate_exp + boff0);
            *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + 4096u + wave_idx * 1024u + lane * 16u) =
                weave_gload_u4(b_up_exp + boff0);
        }
        if (sa_active) {
            reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff] : 0.0f;
        }
        float sb_g_cur = weave_as1_arr(bs_gate_row)[0];
        float sb_u_cur = weave_as1_arr(bs_up_row)[0];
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
            const uint64_t boff_n = ((static_cast<uint64_t>(n16_b) * num_k64 + next_k64) * 64ull + lane) * 16ull;
            const uint4 bg_next = weave_gload_u4(b_gate_exp + boff_n);
            const uint4 bu_next = weave_gload_u4(b_up_exp + boff_n);
            const float sa_next = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff + next_sidx] : 0.0f;
            const float sb_g_next = weave_as1_arr(bs_gate_row)[next_sidx];
            const float sb_u_next = weave_as1_arr(bs_up_row)[next_sidx];

            const unsigned cur_st = k64 & 1u;
            const WeaveLdsU8* lds_bg_cur = lds + kBBaseOff + cur_st * kBStageBytes;
            weave_lds_s1_k64_mfma_range<0u, kMXDL, kNXDL>(
                lds + cur_st * kAStageBytes, lds_bg_cur, lds_bg_cur + 4096u,
                reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u),
                row_base_w, b_chunk_w, lane, m_lane, k_grp,
                sb_g_cur, sb_u_cur, gate_acc, up_acc);

            const unsigned nxt_st = next_k64 & 1u;
            WeaveLdsU8* lds_a_nxt  = lds + nxt_st * kAStageBytes;
            WeaveLdsU8* lds_bg_nxt = lds + kBBaseOff + nxt_st * kBStageBytes;
            #pragma unroll
            for (unsigned ap = 0u; ap < kAPasses; ++ap) {
                const unsigned r = ap * 64u + a_r64;
                *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + r * 64u + (a_c16 ^ ((r >> 1u) & 3u)) * 16u) = a_next[ap];
            }
            *reinterpret_cast<WeaveLdsU4*>(lds_bg_nxt + wave_idx * 1024u + lane * 16u) = bg_next;
            *reinterpret_cast<WeaveLdsU4*>(lds_bg_nxt + 4096u + wave_idx * 1024u + lane * 16u) = bu_next;
            if (sa_active) {
                reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + nxt_st * 512u)[tid] = sa_next;
            }
            sb_g_cur = sb_g_next;
            sb_u_cur = sb_u_next;
            weave_4wave_lds_barrier_65440(arena);
        }

        {
            const unsigned cur_st = (num_k64 - 1u) & 1u;
            const WeaveLdsU8* lds_bg_cur = lds + kBBaseOff + cur_st * kBStageBytes;
            weave_lds_s1_k64_mfma_range<0u, kMXDL, kNXDL>(
                lds + cur_st * kAStageBytes, lds_bg_cur, lds_bg_cur + 4096u,
                reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u),
                row_base_w, b_chunk_w, lane, m_lane, k_grp,
                sb_g_cur, sb_u_cur, gate_acc, up_acc);
        }
        weave_4wave_lds_barrier_65440(arena);

        WeaveLdsU16* dst_half = (n_half == 0u) ? lds_half0 : reinterpret_cast<WeaveLdsU16*>(lds);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const unsigned r = row_base_w + mx * 16u + m_lane;
            #pragma unroll
            for (unsigned nx = 0u; nx < kNXDL; ++nx) {
                const unsigned col = (b_chunk_w + nx) * 16u + k_grp * 4u;
                const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][0]) * up_acc[mx][nx][0])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][1]) * up_acc[mx][nx][1])) << 16u);
                const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][2]) * up_acc[mx][nx][2])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][3]) * up_acc[mx][nx][3])) << 16u);
                *reinterpret_cast<WeaveLdsU2*>(dst_half + r * 64u + col) = make_uint2(p0, p1);
            }
        }
        weave_4wave_lds_barrier_65440(arena);
    }

    const WeaveLdsU16* lds_half1 = reinterpret_cast<const WeaveLdsU16*>(lds);
    const unsigned q_row = tid >> 4u;
    const unsigned q_lane = tid & 15u;

    #pragma clang loop unroll(disable)
    for (unsigned r0 = 0u; r0 < kBM; r0 += 16u) {
        const unsigned r = r0 + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        const WeaveLdsU16* src_p = (q_lane < 8u)
            ? (lds_half0 + r * 64u + q_lane * 8u)
            : (lds_half1 + r * 64u + (q_lane - 8u) * 8u);
        uint4 raw = make_uint4(0,0,0,0); if (valid) { raw = *reinterpret_cast<const WeaveLdsU4*>(src_p); }
        weave_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}



// ============================================================================
// ZERO-COPY UNROLLED REGISTER PIPELINES FOR BM=16 & BM=32 (ZERO v_mov_b32!)
// Eliminates same-iteration s_waitcnt vmcnt(0) stalls caused by register rotation!
// ============================================================================
template <unsigned kBM>
__device__ __forceinline__ void weave_s1_small_1x4_zc2(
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
    constexpr unsigned kTokenCacheOffset = 16384u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokenCacheOffset);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows) ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu) : num_tokens;
    }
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

    const unsigned n16_base = tile_n * 8u + wave_idx * 2u;
    uint64_t b_col_off[2];
    b_col_off[0] = (static_cast<uint64_t>(n16_base + 0u) * num_k64 * 64ull + lane) * 16ull;
    b_col_off[1] = (static_cast<uint64_t>(n16_base + 1u) * num_k64 * 64ull + lane) * 16ull;

    WeaveFloat4 gate_acc[kMXDL][2];
    WeaveFloat4 up_acc[kMXDL][2];
    uint32_t a_m_off[kMXDL];
    uint32_t sa_m_off[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        gate_acc[mx][0] = {0,0,0,0}; gate_acc[mx][1] = {0,0,0,0};
        up_acc[mx][0]   = {0,0,0,0}; up_acc[mx][1]   = {0,0,0,0};
        const unsigned r = mx * 16u + m_lane;
        const uint32_t tok = lds_tok[r];
        const bool ok = (r < valid_rows) && (tok < num_tokens);
        a_m_off[mx]  = ok ? (tok * K + k_grp * 16u) : 0xffffffffu;
        sa_m_off[mx] = ok ? (tok * num_k128) : 0xffffffffu;
    }

    auto load_k128 = [&](unsigned kb, uint4 (&av0)[kMXDL], uint4 (&av1)[kMXDL],
                         uint4 (&bg0)[2], uint4 (&bu0)[2], uint4 (&bg1)[2], uint4 (&bu1)[2],
                         float (&sa)[kMXDL], float& sbg, float& sbu) {
        const uint32_t ak = kb * 128u;
        const uint64_t bk = static_cast<uint64_t>(kb) * 2048ull;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av0[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak) : make_uint4(0,0,0,0);
            av1[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak + 64u) : make_uint4(0,0,0,0);
            sa[mx]  = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx] + kb] : 0.0f;
        }
        bg0[0] = weave_gload_u4(b_gate_exp + b_col_off[0] + bk);
        bg0[1] = weave_gload_u4(b_gate_exp + b_col_off[1] + bk);
        bu0[0] = weave_gload_u4(b_up_exp   + b_col_off[0] + bk);
        bu0[1] = weave_gload_u4(b_up_exp   + b_col_off[1] + bk);
        bg1[0] = weave_gload_u4(b_gate_exp + b_col_off[0] + bk + 1024ull);
        bg1[1] = weave_gload_u4(b_gate_exp + b_col_off[1] + bk + 1024ull);
        bu1[0] = weave_gload_u4(b_up_exp   + b_col_off[0] + bk + 1024ull);
        bu1[1] = weave_gload_u4(b_up_exp   + b_col_off[1] + bk + 1024ull);
        sbg = weave_as1_arr(bs_gate_row)[kb];
        sbu = weave_as1_arr(bs_up_row)[kb];
    };

    if constexpr (kBM == 16u) {
        if ((num_k128 >= 2u) && ((num_k128 & 1u) == 0u)) {
            uint4 av0_a[1], av1_a[1], bg0_a[2], bu0_a[2], bg1_a[2], bu1_a[2];
            uint4 av0_b[1], av1_b[1], bg0_b[2], bu0_b[2], bg1_b[2], bu1_b[2];
            float sa_a[1], sa_b[1], sbg_a, sbu_a, sbg_b, sbu_b;

            load_k128(0u, av0_a, av1_a, bg0_a, bu0_a, bg1_a, bu1_a, sa_a, sbg_a, sbu_a);
            load_k128(1u, av0_b, av1_b, bg0_b, bu0_b, bg1_b, bu1_b, sa_b, sbg_b, sbu_b);

            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb + 2u < num_k128; kb += 2u) {
                weave_s1_direct_reg_k128_mfma<1u>(av0_a, av1_a, bg0_a, bu0_a, bg1_a, bu1_a, sa_a, sbg_a, sbu_a, gate_acc, up_acc);
                load_k128(kb + 2u, av0_a, av1_a, bg0_a, bu0_a, bg1_a, bu1_a, sa_a, sbg_a, sbu_a);

                weave_s1_direct_reg_k128_mfma<1u>(av0_b, av1_b, bg0_b, bu0_b, bg1_b, bu1_b, sa_b, sbg_b, sbu_b, gate_acc, up_acc);
                load_k128(kb + 3u, av0_b, av1_b, bg0_b, bu0_b, bg1_b, bu1_b, sa_b, sbg_b, sbu_b);
            }
            weave_s1_direct_reg_k128_mfma<1u>(av0_a, av1_a, bg0_a, bu0_a, bg1_a, bu1_a, sa_a, sbg_a, sbu_a, gate_acc, up_acc);
            weave_s1_direct_reg_k128_mfma<1u>(av0_b, av1_b, bg0_b, bu0_b, bg1_b, bu1_b, sa_b, sbg_b, sbu_b, gate_acc, up_acc);
        } else {
            #pragma clang loop unroll(disable)
            for (unsigned kb = 0u; kb < num_k128; ++kb) {
                uint4 av0[1], av1[1], bg0[2], bu0[2], bg1[2], bu1[2];
                float sa[1], sbg, sbu;
                load_k128(kb, av0, av1, bg0, bu0, bg1, bu1, sa, sbg, sbu);
                weave_s1_direct_reg_k128_mfma<1u>(av0, av1, bg0, bu0, bg1, bu1, sa, sbg, sbu, gate_acc, up_acc);
            }
        }
    } else {
        // Zero-Copy 2-Half K=128 Pipeline for BM=32 Stage 1 (only 80 VGPRs total -> ZERO spills, ZERO v_mov_b32!)
        uint4 av0[2], bg0[2], bu0[2], av1[2], bg1[2], bu1[2];
        float sa[2], sbg, sbu;
        #pragma unroll
        for (unsigned mx = 0u; mx < 2u; ++mx) {
            av0[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx]) : make_uint4(0,0,0,0);
            sa[mx]  = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx]] : 0.0f;
        }
        bg0[0] = weave_gload_u4(b_gate_exp + b_col_off[0]);
        bg0[1] = weave_gload_u4(b_gate_exp + b_col_off[1]);
        bu0[0] = weave_gload_u4(b_up_exp   + b_col_off[0]);
        bu0[1] = weave_gload_u4(b_up_exp   + b_col_off[1]);
        sbg = weave_as1_arr(bs_gate_row)[0];
        sbu = weave_as1_arr(bs_up_row)[0];

        #pragma unroll
        for (unsigned mx = 0u; mx < 2u; ++mx) {
            av1[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + 64u) : make_uint4(0,0,0,0);
        }
        bg1[0] = weave_gload_u4(b_gate_exp + b_col_off[0] + 1024ull);
        bg1[1] = weave_gload_u4(b_gate_exp + b_col_off[1] + 1024ull);
        bu1[0] = weave_gload_u4(b_up_exp   + b_col_off[0] + 1024ull);
        bu1[1] = weave_gload_u4(b_up_exp   + b_col_off[1] + 1024ull);

        #pragma clang loop unroll(disable)
        for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
            const unsigned nkb = kb + 1u;
            const uint32_t nak = nkb * 128u;
            const uint64_t nbk = static_cast<uint64_t>(nkb) * 2048ull;

            weave_s1_direct_reg_half_mfma<2u>(av0, bg0, bu0, sa, sbg, sbu, gate_acc, up_acc);
            #pragma unroll
            for (unsigned mx = 0u; mx < 2u; ++mx) {
                av0[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + nak) : make_uint4(0,0,0,0);
            }
            bg0[0] = weave_gload_u4(b_gate_exp + b_col_off[0] + nbk);
            bg0[1] = weave_gload_u4(b_gate_exp + b_col_off[1] + nbk);
            bu0[0] = weave_gload_u4(b_up_exp   + b_col_off[0] + nbk);
            bu0[1] = weave_gload_u4(b_up_exp   + b_col_off[1] + nbk);

            weave_s1_direct_reg_half_mfma<2u>(av1, bg1, bu1, sa, sbg, sbu, gate_acc, up_acc);
            #pragma unroll
            for (unsigned mx = 0u; mx < 2u; ++mx) {
                av1[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + nak + 64u) : make_uint4(0,0,0,0);
                sa[mx]  = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx] + nkb] : 0.0f;
            }
            bg1[0] = weave_gload_u4(b_gate_exp + b_col_off[0] + nbk + 1024ull);
            bg1[1] = weave_gload_u4(b_gate_exp + b_col_off[1] + nbk + 1024ull);
            bu1[0] = weave_gload_u4(b_up_exp   + b_col_off[0] + nbk + 1024ull);
            bu1[1] = weave_gload_u4(b_up_exp   + b_col_off[1] + nbk + 1024ull);
            sbg = weave_as1_arr(bs_gate_row)[nkb];
            sbu = weave_as1_arr(bs_up_row)[nkb];
        }
        weave_s1_direct_reg_k128_mfma<2u>(av0, av1, bg0, bu0, bg1, bu1, sa, sbg, sbu, gate_acc, up_acc);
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
                weave_bk64_silu(gate_acc[mx][nx][0]) * up_acc[mx][nx][0])) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx][1]) * up_acc[mx][nx][1])) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx][2]) * up_acc[mx][nx][2])) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx][3]) * up_acc[mx][nx][3])) << 16u);
            *reinterpret_cast<WeaveLdsU2*>(lds_q + r * 128u + col) = make_uint2(p0, p1);
        }
    }
    weave_4wave_lds_barrier_65440(arena);

    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        uint4 raw = make_uint4(0,0,0,0);
        if (valid) { raw = *reinterpret_cast<const WeaveLdsU4*>(lds_q + r * 128u + q_lane * 8u); }
        weave_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

template <unsigned kBM>
__device__ __forceinline__ void weave_s2_small_1x4_zc(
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
    constexpr unsigned kTokenCacheOffset = 16384u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokenCacheOffset);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows) ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu) : route_rows;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = K >> 7u;
    const unsigned num_k64 = K >> 6u;
    const unsigned n_blocks = N >> 7u;
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * N * K;
    const float* bs_row = b_scale_base + (static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * n_blocks + tile_n) * num_k128;

    const unsigned n16_base = tile_n * 8u + wave_idx * 2u;
    uint64_t b_col_off[2];
    b_col_off[0] = (static_cast<uint64_t>(n16_base + 0u) * num_k64 * 64ull + lane) * 16ull;
    b_col_off[1] = (static_cast<uint64_t>(n16_base + 1u) * num_k64 * 64ull + lane) * 16ull;

    WeaveFloat4 acc[kMXDL][2];
    uint32_t a_m_off[kMXDL];
    uint32_t sa_m_off[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        acc[mx][0] = {0,0,0,0}; acc[mx][1] = {0,0,0,0};
        const unsigned r = mx * 16u + m_lane;
        const uint32_t tok = lds_tok[r];
        const bool ok = (r < valid_rows) && (tok < route_rows);
        a_m_off[mx]  = ok ? (tok * K + k_grp * 16u) : 0xffffffffu;
        sa_m_off[mx] = ok ? (tok * num_k128) : 0xffffffffu;
    }

