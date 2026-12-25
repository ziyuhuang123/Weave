    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_roff[4];
    #pragma unroll
    for (unsigned ap = 0u; ap < 4u; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_roff[ap] = ((r < valid_rows) && (tok < num_tokens)) ? (tok * K + a_c16 * 16u) : 0xffffffffu;
    }
    const uint32_t tok_sa = lds_tok[tid];
    const uint32_t sa_roff = ((tid < valid_rows) && (tok_sa < num_tokens)) ? (tok_sa * num_k128) : 0xffffffffu;

    const uint8_t* b_my_exp = (wave_idx < 2u) ? b_gate_exp : b_up_exp;
    const unsigned b_my_nx  = wave_idx & 1u;

    #pragma clang loop unroll(disable)
    for (unsigned sub_n = 0u; sub_n < 4u; ++sub_n) {
        WeaveFloat4 gate_acc[kMXDL][kNXDL];
        WeaveFloat4 up_acc[kMXDL][kNXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            gate_acc[mx][0] = {0,0,0,0}; gate_acc[mx][1] = {0,0,0,0};
            up_acc[mx][0]   = {0,0,0,0}; up_acc[mx][1]   = {0,0,0,0};
        }

        const unsigned n16_my = tile_n * 8u + sub_n * 2u + b_my_nx;

        #pragma unroll
        for (unsigned ap = 0u; ap < 4u; ++ap) {
            const unsigned r = ap * 64u + a_r64;
            const uint4 av = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap]) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<WeaveLdsU4*>(lds + r * 64u + (a_c16 ^ ((r >> 1u) & 3u)) * 16u) = av;
        }
        *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + wave_idx * 1024u + lane * 16u) =
            weave_gload_u4(b_my_exp + (static_cast<uint64_t>(n16_my) * num_k64 * 64ull + lane) * 16ull);
        reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff] : 0.0f;
        float sb_g_cur = weave_as1_arr(bs_gate_row)[0];
        float sb_u_cur = weave_as1_arr(bs_up_row)[0];
        weave_4wave_lds_barrier_65440(arena);

        #pragma clang loop unroll(disable)
        for (unsigned k64 = 0u; k64 + 1u < num_k64; ++k64) {
            const unsigned next_k64 = k64 + 1u;
            const unsigned next_sidx = next_k64 >> 1u;
            const uint32_t ak_off = next_k64 * 64u;
            const unsigned cur_st = k64 & 1u;
            const unsigned nxt_st = next_k64 & 1u;
            const WeaveLdsU8* lds_a_cur  = lds + cur_st * kAStageBytes;
            const WeaveLdsU8* lds_bg_cur = lds + kBBaseOff + cur_st * kBStageBytes;
            const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 1024u);
            WeaveLdsU8* lds_a_nxt = lds + nxt_st * kAStageBytes;

            // Half-A #0 (ap=0,1) + B_next hidden behind mx=0..1 (256 cycles)!
            const uint4 an0 = (a_roff[0] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[0] + ak_off) : make_uint4(0,0,0,0);
            const uint4 an1 = (a_roff[1] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[1] + ak_off) : make_uint4(0,0,0,0);
            const uint4 b_next = weave_gload_u4(
                b_my_exp + ((static_cast<uint64_t>(n16_my) * num_k64 + next_k64) * 64ull + lane) * 16ull);

            weave_lds_s1_k64_mfma_range<0u, 2u, kNXDL>(
                lds_a_cur, lds_bg_cur, lds_bg_cur + 2048u, lds_sa_cur,
                row_base_w, 0u, lane, m_lane, k_grp, sb_g_cur, sb_u_cur, gate_acc, up_acc);

            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (0u + a_r64) * 64u + (a_c16 ^ (((0u + a_r64) >> 1u) & 3u)) * 16u) = an0;
            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (64u + a_r64) * 64u + (a_c16 ^ (((64u + a_r64) >> 1u) & 3u)) * 16u) = an1;

            // Half-A #1 (ap=2,3) + scales hidden behind mx=2..3 (256 cycles), reusing an0/an1 VGPRs!
            const uint4 an2 = (a_roff[2] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[2] + ak_off) : make_uint4(0,0,0,0);
            const uint4 an3 = (a_roff[3] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[3] + ak_off) : make_uint4(0,0,0,0);
            const float sa_next = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff + next_sidx] : 0.0f;
            const float sb_g_next = weave_as1_arr(bs_gate_row)[next_sidx];
            const float sb_u_next = weave_as1_arr(bs_up_row)[next_sidx];

            weave_lds_s1_k64_mfma_range<2u, 4u, kNXDL>(
                lds_a_cur, lds_bg_cur, lds_bg_cur + 2048u, lds_sa_cur,
                row_base_w, 0u, lane, m_lane, k_grp, sb_g_cur, sb_u_cur, gate_acc, up_acc);

            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (128u + a_r64) * 64u + (a_c16 ^ (((128u + a_r64) >> 1u) & 3u)) * 16u) = an2;
            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (192u + a_r64) * 64u + (a_c16 ^ (((192u + a_r64) >> 1u) & 3u)) * 16u) = an3;
            *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + nxt_st * kBStageBytes + wave_idx * 1024u + lane * 16u) = b_next;
            reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + nxt_st * 1024u)[tid] = sa_next;
            sb_g_cur = sb_g_next;
            sb_u_cur = sb_u_next;
            weave_4wave_lds_barrier_65440(arena);
        }

        {
            const unsigned cur_st = (num_k64 - 1u) & 1u;
            const WeaveLdsU8* lds_bg_cur = lds + kBBaseOff + cur_st * kBStageBytes;
            weave_lds_s1_k64_mfma_range<0u, 4u, kNXDL>(
                lds + cur_st * kAStageBytes, lds_bg_cur, lds_bg_cur + 2048u,
                reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 1024u),
                row_base_w, 0u, lane, m_lane, k_grp, sb_g_cur, sb_u_cur, gate_acc, up_acc);
        }
        weave_4wave_lds_barrier_65440(arena);

        WeaveLdsU16* lds_sub = reinterpret_cast<WeaveLdsU16*>(lds);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const unsigned r = row_base_w + mx * 16u + m_lane;
            #pragma unroll
            for (unsigned nx = 0u; nx < kNXDL; ++nx) {
                const unsigned col = nx * 16u + k_grp * 4u;
                const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][0]) * up_acc[mx][nx][0])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][1]) * up_acc[mx][nx][1])) << 16u);
                const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][2]) * up_acc[mx][nx][2])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][nx][3]) * up_acc[mx][nx][3])) << 16u);
                *reinterpret_cast<WeaveLdsU2*>(lds_sub + r * 32u + col) = make_uint2(p0, p1);
            }
        }
        weave_4wave_lds_barrier_65440(arena);

        if (sub_n < 3u) {
            const unsigned s_row = tid >> 2u;
            const unsigned s_lane = tid & 3u;
            #pragma clang loop unroll(disable)
            for (unsigned r0 = 0u; r0 < 256u; r0 += 64u) {
                const unsigned r = r0 + s_row;
                if (r < valid_rows && (row_offset + r) < route_rows) {
                    const uint4 val = *reinterpret_cast<const WeaveLdsU4*>(lds_sub + r * 32u + s_lane * 8u);
                    weave_gstore_u4(stage1_tmp_bf16 + static_cast<uint64_t>(row_offset + r) * N + tile_n * 128u + sub_n * 32u + s_lane * 8u, val);
                }
            }
            weave_4wave_lds_barrier_65440(arena);
        }
    }

    const WeaveLdsU16* lds_sub3 = reinterpret_cast<const WeaveLdsU16*>(lds);
    const unsigned q_row = tid >> 4u;
    const unsigned q_lane = tid & 15u;

    #pragma clang loop unroll(disable)
    for (unsigned r0 = 0u; r0 < 256u; r0 += 16u) {
        const unsigned r = r0 + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        uint4 raw = make_uint4(0,0,0,0);
        if (valid) {
            if (q_lane < 12u) {
                raw = weave_gload_u4(stage1_tmp_bf16 + static_cast<uint64_t>(dense_row) * N + tile_n * 128u + q_lane * 8u);
            } else {
                raw = *reinterpret_cast<const WeaveLdsU4*>(lds_sub3 + r * 32u + (q_lane - 12u) * 8u);
            }
        }
        weave_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ void weave_s2_true_bm256(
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

    constexpr unsigned kMXDL = 4u;
    constexpr unsigned kNXDL = 4u;
    constexpr unsigned kAStageBytes = 16384u;
    constexpr unsigned kBBaseOff = 32768u;
    constexpr unsigned kBStageBytes = 4096u;
    constexpr unsigned kSaBaseOff = 40960u;
    constexpr unsigned kTokOff = 43008u;

    const unsigned row_base_w = wave_idx * 64u;
    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    lds_tok[tid] = (tid < valid_rows) ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu) : route_rows;
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = K >> 7u;
    const unsigned num_k64 = K >> 6u;
    const unsigned n_blocks = N >> 7u;
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * N * K;
    const float* bs_row = b_scale_base + (static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * n_blocks + tile_n) * num_k128;

    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_roff[4];
    #pragma unroll
    for (unsigned ap = 0u; ap < 4u; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_roff[ap] = ((r < valid_rows) && (tok < route_rows)) ? (tok * K + a_c16 * 16u) : 0xffffffffu;
    }
    const uint32_t tok_sa = lds_tok[tid];
    const uint32_t sa_roff = ((tid < valid_rows) && (tok_sa < route_rows)) ? (tok_sa * num_k128) : 0xffffffffu;

    #pragma clang loop unroll(disable)
    for (unsigned n_half = 0u; n_half < 2u; ++n_half) {
        WeaveFloat4 acc[kMXDL][kNXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            #pragma unroll
            for (unsigned nx = 0u; nx < kNXDL; ++nx) acc[mx][nx] = {0,0,0,0};
        }

        const unsigned n16_my = tile_n * 8u + n_half * 4u + wave_idx;

        #pragma unroll
        for (unsigned ap = 0u; ap < 4u; ++ap) {
            const unsigned r = ap * 64u + a_r64;
            const uint4 av = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap]) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<WeaveLdsU4*>(lds + r * 64u + (a_c16 ^ ((r >> 1u) & 3u)) * 16u) = av;
        }
        *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + wave_idx * 1024u + lane * 16u) =
            weave_gload_u4(b_exp + (static_cast<uint64_t>(n16_my) * num_k64 * 64ull + lane) * 16ull);
        reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff] : 0.0f;
        float sb_cur = weave_as1_arr(bs_row)[0];
        weave_4wave_lds_barrier_65440(arena);

        #pragma clang loop unroll(disable)
        for (unsigned k64 = 0u; k64 + 1u < num_k64; ++k64) {
            const unsigned next_k64 = k64 + 1u;
            const unsigned next_sidx = next_k64 >> 1u;
            const uint32_t ak_off = next_k64 * 64u;
            const unsigned cur_st = k64 & 1u;
            const unsigned nxt_st = next_k64 & 1u;
            const WeaveLdsU8* lds_a_cur = lds + cur_st * kAStageBytes;
            const WeaveLdsU8* lds_b_cur = lds + kBBaseOff + cur_st * kBStageBytes;
            const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 1024u);
            WeaveLdsU8* lds_a_nxt = lds + nxt_st * kAStageBytes;

            const uint4 an0 = (a_roff[0] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[0] + ak_off) : make_uint4(0,0,0,0);
            const uint4 an1 = (a_roff[1] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[1] + ak_off) : make_uint4(0,0,0,0);
            const uint4 b_next = weave_gload_u4(
                b_exp + ((static_cast<uint64_t>(n16_my) * num_k64 + next_k64) * 64ull + lane) * 16ull);

            weave_lds_s2_k64_mfma_range<0u, 2u, kNXDL>(
                lds_a_cur, lds_b_cur, lds_sa_cur, row_base_w, 0u, lane, m_lane, k_grp, sb_cur, acc);

            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (0u + a_r64) * 64u + (a_c16 ^ (((0u + a_r64) >> 1u) & 3u)) * 16u) = an0;
            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (64u + a_r64) * 64u + (a_c16 ^ (((64u + a_r64) >> 1u) & 3u)) * 16u) = an1;

            const uint4 an2 = (a_roff[2] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[2] + ak_off) : make_uint4(0,0,0,0);
            const uint4 an3 = (a_roff[3] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[3] + ak_off) : make_uint4(0,0,0,0);
            const float sa_next = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff + next_sidx] : 0.0f;
            const float sb_next = weave_as1_arr(bs_row)[next_sidx];

            weave_lds_s2_k64_mfma_range<2u, 4u, kNXDL>(
                lds_a_cur, lds_b_cur, lds_sa_cur, row_base_w, 0u, lane, m_lane, k_grp, sb_cur, acc);

            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (128u + a_r64) * 64u + (a_c16 ^ (((128u + a_r64) >> 1u) & 3u)) * 16u) = an2;
            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + (192u + a_r64) * 64u + (a_c16 ^ (((192u + a_r64) >> 1u) & 3u)) * 16u) = an3;
            *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + nxt_st * kBStageBytes + wave_idx * 1024u + lane * 16u) = b_next;
            reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + nxt_st * 1024u)[tid] = sa_next;
            sb_cur = sb_next;
            weave_4wave_lds_barrier_65440(arena);
        }

        {
            const unsigned cur_st = (num_k64 - 1u) & 1u;
            weave_lds_s2_k64_mfma_range<0u, 4u, kNXDL>(
                lds + cur_st * kAStageBytes,
                lds + kBBaseOff + cur_st * kBStageBytes,
                reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 1024u),
                row_base_w, 0u, lane, m_lane, k_grp, sb_cur, acc);
        }
        weave_4wave_lds_barrier_65440(arena);

        WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const unsigned r = row_base_w + mx * 16u + m_lane;
            const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
            #pragma unroll
            for (unsigned nx = 0u; nx < kNXDL; ++nx) {
                const unsigned col = nx * 16u + k_grp * 4u;
                const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][0] * weight)) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][1] * weight)) << 16u);
                const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][2] * weight)) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx][3] * weight)) << 16u);
                const unsigned c8 = (col >> 2u) ^ (r & 7u);
                *reinterpret_cast<WeaveLdsU2*>(lds_c + r * 64u + c8 * 4u) = make_uint2(p0, p1);
            }
        }
        weave_4wave_lds_barrier_65440(arena);

        const unsigned h_row = tid >> 3u;
        const unsigned h_lane = tid & 7u;
        #pragma unroll
        for (unsigned r0 = 0u; r0 < 256u; r0 += 32u) {
            const unsigned r = r0 + h_row;
            const uint32_t tok_m = lds_tok[r];
            if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
                const unsigned c8_0 = (h_lane * 2u + 0u) ^ (r & 7u);
                const unsigned c8_1 = (h_lane * 2u + 1u) ^ (r & 7u);
                const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 64u + c8_0 * 4u);
                const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 64u + c8_1 * 4u);
                weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n * 128u + n_half * 64u + h_lane * 8u, make_uint4(u0.x, u0.y, u1.x, u1.y));
            }
        }
        weave_4wave_lds_barrier_65440(arena);
    }
    asm volatile("" ::: "memory");
}


template <unsigned kMXDL, unsigned kNXDL>
__device__ __forceinline__ void weave_s2_direct_reg_k128_mfma(
    const uint4 (&av0)[kMXDL],
    const uint4 (&av1)[kMXDL],
    const uint4 (&b0)[kNXDL],
    const uint4 (&b1)[kNXDL],
    const float (&sa_m)[kMXDL],
    float sb,
    WeaveFloat4 (&acc)[kMXDL][kNXDL])
{
    int64_t b0_lo[kNXDL], b0_hi[kNXDL], b1_lo[kNXDL], b1_hi[kNXDL];
    #pragma unroll
    for (unsigned nx = 0u; nx < kNXDL; ++nx) {
        b0_lo[nx] = weave_pack_i64(b0[nx].x, b0[nx].y);
        b0_hi[nx] = weave_pack_i64(b0[nx].z, b0[nx].w);
        b1_lo[nx] = weave_pack_i64(b1[nx].x, b1[nx].y);
        b1_hi[nx] = weave_pack_i64(b1[nx].z, b1[nx].w);
    }
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const int64_t a00 = weave_pack_i64(av0[mx].x, av0[mx].y);
        const int64_t a01 = weave_pack_i64(av0[mx].z, av0[mx].w);
        const int64_t a10 = weave_pack_i64(av1[mx].x, av1[mx].y);
        const int64_t a11 = weave_pack_i64(av1[mx].z, av1[mx].w);
        const float sab = sa_m[mx] * sb;
        #pragma unroll
        for (unsigned nx = 0u; nx < kNXDL; ++nx) {
            WeaveFloat4 t = {0,0,0,0};
            t = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_lo[nx], a00, t, 0, 0, 0);
            t = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_hi[nx], a01, t, 0, 0, 0);
            t = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_lo[nx], a10, t, 0, 0, 0);
            t = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_hi[nx], a11, t, 0, 0, 0);
            acc[mx][nx] += t * sab;
        }
    }
}

// ============================================================================
// AITER-INSPIRED 1x4 WAVE LAYOUT + BK=128 DOUBLE-BUFFERED A-LDS + ZERO B IN LDS!
// - BM=64  Stage 1: 1-pass 64x128  (kMXDL=4, kNXDL=2 -> 64 acc VGPRs, 16KB A-LDS, 0 B-LDS, 1 barrier/K128!)
// - BM=128 Stage 1: 2-pass 128x64  (kMXDL=8, kNXDL=1 -> 64 acc VGPRs, 32KB A-LDS, 0 B-LDS, 1 barrier/K128, 0 global tmp!)
// - BM=64  Stage 2: 1-pass 64x128  (kMXDL=4, kNXDL=2 -> 32 acc VGPRs, 16KB A-LDS, 0 B-LDS, 1 barrier/K128!)
// - BM=128 Stage 2: 1-pass 128x128 (kMXDL=8, kNXDL=2 -> 64 acc VGPRs, 32KB A-LDS, 0 B-LDS, 1 barrier/K128!)
// ============================================================================
template <unsigned kBM>
__device__ __forceinline__ void weave_s1_1x4_bk128_zerob(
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
    static_assert(kBM == 64u || kBM == 128u);
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kSubNPasses = (kBM == 64u) ? 1u : 2u;
    constexpr unsigned kMXDL = kBM / 16u;
    constexpr unsigned kNXDL = (kBM == 64u) ? 2u : 1u;
    constexpr unsigned kAPasses = kBM / 32u;
    constexpr unsigned kAStageBytes = kBM * 128u;
    constexpr unsigned kSaBaseOff = (kBM == 64u) ? 16384u : 32768u;
    constexpr unsigned kTokOff = (kBM == 64u) ? 17408u : 33792u;
    constexpr unsigned kHalf0Off = 48128u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows) ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu) : num_tokens;
    }
    weave_4wave_lds_barrier_65440(arena);

