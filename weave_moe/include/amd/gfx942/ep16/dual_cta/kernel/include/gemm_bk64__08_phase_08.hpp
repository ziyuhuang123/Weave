    const unsigned num_k128 = K >> 7u;
    const unsigned num_k64 = K >> 6u;
    const unsigned n_blocks = N >> 7u;
    const uint64_t expert_b_bytes = static_cast<uint64_t>(N) * K * 2ull;
    const uint8_t* b_gate_exp = b_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * expert_b_bytes;
    const uint8_t* b_up_exp = b_gate_exp + static_cast<uint64_t>(N) * K;
    const uint64_t expert_bs_stride = static_cast<uint64_t>(n_blocks) * 2ull * num_k128;
    const float* bs_gate_row = b_scale_base + static_cast<uint64_t>(static_cast<uint32_t>(expert_id)) * expert_bs_stride + static_cast<uint64_t>(tile_n) * num_k128;
    const float* bs_up_row = bs_gate_row + static_cast<uint64_t>(n_blocks) * num_k128;

    const unsigned a_r32 = tid >> 3u;
    const unsigned a_c16 = tid & 7u;
    uint32_t a_roff[kAPasses];
    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 32u + a_r32;
        const uint32_t tok = lds_tok[r];
        a_roff[ap] = ((r < valid_rows) && (tok < num_tokens)) ? (tok * K + a_c16 * 16u) : 0xffffffffu;
    }
    const bool sa_active = (tid < kBM);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : num_tokens;
    const uint32_t sa_roff = ((tid < valid_rows) && sa_active && (tok_sa < num_tokens)) ? (tok_sa * num_k128) : 0xffffffffu;

    WeaveLdsU16* lds_half0 = reinterpret_cast<WeaveLdsU16*>(lds + kHalf0Off);

    #pragma clang loop unroll(disable)
    for (unsigned n_half = 0u; n_half < kSubNPasses; ++n_half) {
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

        uint64_t b_col_off[kNXDL];
        #pragma unroll
        for (unsigned nx = 0u; nx < kNXDL; ++nx) {
            const unsigned n16 = (kBM == 64u)
                ? (tile_n * 8u + wave_idx * 2u + nx)
                : (tile_n * 8u + n_half * 4u + wave_idx);
            b_col_off[nx] = (static_cast<uint64_t>(n16) * num_k64 * 64ull + lane) * 16ull;
        }

        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            const unsigned r = ap * 32u + a_r32;
            const uint4 av = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap]) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<WeaveLdsU4*>(lds + r * 128u + (a_c16 ^ (r & 7u)) * 16u) = av;
        }
        if (sa_active) {
            reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff] : 0.0f;
        }
        WeaveI64x2 bg0[kNXDL], bu0[kNXDL], bg1[kNXDL], bu1[kNXDL];
        #pragma unroll
        for (unsigned nx = 0u; nx < kNXDL; ++nx) {
            bg0[nx] = weave_gload_i64x2(b_gate_exp + b_col_off[nx]);
            bu0[nx] = weave_gload_i64x2(b_up_exp   + b_col_off[nx]);
            bg1[nx] = weave_gload_i64x2(b_gate_exp + b_col_off[nx] + 1024ull);
            bu1[nx] = weave_gload_i64x2(b_up_exp   + b_col_off[nx] + 1024ull);
        }
        float sb_g_cur = weave_as1_arr(bs_gate_row)[0];
        float sb_u_cur = weave_as1_arr(bs_up_row)[0];
        weave_4wave_lds_barrier_65440(arena);

        #pragma clang loop unroll(disable)
        for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
            const unsigned next_kb = kb + 1u;
            const uint32_t ak_off = next_kb * 128u;
            const uint64_t bk_off = static_cast<uint64_t>(next_kb) * 2048ull;
            const unsigned cur_st = kb & 1u;
            const unsigned nxt_st = next_kb & 1u;
            const WeaveLdsU8* lds_a_cur = lds + cur_st * kAStageBytes;
            const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u);
            WeaveLdsU8* lds_a_nxt = lds + nxt_st * kAStageBytes;

            // Prefetch A_next BEFORE the 32 MFMAs (512 cycles of HBM3 flight time, 0 extra B_next VGPRs -> 0 spills!)
            uint4 a_next[kAPasses];
            #pragma unroll
            for (unsigned ap = 0u; ap < kAPasses; ++ap) {
                a_next[ap] = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap] + ak_off) : make_uint4(0u, 0u, 0u, 0u);
            }
            const float sa_next = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff + next_kb] : 0.0f;

            // In-place 2-phase W1 prefetch (nx=0 -> reload nx=0 -> nx=1 hides 512 cycles of HBM3! 0 extra VGPRs!)
            #pragma unroll
            for (unsigned nx = 0u; nx < kNXDL; ++nx) {
                #pragma unroll
                for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                    const unsigned rm = mx * 16u + m_lane;
                    const WeaveI64x2 av0 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
                    const WeaveI64x2 av1 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
                    const float sa_val = lds_sa_cur[rm];
                    const float sab_g = sa_val * sb_g_cur;
                    const float sab_u = sa_val * sb_u_cur;
                    WeaveFloat4 tg = {0,0,0,0}, tu = {0,0,0,0};
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0[nx][0], av0[0], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0[nx][0], av0[0], tu, 0, 0, 0);
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0[nx][1], av0[1], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0[nx][1], av0[1], tu, 0, 0, 0);
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1[nx][0], av1[0], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1[nx][0], av1[0], tu, 0, 0, 0);
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1[nx][1], av1[1], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1[nx][1], av1[1], tu, 0, 0, 0);
                    gate_acc[mx][nx] += tg * sab_g;
                    up_acc[mx][nx]   += tu * sab_u;
                }
                bg0[nx] = weave_gload_i64x2(b_gate_exp + b_col_off[nx] + bk_off);
                bu0[nx] = weave_gload_i64x2(b_up_exp   + b_col_off[nx] + bk_off);
                bg1[nx] = weave_gload_i64x2(b_gate_exp + b_col_off[nx] + bk_off + 1024ull);
                bu1[nx] = weave_gload_i64x2(b_up_exp   + b_col_off[nx] + bk_off + 1024ull);
            }
            const float sb_g_next = weave_as1_arr(bs_gate_row)[next_kb];
            const float sb_u_next = weave_as1_arr(bs_up_row)[next_kb];

            #pragma unroll
            for (unsigned ap = 0u; ap < kAPasses; ++ap) {
                const unsigned r = ap * 32u + a_r32;
                *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + r * 128u + (a_c16 ^ (r & 7u)) * 16u) = a_next[ap];
            }
            if (sa_active) {
                reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + nxt_st * 512u)[tid] = sa_next;
            }
            sb_g_cur = sb_g_next;
            sb_u_cur = sb_u_next;
            weave_4wave_lds_barrier_65440(arena);
        }

        {
            const unsigned cur_st = (num_k128 - 1u) & 1u;
            const WeaveLdsU8* lds_a_cur = lds + cur_st * kAStageBytes;
            const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u);
            #pragma unroll
            for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                const unsigned rm = mx * 16u + m_lane;
                const WeaveI64x2 av0 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
                const WeaveI64x2 av1 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
                const float sa_val = lds_sa_cur[rm];
                const float sab_g = sa_val * sb_g_cur;
                const float sab_u = sa_val * sb_u_cur;
                #pragma unroll
                for (unsigned nx = 0u; nx < kNXDL; ++nx) {
                    WeaveFloat4 tg = {0,0,0,0}, tu = {0,0,0,0};
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0[nx][0], av0[0], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0[nx][0], av0[0], tu, 0, 0, 0);
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0[nx][1], av0[1], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0[nx][1], av0[1], tu, 0, 0, 0);
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1[nx][0], av1[0], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1[nx][0], av1[0], tu, 0, 0, 0);
                    tg = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1[nx][1], av1[1], tg, 0, 0, 0);
                    tu = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1[nx][1], av1[1], tu, 0, 0, 0);
                    gate_acc[mx][nx] += tg * sab_g;
                    up_acc[mx][nx]   += tu * sab_u;
                }
            }
        }
        weave_4wave_lds_barrier_65440(arena);

        if constexpr (kBM == 64u) {
            WeaveLdsU16* lds_q = reinterpret_cast<WeaveLdsU16*>(lds);
            #pragma unroll
            for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                const unsigned r = mx * 16u + m_lane;
                #pragma unroll
                for (unsigned nx = 0u; nx < kNXDL; ++nx) {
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
        } else {
            WeaveLdsU16* dst_half = (n_half == 0u) ? lds_half0 : reinterpret_cast<WeaveLdsU16*>(lds);
            #pragma unroll
            for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                const unsigned r = mx * 16u + m_lane;
                const unsigned col = wave_idx * 16u + k_grp * 4u;
                const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][0][0]) * up_acc[mx][0][0])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][0][1]) * up_acc[mx][0][1])) << 16u);
                const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][0][2]) * up_acc[mx][0][2])) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                    weave_bk64_silu(gate_acc[mx][0][3]) * up_acc[mx][0][3])) << 16u);
                *reinterpret_cast<WeaveLdsU2*>(dst_half + r * 64u + col) = make_uint2(p0, p1);
            }
            weave_4wave_lds_barrier_65440(arena);
        }
    }

    unsigned q_tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(q_tid));
    const unsigned q_row = q_tid >> 4u;
    const unsigned q_lane = q_tid & 15u;
    if constexpr (kBM == 64u) {
        const WeaveLdsU16* lds_q = reinterpret_cast<const WeaveLdsU16*>(lds);
        #pragma clang loop unroll(disable)
        for (unsigned r0 = 0u; r0 < 64u; r0 += 16u) {
            const unsigned r = r0 + q_row;
            const unsigned dense_row = row_offset + r;
            const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
            uint4 raw = make_uint4(0,0,0,0);
            if (valid) { raw = *reinterpret_cast<const WeaveLdsU4*>(lds_q + r * 128u + q_lane * 8u); }
            weave_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
        }
    } else {
        const WeaveLdsU16* lds_half1 = reinterpret_cast<const WeaveLdsU16*>(lds);
        #pragma clang loop unroll(disable)
        for (unsigned r0 = 0u; r0 < 128u; r0 += 16u) {
            const unsigned r = r0 + q_row;
            const unsigned dense_row = row_offset + r;
            const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
            const WeaveLdsU16* src_p = (q_lane < 8u)
                ? (lds_half0 + r * 64u + q_lane * 8u)
                : (lds_half1 + r * 64u + (q_lane - 8u) * 8u);
            uint4 raw = make_uint4(0,0,0,0);
            if (valid) { raw = *reinterpret_cast<const WeaveLdsU4*>(src_p); }
            weave_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
        }
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

template <unsigned kBM>
__device__ __forceinline__ void weave_s2_1x4_bk128_zerob(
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

    constexpr unsigned kMXDL = kBM / 16u;
    constexpr unsigned kNXDL = 2u;
    constexpr unsigned kAPasses = kBM / 32u;
    constexpr unsigned kAStageBytes = kBM * 128u;
    constexpr unsigned kSaBaseOff = (kBM == 64u) ? 16384u : 32768u;
    constexpr unsigned kTokOff = (kBM == 64u) ? 17408u : 33792u;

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

    const unsigned a_r32 = tid >> 3u;
    const unsigned a_c16 = tid & 7u;
    uint32_t a_roff[kAPasses];
    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 32u + a_r32;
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

    uint64_t b_col_off[2];
    b_col_off[0] = (static_cast<uint64_t>(tile_n * 8u + wave_idx * 2u + 0u) * num_k64 * 64ull + lane) * 16ull;
    b_col_off[1] = (static_cast<uint64_t>(tile_n * 8u + wave_idx * 2u + 1u) * num_k64 * 64ull + lane) * 16ull;

    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 32u + a_r32;
        const uint4 av = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap]) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<WeaveLdsU4*>(lds + r * 128u + (a_c16 ^ (r & 7u)) * 16u) = av;
    }
    if (sa_active) {
        reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff] : 0.0f;
    }
    WeaveI64x2 bw0[2], bw1[2];
    bw0[0] = weave_gload_i64x2(b_exp + b_col_off[0]);
    bw0[1] = weave_gload_i64x2(b_exp + b_col_off[1]);
    bw1[0] = weave_gload_i64x2(b_exp + b_col_off[0] + 1024ull);
    bw1[1] = weave_gload_i64x2(b_exp + b_col_off[1] + 1024ull);
    float sb_cur = weave_as1_arr(bs_row)[0];
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
        const unsigned next_kb = kb + 1u;
        const uint32_t ak_off = next_kb * 128u;
        const uint64_t bk_off = static_cast<uint64_t>(next_kb) * 2048ull;
        const unsigned cur_st = kb & 1u;
        const unsigned nxt_st = next_kb & 1u;
        const WeaveLdsU8* lds_a_cur = lds + cur_st * kAStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u);
        WeaveLdsU8* lds_a_nxt = lds + nxt_st * kAStageBytes;

        // Prefetch ALL of A_next AND ALL of B_next BEFORE the 16..32 MFMAs (only 72..112 VGPRs total -> 0 spills!)
        uint4 a_next[kAPasses];
        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            a_next[ap] = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap] + ak_off) : make_uint4(0u, 0u, 0u, 0u);
        }
        const WeaveI64x2 bw0_n0 = weave_gload_i64x2(b_exp + b_col_off[0] + bk_off);
        const WeaveI64x2 bw0_n1 = weave_gload_i64x2(b_exp + b_col_off[1] + bk_off);
        const WeaveI64x2 bw1_n0 = weave_gload_i64x2(b_exp + b_col_off[0] + bk_off + 1024ull);
        const WeaveI64x2 bw1_n1 = weave_gload_i64x2(b_exp + b_col_off[1] + bk_off + 1024ull);
        const float sa_next = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff + next_kb] : 0.0f;
        const float sb_next = weave_as1_arr(bs_row)[next_kb];

        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const unsigned rm = mx * 16u + m_lane;
            const WeaveI64x2 av0 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
            const WeaveI64x2 av1 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
            const float sab = lds_sa_cur[rm] * sb_cur;
            WeaveFloat4 t0 = {0,0,0,0}, t1 = {0,0,0,0};
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[0][0], av0[0], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[1][0], av0[0], t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[0][1], av0[1], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[1][1], av0[1], t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[0][0], av1[0], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[1][0], av1[0], t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[0][1], av1[1], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[1][1], av1[1], t1, 0, 0, 0);
            acc[mx][0] += t0 * sab;
            acc[mx][1] += t1 * sab;
        }

        bw0[0] = bw0_n0; bw0[1] = bw0_n1;
        bw1[0] = bw1_n0; bw1[1] = bw1_n1;

        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            const unsigned r = ap * 32u + a_r32;
            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + r * 128u + (a_c16 ^ (r & 7u)) * 16u) = a_next[ap];
        }
        if (sa_active) {
            reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + nxt_st * 512u)[tid] = sa_next;
        }
        sb_cur = sb_next;
        weave_4wave_lds_barrier_65440(arena);
    }

    {
        const unsigned cur_st = (num_k128 - 1u) & 1u;
        const WeaveLdsU8* lds_a_cur = lds + cur_st * kAStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const unsigned rm = mx * 16u + m_lane;
            const WeaveI64x2 av0 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
            const WeaveI64x2 av1 = weave_lds_load_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
            const float sab = lds_sa_cur[rm] * sb_cur;
            WeaveFloat4 t0 = {0,0,0,0}, t1 = {0,0,0,0};
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[0][0], av0[0], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[1][0], av0[0], t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[0][1], av0[1], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw0[1][1], av0[1], t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[0][0], av1[0], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[1][0], av1[0], t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[0][1], av1[1], t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bw1[1][1], av1[1], t1, 0, 0, 0);
            acc[mx][0] += t0 * sab;
            acc[mx][1] += t1 * sab;
        }
    }

