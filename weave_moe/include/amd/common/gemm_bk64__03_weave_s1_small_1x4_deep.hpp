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

// ============================================================================
template <unsigned kBM>
__device__ __forceinline__ void weave_s1_small_1x4_deep(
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

    auto load_s1_half = [&](unsigned k64_idx, uint4 (&av)[kMXDL], uint4 (&bg)[2], uint4 (&bu)[2]) {
        const uint32_t ak = k64_idx * 64u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak) : make_uint4(0,0,0,0);
        }
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const uint64_t boff = ((static_cast<uint64_t>(n16_base + nx) * num_k64 + k64_idx) * 64ull + lane) * 16ull;
            bg[nx] = weave_gload_u4(b_gate_exp + boff);
            bu[nx] = weave_gload_u4(b_up_exp + boff);
        }
    };

    auto load_s1_scales = [&](unsigned k128_idx, float (&sa)[kMXDL], float& sbg, float& sbu) {
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            sa[mx] = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx] + k128_idx] : 0.0f;
        }
        sbg = weave_as1_arr(bs_gate_row)[k128_idx];
        sbu = weave_as1_arr(bs_up_row)[k128_idx];
    };

    if (num_k128 >= 2u) {
        // 2-k128 (K=256, 4 k64 stages = >3 MB across GPU!) deep software pipeline
        uint4 av0_c[kMXDL], av1_c[kMXDL], bg0_c[2], bu0_c[2], bg1_c[2], bu1_c[2];
        uint4 av0_n[kMXDL], av1_n[kMXDL], bg0_n[2], bu0_n[2], bg1_n[2], bu1_n[2];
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
            weave_s1_direct_reg_half_mfma<kMXDL>(av0_c, bg0_c, bu0_c, sa_c, sbg_c, sbu_c, gate_acc, up_acc);
            load_s1_half(nn * 2u + 0u, av0_c, bg0_c, bu0_c);
            float sa_nn[kMXDL], sbg_nn, sbu_nn;
            load_s1_scales(nn, sa_nn, sbg_nn, sbu_nn);

            weave_s1_direct_reg_half_mfma<kMXDL>(av1_c, bg1_c, bu1_c, sa_c, sbg_c, sbu_c, gate_acc, up_acc);
            load_s1_half(nn * 2u + 1u, av1_c, bg1_c, bu1_c);

            #pragma unroll
            for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                const uint4 t0 = av0_c[mx]; av0_c[mx] = av0_n[mx]; av0_n[mx] = t0;
                const uint4 t1 = av1_c[mx]; av1_c[mx] = av1_n[mx]; av1_n[mx] = t1;
                sa_c[mx] = sa_n[mx]; sa_n[mx] = sa_nn[mx];
            }
            #pragma unroll
            for (unsigned nx = 0u; nx < 2u; ++nx) {
                const uint4 g0 = bg0_c[nx]; bg0_c[nx] = bg0_n[nx]; bg0_n[nx] = g0;
                const uint4 u0 = bu0_c[nx]; bu0_c[nx] = bu0_n[nx]; bu0_n[nx] = u0;
                const uint4 g1 = bg1_c[nx]; bg1_c[nx] = bg1_n[nx]; bg1_n[nx] = g1;
                const uint4 u1 = bu1_c[nx]; bu1_c[nx] = bu1_n[nx]; bu1_n[nx] = u1;
            }
            sbg_c = sbg_n; sbu_c = sbu_n;
            sbg_n = sbg_nn; sbu_n = sbu_nn;
        }

        weave_s1_direct_reg_k128_mfma<kMXDL>(av0_c, av1_c, bg0_c, bu0_c, bg1_c, bu1_c, sa_c, sbg_c, sbu_c, gate_acc, up_acc);
        weave_s1_direct_reg_k128_mfma<kMXDL>(av0_n, av1_n, bg0_n, bu0_n, bg1_n, bu1_n, sa_n, sbg_n, sbu_n, gate_acc, up_acc);
    } else {
        uint4 av0[kMXDL], av1[kMXDL], bg0[2], bu0[2], bg1[2], bu1[2];
        float sa[kMXDL], sbg, sbu;
        load_s1_half(0u, av0, bg0, bu0);
        load_s1_scales(0u, sa, sbg, sbu);
        load_s1_half(1u, av1, bg1, bu1);
        weave_s1_direct_reg_half_mfma<kMXDL>(av0, bg0, bu0, sa, sbg, sbu, gate_acc, up_acc);
        weave_s1_direct_reg_half_mfma<kMXDL>(av1, bg1, bu1, sa, sbg, sbu, gate_acc, up_acc);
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
__device__ __forceinline__ void weave_s2_small_1x4_deep(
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

    auto s2_half = [&](const uint4 (&av)[kMXDL], const uint4 (&bc)[2], const float (&sam)[kMXDL], float sbc) {
        const int64_t b0_lo = weave_pack_i64(bc[0].x, bc[0].y);
        const int64_t b0_hi = weave_pack_i64(bc[0].z, bc[0].w);
        const int64_t b1_lo = weave_pack_i64(bc[1].x, bc[1].y);
        const int64_t b1_hi = weave_pack_i64(bc[1].z, bc[1].w);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const int64_t a0 = weave_pack_i64(av[mx].x, av[mx].y);
            const int64_t a1 = weave_pack_i64(av[mx].z, av[mx].w);
            WeaveFloat4 t0 = {0,0,0,0}, t1 = {0,0,0,0};
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_lo, a0, t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_lo, a0, t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_hi, a1, t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_hi, a1, t1, 0, 0, 0);
            const float sab = sam[mx] * sbc;
            acc[mx][0] += t0 * sab;
            acc[mx][1] += t1 * sab;
        }
    };

    auto load_s2_half = [&](unsigned k64_idx, uint4 (&av)[kMXDL], uint4 (&bc)[2]) {
        const uint32_t ak = k64_idx * 64u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak) : make_uint4(0,0,0,0);
        }
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const uint64_t boff = ((static_cast<uint64_t>(n16_base + nx) * num_k64 + k64_idx) * 64ull + lane) * 16ull;
            bc[nx] = weave_gload_u4(b_exp + boff);
        }
    };

    auto load_s2_scales = [&](unsigned k128_idx, float (&sa)[kMXDL], float& sb) {
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            sa[mx] = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx] + k128_idx] : 0.0f;
        }
        sb = weave_as1_arr(bs_row)[k128_idx];
    };

    if (num_k128 >= 3u) {
        // 3-k128 (K=384, 6 k64 halves = >3.84 MB in flight across GPU!) deep software pipeline
        uint4 av0_0[kMXDL], av1_0[kMXDL], b0_0[2], b1_0[2];
        uint4 av0_1[kMXDL], av1_1[kMXDL], b0_1[2], b1_1[2];
        uint4 av0_2[kMXDL], av1_2[kMXDL], b0_2[2], b1_2[2];
        float sa_0[kMXDL], sa_1[kMXDL], sa_2[kMXDL], sb_0, sb_1, sb_2;

        load_s2_half(0u, av0_0, b0_0); load_s2_scales(0u, sa_0, sb_0); load_s2_half(1u, av1_0, b1_0);
        load_s2_half(2u, av0_1, b0_1); load_s2_scales(1u, sa_1, sb_1); load_s2_half(3u, av1_1, b1_1);
        load_s2_half(4u, av0_2, b0_2); load_s2_scales(2u, sa_2, sb_2); load_s2_half(5u, av1_2, b1_2);

        #pragma clang loop unroll(disable)
        for (unsigned k128 = 0u; k128 + 3u < num_k128; ++k128) {
            const unsigned nn = k128 + 3u;
            s2_half(av0_0, b0_0, sa_0, sb_0);
            load_s2_half(nn * 2u + 0u, av0_0, b0_0);
            float sa_nn[kMXDL], sb_nn;
            load_s2_scales(nn, sa_nn, sb_nn);

            s2_half(av1_0, b1_0, sa_0, sb_0);
            load_s2_half(nn * 2u + 1u, av1_0, b1_0);

            #pragma unroll
            for (unsigned mx = 0u; mx < kMXDL; ++mx) {
                const uint4 t0 = av0_0[mx]; av0_0[mx] = av0_1[mx]; av0_1[mx] = av0_2[mx]; av0_2[mx] = t0;
                const uint4 t1 = av1_0[mx]; av1_0[mx] = av1_1[mx]; av1_1[mx] = av1_2[mx]; av1_2[mx] = t1;
                sa_0[mx] = sa_1[mx]; sa_1[mx] = sa_2[mx]; sa_2[mx] = sa_nn[mx];
            }
            #pragma unroll
            for (unsigned nx = 0u; nx < 2u; ++nx) {
                const uint4 q0 = b0_0[nx]; b0_0[nx] = b0_1[nx]; b0_1[nx] = b0_2[nx]; b0_2[nx] = q0;
                const uint4 q1 = b1_0[nx]; b1_0[nx] = b1_1[nx]; b1_1[nx] = b1_2[nx]; b1_2[nx] = q1;
            }
            sb_0 = sb_1; sb_1 = sb_2; sb_2 = sb_nn;
        }

        weave_s2_direct_reg_k128_mfma<kMXDL, 2u>(av0_0, av1_0, b0_0, b1_0, sa_0, sb_0, acc);
        weave_s2_direct_reg_k128_mfma<kMXDL, 2u>(av0_1, av1_1, b0_1, b1_1, sa_1, sb_1, acc);
        weave_s2_direct_reg_k128_mfma<kMXDL, 2u>(av0_2, av1_2, b0_2, b1_2, sa_2, sb_2, acc);
    } else {
        #pragma clang loop unroll(disable)
        for (unsigned k128 = 0u; k128 < num_k128; ++k128) {
            uint4 av0[kMXDL], av1[kMXDL], b0[2], b1[2];
            float sa[kMXDL], sb;
            load_s2_half(k128 * 2u + 0u, av0, b0);
            load_s2_scales(k128, sa, sb);
            load_s2_half(k128 * 2u + 1u, av1, b1);
            weave_s2_direct_reg_k128_mfma<kMXDL, 2u>(av0, av1, b0, b1, sa, sb, acc);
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

// ============================================================================
// TIER 3 & TIER 4: TRUE SINGLE-PASS BM = 64 & BM = 128 (2x2 Wave Layout!)
// Computes FULL kBM x 128 in ONE SINGLE PASS (0 n_half loop, 1.0x A load, 1.0x B load)!
