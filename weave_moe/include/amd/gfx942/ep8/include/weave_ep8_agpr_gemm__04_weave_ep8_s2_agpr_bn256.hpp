    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned h_row = tid >> 3u;
    const unsigned h_lane = tid & 7u;
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        const unsigned col = wave_idx * 16u + k_grp * 4u;
        const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].lo[0] * weight)) |
            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].lo[1] * weight)) << 16u);
        const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].hi[0] * weight)) |
            (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx].hi[1] * weight)) << 16u);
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
                weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n64 * 64u + h_lane * 8u,
                                make_uint4(u0.x, u0.y, u1.x, u1.y));
            }
        }
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

// ============================================================================
// 5. STAGE 2 BN=256 (BM=16, 32, 64): 1x4 Split-B Computing (tile_n, tile_n+1)
//    Halves A traffic & K-loop barriers! Proven +11%..+12% faster on S=128!
// ============================================================================
template <unsigned kBM>
static __device__ __forceinline__ void weave_ep8_s2_agpr_bn256(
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
    constexpr unsigned kAPasses = (kBM + 31u) / 32u;
    constexpr unsigned kAStageBytes = kBM * 128u;
    constexpr unsigned kSaBaseOff = 16384u;
    constexpr unsigned kTokOff = 17408u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < kBM) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu)
            : route_rows;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned nk = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64 = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint64_t nk_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(exp_u) * nk_bytes;
    const float* bs_row0 = b_scale_base + (static_cast<uint64_t>(exp_u) * n_blocks + tile_n) * nk;
    WeaveAgprConstAs4* bs0_s = weave_agpr_make_as4_f32(bs_row0);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(route_rows * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(route_rows * nk * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(nk_bytes));
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_exp, b_limit);

    const unsigned a_r32 = tid >> 3u;
    const unsigned a_c16 = tid & 7u;
    const bool a_thr = (kBM >= 32u) || (a_r32 < kBM);
    uint32_t a_voff[kAPasses];
    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 32u + a_r32;
        const uint32_t tok = a_thr ? lds_tok[(r < kBM) ? r : 0u] : route_rows;
        const bool ok = a_thr && (r < valid_rows) && (tok < route_rows);
        a_voff[ap] = ok ? (tok * K + a_c16 * 16u) : a_limit;
    }
    const bool sa_active = (tid < kBM);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : route_rows;
    const uint32_t sa_voff = ((tid < valid_rows) && sa_active && (tok_sa < route_rows))
        ? (tok_sa * nk * 4u) : sa_limit;

    WeaveAgprAcc4 acc[kMXDL][2][2];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        #pragma unroll
        for (unsigned h = 0u; h < 2u; ++h) {
            weave_agpr_acc_zero(acc[mx][h][0]);
            weave_agpr_acc_zero(acc[mx][h][1]);
        }
    }

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_half_soff = __builtin_amdgcn_readfirstlane(8u * b_nstride);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

    WeaveAgprI64x2 ar[kAPasses];
    float sar, sb0r, sb1r;
    WeaveAgprI64x2 b0_0, b0_1, b0_2, b0_3;
    WeaveAgprI64x2 b1_0, b1_1, b1_2, b1_3;

    auto issue_a = [&](unsigned step) {
        const unsigned s = (step < nk) ? step : (nk - 1u);
        const uint32_t ak = s * 128u;
        const uint32_t sak = s * 4u;
        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            ar[ap] = weave_ep8_ld_i64x2(a_rsrc, a_voff[ap], ak);
        }
        sar = weave_ep8_ld_f32(sa_rsrc, sa_voff, sak);
    };
    auto issue_b0 = [&](unsigned step) {
        const unsigned s = (step < nk) ? step : (nk - 1u);
        const uint32_t bk = s * 2048u;
        b0_0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk);
        b0_1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + b_nstride);
        b0_2 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + 1024u);
        b0_3 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + 1024u + b_nstride);
        sb0r = bs0_s[s];
    };
    auto issue_b1 = [&](unsigned step) {
        const unsigned s = (step < nk) ? step : (nk - 1u);
        const uint32_t bk = b_half_soff + s * 2048u;
        b1_0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk);
        b1_1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + b_nstride);
        b1_2 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + 1024u);
        b1_3 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + 1024u + b_nstride);
        sb1r = bs0_s[nk + s];
    };
    auto stage_a = [&](unsigned step) {
        WeaveLdsU8* dst = lds + (step & 1u) * kAStageBytes;
        #pragma unroll
        for (unsigned ap = 0u; ap < kAPasses; ++ap) {
            const unsigned r = ap * 32u + a_r32;
            if (a_thr) weave_ep8_lds_st_i64x2(dst + r * 128u + (a_c16 ^ (r & 7u)) * 16u, ar[ap]);
        }
        if (sa_active) {
            reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + (step & 1u) * 512u)[tid] = sar;
        }
    };

    issue_a(0u);
    issue_b0(0u);
    issue_b1(0u);
    stage_a(0u);
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned kb = 0u; kb < nk; ++kb) {
        issue_a(kb + 1u);
        const WeaveLdsU8* lds_a_cur = lds + (kb & 1u) * kAStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + (kb & 1u) * 512u);
        WeaveAgprI64x2 av0[kMXDL], av1[kMXDL];
        float sa[kMXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const unsigned rm = mx * 16u + m_lane;
            av0[mx] = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
            av1[mx] = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
            sa[mx] = lds_sa_cur[rm];
        }

        WeaveAgprF32x4 t10[kMXDL], t11[kMXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const float sab0 = sa[mx] * sb0r;
            WeaveAgprF32x4 t00, t01;
            weave_mfma_f8_z(t00, b0_0[0], av0[mx][0]);
            weave_mfma_f8_z(t01, b0_1[0], av0[mx][0]);
            weave_mfma_f8_a(t00, b0_0[1], av0[mx][1]);
            weave_mfma_f8_a(t01, b0_1[1], av0[mx][1]);
            weave_mfma_f8_a(t00, b0_2[0], av1[mx][0]);
            weave_mfma_f8_a(t01, b0_3[0], av1[mx][0]);
            weave_mfma_f8_a(t00, b0_2[1], av1[mx][1]);
            weave_mfma_f8_a(t01, b0_3[1], av1[mx][1]);

            weave_mfma_f8_z(t10[mx], b1_0[0], av0[mx][0]);
            weave_mfma_f8_z(t11[mx], b1_1[0], av0[mx][0]);
            weave_mfma_f8_a(t10[mx], b1_0[1], av0[mx][1]);
            weave_mfma_f8_a(t11[mx], b1_1[1], av0[mx][1]);
            weave_agpr_prom_acc4(acc[mx][0][0], t00, sab0);
            weave_agpr_prom_acc4(acc[mx][0][1], t01, sab0);
            weave_mfma_f8_a(t10[mx], b1_2[0], av1[mx][0]);
            weave_mfma_f8_a(t11[mx], b1_3[0], av1[mx][0]);
            weave_mfma_f8_a(t10[mx], b1_2[1], av1[mx][1]);
            weave_mfma_f8_a(t11[mx], b1_3[1], av1[mx][1]);
        }
        const float sb1_cur = sb1r;
        issue_b0(kb + 1u);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const float sab1 = sa[mx] * sb1_cur;
            weave_agpr_prom_acc4(acc[mx][1][0], t10[mx], sab1);
            weave_agpr_prom_acc4(acc[mx][1][1], t11[mx], sab1);
        }
        issue_b1(kb + 1u);

        stage_a(kb + 1u);
        weave_4wave_lds_barrier_65440(arena);
    }

    const unsigned c_row = tid >> 4u;
    const unsigned c_lane = tid & 15u;
    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    auto run_ep_bn256 = [&]<unsigned kH>() {
        weave_4wave_lds_barrier_65440(arena);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const unsigned r = mx * 16u + m_lane;
            const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
            #pragma unroll
            for (unsigned nx = 0u; nx < 2u; ++nx) {
                const unsigned col = (wave_idx * 2u + nx) * 16u + k_grp * 4u;
                const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][kH][nx].lo[0] * weight)) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][kH][nx].lo[1] * weight)) << 16u);
                const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][kH][nx].hi[0] * weight)) |
                    (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][kH][nx].hi[1] * weight)) << 16u);
                const unsigned c8 = (col >> 2u) ^ (r & 7u);
                *reinterpret_cast<WeaveLdsU2*>(lds_c + r * 128u + c8 * 4u) = make_uint2(p0, p1);
            }
        }
        weave_4wave_lds_barrier_65440(arena);
        #pragma clang loop unroll(disable)
        for (unsigned r0 = 0u; r0 < kBM; r0 += 16u) {
            const unsigned r = r0 + c_row;
            const uint32_t tok_m = lds_tok[r];
            if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
                const unsigned c8_0 = (c_lane * 2u + 0u) ^ (r & 7u);
                const unsigned c8_1 = (c_lane * 2u + 1u) ^ (r & 7u);
                const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 128u + c8_0 * 4u);
                const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + r * 128u + c8_1 * 4u);
                weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N + (tile_n + kH) * 128u + c_lane * 8u,
                                make_uint4(u0.x, u0.y, u1.x, u1.y));
            }
        }
    };
    run_ep_bn256.template operator()<0u>();
    run_ep_bn256.template operator()<1u>();
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

// ============================================================================
// 6. STAGE 2 BN=128 SMALL (BM=16, 32): 3-Stage (K=384) Deep Pipeline
// ============================================================================
template <unsigned kBM>
static __device__ __forceinline__ void weave_ep8_s2_small_deep(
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
    constexpr unsigned kTokOff = 16384u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < kBM) {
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

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

    WeaveAgprAcc4 acc[kMXDL][2];
    uint32_t a_voff[kMXDL];
    uint32_t sa_voff[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        weave_agpr_acc_zero(acc[mx][0]); weave_agpr_acc_zero(acc[mx][1]);
        const unsigned r = mx * 16u + m_lane;
        const uint32_t tok = lds_tok[r];
        const bool ok = (r < valid_rows) && (tok < route_rows);
        a_voff[mx]  = ok ? (tok * K + k_grp * 16u) : a_limit;
        sa_voff[mx] = ok ? (tok * num_k128 * 4u) : sa_limit;
    }

    auto load_half = [&](unsigned k64_idx, WeaveAgprI64x2 (&av)[kMXDL], WeaveAgprI64x2 (&bc)[2]) {
        const uint32_t ak = k64_idx * 64u;
        const uint32_t bk = k64_idx * 1024u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av[mx] = weave_ep8_ld_i64x2(a_rsrc, a_voff[mx], ak);
        }
        bc[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk);
        bc[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk + b_nstride);
    };
    auto load_scales = [&](unsigned k128_idx, float (&sa)[kMXDL], float& sb) {
        const uint32_t sak = k128_idx * 4u;
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            sa[mx] = weave_ep8_ld_f32(sa_rsrc, sa_voff[mx], sak);
        }
        sb = bs_s[k128_idx];
    };
    auto mfma_half = [&](const WeaveAgprI64x2 (&av)[kMXDL], const WeaveAgprI64x2 (&bc)[2],
                         const float (&sa)[kMXDL], float sb) {
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const float sab = sa[mx] * sb;
            WeaveAgprF32x4 t0, t1;
            weave_mfma_f8_z(t0, bc[0][0], av[mx][0]);
            weave_mfma_f8_z(t1, bc[1][0], av[mx][0]);
            weave_mfma_f8_a(t0, bc[0][1], av[mx][1]);
            weave_mfma_f8_a(t1, bc[1][1], av[mx][1]);
            weave_agpr_prom_acc4(acc[mx][0], t0, sab);
            weave_agpr_prom_acc4(acc[mx][1], t1, sab);
        }
    };
    auto mfma_k128 = [&](const WeaveAgprI64x2 (&av0)[kMXDL], const WeaveAgprI64x2 (&av1)[kMXDL],
                         const WeaveAgprI64x2 (&b0)[2], const WeaveAgprI64x2 (&b1)[2],
                         const float (&sa)[kMXDL], float sb) {
        WeaveAgprF32x4 t0[kMXDL], t1[kMXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            weave_mfma_f8_z(t0[mx], b0[0][0], av0[mx][0]);
            weave_mfma_f8_z(t1[mx], b0[1][0], av0[mx][0]);
            weave_mfma_f8_a(t0[mx], b0[0][1], av0[mx][1]);
            weave_mfma_f8_a(t1[mx], b0[1][1], av0[mx][1]);
            weave_mfma_f8_a(t0[mx], b1[0][0], av1[mx][0]);
            weave_mfma_f8_a(t1[mx], b1[1][0], av1[mx][0]);
            weave_mfma_f8_a(t0[mx], b1[0][1], av1[mx][1]);
            weave_mfma_f8_a(t1[mx], b1[1][1], av1[mx][1]);
        }
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            const float sab = sa[mx] * sb;
            weave_agpr_prom_acc4(acc[mx][0], t0[mx], sab);
            weave_agpr_prom_acc4(acc[mx][1], t1[mx], sab);
        }
    };

