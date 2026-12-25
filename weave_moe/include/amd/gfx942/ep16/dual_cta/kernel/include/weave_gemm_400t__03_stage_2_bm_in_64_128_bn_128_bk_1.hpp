// ============================================================================
// STAGE 2: BM in {64, 128}, BN = 128, BK = 128 (2 x K=64), 2x2 Waves,
//          ZERO K-Loop Barriers, 17.5KB LDS, vmcnt(13) Deep Prefetch, 0 Spills!
// ============================================================================
template <unsigned kBM>
__device__ __forceinline__ void weave_s2_400t_2x2(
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
    unsigned char* arena,
    const unsigned* row_dir = nullptr,
    const uint64_t* peer_tab = nullptr,
    const uint64_t* node_tab = nullptr,
    unsigned node_row_base = 0u,
    unsigned my_node = 0u)
{
    static_assert(kBM == 64u || kBM == 128u);
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned wm = wave_idx >> 1u;
    const unsigned wn = wave_idx & 1u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;
    const unsigned ld_r = lane >> 2u;
    const unsigned ld_c16 = lane & 3u;

    constexpr unsigned kHalfM = kBM >> 1u;
    constexpr unsigned kMXDL = kHalfM >> 4u;
    constexpr bool kNoCse = (kBM == 128u);
    constexpr unsigned kTokOff = 16384u;
    constexpr unsigned kSaLdsOff = 16896u;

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
    const unsigned exp_u    = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint64_t nk_bytes = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(exp_u) * nk_bytes;
    const float* bs_ptr = b_scale_base
        + (static_cast<uint64_t>(exp_u) * n_blocks + tile_n) * num_k128;
    WeaveConstF32As4* bs_s = weave_make_as4_f32(bs_ptr);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(route_rows * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(route_rows * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(nk_bytes));

    const WeaveI32x4 a_rsrc  = weave_make_buf_rsrc(a_base, a_limit);
    const WeaveI32x4 sa_rsrc = weave_make_buf_rsrc(a_scale_base, sa_limit);
    const WeaveI32x4 b_rsrc  = weave_make_buf_rsrc(b_exp, b_limit);

    uint32_t a_voff[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const unsigned r_ld = wm * kHalfM + mx * 16u + ld_r;
        const uint32_t tok_ld = lds_tok[r_ld];
        a_voff[mx] = ((r_ld < valid_rows) && (tok_ld < route_rows))
            ? (tok_ld * K + ld_c16 * 16u) : a_limit;
    }
    const unsigned r_sa = wm * kHalfM + lane;
    const bool sa_in_m = (lane < kHalfM);
    const uint32_t tok_sa = sa_in_m ? lds_tok[r_sa] : route_rows;
    const uint32_t sa_voff = (sa_in_m && (r_sa < valid_rows) && (tok_sa < route_rows))
        ? (tok_sa * num_k128 * 4u) : sa_limit;

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wn * 4u) * num_k64 * 64u + lane) * 16u;

    WeaveLdsU8* const lds_wr0 = lds + wave_idx * 4096u
        + ld_r * 64u + (ld_c16 ^ ((ld_r >> 1u) & 3u)) * 16u;
    WeaveLdsU8* const lds_rd0 = lds + wave_idx * 4096u
        + m_lane * 64u + (k_grp ^ ((m_lane >> 1u) & 3u)) * 16u;
    WeaveLdsF32* const lds_sa_wr = reinterpret_cast<WeaveLdsF32*>(lds + kSaLdsOff + wave_idx * 256u) + lane;
    const WeaveLdsF32* const lds_sa_rd = reinterpret_cast<const WeaveLdsF32*>(lds + kSaLdsOff + wave_idx * 256u) + m_lane;

    WeaveAcc4 acc[kMXDL][4];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        #pragma unroll
        for (unsigned nx = 0u; nx < 4u; ++nx) weave_acc_zero(acc[mx][nx]);
    }

    WeaveI64x2 bw0[4], bw1[4];
    WeaveI64x2 a_ready[kMXDL], a_inflight[kMXDL];

    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        a_inflight[mx] = weave_s2_a_load_i64x2(a_rsrc, a_voff[mx], 0u);
    }
    const float sa0 = weave_s2_sa_load(sa_rsrc, sa_voff, 0u);
    bw0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, 0u);
    bw0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_nstride);
    bw0[2] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_nstride * 2u);
    bw0[3] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_nstride * 3u);
    float sb_cur = bs_s[0];

    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        a_ready[mx] = weave_s2_a_load_i64x2(a_rsrc, a_voff[mx], 64u);
    }
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        weave_lds_store_i64x2(lds_wr0 + mx * 1024u, a_inflight[mx]);
    }
    *lds_sa_wr = sa0;
    __builtin_amdgcn_s_waitcnt(0xc07f);

    uint32_t a_soff = 0u, b_soff = 0u, sa_soff = 0u;
    WeaveI64x2 dummy_a[1];

    #pragma clang loop unroll(disable)
    for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
        const uint32_t nxt_kb = kb + 1u;
        const uint32_t b_soff_h1 = b_soff + 1024u;

        bw1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1);
        bw1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            a_inflight[mx] = weave_s2_a_load_i64x2(a_rsrc, a_voff[mx], a_soff + 128u);
        }
        const float sa_nxt = weave_s2_sa_load(sa_rsrc, sa_voff, sa_soff + 4u);
        const float sb_nxt = bs_s[nxt_kb];

        weave_400t_pair_k64<kMXDL, 0u, kNoCse, 0u, 0u, 1>(
            lds_rd0, lds_wr0, lds_sa_rd, bw0[0], bw0[1], sb_cur, dummy_a, acc);

        bw1[2] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 2u);
        bw1[3] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 3u);
        weave_400t_pair_k64<kMXDL, 2u, kNoCse, 0u, kMXDL, kMXDL>(
            lds_rd0, lds_wr0, lds_sa_rd, bw0[2], bw0[3], sb_cur, a_ready, acc);
        asm volatile("" ::: "memory");

        a_soff  += 128u;
        b_soff  += 2048u;
        sa_soff += 4u;

        bw0[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff);
        bw0[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride);
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            a_ready[mx] = weave_s2_a_load_i64x2(a_rsrc, a_voff[mx], a_soff + 64u);
        }
        weave_400t_pair_k64<kMXDL, 0u, kNoCse, 0u, 0u, 1>(
            lds_rd0, lds_wr0, lds_sa_rd, bw1[0], bw1[1], sb_cur, dummy_a, acc);

        bw0[2] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride * 2u);
        bw0[3] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff + b_nstride * 3u);
        weave_400t_pair_k64<kMXDL, 2u, kNoCse, 0u, kMXDL, kMXDL>(
            lds_rd0, lds_wr0, lds_sa_rd, bw1[2], bw1[3], sb_cur, a_inflight, acc);

        *lds_sa_wr = sa_nxt;
        sb_cur = sb_nxt;
        asm volatile("" ::: "memory");
    }

    {
        const uint32_t b_soff_h1 = b_soff + 1024u;
        bw1[0] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1);
        bw1[1] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride);
        weave_400t_pair_k64<kMXDL, 0u, kNoCse, 0u, 0u, 1>(
            lds_rd0, lds_wr0, lds_sa_rd, bw0[0], bw0[1], sb_cur, dummy_a, acc);

        bw1[2] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 2u);
        bw1[3] = weave_buf_load_i64x2(b_rsrc, b_voff0, b_soff_h1 + b_nstride * 3u);
        weave_400t_pair_k64<kMXDL, 2u, kNoCse, 0u, kMXDL, kMXDL>(
            lds_rd0, lds_wr0, lds_sa_rd, bw0[2], bw0[3], sb_cur, a_ready, acc);
        asm volatile("" ::: "memory");

        weave_400t_pair_k64<kMXDL, 0u, kNoCse, 0u, 0u, 1>(
            lds_rd0, lds_wr0, lds_sa_rd, bw1[0], bw1[1], sb_cur, dummy_a, acc);
        weave_400t_pair_k64<kMXDL, 2u, kNoCse, 0u, 0u, 1>(
            lds_rd0, lds_wr0, lds_sa_rd, bw1[2], bw1[3], sb_cur, dummy_a, acc);
    }

    weave_4wave_lds_barrier_65440(arena);
    WeaveLdsU16* lds_c = reinterpret_cast<WeaveLdsU16*>(lds);
    const unsigned c_row = tid >> 4u;
    const unsigned c_lane = tid & 15u;

    constexpr unsigned kEpiPasses = (kBM == 128u) ? 2u : 1u;
    #pragma unroll
    for (unsigned ep = 0u; ep < kEpiPasses; ++ep) {
        const unsigned mx_base = ep * 2u;
        #pragma unroll
        for (unsigned m_i = 0u; m_i < 2u; ++m_i) {
            const unsigned mx = mx_base + m_i;
            const unsigned r = wm * kHalfM + mx * 16u + m_lane;
            const unsigned lds_r = wm * 32u + m_i * 16u + m_lane;
            const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
            #pragma unroll
            for (unsigned nx = 0u; nx < 4u; ++nx) {
                const unsigned col = (wn * 4u + nx) * 16u + k_grp * 4u;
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
        for (unsigned r0_i = 0u; r0_i < 64u; r0_i += 16u) {
            const unsigned lds_r = r0_i + c_row;
            const unsigned r = (kBM == 128u)
                ? ((lds_r < 32u) ? (ep * 32u + lds_r) : (64u + ep * 32u + (lds_r - 32u)))
                : lds_r;
            const uint32_t tok_m = lds_tok[r];
            if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
                const unsigned c8_0 = (c_lane * 2u + 0u) ^ (lds_r & 7u);
                const unsigned c8_1 = (c_lane * 2u + 1u) ^ (lds_r & 7u);
                const uint2 u0 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + lds_r * 128u + c8_0 * 4u);
                const uint2 u1 = *reinterpret_cast<const WeaveLdsU2*>(lds_c + lds_r * 128u + c8_1 * 4u);
                uint16_t* dst_p = c_out_base + static_cast<uint64_t>(tok_m) * N + tile_n * 128u + c_lane * 8u;
                uint16_t* direct_p = weave_direct_row_dst(row_dir, peer_tab, node_tab, node_row_base, my_node, tok_m, N);
                if (direct_p != nullptr) {
                    direct_p += static_cast<uint64_t>(tile_n) * 128u + c_lane * 8u;
                    weave_gstore_u4_wt(direct_p, make_uint4(u0.x, u0.y, u1.x, u1.y));
                } else {
                    weave_gstore_u4(dst_p, make_uint4(u0.x, u0.y, u1.x, u1.y));
                }
            }
        }
        weave_4wave_lds_barrier_65440(arena);
    }
    asm volatile("" ::: "memory");
}
