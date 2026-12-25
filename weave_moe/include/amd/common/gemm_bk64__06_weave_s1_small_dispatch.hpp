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

