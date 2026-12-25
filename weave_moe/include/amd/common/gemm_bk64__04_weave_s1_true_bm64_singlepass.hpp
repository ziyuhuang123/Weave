// ============================================================================
__device__ __forceinline__ void weave_s1_true_bm64_singlepass(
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
    constexpr unsigned kBM = 64u;
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kMXDL = kBM / 32u;          // 2 for BM=64 (64 acc VGPRs), 4 for BM=128 (128 acc VGPRs)
    constexpr unsigned kNXDL = 4u;                 // 64 N-cols per wave -> 128 N-cols across 2x2 waves!
    constexpr unsigned kAPasses = kBM / 64u;       // 1 for BM=64, 2 for BM=128
    constexpr unsigned kAStageBytes = kBM * 64u;   // 4096 or 8192
    constexpr unsigned kBStageBytes = 16384u;      // 8 gate (8192B) + 8 up (8192B)
    constexpr unsigned kBBaseOff = 2u * kAStageBytes; // 8192 or 16384; + 32768 = 40960 or 49152
    constexpr unsigned kSaBaseOff = 49152u;
    constexpr unsigned kTokOff = 50176u;

    const unsigned mw = wave_idx >> 1u;
    const unsigned nw = wave_idx & 1u;
    const unsigned row_base_w = mw * (kBM / 2u);
    const unsigned b_chunk_w  = nw * 4u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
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

    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_roff[kAPasses];
    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_roff[ap] = ((r < valid_rows) && (tok < num_tokens)) ? (tok * K + a_c16 * 16u) : 0xffffffffu;
    }
    const bool sa_active = (tid < kBM);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : num_tokens;
    const uint32_t sa_roff = ((tid < valid_rows) && sa_active && (tok_sa < num_tokens)) ? (tok_sa * num_k128) : 0xffffffffu;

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

    const unsigned n16_b0 = tile_n * 8u + wave_idx;
    const unsigned n16_b1 = tile_n * 8u + 4u + wave_idx;

    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint4 av = (a_roff[ap] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[ap]) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<WeaveLdsU4*>(lds + r * 64u + (a_c16 ^ ((r >> 1u) & 3u)) * 16u) = av;
    }
    {
        const uint64_t boff0 = (static_cast<uint64_t>(n16_b0) * num_k64 * 64ull + lane) * 16ull;
        const uint64_t boff1 = (static_cast<uint64_t>(n16_b1) * num_k64 * 64ull + lane) * 16ull;
        *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + wave_idx * 1024u + lane * 16u) = weave_gload_u4(b_gate_exp + boff0);
        *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + (4u + wave_idx) * 1024u + lane * 16u) = weave_gload_u4(b_gate_exp + boff1);
        *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + 8192u + wave_idx * 1024u + lane * 16u) = weave_gload_u4(b_up_exp + boff0);
        *reinterpret_cast<WeaveLdsU4*>(lds + kBBaseOff + 8192u + (4u + wave_idx) * 1024u + lane * 16u) = weave_gload_u4(b_up_exp + boff1);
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
        const uint32_t ak_off = next_k64 * 64u;

        constexpr unsigned kMXHalf = kMXDL / 2u;
        const unsigned cur_st = k64 & 1u;
        const unsigned nxt_st = next_k64 & 1u;
        const WeaveLdsU8* lds_a_cur  = lds + cur_st * kAStageBytes;
        const WeaveLdsU8* lds_bg_cur = lds + kBBaseOff + cur_st * kBStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u);
        WeaveLdsU8* lds_a_nxt  = lds + nxt_st * kAStageBytes;
        WeaveLdsU8* lds_bg_nxt = lds + kBBaseOff + nxt_st * kBStageBytes;

        const uint64_t boff0_n = ((static_cast<uint64_t>(n16_b0) * num_k64 + next_k64) * 64ull + lane) * 16ull;
        const uint64_t boff1_n = ((static_cast<uint64_t>(n16_b1) * num_k64 + next_k64) * 64ull + lane) * 16ull;

        const uint4 an0 = (a_roff[0] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[0] + ak_off) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 bg0_next = weave_gload_u4(b_gate_exp + boff0_n);
        const uint4 bg1_next = weave_gload_u4(b_gate_exp + boff1_n);
        __builtin_amdgcn_sched_barrier(0);

        weave_lds_s1_k64_mfma_range<0u, kMXHalf, kNXDL>(
            lds_a_cur, lds_bg_cur, lds_bg_cur + 8192u, lds_sa_cur,
            row_base_w, b_chunk_w, lane, m_lane, k_grp, sb_g_cur, sb_u_cur, gate_acc, up_acc);

        *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + a_r64 * 64u + (a_c16 ^ ((a_r64 >> 1u) & 3u)) * 16u) = an0;
        *reinterpret_cast<WeaveLdsU4*>(lds_bg_nxt + wave_idx * 1024u + lane * 16u) = bg0_next;
        *reinterpret_cast<WeaveLdsU4*>(lds_bg_nxt + (4u + wave_idx) * 1024u + lane * 16u) = bg1_next;
        __builtin_amdgcn_sched_barrier(0);

        uint4 an1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kAPasses > 1u) {
            an1 = (a_roff[1] != 0xffffffffu) ? weave_gload_u4(a_base + a_roff[1] + ak_off) : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint4 bu0_next = weave_gload_u4(b_up_exp + boff0_n);
        const uint4 bu1_next = weave_gload_u4(b_up_exp + boff1_n);
        const float sa_next = (sa_roff != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_roff + next_sidx] : 0.0f;
        const float sb_g_next = weave_as1_arr(bs_gate_row)[next_sidx];
        const float sb_u_next = weave_as1_arr(bs_up_row)[next_sidx];
        __builtin_amdgcn_sched_barrier(0);

        weave_lds_s1_k64_mfma_range<kMXHalf, kMXDL, kNXDL>(
            lds_a_cur, lds_bg_cur, lds_bg_cur + 8192u, lds_sa_cur,
            row_base_w, b_chunk_w, lane, m_lane, k_grp, sb_g_cur, sb_u_cur, gate_acc, up_acc);

        if constexpr (kAPasses > 1u) {
            const unsigned r1 = 64u + a_r64;
            *reinterpret_cast<WeaveLdsU4*>(lds_a_nxt + r1 * 64u + (a_c16 ^ ((r1 >> 1u) & 3u)) * 16u) = an1;
        }
        *reinterpret_cast<WeaveLdsU4*>(lds_bg_nxt + 8192u + wave_idx * 1024u + lane * 16u) = bu0_next;
        *reinterpret_cast<WeaveLdsU4*>(lds_bg_nxt + 8192u + (4u + wave_idx) * 1024u + lane * 16u) = bu1_next;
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
            lds + cur_st * kAStageBytes, lds_bg_cur, lds_bg_cur + 8192u,
            reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u),
            row_base_w, b_chunk_w, lane, m_lane, k_grp,
            sb_g_cur, sb_u_cur, gate_acc, up_acc);
    }
    weave_4wave_lds_barrier_65440(arena);

    // Single-pass epilogue: kBM * 128 * 2B <= 32768B in lds[0..32768) (lds_tok at 50176 untouched!)
    WeaveLdsU16* lds_q = reinterpret_cast<WeaveLdsU16*>(lds);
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
            *reinterpret_cast<WeaveLdsU2*>(lds_q + r * 128u + col) = make_uint2(p0, p1);
        }
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned q_row = tid >> 4u;
    const unsigned q_lane = tid & 15u;
    #pragma clang loop unroll(disable)
    for (unsigned r0 = 0u; r0 < kBM; r0 += 16u) {
        const unsigned r = r0 + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        uint4 raw = make_uint4(0,0,0,0);
        if (valid) { raw = *reinterpret_cast<const WeaveLdsU4*>(lds_q + r * 128u + q_lane * 8u); }
        weave_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

// TIER 3 & TIER 4: TRUE BM = 64 (2x2) & TRUE BM = 128 (4x1 Stage1 / 2x2 Stage2)
// ============================================================================
template <unsigned kBM>
__device__ __forceinline__ void weave_s1_true_bm64_bm128(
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

    constexpr unsigned kMXDL = 2u;
    constexpr unsigned kNXDL = (kBM == 128u) ? 4u : 2u;
    constexpr unsigned kAPasses = kBM / 64u;
    constexpr unsigned kAStageBytes = kBM * 64u;
    constexpr unsigned kBStageBytes = 8192u;
    constexpr unsigned kBBaseOff = 2u * kAStageBytes;
    constexpr unsigned kHalf0Off = 32768u;
    constexpr unsigned kSaBaseOff = 49152u;
    constexpr unsigned kTokOff = 50176u;

    const unsigned row_base_w = (kBM == 128u) ? (wave_idx * 32u) : ((wave_idx >> 1u) * 32u);
    const unsigned b_chunk_w  = (kBM == 128u) ? 0u : ((wave_idx & 1u) * 2u);

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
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

    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_roff[kAPasses];
    #pragma unroll
    for (unsigned ap = 0u; ap < kAPasses; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_roff[ap] = ((r < valid_rows) && (tok < num_tokens)) ? (tok * K + a_c16 * 16u) : 0xffffffffu;
    }
    const bool sa_active = (tid < kBM);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : num_tokens;
    const uint32_t sa_roff = ((tid < valid_rows) && sa_active && (tok_sa < num_tokens)) ? (tok_sa * num_k128) : 0xffffffffu;

    WeaveLdsU16* lds_half0 = reinterpret_cast<WeaveLdsU16*>(lds + kHalf0Off);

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

