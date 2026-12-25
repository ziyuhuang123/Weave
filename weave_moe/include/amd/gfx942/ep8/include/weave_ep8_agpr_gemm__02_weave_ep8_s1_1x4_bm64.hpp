// ============================================================================
static __device__ __forceinline__ void weave_ep8_s1_1x4_bm64(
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
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kStageBytes = 8192u; // 64 * 128
    constexpr unsigned kSaBaseOff  = 16384u;
    constexpr unsigned kTokOff     = 17408u;

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < 64u) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu)
            : num_tokens;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u    = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint32_t nk_bytes = __builtin_amdgcn_readfirstlane(N * K);
    const uint8_t* b_gate_exp = b_base + static_cast<uint64_t>(exp_u) * (static_cast<uint64_t>(nk_bytes) * 2ull);

    const uint64_t expert_bs_stride = static_cast<uint64_t>(n_blocks) * 2ull * num_k128;
    const float* bs_gate_ptr = b_scale_base + static_cast<uint64_t>(exp_u) * expert_bs_stride
        + static_cast<uint64_t>(tile_n) * num_k128;
    const uint32_t bs_up_stride = __builtin_amdgcn_readfirstlane(n_blocks * num_k128);
    WeaveAgprConstAs4* bs_gate_s = weave_agpr_make_as4_f32(bs_gate_ptr);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(num_tokens * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(num_tokens * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(nk_bytes * 2u);
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_gate_exp, b_limit);

    const unsigned a_r32 = tid >> 3u;
    const unsigned a_c16 = tid & 7u;
    uint32_t a_voff[2];
    #pragma unroll
    for (unsigned ap = 0u; ap < 2u; ++ap) {
        const unsigned r = ap * 32u + a_r32;
        const uint32_t tok = lds_tok[r];
        a_voff[ap] = ((r < valid_rows) && (tok < num_tokens)) ? (tok * K + a_c16 * 16u) : a_limit;
    }
    const bool sa_active = (tid < 64u);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : num_tokens;
    const uint32_t sa_voff = (sa_active && (tid < valid_rows) && (tok_sa < num_tokens))
        ? (tok_sa * num_k128 * 4u) : sa_limit;

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

    WeaveAgprAcc4 gate_acc[4][2];
    WeaveAgprAcc4 up_acc[4][2];
    #pragma unroll
    for (unsigned mx = 0u; mx < 4u; ++mx) {
        weave_agpr_acc_zero(gate_acc[mx][0]); weave_agpr_acc_zero(gate_acc[mx][1]);
        weave_agpr_acc_zero(up_acc[mx][0]);   weave_agpr_acc_zero(up_acc[mx][1]);
    }

    // Prologue: kb = 0
    {
        const WeaveAgprI64x2 a0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], 0u);
        const WeaveAgprI64x2 a1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], 0u);
        const float sa0 = weave_ep8_ld_f32(sa_rsrc, sa_voff, 0u);
        const unsigned r0 = a_r32, r1 = 32u + a_r32;
        weave_ep8_lds_st_i64x2(lds + r0 * 128u + (a_c16 ^ (r0 & 7u)) * 16u, a0);
        weave_ep8_lds_st_i64x2(lds + r1 * 128u + (a_c16 ^ (r1 & 7u)) * 16u, a1);
        if (sa_active) reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = sa0;
    }
    WeaveAgprI64x2 bg0[2], bu0[2], bg1[2], bu1[2];
    bg0[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 0u);
    bg0[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, b_nstride);
    bu0[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes);
    bu0[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + b_nstride);
    bg1[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 1024u);
    bg1[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 1024u + b_nstride);
    bu1[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + 1024u);
    bu1[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + 1024u + b_nstride);
    float sb_g_cur = bs_gate_s[0];
    float sb_u_cur = bs_gate_s[bs_up_stride];
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned kb = 0u; kb + 1u < num_k128; ++kb) {
        const unsigned nxt_kb = kb + 1u;
        const uint32_t ak_off = nxt_kb * 128u;
        const uint32_t bk_off = nxt_kb * 2048u;
        const WeaveLdsU8* lds_a_cur = lds + (kb & 1u) * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + (kb & 1u) * 512u);
        WeaveLdsU8* lds_a_nxt = lds + (nxt_kb & 1u) * kStageBytes;

        // Prefetch BOTH A_next AND ALL of B_next BEFORE the 32 MFMAs (512 full cycles of HBM3 flight!)
        const WeaveAgprI64x2 a_n0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], ak_off);
        const WeaveAgprI64x2 a_n1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], ak_off);
        const float sa_nxt = weave_ep8_ld_f32(sa_rsrc, sa_voff, nxt_kb * 4u);
        const WeaveAgprI64x2 bg0_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off);
        const WeaveAgprI64x2 bg0_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off + b_nstride);
        const WeaveAgprI64x2 bu0_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off);
        const WeaveAgprI64x2 bu0_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off + b_nstride);
        const WeaveAgprI64x2 bg1_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off + 1024u);
        const WeaveAgprI64x2 bg1_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, bk_off + 1024u + b_nstride);
        const WeaveAgprI64x2 bu1_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off + 1024u);
        const WeaveAgprI64x2 bu1_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off + 1024u + b_nstride);
        const float sb_g_nxt = bs_gate_s[nxt_kb];
        const float sb_u_nxt = bs_gate_s[bs_up_stride + nxt_kb];

        #pragma unroll
        for (unsigned mx = 0u; mx < 4u; ++mx) {
            const unsigned rm = mx * 16u + m_lane;
            const WeaveAgprI64x2 av0 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
            const WeaveAgprI64x2 av1 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
            const float sa_val = lds_sa_cur[rm];
            const float sab_g = sa_val * sb_g_cur;
            const float sab_u = sa_val * sb_u_cur;

            WeaveAgprF32x4 tg0, tg1, tu0, tu1;
            weave_mfma_f8_z(tg0, bg0[0][0], av0[0]);
            weave_mfma_f8_z(tg1, bg0[1][0], av0[0]);
            weave_mfma_f8_a(tg0, bg0[0][1], av0[1]);
            weave_mfma_f8_a(tg1, bg0[1][1], av0[1]);
            weave_mfma_f8_a(tg0, bg1[0][0], av1[0]);
            weave_mfma_f8_a(tg1, bg1[1][0], av1[0]);
            weave_mfma_f8_a(tg0, bg1[0][1], av1[1]);
            weave_mfma_f8_a(tg1, bg1[1][1], av1[1]);

            weave_mfma_f8_z(tu0, bu0[0][0], av0[0]);
            weave_mfma_f8_z(tu1, bu0[1][0], av0[0]);
            weave_mfma_f8_a(tu0, bu0[0][1], av0[1]);
            weave_mfma_f8_a(tu1, bu0[1][1], av0[1]);
            weave_agpr_prom_acc4(gate_acc[mx][0], tg0, sab_g);
            weave_agpr_prom_acc4(gate_acc[mx][1], tg1, sab_g);
            weave_mfma_f8_a(tu0, bu1[0][0], av1[0]);
            weave_mfma_f8_a(tu1, bu1[1][0], av1[0]);
            weave_mfma_f8_a(tu0, bu1[0][1], av1[1]);
            weave_mfma_f8_a(tu1, bu1[1][1], av1[1]);

            weave_agpr_prom_acc4(up_acc[mx][0], tu0, sab_u);
            weave_agpr_prom_acc4(up_acc[mx][1], tu1, sab_u);
        }

        bg0[0] = bg0_n0; bg0[1] = bg0_n1;
        bu0[0] = bu0_n0; bu0[1] = bu0_n1;
        bg1[0] = bg1_n0; bg1[1] = bg1_n1;
        bu1[0] = bu1_n0; bu1[1] = bu1_n1;
        const unsigned r0 = a_r32, r1 = 32u + a_r32;
        weave_ep8_lds_st_i64x2(lds_a_nxt + r0 * 128u + (a_c16 ^ (r0 & 7u)) * 16u, a_n0);
        weave_ep8_lds_st_i64x2(lds_a_nxt + r1 * 128u + (a_c16 ^ (r1 & 7u)) * 16u, a_n1);
        if (sa_active) reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff + (nxt_kb & 1u) * 512u)[tid] = sa_nxt;
        sb_g_cur = sb_g_nxt;
        sb_u_cur = sb_u_nxt;
        weave_4wave_lds_barrier_65440(arena);
    }

    // Epilogue K-step: kb = num_k128 - 1
    {
        const unsigned cur_st = (num_k128 - 1u) & 1u;
        const WeaveLdsU8* lds_a_cur = lds + cur_st * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(lds + kSaBaseOff + cur_st * 512u);
        #pragma unroll
        for (unsigned mx = 0u; mx < 4u; ++mx) {
            const unsigned rm = mx * 16u + m_lane;
            const WeaveAgprI64x2 av0 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + (k_grp ^ (rm & 7u)) * 16u);
            const WeaveAgprI64x2 av1 = weave_ep8_lds_ld_i64x2(lds_a_cur + rm * 128u + ((4u + k_grp) ^ (rm & 7u)) * 16u);
            const float sa_val = lds_sa_cur[rm];
            const float sab_g = sa_val * sb_g_cur;
            const float sab_u = sa_val * sb_u_cur;

            WeaveAgprF32x4 tg0, tg1, tu0, tu1;
            weave_mfma_f8_z(tg0, bg0[0][0], av0[0]);
            weave_mfma_f8_z(tg1, bg0[1][0], av0[0]);
            weave_mfma_f8_a(tg0, bg0[0][1], av0[1]);
            weave_mfma_f8_a(tg1, bg0[1][1], av0[1]);
            weave_mfma_f8_a(tg0, bg1[0][0], av1[0]);
            weave_mfma_f8_a(tg1, bg1[1][0], av1[0]);
            weave_mfma_f8_a(tg0, bg1[0][1], av1[1]);
            weave_mfma_f8_a(tg1, bg1[1][1], av1[1]);

            weave_mfma_f8_z(tu0, bu0[0][0], av0[0]);
            weave_mfma_f8_z(tu1, bu0[1][0], av0[0]);
            weave_mfma_f8_a(tu0, bu0[0][1], av0[1]);
            weave_mfma_f8_a(tu1, bu0[1][1], av0[1]);
            weave_agpr_prom_acc4(gate_acc[mx][0], tg0, sab_g);
            weave_agpr_prom_acc4(gate_acc[mx][1], tg1, sab_g);
            weave_mfma_f8_a(tu0, bu1[0][0], av1[0]);
            weave_mfma_f8_a(tu1, bu1[1][0], av1[0]);
            weave_mfma_f8_a(tu0, bu1[0][1], av1[1]);
            weave_mfma_f8_a(tu1, bu1[1][1], av1[1]);

            weave_agpr_prom_acc4(up_acc[mx][0], tu0, sab_u);
            weave_agpr_prom_acc4(up_acc[mx][1], tu1, sab_u);
        }
    }
    weave_4wave_lds_barrier_65440(arena);

    WeaveLdsU16* lds_q = reinterpret_cast<WeaveLdsU16*>(lds);
    #pragma unroll
    for (unsigned mx = 0u; mx < 4u; ++mx) {
        const unsigned r = mx * 16u + m_lane;
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const unsigned col = (wave_idx * 2u + nx) * 16u + k_grp * 4u;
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
    for (unsigned r0 = 0u; r0 < 64u; r0 += 16u) {
        const unsigned r = r0 + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (valid) raw = *reinterpret_cast<const WeaveLdsU4*>(lds_q + r * 128u + q_lane * 8u);
        weave_ep8_quant_bf16x8_store(raw, valid, q_lane, static_cast<uint64_t>(dense_row) * n_blocks + tile_n, quant_out_base, quant_scale_base);
    }
    weave_4wave_lds_barrier_65440(arena);
    asm volatile("" ::: "memory");
}

// ============================================================================
// 3. STAGE 1 BM=128: SINGLE-PASS 1x4 Cooperative A-LDS (BK=64 Ping-Pong)
//    LDS = 17,920 B (< 32 KB -> ALL 8 waves/CU run native BM=128, 0 split_128!),
//    1.0x A load, 1.0x B load, 512-cycle full B_next + A_next HBM3 prefetch!
// ============================================================================
static __device__ __forceinline__ void weave_ep8_s1_1x4_bm128(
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
    asm volatile("" ::: "memory");
    unsigned tid = threadIdx.x & 255u;
    asm volatile("" : "+v"(tid));
    WeaveLdsU8* const lds = weave_lds_ptr(arena);

    const unsigned wave_idx = tid >> 6u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp = lane >> 4u;

    constexpr unsigned kStageBytes = 8192u;  // 128 * 64 B
    constexpr unsigned kSaBaseOff  = 16384u; // 2 * 512 B = 1024 B
    constexpr unsigned kTokOff     = 17408u; // 128 * 4 B = 512 B (total 17,920 B!)

    WeaveLdsU32* lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + kTokOff);
    if (tid < 128u) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s_ids_tile)[tid]) & 0xffffffu)
            : num_tokens;
    }
    weave_4wave_lds_barrier_65440(arena);

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u    = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint32_t nk_bytes = __builtin_amdgcn_readfirstlane(N * K);
    const uint8_t* b_gate_exp = b_base + static_cast<uint64_t>(exp_u) * (static_cast<uint64_t>(nk_bytes) * 2ull);

    const uint64_t expert_bs_stride = static_cast<uint64_t>(n_blocks) * 2ull * num_k128;
    const float* bs_gate_ptr = b_scale_base + static_cast<uint64_t>(exp_u) * expert_bs_stride
        + static_cast<uint64_t>(tile_n) * num_k128;
    const uint32_t bs_up_stride = __builtin_amdgcn_readfirstlane(n_blocks * num_k128);
    WeaveAgprConstAs4* bs_gate_s = weave_agpr_make_as4_f32(bs_gate_ptr);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(num_tokens * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(num_tokens * num_k128 * 4u);
    const uint32_t b_limit  = __builtin_amdgcn_readfirstlane(nk_bytes * 2u);
    const WeaveEp8ABuf a_rsrc  = weave_ep8_make_abuf(a_base, a_limit);
    const WeaveEp8ABuf sa_rsrc = weave_ep8_make_abuf(a_scale_base, sa_limit);
    const WeaveEp8BBuf b_rsrc  = weave_ep8_make_bbuf(b_gate_exp, b_limit);

    const unsigned a_r64 = tid >> 2u;
    const unsigned a_c16 = tid & 3u;
    uint32_t a_voff[2];
    #pragma unroll
    for (unsigned ap = 0u; ap < 2u; ++ap) {
        const unsigned r = ap * 64u + a_r64;
        const uint32_t tok = lds_tok[r];
        a_voff[ap] = ((r < valid_rows) && (tok < num_tokens)) ? (tok * K + a_c16 * 16u) : a_limit;
    }
    const bool sa_active = (tid < 128u);
    const uint32_t tok_sa = sa_active ? lds_tok[tid] : num_tokens;
    const uint32_t sa_voff = (sa_active && (tid < valid_rows) && (tok_sa < num_tokens))
        ? (tok_sa * num_k128 * 4u) : sa_limit;

    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);
    const uint32_t b_voff0 = ((tile_n * 8u + wave_idx * 2u) * num_k64 * 64u + lane) * 16u;

    WeaveAgprAcc4 gate_acc[8][2];
    WeaveAgprAcc4 up_acc[8][2];
    #pragma unroll
    for (unsigned mx = 0u; mx < 8u; ++mx) {
        weave_agpr_acc_zero(gate_acc[mx][0]); weave_agpr_acc_zero(gate_acc[mx][1]);
        weave_agpr_acc_zero(up_acc[mx][0]);   weave_agpr_acc_zero(up_acc[mx][1]);
    }

    // Prologue: k64 = 0
    {
        const WeaveAgprI64x2 a0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], 0u);
        const WeaveAgprI64x2 a1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], 0u);
        const float sa0 = weave_ep8_ld_f32(sa_rsrc, sa_voff, 0u);
        const unsigned r0 = a_r64, r1 = 64u + a_r64;
        weave_ep8_lds_st_i64x2(lds + r0 * 64u + (a_c16 ^ ((r0 >> 1u) & 3u)) * 16u, a0);
        weave_ep8_lds_st_i64x2(lds + r1 * 64u + (a_c16 ^ ((r1 >> 1u) & 3u)) * 16u, a1);
        if (sa_active) reinterpret_cast<WeaveLdsF32*>(lds + kSaBaseOff)[tid] = sa0;
    }
    WeaveAgprI64x2 bg_cur[2], bu_cur[2];
    bg_cur[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, 0u);
    bg_cur[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, b_nstride);
    bu_cur[0] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes);
    bu_cur[1] = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + b_nstride);
    float sb_g_cur = bs_gate_s[0];
    float sb_u_cur = bs_gate_s[bs_up_stride];
    weave_4wave_lds_barrier_65440(arena);

    #pragma clang loop unroll(disable)
    for (unsigned k64 = 0u; k64 + 1u < num_k64; ++k64) {
        const unsigned nxt_k64 = k64 + 1u;
        const uint32_t ak_off = nxt_k64 * 64u;
        const uint32_t bk_off = nxt_k64 * 1024u;
        const bool need_next_scale = ((nxt_k64 & 1u) == 0u);
        const unsigned nxt_k128 = nxt_k64 >> 1u;

        const WeaveLdsU8* lds_a_cur = lds + (k64 & 1u) * kStageBytes;
        const WeaveLdsF32* lds_sa_cur = reinterpret_cast<const WeaveLdsF32*>(
            lds + kSaBaseOff + ((k64 >> 1u) & 1u) * 512u);
        WeaveLdsU8* lds_a_nxt = lds + (nxt_k64 & 1u) * kStageBytes;

        // Staggered full prefetch: issue A_next + Bu_next BEFORE Gate (512 cycles flight),
        // then reload Bg_cur IN-PLACE right after Gate (256+ cycles flight, saves 16 VGPRs -> 0 spills!)
        const WeaveAgprI64x2 a_n0 = weave_ep8_ld_i64x2(a_rsrc, a_voff[0], ak_off);
        const WeaveAgprI64x2 a_n1 = weave_ep8_ld_i64x2(a_rsrc, a_voff[1], ak_off);
        const WeaveAgprI64x2 bu_n0 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off);
        const WeaveAgprI64x2 bu_n1 = weave_ep8_ld_i64x2(b_rsrc, b_voff0, nk_bytes + bk_off + b_nstride);
        float sa_nxt = 0.0f, sb_g_nxt = sb_g_cur, sb_u_nxt = sb_u_cur;
        if (need_next_scale) {
            sa_nxt = weave_ep8_ld_f32(sa_rsrc, sa_voff, nxt_k128 * 4u);
            sb_g_nxt = bs_gate_s[nxt_k128];
            sb_u_nxt = bs_gate_s[bs_up_stride + nxt_k128];
        }

