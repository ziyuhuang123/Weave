template <unsigned kMXBegin, unsigned kMXEnd, unsigned kNXDL>
__device__ __forceinline__ void weave_lds_s2_k64_mfma_range(
    const WeaveLdsU8* lds_a,
    const WeaveLdsU8* lds_b,
    const WeaveLdsF32* lds_sa,
    unsigned row_base_w,
    unsigned b_chunk_base,
    unsigned lane,
    unsigned m_lane,
    unsigned k_grp,
    float sb,
    WeaveFloat4 (*acc)[kNXDL])
{
    static_assert((kNXDL % 2u) == 0u);
    #pragma unroll
    for (unsigned n0 = 0u; n0 < kNXDL; n0 += 2u) {
        const uint4 bv0 = *reinterpret_cast<const WeaveLdsU4*>(lds_b + (b_chunk_base + n0 + 0u) * 1024u + lane * 16u);
        const uint4 bv1 = *reinterpret_cast<const WeaveLdsU4*>(lds_b + (b_chunk_base + n0 + 1u) * 1024u + lane * 16u);
        const int64_t b0_lo = weave_pack_i64(bv0.x, bv0.y);
        const int64_t b0_hi = weave_pack_i64(bv0.z, bv0.w);
        const int64_t b1_lo = weave_pack_i64(bv1.x, bv1.y);
        const int64_t b1_hi = weave_pack_i64(bv1.z, bv1.w);

        #pragma unroll
        for (unsigned mx = kMXBegin; mx < kMXEnd; ++mx) {
            const unsigned r = row_base_w + mx * 16u + m_lane;
            const unsigned swz = k_grp ^ ((r >> 1u) & 3u);
            const uint4 av = *reinterpret_cast<const WeaveLdsU4*>(lds_a + r * 64u + swz * 16u);
            const float sa = lds_sa[r];
            const int64_t a0 = weave_pack_i64(av.x, av.y);
            const int64_t a1 = weave_pack_i64(av.z, av.w);

            WeaveFloat4 t0 = {0,0,0,0}, t1 = {0,0,0,0};
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_lo, a0, t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_lo, a0, t1, 0, 0, 0);
            t0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b0_hi, a1, t0, 0, 0, 0);
            t1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(b1_hi, a1, t1, 0, 0, 0);

            const float sab = sa * sb;
            acc[mx][n0 + 0u] += t0 * sab;
            acc[mx][n0 + 1u] += t1 * sab;
        }
    }
}
// ============================================================================
// TIER 1 & TIER 2: BM = 16 and BM = 32 (1x4 Wave Layout, ZERO K-Loop Barriers!)
// Each wave reads A directly into registers (shared CU L1 TCP hit across 4 waves)
// -> 0 ds_read/ds_write and 0 weave_4wave_lds_barrier_65440 in the entire K-loop!
// ============================================================================
template <unsigned kMXDL>
__device__ __forceinline__ void weave_s1_direct_reg_k128_mfma(
    const uint4 (&av0)[kMXDL],
    const uint4 (&av1)[kMXDL],
    const uint4 (&bg0)[2],
    const uint4 (&bu0)[2],
    const uint4 (&bg1)[2],
    const uint4 (&bu1)[2],
    const float (&sa_m)[kMXDL],
    float sb_g,
    float sb_u,
    WeaveFloat4 (&gate_acc)[kMXDL][2],
    WeaveFloat4 (&up_acc)[kMXDL][2])
{
    const int64_t bg00_lo = weave_pack_i64(bg0[0].x, bg0[0].y);
    const int64_t bg00_hi = weave_pack_i64(bg0[0].z, bg0[0].w);
    const int64_t bg01_lo = weave_pack_i64(bg0[1].x, bg0[1].y);
    const int64_t bg01_hi = weave_pack_i64(bg0[1].z, bg0[1].w);
    const int64_t bu00_lo = weave_pack_i64(bu0[0].x, bu0[0].y);
    const int64_t bu00_hi = weave_pack_i64(bu0[0].z, bu0[0].w);
    const int64_t bu01_lo = weave_pack_i64(bu0[1].x, bu0[1].y);
    const int64_t bu01_hi = weave_pack_i64(bu0[1].z, bu0[1].w);

    const int64_t bg10_lo = weave_pack_i64(bg1[0].x, bg1[0].y);
    const int64_t bg10_hi = weave_pack_i64(bg1[0].z, bg1[0].w);
    const int64_t bg11_lo = weave_pack_i64(bg1[1].x, bg1[1].y);
    const int64_t bg11_hi = weave_pack_i64(bg1[1].z, bg1[1].w);
    const int64_t bu10_lo = weave_pack_i64(bu1[0].x, bu1[0].y);
    const int64_t bu10_hi = weave_pack_i64(bu1[0].z, bu1[0].w);
    const int64_t bu11_lo = weave_pack_i64(bu1[1].x, bu1[1].y);
    const int64_t bu11_hi = weave_pack_i64(bu1[1].z, bu1[1].w);

    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const int64_t a00 = weave_pack_i64(av0[mx].x, av0[mx].y);
        const int64_t a01 = weave_pack_i64(av0[mx].z, av0[mx].w);
        const int64_t a10 = weave_pack_i64(av1[mx].x, av1[mx].y);
        const int64_t a11 = weave_pack_i64(av1[mx].z, av1[mx].w);

        WeaveFloat4 tg0 = {0,0,0,0}, tg1 = {0,0,0,0}, tu0 = {0,0,0,0}, tu1 = {0,0,0,0};
        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg00_lo, a00, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg01_lo, a00, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu00_lo, a00, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu01_lo, a00, tu1, 0, 0, 0);

        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg00_hi, a01, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg01_hi, a01, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu00_hi, a01, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu01_hi, a01, tu1, 0, 0, 0);

        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg10_lo, a10, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg11_lo, a10, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu10_lo, a10, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu11_lo, a10, tu1, 0, 0, 0);

        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg10_hi, a11, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg11_hi, a11, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu10_hi, a11, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu11_hi, a11, tu1, 0, 0, 0);

        const float sab_g = sa_m[mx] * sb_g;
        const float sab_u = sa_m[mx] * sb_u;
        gate_acc[mx][0] += tg0 * sab_g;
        gate_acc[mx][1] += tg1 * sab_g;
        up_acc[mx][0]   += tu0 * sab_u;
        up_acc[mx][1]   += tu1 * sab_u;
    }
}

template <unsigned kMXDL>
__device__ __forceinline__ void weave_s1_direct_reg_half_mfma(
    const uint4 (&av)[kMXDL],
    const uint4 (&bg)[2],
    const uint4 (&bu)[2],
    const float (&sa_m)[kMXDL],
    float sb_g,
    float sb_u,
    WeaveFloat4 (&gate_acc)[kMXDL][2],
    WeaveFloat4 (&up_acc)[kMXDL][2])
{
    const int64_t bg0_lo = weave_pack_i64(bg[0].x, bg[0].y);
    const int64_t bg0_hi = weave_pack_i64(bg[0].z, bg[0].w);
    const int64_t bg1_lo = weave_pack_i64(bg[1].x, bg[1].y);
    const int64_t bg1_hi = weave_pack_i64(bg[1].z, bg[1].w);
    const int64_t bu0_lo = weave_pack_i64(bu[0].x, bu[0].y);
    const int64_t bu0_hi = weave_pack_i64(bu[0].z, bu[0].w);
    const int64_t bu1_lo = weave_pack_i64(bu[1].x, bu[1].y);
    const int64_t bu1_hi = weave_pack_i64(bu[1].z, bu[1].w);

    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        const int64_t a0 = weave_pack_i64(av[mx].x, av[mx].y);
        const int64_t a1 = weave_pack_i64(av[mx].z, av[mx].w);

        WeaveFloat4 tg0 = {0,0,0,0}, tg1 = {0,0,0,0}, tu0 = {0,0,0,0}, tu1 = {0,0,0,0};
        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0_lo, a0, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1_lo, a0, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0_lo, a0, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1_lo, a0, tu1, 0, 0, 0);

        tg0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg0_hi, a1, tg0, 0, 0, 0);
        tg1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bg1_hi, a1, tg1, 0, 0, 0);
        tu0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu0_hi, a1, tu0, 0, 0, 0);
        tu1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(bu1_hi, a1, tu1, 0, 0, 0);

        const float sab_g = sa_m[mx] * sb_g;
        const float sab_u = sa_m[mx] * sb_u;
        gate_acc[mx][0] += tg0 * sab_g;
        gate_acc[mx][1] += tg1 * sab_g;
        up_acc[mx][0]   += tu0 * sab_u;
        up_acc[mx][1]   += tu1 * sab_u;
    }
}

template <unsigned kBM>
__device__ __forceinline__ void weave_s1_small_1x4_v10(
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

    // Prologue: k128 = 0, Half 0
    uint4 av0_cur[kMXDL];
    float sa_cur[kMXDL];
    #pragma unroll
    for (unsigned mx = 0u; mx < kMXDL; ++mx) {
        av0_cur[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx]) : make_uint4(0,0,0,0);
        sa_cur[mx]  = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx]] : 0.0f;
    }
    uint4 bg0[2], bu0[2];
    #pragma unroll
    for (unsigned nx = 0u; nx < 2u; ++nx) {
        const uint64_t boff = (static_cast<uint64_t>(n16_base + nx) * num_k64 * 64ull + lane) * 16ull;
        bg0[nx] = weave_gload_u4(b_gate_exp + boff);
        bu0[nx] = weave_gload_u4(b_up_exp + boff);
    }
    float sb_gate_cur = weave_as1_arr(bs_gate_row)[0];
    float sb_up_cur   = weave_as1_arr(bs_up_row)[0];

    // 100% BARRIER-FREE K-LOOP! Waves 0..3 stream independently at full HBM3 speed!
    #pragma clang loop unroll(disable)
    for (unsigned k128 = 0u; k128 + 1u < num_k128; ++k128) {
        const unsigned k64_odd = k128 * 2u + 1u;
        const unsigned next_k128 = k128 + 1u;
        const uint32_t ak_odd  = k128 * 128u + 64u;
        const uint32_t ak_next = next_k128 * 128u;

        uint4 av1_cur[kMXDL], bg1[2], bu1[2];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av1_cur[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak_odd) : make_uint4(0,0,0,0);
        }
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const uint64_t boff1 = ((static_cast<uint64_t>(n16_base + nx) * num_k64 + k64_odd) * 64ull + lane) * 16ull;
            bg1[nx] = weave_gload_u4(b_gate_exp + boff1);
            bu1[nx] = weave_gload_u4(b_up_exp + boff1);
        }

        weave_s1_direct_reg_half_mfma<kMXDL>(av0_cur, bg0, bu0, sa_cur, sb_gate_cur, sb_up_cur, gate_acc, up_acc);

        uint4 av0_next[kMXDL];
        float sa_next[kMXDL];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av0_next[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak_next) : make_uint4(0,0,0,0);
            sa_next[mx]  = (sa_m_off[mx] != 0xffffffffu) ? weave_as1_arr(a_scale_base)[sa_m_off[mx] + next_k128] : 0.0f;
        }
        const unsigned next_k64_even = next_k128 * 2u;
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const uint64_t boff_n = ((static_cast<uint64_t>(n16_base + nx) * num_k64 + next_k64_even) * 64ull + lane) * 16ull;
            bg0[nx] = weave_gload_u4(b_gate_exp + boff_n);
            bu0[nx] = weave_gload_u4(b_up_exp + boff_n);
        }
        const float sb_gate_next = weave_as1_arr(bs_gate_row)[next_k128];
        const float sb_up_next   = weave_as1_arr(bs_up_row)[next_k128];

        weave_s1_direct_reg_half_mfma<kMXDL>(av1_cur, bg1, bu1, sa_cur, sb_gate_cur, sb_up_cur, gate_acc, up_acc);

        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av0_cur[mx] = av0_next[mx];
            sa_cur[mx]  = sa_next[mx];
        }
        sb_gate_cur = sb_gate_next;
        sb_up_cur   = sb_up_next;
    }

    {
        const unsigned k128 = num_k128 - 1u;
        const unsigned k64_odd = k128 * 2u + 1u;
        const uint32_t ak_odd = k128 * 128u + 64u;
        uint4 av1_cur[kMXDL], bg1[2], bu1[2];
        #pragma unroll
        for (unsigned mx = 0u; mx < kMXDL; ++mx) {
            av1_cur[mx] = (a_m_off[mx] != 0xffffffffu) ? weave_gload_u4(a_base + a_m_off[mx] + ak_odd) : make_uint4(0,0,0,0);
        }
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const uint64_t boff1 = ((static_cast<uint64_t>(n16_base + nx) * num_k64 + k64_odd) * 64ull + lane) * 16ull;
            bg1[nx] = weave_gload_u4(b_gate_exp + boff1);
            bu1[nx] = weave_gload_u4(b_up_exp + boff1);
        }
        weave_s1_direct_reg_half_mfma<kMXDL>(av0_cur, bg0, bu0, sa_cur, sb_gate_cur, sb_up_cur, gate_acc, up_acc);
        weave_s1_direct_reg_half_mfma<kMXDL>(av1_cur, bg1, bu1, sa_cur, sb_gate_cur, sb_up_cur, gate_acc, up_acc);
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
__device__ __forceinline__ void weave_s2_small_1x4_v10(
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

