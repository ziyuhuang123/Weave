    // Issue order matters: A(k+2) is issued LAST so that `vmcnt(1)` leaves it
    // in flight while completing A(k+1), B(k+1) and sa(k+1).
    auto issue_b = [&](unsigned kk) {
        const uint32_t soff_b = kk * 1024u;
        rb0 = weave_buf_load_i64x2(b_rsrc, b_voff, soff_b);
        rb1 = weave_buf_load_i64x2(b_rsrc, b_voff + 16u, soff_b);
        // Issued by ALL 512 threads (OOB-clamped to sa_limit for tid>=128) so
        // the per-wave outstanding-load count is uniform.
        rsa = weave_buf_load_f32(sa_rsrc, sa_voff, (kk >> 1u) * 4u);
    };
    auto issue_a = [&](unsigned kk, auto slotv) {
        constexpr unsigned slot = decltype(slotv)::value;
        ra[slot] = weave_buf_load_i64x2(a_rsrc, a_voff, kk * 64u);
    };
    auto commit = [&](auto slotv, auto stv) {
        constexpr unsigned slot = decltype(slotv)::value;
        constexpr unsigned st = decltype(stv)::value;
        weave_lds_store_i64x2(a_wr + st * HR1_S1_ASTR, ra[slot]);
        weave_lds_store_i64x2(b_wr + st * HR1_S1_BSTR, rb0);
        weave_lds_store_i64x2(b_wr + st * HR1_S1_BSTR + 16u, rb1);
        if (tid < HR1_BM) {
            reinterpret_cast<WeaveLdsF32*>(lds + HR1_S1_SA + st * 512u)[tid] = rsa;
        }
    };

    // prologue: stages 0 and 1 resident before the first MFMA
    issue_b(0u); issue_a(0u, hr1_ic<0>{});
    __builtin_amdgcn_s_waitcnt(0x0000);   // vmcnt(0): prologue only, outside K-loop
    commit(hr1_ic<0>{}, hr1_ic<0>{});
    issue_b(1u); issue_a(1u, hr1_ic<1>{});
    __builtin_amdgcn_s_waitcnt(0x0000);   // vmcnt(0): prologue only, outside K-loop
    commit(hr1_ic<1>{}, hr1_ic<1>{});
    hr1_barrier();

    float sb_g_cur = bs_gate_s[0];
    float sb_u_cur = bs_gate_s[bs_up_stride];

    // One K-step.  CUR/NXT are compile-time so the ring stays in SSA.
    auto step = [&](unsigned k64, auto curv, auto nxtv) {
        constexpr unsigned cur = decltype(curv)::value;
        constexpr unsigned nxt = decltype(nxtv)::value;
        const unsigned kn = (k64 + 1u < num_k64) ? (k64 + 1u) : (num_k64 - 1u);
        // clamped so the loop stays branch-free and vmcnt(1) is valid on every
        // iteration, including the last two.
        const unsigned kl = (k64 + 2u < num_k64) ? (k64 + 2u) : (num_k64 - 1u);
        issue_b(kn);
        issue_a(kl, curv);

        // Weave scales are per 128 K elements; kn is a 64-element step, so both k64 halves of a
        // 128 group must read the SAME scale (the A-scale path above already uses kk>>1).
        const float sb_g_nxt = bs_gate_s[kn >> 1u];
        const float sb_u_nxt = bs_gate_s[bs_up_stride + (kn >> 1u)];

        WeaveLdsU8* const ap = a_rd + cur * HR1_S1_ASTR;
        const WeaveLdsF32* const sp = sa_rd + cur * 128u;
        WeaveLdsU8* const bp = b_rd + cur * HR1_S1_BSTR;
        hr1_s1_mhalf_k64<0u>(ap,        sp, bp, sb_g_cur, sb_u_cur, gate_acc, up_acc);
        hr1_s1_mhalf_k64<2u>(ap + 2048u, sp, bp, sb_g_cur, sb_u_cur, gate_acc, up_acc);

        // Drain everything except the single newest load (A for k64+2).
        hr1_wait_vmcnt1();
        commit(nxtv, nxtv);
        sb_g_cur = sb_g_nxt;
        sb_u_cur = sb_u_nxt;
        hr1_barrier();
    };

    // BRANCH-FREE loop tail.  num_k64 = K/64 is EVEN for every supported model
    // (H and I are all multiples of 128).  Expressing the trip count as
    // num_k64>>1 PAIRS (rather than `k64 < num_k64; k64 += 2`) tells the backend
    // there is no remainder, so it does not peel a cold last iteration that
    // would split the software pipeline and inflate the preheader live set.
    const unsigned n_pairs = num_k64 >> 1;
    #pragma clang loop unroll(disable)
    for (unsigned p = 0u; p < n_pairs; ++p) {
        const unsigned k64 = p * 2u;
        step(k64,      hr1_ic<0>{}, hr1_ic<1>{});
        step(k64 + 1u, hr1_ic<1>{}, hr1_ic<0>{});
    }

    // ---- epilogue: SiLU(gate)*up -> BF16 in LDS (pair-swizzled) -----------
    WeaveLdsU8* const epi = lds;   // reuses [0, 32768)
    #pragma unroll
    for (unsigned mx = 0u; mx < 4u; ++mx) {
        const unsigned r = wm * 64u + mx * 16u + m_lane;
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const unsigned col = (wn * 2u + nx) * 16u + k_grp * 4u;
            const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].lo[0]) * up_acc[mx][nx].lo[0])) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].lo[1]) * up_acc[mx][nx].lo[1])) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].hi[0]) * up_acc[mx][nx].hi[0])) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(
                weave_bk64_silu(gate_acc[mx][nx].hi[1]) * up_acc[mx][nx].hi[1])) << 16u);
            const unsigned pair = ((col >> 3u) ^ (r & 7u)) * 16u + (col & 7u) * 2u;
            *reinterpret_cast<WeaveLdsU2*>(epi + r * 256u + pair) = make_uint2(p0, p1);
        }
    }
    hr1_barrier();

    // Buffer resources are built HERE (after the K-loop) so no 64-bit output
    // pointer has to stay live across the 256-VGPR K-loop body.
    const uint32_t q_limit  = __builtin_amdgcn_readfirstlane(route_rows * n_blocks * 128u);
    const uint32_t qs_limit = __builtin_amdgcn_readfirstlane(route_rows * n_blocks * 4u);
    const WeaveI32x4 q_rsrc  = weave_make_buf_rsrc(quant_out_base, q_limit);
    const WeaveI32x4 qs_rsrc = weave_make_buf_rsrc(quant_scale_base, qs_limit);

    // Re-derive the LDS row address from a value the compiler must treat as
    // modified here.  Without this barrier-side clobber clang hoists the
    // per-lane `epi + r*256 + ...` address above the epilogue barrier, keeping
    // one more VGPR live across the 256-VGPR K body (the last folded spill).
    unsigned q_seed = tid;
    asm volatile("" : "+v"(q_seed));
    const unsigned q_row = q_seed >> 4u;   // 0..31
    const unsigned q_lane = q_seed & 15u;
    #pragma clang loop unroll(disable)
    for (unsigned r0_i = 0u; r0_i < HR1_BM; r0_i += 32u) {
        const unsigned r = r0_i + q_row;
        const unsigned dense_row = row_offset + r;
        const bool valid = (r < valid_rows) && (dense_row < route_rows) && (lds_tok[r] < num_tokens);
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (valid) {
            raw = *reinterpret_cast<const WeaveLdsU4*>(epi + r * 256u + ((q_lane ^ (r & 7u)) * 16u));
        }
        hr1_quant_bf16x8_store_buf(raw, valid, q_lane, dense_row * n_blocks + tile_n,
                                   q_rsrc, qs_rsrc);
    }
    hr1_barrier();
}

// ===========================================================================
// GEMM2 (down proj + routing weight + BF16 store), 8-wave cooperative.
// Drop-in signature-compatible with weave_s2_400t_2x2<128u>.
// ===========================================================================
__device__ __forceinline__ void hr1_s2_8wave_compute(
    const int32_t* __restrict__ s2_ids_tile,
    int32_t expert_id,
    const uint8_t* __restrict__ a_base,
    const uint8_t* __restrict__ b_base,
    const float* __restrict__ a_scale_base,
    const float* __restrict__ b_scale_base,
    const float* __restrict__ weights_tile,
    unsigned valid_rows,
    unsigned tile_n,
    unsigned route_rows,
    unsigned N,
    unsigned K,
    unsigned char* arena)
{
    (void)arena;
    WeaveLdsU8* const lds = reinterpret_cast<WeaveLdsU8*>(
        reinterpret_cast<uintptr_t>(HR1_LDS_ARENA));
    static_assert(HR1_S2_TOTAL <= 65536u, "HR1 S2 LDS budget");

    const unsigned tid  = threadIdx.x;
    const unsigned wave = tid >> 6u;
    const unsigned wm   = wave >> 2u;
    const unsigned wn   = wave & 3u;
    const unsigned lane = tid & 63u;
    const unsigned m_lane = lane & 15u;
    const unsigned k_grp  = lane >> 4u;

    const unsigned num_k128 = __builtin_amdgcn_readfirstlane(K >> 7u);
    const unsigned num_k64  = __builtin_amdgcn_readfirstlane(K >> 6u);
    const unsigned n_blocks = __builtin_amdgcn_readfirstlane(N >> 7u);
    const unsigned exp_u    = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(expert_id));
    const uint32_t nk_bytes = __builtin_amdgcn_readfirstlane(N * K);
    const uint8_t* b_exp = b_base + static_cast<uint64_t>(exp_u) * nk_bytes;
    const float* bs_ptr = b_scale_base
        + (static_cast<uint64_t>(exp_u) * n_blocks + tile_n) * num_k128;
    WeaveConstF32As4* bs_s = weave_make_as4_f32(bs_ptr);

    const uint32_t a_limit  = __builtin_amdgcn_readfirstlane(route_rows * K);
    const uint32_t sa_limit = __builtin_amdgcn_readfirstlane(route_rows * num_k128 * 4u);
    const WeaveI32x4 a_rsrc  = weave_make_buf_rsrc(a_base, a_limit);
    const WeaveI32x4 sa_rsrc = weave_make_buf_rsrc(a_scale_base, sa_limit);
    const WeaveI32x4 b_rsrc  = weave_make_buf_rsrc(b_exp, nk_bytes);
    const uint32_t b_nstride = __builtin_amdgcn_readfirstlane(num_k64 * 1024u);

    WeaveLdsU32* const lds_tok = reinterpret_cast<WeaveLdsU32*>(lds + HR1_S2_TOK);
    if (tid < HR1_BM) {
        lds_tok[tid] = (tid < valid_rows)
            ? (static_cast<uint32_t>(weave_as1_arr(s2_ids_tile)[tid]) & 0xffffffu)
            : route_rows;
    }
    hr1_barrier();

    const unsigned a_row = tid >> 2u;
    const unsigned a_chk = tid & 3u;
    const uint32_t tok_a = lds_tok[a_row];
    const uint32_t a_voff = (tok_a < route_rows) ? (tok_a * K + a_chk * 16u) : a_limit;
    WeaveLdsU8* const a_wr = lds + HR1_S2_A0 + a_row * 64u
        + ((a_chk ^ ((a_row >> 1u) & 3u)) * 16u);
    const uint32_t sa_voff = (tid < HR1_BM)
        ? ((lds_tok[tid] < route_rows) ? (lds_tok[tid] * num_k128 * 4u) : sa_limit)
        : sa_limit;

    // B: 8192 B / 512 threads = 16 B each; block = tid>>6 (0..7)
    const unsigned b_blk = tid >> 6u;
    const unsigned b_in  = (tid & 63u) * 16u;
    const uint32_t b_voff = (tile_n * 8u + b_blk) * b_nstride + b_in;
    WeaveLdsU8* const b_wr = lds + HR1_S2_B0 + b_blk * 1024u + b_in;

    const unsigned r0 = wm * 64u + m_lane;
    WeaveLdsU8* const a_rd = lds + HR1_S2_A0 + r0 * 64u
        + ((k_grp ^ ((m_lane >> 1u) & 3u)) * 16u);
    const WeaveLdsF32* const sa_rd = reinterpret_cast<const WeaveLdsF32*>(lds + HR1_S2_SA) + r0;
    WeaveLdsU8* const b_rd = lds + HR1_S2_B0 + (wn * 2u) * 1024u + lane * 16u;

    WeaveAcc4 acc[4][2];
    #pragma unroll
    for (unsigned mx = 0u; mx < 4u; ++mx) {
        weave_acc_zero(acc[mx][0]);
        weave_acc_zero(acc[mx][1]);
    }

    WeaveI64x2 ra[2], rb[2];
    float rsa[2];
    auto issue = [&](unsigned kk, auto slotv) {
        constexpr unsigned slot = decltype(slotv)::value;
        ra[slot]  = weave_buf_load_i64x2(a_rsrc, a_voff, kk * 64u);
        rb[slot]  = weave_buf_load_i64x2(b_rsrc, b_voff, kk * 1024u);
        // issued by all 512 threads (OOB-clamped) -> exactly 3 outstanding/wave.
        rsa[slot] = weave_buf_load_f32(sa_rsrc, sa_voff, (kk >> 1u) * 4u);
    };
    auto commit = [&](auto slotv, auto stv) {
        constexpr unsigned slot = decltype(slotv)::value;
        constexpr unsigned st = decltype(stv)::value;
        weave_lds_store_i64x2(a_wr + st * HR1_S2_ASTR, ra[slot]);
        weave_lds_store_i64x2(b_wr + st * HR1_S2_BSTR, rb[slot]);
        if (tid < HR1_BM) {
            reinterpret_cast<WeaveLdsF32*>(lds + HR1_S2_SA + st * 512u)[tid] = rsa[slot];
        }
    };

    issue(0u, hr1_ic<0>{});
    issue(1u, hr1_ic<1>{});
    __builtin_amdgcn_s_waitcnt(0x0000);   // prologue only
    commit(hr1_ic<0>{}, hr1_ic<0>{});
    commit(hr1_ic<1>{}, hr1_ic<1>{});
    hr1_barrier();

    float sb_cur = bs_s[0];
    auto step = [&](unsigned k64, auto curv, auto nxtv) {
        constexpr unsigned cur = decltype(curv)::value;
        constexpr unsigned nxt = decltype(nxtv)::value;
        const unsigned kl = (k64 + 2u < num_k64) ? (k64 + 2u) : (num_k64 - 1u);
        issue(kl, curv);
        const unsigned kn = (k64 + 1u < num_k64) ? (k64 + 1u) : (num_k64 - 1u);
        // Same per-128 scale contract as S1: kn is a 64-element step, the table is per 128.
        const float sb_nxt = bs_s[kn >> 1u];

        WeaveLdsU8* const ap = a_rd + cur * HR1_S2_ASTR;
        const WeaveLdsF32* const sp = sa_rd + cur * 128u;
        WeaveLdsU8* const bp = b_rd + cur * HR1_S2_BSTR;
        const WeaveI64x2 b0 = weave_lds_load_i64x2(bp);
        const WeaveI64x2 b1 = weave_lds_load_i64x2(bp + 1024u);
        hr1_s2_pair_k64(ap, sp, b0, b1, sb_cur, acc);

        hr1_wait_vmcnt3();
        commit(nxtv, nxtv);
        sb_cur = sb_nxt;
        hr1_barrier();
    };
    // BRANCH-FREE loop tail (num_k64 = K/64 is even for every supported model).
    const unsigned n_pairs = num_k64 >> 1;
    #pragma clang loop unroll(disable)
    for (unsigned p = 0u; p < n_pairs; ++p) {
        const unsigned k64 = p * 2u;
        step(k64,      hr1_ic<0>{}, hr1_ic<1>{});
        step(k64 + 1u, hr1_ic<1>{}, hr1_ic<0>{});
    }

    WeaveLdsU8* const epi = lds;
    #pragma unroll
    for (unsigned mx = 0u; mx < 4u; ++mx) {
        const unsigned r = wm * 64u + mx * 16u + m_lane;
        const float weight = (r < valid_rows) ? weave_as1_arr(weights_tile)[r] : 0.0f;
        #pragma unroll
        for (unsigned nx = 0u; nx < 2u; ++nx) {
            const unsigned col = (wn * 2u + nx) * 16u + k_grp * 4u;
            const uint32_t p0 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[0] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].lo[1] * weight)) << 16u);
            const uint32_t p1 = static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[0] * weight)) |
                (static_cast<uint32_t>(weave_bk64_f32_to_bf16_bits(acc[mx][nx].hi[1] * weight)) << 16u);
            const unsigned pair = ((col >> 3u) ^ (r & 7u)) * 16u + (col & 7u) * 2u;
            *reinterpret_cast<WeaveLdsU2*>(epi + r * 256u + pair) = make_uint2(p0, p1);
        }
    }
    hr1_barrier();
}

// Store half of GEMM2, deliberately a separate function.  The S1F table bases
// and the dense output base are first materialised HERE, after the 256-VGPR
// K-loop.  Keeping those 64-bit addresses out of the K-loop live range is what
// removes the spilled-pointer pressure seen when the HR1 body was folded into
// the production megakernel.  The BF16+weight epilogue is already resident in
// LDS at [0,32768); GEMM2's token ids remain at HR1_S2_TOK.
__device__ __forceinline__ void hr1_s2_8wave_store(
    uint16_t* __restrict__ c_out_base,
    unsigned row_offset,
    unsigned valid_rows,
    unsigned tile_n,
    unsigned route_rows,
    unsigned N,
    const unsigned* row_dir = nullptr,
    const uint64_t* peer_tab = nullptr,
    const uint64_t* node_tab = nullptr,
    unsigned node_row_base = 0u,
    unsigned my_node = 0u)
{
    WeaveLdsU8* const lds = reinterpret_cast<WeaveLdsU8*>(
        reinterpret_cast<uintptr_t>(HR1_LDS_ARENA));
    const unsigned tid  = threadIdx.x;
    // The BF16 epilogue tile is 128 rows x 128 columns = 256 B per row.  512 threads cover it as
    // 32 rows x (16 lanes x 8 values): c_lane must span all 16 16-byte lanes of the 256-B row.
    // (The HR1 prototype used 64 rows x 8 lanes = 64 columns and silently dropped half the tile.)
    const unsigned c_row = tid >> 4u;      // 0..31
    const unsigned c_lane = tid & 15u;     // 0..15
    const WeaveLdsU32* const lds_tok =
        reinterpret_cast<const WeaveLdsU32*>(lds + HR1_S2_TOK);
    const WeaveLdsU8* const epi = lds;
    #pragma clang loop unroll(disable)
    for (unsigned r0_i = 0u; r0_i < HR1_BM; r0_i += 32u) {
        const unsigned r = r0_i + c_row;
        const uint32_t tok_m = lds_tok[r];
        if (r < valid_rows && tok_m < route_rows && (row_offset + r) < route_rows) {
            const uint4 u = *reinterpret_cast<const WeaveLdsU4*>(
                epi + r * 256u + ((c_lane ^ (r & 7u)) * 16u));
            uint16_t* direct_p = weave_direct_row_dst(row_dir, peer_tab, node_tab,
                                                      node_row_base, my_node, tok_m, N);
            if (direct_p != nullptr) {
                direct_p += static_cast<uint64_t>(tile_n) * 128u + c_lane * 8u;
                weave_gstore_u4_wt(direct_p, u);
            } else {
                weave_gstore_u4(c_out_base + static_cast<uint64_t>(tok_m) * N
                                + tile_n * 128u + c_lane * 8u, u);
            }
        }
    }
    hr1_barrier();
}
