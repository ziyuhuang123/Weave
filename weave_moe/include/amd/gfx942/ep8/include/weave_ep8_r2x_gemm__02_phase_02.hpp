        f4 tq[2][MB];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            f4 (&tmp)[MB] = tq[nb & 1];
            f4 (&tp)[MB]  = tq[(nb + 1) & 1];
            int slotm = 0;
            #pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                const int kk = k32 >> 1;
                const long bv = (k32 & 1) ? hi8(bc[nb][kk]) : lo8(bc[nb][kk]);
                #pragma unroll
                for (int mb = 0; mb < MB; ++mb) {
                    const long av = (k32 & 1) ? hi8(af[mb][kk]) : lo8(af[mb][kk]);
                    tmp[mb] = mma(bv, av, k32 == 0 ? f4{0.f, 0.f, 0.f, 0.f} : tmp[mb]);
                    if constexpr (MB > 1) {
                        constexpr int NUM_BLOADS = NB * 2;
                        // MB==2 has 32 MFMAs/step: start B prefetch at MFMA 0 for maximum HBM hiding.
                        constexpr int STRIDE = (MB == 2) ? 2 : ((IL_S * MB / 4) > 0 ? (IL_S * MB / 4) : 1);
                        constexpr int BPOS_RAW = (MB == 2) ? 0 : ((IL_B * MB / 4) > 0 ? (IL_B * MB / 4) : 1);
                        constexpr int TOTAL_MFMAS = NB * 4 * MB;
                        constexpr int BPOS = (BPOS_RAW + (NUM_BLOADS - 1) * STRIDE < TOTAL_MFMAS)
                            ? BPOS_RAW : 0;
                        const int g = nb * 4 * MB + k32 * MB + mb;
                        #pragma unroll
                        for (int i = 0; i < NUM_BLOADS; ++i) {
                            if (g == BPOS + i * STRIDE) {
                                __builtin_amdgcn_sched_barrier(0);
                                if (i & 1) bn[i >> 1][1] = buf_ld_u4<0>(rB, bvo1, b_soff[i >> 1] + oI);
                                else       bn[i >> 1][0] = buf_ld_u4<0>(rB, bvo0, b_soff[i >> 1] + oI);
                            }
                        }
                    }
                    ++slotm;
                    if (nb > 0 && (slotm & 1) == 0 && (slotm >> 1) <= MB) {
                        const int j = (slotm >> 1) - 1;
                        const float* smp = (G1 && (nb - 1) >= 2) ? sm1 : sm0;
                        fold4(acc[nb - 1][j], tp[j], smp[j]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        {
            const float* smp = G1 ? sm1 : sm0;
            #pragma unroll
            for (int mb = 0; mb < MB; ++mb) fold4(acc[NB - 1][mb], tq[(NB - 1) & 1][mb], smp[mb]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const int ws = (slot + 2) >= 3 ? (slot - 1) : (slot + 2);
            if (lr < BM) {
                *reinterpret_cast<LdsU4*>(aW0 + ws * kSTA) = v0;
                *reinterpret_cast<LdsU4*>(aW1 + ws * kSTA) = v1;
            }
            if (tid < BM) lsa[ws * 64 + tid] = s2;
            bar<SW>(bar_addr, wn, lane);
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    };

    #pragma clang loop unroll(disable)
    for (int k = 0; k < nk; k += 2) {
        step(k, bA, bB);
        if (k + 1 < nk) step(k + 1, bB, bA);
    }

    if constexpr (G1) {
        const int le = lane_fresh();
        float h[2][MB][4];
        float am[MB];
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            float m = 0.f;
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float g = acc[j][mb][v], u = acc[2 + j][mb][v];
                    const float x = bf16r(g * u * __builtin_amdgcn_rcpf(1.f + __expf(-g)));
                    h[j][mb][v] = x;
                    m = fmaxf(m, fabsf(x));
                }
            m = fmaxf(m, xor_fresh(m, 16));
            m = fmaxf(m, xor_fresh(m, 32));
            am[mb] = m;
        }
        if (le < 16)
            #pragma unroll
            for (int mb = 0; mb < MB; ++mb) lrm[wn * 64 + mb * 16 + le] = am[mb];
        bar<SW>(bar_addr, wn, lane);

        uint8_t* q = reinterpret_cast<uint8_t*>(out);
        const unsigned NS = NO_u >> 7;
        const i4 rq = make_srsrc(q, route_u * NO_u);
        const i4 rs = make_srsrc(oscale, route_u * NS * 4u);
        const int32_t aux = SC1_STORE ? 16 : 0;

        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int row = mb * 16 + (le & 15);
            const float a = fmaxf(fmaxf(lrm[row], lrm[64 + row]), fmaxf(lrm[128 + row], lrm[192 + row]));
            const float sc = fmaxf(a, 1e-10f) * (1.f / 240.f);
            const float inv = 1.f / sc;
            const uint32_t prow = row_start + static_cast<uint32_t>(row);
            if (row < valid && prow < route_u) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float y[4];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) y[v] = __builtin_amdgcn_fmed3f(h[j][mb][v] * inv, 240.f, -240.f);
                    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(y[0], y[1], 0, false);
                    pk     = __builtin_amdgcn_cvt_pk_fp8_f32(y[2], y[3], pk, true);
                    const int32_t qoff = static_cast<int32_t>(
                        static_cast<size_t>(prow) * NO_u + nbk_u * 128 + wn * 32 + j * 16 + (le >> 4) * 4);
                    raw_buf_store_i32(pk, rq, qoff, 0, aux);
                }
                if (wn == 0u && le < 16) {
                    raw_buf_store_i32(__float_as_int(sc), rs,
                                      static_cast<int32_t>((static_cast<size_t>(prow) * NS + nbk_u) * 4u), 0, aux);
                }
            }
        }
    } else {
        asm volatile("" ::: "memory");
        uint16_t* o = reinterpret_cast<uint16_t*>(out);
        const i4 ro = make_srsrc(o, route_u * NO_u * 2u);
        const int32_t aux = SC1_STORE ? 16 : 0;
        const int le = lane_fresh();
        constexpr int W_COLS = (BN2 == 256) ? 64 : 32;
        #pragma unroll
        for (int mb = 0; mb < MB; ++mb) {
            const int row = mb * 16 + (le & 15);
            const uint32_t prow = row_start + static_cast<uint32_t>(row);
            if (row < valid && prow < route_u) {
                const uint32_t tok = static_cast<uint32_t>(ids_slice[row]) & 0xffffffu;
                if (tok < route_u) {
                    const float w = wts_slice[row];
                    const size_t base_el = static_cast<size_t>(tok) * NO_u + nbk_u * BN2 + wn * W_COLS + (le >> 4) * 4;
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        const f4 c = acc[nb][mb] * w;
                        i2 pk;
                        pk[0] = static_cast<int32_t>(bf16bits(c[0]) | (bf16bits(c[1]) << 16));
                        pk[1] = static_cast<int32_t>(bf16bits(c[2]) | (bf16bits(c[3]) << 16));
                        raw_buf_store_i32x2(pk, ro, static_cast<int32_t>((base_el + nb * 16) * 2u), 0, aux);
                    }
                }
            }
        }
    }
}

template <int G1, int SW = 1, int BN2 = 256, int SC1_STORE = 0, int A_AUX = 0, int SA_AUX = (G1 ? 1 : 0)>
WR2X_DEV void unit(
    LdsU8* __restrict__ lds, uint32_t bar_addr, const int gtid,
    const int32_t* __restrict__ ids_slice, const float* __restrict__ wts_slice,
    const uint32_t row_start, const int valid, const int nbk, const int e,
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const float* __restrict__ sa, const float* __restrict__ sb,
    void* __restrict__ out, float* __restrict__ oscale,
    const unsigned a_rows, const unsigned K, const unsigned NO, const unsigned route_rows)
{
    const int mbsel = __builtin_amdgcn_readfirstlane((valid + 15) >> 4);
    if (mbsel <= 1)      body<1, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
    else if (mbsel == 2) body<2, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
    else if (mbsel == 3) body<3, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
    else                 body<4, G1, SW, BN2, SC1_STORE, A_AUX, SA_AUX>(lds, bar_addr, gtid, ids_slice, wts_slice, row_start, valid, nbk, e, A, B, sa, sb, out, oscale, a_rows, K, NO, route_rows);
}

}  // namespace weave_r2x
