// Bit-exact C++ port of weave_moe/mega/sb_amd.py's packed Scheme B AMD selector.
//
// This is the CDNA3 (gfx942 MI308X EP8) counterpart of select_hwmodel_core in
// routing_features.hpp.  The two layouts are DIFFERENT and must not be mixed:
// sb_amd packs kSbCoeffStride = 32 doubles + kSbMetaStride = 5 int32 per variant,
// with a 20-double adaptive tier LUT (af1[5], ae1[5], af2[5], ae2[5]).
//
// Every expression below is in the exact FP order of sb_amd._rank_total and
// sb_amd._select_hw_rows_py.  Build with -ffp-contract=off so no FMA is formed;
// the parity contract is IEEE-754 binary64 byte equality, not a tolerance.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

static constexpr int kSbCoeffStride = 32;
static constexpr int kSbMetaStride = 5;
static constexpr int kSbTierCount = 5;
static constexpr int kSbAdLutLen = 4 * kSbTierCount;
static constexpr int32_t kSbFlagAdaptive = 1 << 0;
static constexpr int32_t kSbFlagOwnerComm = 1 << 1;

// sb_amd._ceil_div
static inline double sb_ceil_div(double a, double b) {
    return b > 0.0 ? std::ceil(a / b) : 0.0;
}

// sb_amd._hot_plan(hot, adaptive=True, mode_full) -> (k_hot, largest_tier_index)
static inline std::tuple<int, int> sb_hot_plan(int hot, bool mode_full) {
    if (hot <= 0)
        return {0, -1};
    const int q = (hot + 15) / 16;
    int n256 = 0, n128 = 0, n64 = 0, n32 = 0, n16 = 0;
    if (mode_full) {
        const int base = q / 16;
        const int rem = q % 16;
        n256 = base + (rem >= 12 ? 1 : 0);
        n128 = (6 <= rem and rem <= 11) ? 1 : 0;
        n64 = (rem == 3 or rem == 4 or rem == 5 or rem == 11) ? 1 : 0;
        n32 = (rem == 2 or rem == 10) ? 1 : 0;
        n16 = (rem == 1 or rem == 5 or rem == 9) ? 1 : 0;
    } else {
        const int base = q / 4;
        const int rem = q % 4;
        n64 = base + (rem == 3 ? 1 : 0);
        n32 = (rem == 2) ? 1 : 0;
        n16 = (rem == 1) ? 1 : 0;
    }
    const int k = n256 + n128 + n64 + n32 + n16;
    if (n256 > 0) return {k, 4};
    if (n128 > 0) return {k, 3};
    if (n64 > 0) return {k, 2};
    if (n32 > 0) return {k, 1};
    return {k, 0};
}

// sb_amd._rank_total -- strictly unified 4-step per-rank timeline arithmetic (us).
static inline double sb_rank_total(
        const double* p, const double* adtab, int ad_off, bool adaptive, bool owner_comm,
        double n_act, double rows, double K1, double K2,
        const double* tiers, const double* firsts, double hot,
        double u_in, double mean_rows, double r_in) {
    (void)hot;
    (void)mean_rows;
    const double N1 = p[8], N2 = p[9], C = p[10];
    const double alpha = p[13];
    const double cold_w = p[29];
    // Step 1: T_hot from real single-card measured tile curves (5-tier adaptive or fixed BM)
    double w_hot, w_cold, K;
    if (adaptive) {
        const double* af1 = adtab + ad_off;
        const double* ae1 = adtab + ad_off + 5;
        const double* af2 = adtab + ad_off + 10;
        const double* ae2 = adtab + ad_off + 15;
        w_hot = 0.0; w_cold = 0.0; K = 0.0;
        for (int t = 0; t < kSbTierCount; ++t) {
            const double nt = tiers[t], ft = firsts[t];
            double d1 = af1[t] - ae1[t];
            if (d1 < 0.0) d1 = 0.0;
            double d2 = af2[t] - ae2[t];
            if (d2 < 0.0) d2 = 0.0;
            w_hot += nt * (ae1[t] * N1 + ae2[t] * N2);
            w_cold += ft * (d1 * N1 + d2 * N2);
            K += nt;
        }
    } else {
        const double tf1 = p[0], te1 = p[1], tf2 = p[2], te2 = p[3];
        double d1 = tf1 - te1;
        if (d1 < 0.0) d1 = 0.0;
        double d2 = tf2 - te2;
        if (d2 < 0.0) d2 = 0.0;
        w_hot = K1 * te1 * N1 + K2 * te2 * N2;
        w_cold = n_act * (d1 * N1 + d2 * N2);
        K = (2.0 * K1 + K2) / 3.0;
    }
    const double J = K * (N1 + N2);
    double f_wave = 1.0;
    if (J > 0.0) {
        const double w_waves = J / C;
        const double q_wave = sb_ceil_div(J, C) / w_waves;
        f_wave = 1.0 + alpha * (q_wave - 1.0);
    }
    const double t_hot = ((w_hot + cold_w * w_cold) / C) * f_wave;
    // Step 2: Unified combined T_GEMM = max((T_hot + T_reload) * factor, T_mem)
    const double e_conc = n_act < p[7] ? n_act : p[7];
    double p_miss = 0.0;
    if (e_conc > 0.0)
        p_miss = p[11] * e_conc / (e_conc + p[12]);
    double ex = K - n_act;
    if (ex < 0.0) ex = 0.0;
    const double t_reload = ex * p_miss * p[4];
    const double t_mem = (n_act + ex * p_miss) * p[4] + rows * p[6];
    const double t_comp_gemm = (t_hot + t_reload) * p[18];
    const double t_gemm = t_comp_gemm >= t_mem ? t_comp_gemm : t_mem;
    // Step 3 & 4: Head + Mid (epilogue_only vs comm_only) + Tail
    const double g_tot = t_gemm + p[17] * rows;
    const double t_scat = p[16] * r_in;
    const double head_cap = p[22];
    const double M_first = u_in < head_cap ? u_in : head_cap;
    const double head = p[21] + M_first * p[30];
    double rem = u_in - M_first;
    if (rem < 0.0) rem = 0.0;
    double comm = rem * p[15];
    double comp;
    if (not owner_comm) {
        const double gmx = g_tot >= t_scat ? g_tot : t_scat;
        const double gmn = g_tot < t_scat ? g_tot : t_scat;
        comp = gmx + p[28] * gmn;
    } else {
        comp = g_tot + p[19];
        comm = comm + t_scat;
    }
    const double mx = comp >= comm ? comp : comm;
    const double mn = comp < comm ? comp : comm;
    const double mid = mx + p[14] * mn;
    const double tail = rows * p[24] + p[23];
    return head + mid + tail;
}

// sb_amd._select_hw_rows_py -- packed-table selection over all ranks.
static std::tuple<int, double, double> select_sb_amd_core(
        const int64_t* feat_rows,
        int world,
        int row_stride,
        int n_bm,
        const double* params,
        const int32_t* meta,
        const double* adtab,
        int num_variants,
        int default_idx,
        int default_block_m,
        double guard_residual) {
    DG_HOST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    const int r_col = 2 + n_bm;
    const int u_col = 3 + n_bm;
    const int h_col = 4 + n_bm;
    const int tile_col = 7 + n_bm;
    const int tier_col = 8 + n_bm;
    const int first_col = 13 + n_bm;
    DG_HOST_ASSERT(row_stride > h_col);

    double mean_rows = 0.0;
    for (int j = 0; j < world; ++j)
        mean_rows += static_cast<double>(
            feat_rows[static_cast<size_t>(j) * static_cast<size_t>(row_stride) + 1]);
    mean_rows = mean_rows / static_cast<double>(world > 1 ? world : 1);

    int best_idx = 0;
    double best_us = std::numeric_limits<double>::infinity();
    int ref_idx = -1;
    double ref_us = std::numeric_limits<double>::infinity();
    double min1 = std::numeric_limits<double>::infinity();
    double min2 = std::numeric_limits<double>::infinity();

    for (int v = 0; v < num_variants; ++v) {
        const double* p = params + static_cast<size_t>(v) * kSbCoeffStride;
        const int32_t* m = meta + static_cast<size_t>(v) * kSbMetaStride;
        const int c1 = 2 + static_cast<int>(m[0]);
        const int c2 = 2 + static_cast<int>(m[1]);
        const int32_t flags = m[2];
        const int ad_off = static_cast<int>(m[3]);
        const int bm1_val = static_cast<int>(m[4]);
        const bool adaptive = (flags & kSbFlagAdaptive) != 0;
        const bool owner_comm = (flags & kSbFlagOwnerComm) != 0;

        double worst = 0.0;
        for (int j = 0; j < world; ++j) {
            const int64_t* row = feat_rows
                + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
            const double n_act = static_cast<double>(row[0]);
            const double d_rows = static_cast<double>(row[1]);
            double K1, K2;
            double tiers[kSbTierCount] = {0.0, 0.0, 0.0, 0.0, 0.0};
            double firsts[kSbTierCount] = {0.0, 0.0, 0.0, 0.0, 0.0};
            if (adaptive) {
                K1 = static_cast<double>(row[tile_col]);
                K2 = K1;
                if (row_stride >= first_col + kSbTierCount) {
                    for (int t = 0; t < kSbTierCount; ++t) {
                        tiers[t] = static_cast<double>(row[tier_col + t]);
                        firsts[t] = static_cast<double>(row[first_col + t]);
                    }
                } else {
                    tiers[4] = K1;
                    firsts[4] = n_act;
                }
            } else {
                K1 = static_cast<double>(row[c1]);
                K2 = static_cast<double>(row[c2]);
            }
            const double d_uin = static_cast<double>(row[u_col]);
            const double d_hot = static_cast<double>(row[h_col]);
            const double d_rin = static_cast<double>(row[r_col]);
            const double total_j = sb_rank_total(
                p, adtab, ad_off, adaptive, owner_comm, n_act, d_rows, K1, K2,
                tiers, firsts, d_hot, d_uin, mean_rows, d_rin);
            if (total_j > worst) worst = total_j;
        }
        if (worst < best_us) {
            best_us = worst; best_idx = v;
        }
        if (default_idx >= 0) {
            if (v == default_idx and worst < ref_us) {
                ref_us = worst; ref_idx = v;
            }
        } else if (default_block_m > 0 and bm1_val == default_block_m and worst < ref_us) {
            ref_us = worst; ref_idx = v;
        }
        if (worst < min1) {
            min2 = min1; min1 = worst;
        } else if (worst < min2) {
            min2 = worst;
        }
    }
    if (guard_residual > 0.0 and ref_idx >= 0 and best_idx != ref_idx and ref_us > 0.0) {
        if (best_us > ref_us * (1.0 - guard_residual)) {
            best_idx = ref_idx; best_us = ref_us;
        }
    }
    const double margin = num_variants > 1
        ? (best_us > 0.0 ? (min2 - best_us) / best_us
                         : std::numeric_limits<double>::infinity())
        : std::numeric_limits<double>::infinity();
    return {best_idx, best_us, margin};
}
