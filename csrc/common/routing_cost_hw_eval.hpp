#pragma once
// FixedBM hardware-model evaluators; included by routing_cost_core.hpp.
#if defined(__CUDACC__) || defined(__HIPCC__)
#define WEAVE_COST_HD __host__ __device__
#else
#define WEAVE_COST_HD
#endif

static constexpr int kHwCoeffStride = 24, kHwMetaStride = 10;
static constexpr int kHwTileLutLen = 256;
static constexpr int kHwAdLutLo = 16;
static constexpr int kHwAdLutHi = 256;
static constexpr int kHwAdLutLen = kHwAdLutHi - kHwAdLutLo + 1;
static constexpr int32_t kHwFlagAdaptive = 1 << 0, kHwFlagSplit = 1 << 1;
static constexpr int32_t kHwFlagHostBm = 1 << 2, kHwFlagPerExpert = 1 << 3;
static constexpr int32_t kHwFlagAdditiveReload = 1 << 4, kHwFlagUnifiedTile = 1 << 5;
static constexpr int32_t kHwFlagSymEpiOverlap = 1 << 6, kHwFlagHostBmCold = 1 << 7;
// Python rounds both LUT coordinates to nearest, ties to even. nearbyint on
// the host follows the caller's FP mode. Clamp before converting to int.
WEAVE_COST_HD static inline int hw_lut_coord(double value, int low, int high) {
    if (value <= low) return low;
    if (value >= high) return high;
    const int n = static_cast<int>(value);
    const double fraction = value - static_cast<double>(n);
    return n + static_cast<int>(fraction > 0.5 || (fraction == 0.5 && (n & 1)));
}

// Shape-adaptive BLOCK_M choice, in exact host-evaluation order.
WEAVE_COST_HD static inline int hw_host_block_m(double mean_rows, int epr) {
    const double exp = mean_rows;
    const double covered = exp + (exp >= 240.0 ? 3.0 : 1.0) * std::sqrt(exp);
    int block_m = exp <= 10.0 ? 16 : 32;
    if (exp > 24.0) {
        int num_blocks = static_cast<int>(std::ceil(covered / 240.0));
        if (num_blocks == 1 and covered > 192.0 and epr < 14)
            num_blocks = 2;
        for (const int candidate : {64, 128, 192, 240}) {
            block_m = candidate;
            if (num_blocks * candidate >= covered)
                break;
        }
    }
    return block_m;
}
WEAVE_COST_HD static inline int hw_bm_column(const int32_t* bms, int n_bm, int bm) {
    int best = 0;
    for (int i = 0; i < n_bm; ++i)
        if (bms[i] <= bm) best = i;
    return 2 + best;
}
struct WeaveCostTerms {
    double T_hot = 0.0, T_reload = 0.0;
    double T_GEMM = 0.0, T_pull = 0.0;
    double T_scat = 0.0, T_head = 0.0;
    double T_tail = 0.0, T_rank = 0.0;
};
struct WeaveSelectionTerms {
    int index = 0;
    double us = 0.0;
    double margin = std::numeric_limits<double>::infinity();
    WeaveCostTerms terms;
};
WEAVE_COST_HD static inline bool weave_is_pow2(int b) {
    return b > 0 and (static_cast<uint32_t>(b) & (static_cast<uint32_t>(b) - 1u)) == 0u;
}
WEAVE_COST_HD static inline unsigned weave_ctz_u32(uint32_t v) {
    unsigned s = 0u;
    while ((v & 1u) == 0u) {
        v >>= 1u;
        ++s;
    }
    return s;
}
// Evaluation-local cache: no heap allocation and no cross-invocation state.
struct WeaveEvalLutCache {
    static constexpr int kMaxEntries = 32;
    static constexpr int kMaxRanks = 64;
    struct Key {
        uint8_t kind = 0;  // 1=pe_split(w_sum), 2=pe_unified(s_ktau), 3=pe_legacy(s_ktau)
        int32_t ad_off = 0, slot = 0;
        int32_t bm1 = 0, bm2 = 0;
        int32_t n1 = 0, n2 = 0;
        WEAVE_COST_HD bool operator==(const Key& o) const {
            return kind == o.kind and ad_off == o.ad_off and slot == o.slot
                   and bm1 == o.bm1 and bm2 == o.bm2 and n1 == o.n1 and n2 == o.n2;
        }
    };
    struct Entry {
        Key key{};
        uint64_t valid_mask = 0ull;
        double vals[kMaxRanks]{};
    };
    int count = 0;
    Entry entries[kMaxEntries]{};
    WEAVE_COST_HD inline bool lookup(const Key& k, int rank, double& out, int& slot_idx) const {
        slot_idx = -1;
        if (rank < 0 or rank >= kMaxRanks) return false;
        const uint64_t bit = 1ull << static_cast<unsigned>(rank);
        for (int i = 0; i < count; ++i) {
            if (entries[i].key == k) {
                slot_idx = i;
                if ((entries[i].valid_mask & bit) != 0ull) {
                    out = entries[i].vals[rank];
                    return true;
                }
                return false;
            }
        }
        return false;
    }
    WEAVE_COST_HD inline void store(const Key& k, int rank, double val, int slot_idx) {
        if (rank < 0 or rank >= kMaxRanks) return;
        int idx = slot_idx;
        if (idx < 0) {
            if (count >= kMaxEntries) return;
            idx = count++;
            entries[idx].key = k;
            entries[idx].valid_mask = 0ull;
        }
        entries[idx].vals[rank] = val;
        entries[idx].valid_mask |= (1ull << static_cast<unsigned>(rank));
    }
};
// FixedBM per-rank timeline, preserving the Python operation order exactly.
WEAVE_COST_HD static inline WeaveCostTerms weave_eval_hw_row_terms(
        const double* p, const int32_t* m, const double* adtab, const int32_t* bms,
        int n_bm, const int64_t* row, const int64_t* hist, int hist_epr,
        WeaveEvalLutCache* lut_cache = nullptr, int rank_idx = -1) {
    const int r_col = 2 + n_bm, u_col = 3 + n_bm, h_col = 4 + n_bm;
    const int pad_col = 6 + n_bm, tile_col = 7 + n_bm;
    const int c1 = 2 + static_cast<int>(m[0]), c2 = 2 + static_cast<int>(m[1]);
    const int32_t flags = m[2];
    const int ad_off = static_cast<int>(m[3]), bm1_val = static_cast<int>(m[4]);
    const int n1 = static_cast<int>(m[5]), n2 = static_cast<int>(m[6]);
    const int C = static_cast<int>(m[7]), ad_slots = static_cast<int>(m[8]);
    const int bm2_val = m[9] > 0 ? static_cast<int>(m[9]) : bm1_val;
    const bool adaptive = (flags & kHwFlagAdaptive) != 0, split = (flags & kHwFlagSplit) != 0;
    const bool hostbm = (flags & kHwFlagHostBm) != 0, hostbm_cold = (flags & kHwFlagHostBmCold) != 0;
    const bool per_expert = (flags & kHwFlagPerExpert) != 0;
    const bool additive_reload = (flags & kHwFlagAdditiveReload) != 0;
    const bool unified_tile = (flags & kHwFlagUnifiedTile) != 0, sym_epi = (flags & kHwFlagSymEpiOverlap) != 0;
    const bool use_pe = per_expert and hist != nullptr and hist_epr > 0 and not split;
    const bool use_pe_split = unified_tile and split and hist != nullptr and hist_epr > 0;
    const double alpha_wave = p[1], wpass_us = p[2];
    const double rho0 = p[3], kappa_l2_bytes = p[4], act_per_row = p[5];
    const double phi = p[6], epi_per_row = p[7], scat_per_row = p[8];
    const double pull_per_row = p[9], head_per_row = p[10];
    const double t_head_fixed = p[11], hoff = p[12], c_cont = p[13];
    const double tail_per_row = p[14], tail_hot = p[15];
    const double m_first_cap = p[16], owner_comm = p[17], dedup = p[18];
    const double wbytes = p[19], epr = p[20];
    const double gamma_epi = p[21], rd_econc_cap = p[22], cold_exp_us = p[23];
    const double n_act = static_cast<double>(row[0]);
    const double d_rows = static_cast<double>(row[1]);
    const double d_rin = static_cast<double>(row[r_col]);
    const double d_uin = static_cast<double>(row[u_col]);
    const double d_hot = static_cast<double>(row[h_col]);
    double K;
    int bm_eff, slot;
    if (adaptive) {
        const double tiles = static_cast<double>(row[tile_col]);
        const double pad = static_cast<double>(row[pad_col]);
        bm_eff = hw_lut_coord(tiles > 0.0 ? pad / tiles : bm1_val, kHwAdLutLo, kHwAdLutHi);
        K = tiles;
        slot = bm_eff - kHwAdLutLo;
    } else if (hostbm) {
        bm_eff = hw_host_block_m(d_rows / epr, static_cast<int>(epr));
        if (bm_eff < kHwAdLutLo) bm_eff = kHwAdLutLo;
        if (bm_eff > kHwAdLutHi) bm_eff = kHwAdLutHi;
        K = static_cast<double>(row[hw_bm_column(bms, n_bm, bm_eff)]);
        slot = bm_eff - kHwAdLutLo;
    } else {
        bm_eff = bm1_val;
        K = static_cast<double>(row[c1]);
        slot = 0;
    }
    const double* lut_ptr = adtab + static_cast<size_t>(ad_off)
                            + static_cast<size_t>(slot) * kHwTileLutLen;
    const int m_eff = K > 0.0 ? hw_lut_coord(d_rows / K, 1, kHwTileLutLen) : 1;
    const double tt = lut_ptr[m_eff - 1];
    const int64_t J = split
        ? row[c1] * n1 + row[c2] * n2
        : static_cast<int64_t>(K) * (n1 + n2);
    double f_wave = 1.0;
    double t_wave = 0.0;
    if (J > 0) {
        const int64_t waves = (J + C - 1) / C;
        const double q_wave = static_cast<double>(C * waves) / static_cast<double>(J);
        f_wave = 1.0 + alpha_wave * (q_wave - 1.0);
        if (use_pe_split) {
            const WeaveEvalLutCache::Key ckey{
                1u, static_cast<int32_t>(ad_off), 0,
                static_cast<int32_t>(bm1_val), static_cast<int32_t>(bm2_val),
                static_cast<int32_t>(n1), static_cast<int32_t>(n2)};
            double w_sum = 0.0;
            int cslot = -1;
            if (lut_cache == nullptr or not lut_cache->lookup(ckey, rank_idx, w_sum, cslot)) {
                const double* lut1 = adtab + static_cast<size_t>(ad_off);
                const double* lut2 = lut1 + kHwTileLutLen;
                const double lut1_bm = lut1[bm1_val - 1];
                const double lut2_bm = lut2[bm2_val - 1];
                const double dn1 = static_cast<double>(n1);
                const double dn2 = static_cast<double>(n2);
                const bool p2_1 = weave_is_pow2(bm1_val);
                const bool p2_2 = weave_is_pow2(bm2_val);
                const unsigned sh1 = p2_1 ? weave_ctz_u32(static_cast<uint32_t>(bm1_val)) : 0u;
                const unsigned sh2 = p2_2 ? weave_ctz_u32(static_cast<uint32_t>(bm2_val)) : 0u;
                const uint64_t mk1 = p2_1 ? (static_cast<uint64_t>(bm1_val) - 1ull) : 0ull;
                const uint64_t mk2 = p2_2 ? (static_cast<uint64_t>(bm2_val) - 1ull) : 0ull;
                w_sum = 0.0;
                for (int e = 0; e < hist_epr; ++e) {
                    const int64_t m_e = hist[e];
                    if (m_e > 0) {
                        const uint64_t um = static_cast<uint64_t>(m_e);
                        const int64_t q1 = p2_1 ? static_cast<int64_t>(um >> sh1) : (m_e / bm1_val);
                        const int64_t r1 = p2_1 ? static_cast<int64_t>(um & mk1) : (m_e - q1 * bm1_val);
                        const int64_t q2 = p2_2 ? static_cast<int64_t>(um >> sh2) : (m_e / bm2_val);
                        const int64_t r2 = p2_2 ? static_cast<int64_t>(um & mk2) : (m_e - q2 * bm2_val);
                        const double t1 = static_cast<double>(q1) * lut1_bm
                                        + (r1 > 0 ? lut1[static_cast<int>(r1) - 1] : 0.0);
                        const double t2 = static_cast<double>(q2) * lut2_bm
                                        + (r2 > 0 ? lut2[static_cast<int>(r2) - 1] : 0.0);
                        w_sum += t1 * dn1 + t2 * dn2;
                    }
                }
                if (lut_cache != nullptr) lut_cache->store(ckey, rank_idx, w_sum, cslot);
            }
            t_wave = (w_sum / static_cast<double>(C)) * f_wave;
        } else if (use_pe) {
            const uint8_t ckind = unified_tile ? 2u : 3u;
            const WeaveEvalLutCache::Key ckey{
                ckind, static_cast<int32_t>(ad_off), static_cast<int32_t>(slot),
                static_cast<int32_t>(bm_eff), 0, 0, 0};
            double s_ktau = 0.0;
            int cslot = -1;
            if (lut_cache == nullptr or not lut_cache->lookup(ckey, rank_idx, s_ktau, cslot)) {
                const bool p2 = weave_is_pow2(bm_eff);
                const unsigned sh = p2 ? weave_ctz_u32(static_cast<uint32_t>(bm_eff)) : 0u;
                const uint64_t mk = p2 ? (static_cast<uint64_t>(bm_eff) - 1ull) : 0ull;
                s_ktau = 0.0;
                if (unified_tile) {
                    const double ih_bm = lut_ptr[bm_eff - 1];
                    for (int e = 0; e < hist_epr; ++e) {
                        const int64_t m_e = hist[e];
                        if (m_e > 0) {
                            const uint64_t um = static_cast<uint64_t>(m_e);
                            const int64_t q_e = p2 ? static_cast<int64_t>(um >> sh) : (m_e / bm_eff);
                            const int64_t r_e = p2 ? static_cast<int64_t>(um & mk) : (m_e - q_e * bm_eff);
                            s_ktau += static_cast<double>(q_e) * ih_bm
                                    + (r_e > 0 ? lut_ptr[static_cast<int>(r_e) - 1] : 0.0);
                        }
                    }
                } else {
                    for (int e = 0; e < hist_epr; ++e) {
                        const int64_t m_e = hist[e];
                        if (m_e > 0) {
                            const uint64_t um = static_cast<uint64_t>(m_e);
                            const int64_t ke = p2
                                ? static_cast<int64_t>((um >> sh) + ((um & mk) != 0ull ? 1ull : 0ull))
                                : ((m_e + bm_eff - 1) / bm_eff);
                            const int mm = m_e <= kHwTileLutLen ? static_cast<int>(m_e) : kHwTileLutLen;
                            s_ktau += static_cast<double>(ke) * lut_ptr[mm - 1];
                        }
                    }
                }
                if (lut_cache != nullptr) lut_cache->store(ckey, rank_idx, s_ktau, cslot);
            }
            t_wave = ((s_ktau * static_cast<double>(n1 + n2)) / static_cast<double>(C)) * f_wave;
        } else {
            t_wave = (static_cast<double>(J) / static_cast<double>(C)) * tt * f_wave;
        }
    }
    const double n_rd = rd_econc_cap > 0.0
        ? (n_act < rd_econc_cap ? n_act : rd_econc_cap) : n_act;
    const double w_act = n_rd * wbytes;
    const double denom = w_act + kappa_l2_bytes;
    const double rho = denom > 0.0 ? rho0 * w_act / denom : 0.0;
    double ex;
    if (split) {
        double ex1 = static_cast<double>(row[c1]) - n_act;
        if (ex1 < 0.0) ex1 = 0.0;
        double ex2 = static_cast<double>(row[c2]) - n_act;
        if (ex2 < 0.0) ex2 = 0.0;
        ex = (2.0 * ex1 + ex2) / 3.0;
    } else {
        ex = K - n_act;
        if (ex < 0.0) ex = 0.0;
    }
    const double t_wpass = n_act * wpass_us;
    const double t_reload = ex * rho * wpass_us;
    const double t_act = d_rows * act_per_row;
    const double cold_us = hostbm_cold
        ? adtab[static_cast<size_t>(ad_off) + static_cast<size_t>(ad_slots) * kHwTileLutLen + static_cast<size_t>(slot)]
        : cold_exp_us;
    const double t_cold_exp = unified_tile ? (n_act * cold_us * f_wave) : 0.0;
    double t_gemm;
    if (sym_epi) {
        const double t_gemm_comp = (t_wave + t_cold_exp + t_reload) * phi;
        const double t_gemm_mem = t_wpass + t_reload + t_act;
        t_gemm = t_gemm_comp > t_gemm_mem ? t_gemm_comp : t_gemm_mem;
    } else if (additive_reload) {
        const double t_w_add = t_wave + t_reload;
        const double t_base_mem = t_wpass + t_act;
        t_gemm = t_w_add > t_base_mem ? t_w_add : t_base_mem;
    } else {
        const double t_mem = t_wpass + t_reload + t_act;
        t_gemm = t_wave > t_mem ? t_wave : t_mem;
    }
    if (not unified_tile) {
        const int64_t j_hot = d_hot > 0.0
            ? ((static_cast<int64_t>(d_hot) + bm_eff - 1) / bm_eff) * (n1 + n2) : 0;
        if (j_hot > 0) {
            double tau_hot = tt;
            if (use_pe) {
                const int mh = static_cast<int64_t>(d_hot) <= kHwTileLutLen
                    ? static_cast<int>(d_hot) : kHwTileLutLen;
                tau_hot = lut_ptr[mh - 1];
            }
            const double t_strag = static_cast<double>((j_hot + C - 1) / C) * tau_hot;
            if (t_strag > t_gemm) t_gemm = t_strag;
        }
    }
    const double d_in = dedup > 0.0 ? d_uin : d_rin;
    const double m_out = per_expert ? d_rin : d_in;
    const double m_first = d_in < m_first_cap ? d_in : m_first_cap;
    const double t_head = t_head_fixed + m_first * head_per_row;
    const double t_pull_rem = (d_in - m_first) * pull_per_row;
    const double t_scat = m_out * scat_per_row;
    const double g_tot = sym_epi
        ? (t_gemm + d_rows * epi_per_row)
        : (t_gemm * phi + d_rows * epi_per_row);
    double comp, comm;
    if (owner_comm > 0.0) {
        comp = g_tot + hoff;
        comm = t_pull_rem + t_scat;
    } else if (sym_epi) {
        const double gmx = g_tot >= t_scat ? g_tot : t_scat;
        const double gmn = g_tot < t_scat ? g_tot : t_scat;
        comp = gmx + gamma_epi * gmn;
        comm = t_pull_rem;
    } else {
        comp = g_tot + t_scat;
        comm = t_pull_rem;
    }
    const double mx = comp >= comm ? comp : comm;
    const double mn = comp < comm ? comp : comm;
    const double t_mid = mx + c_cont * mn;
    const double t_tail = d_rows * tail_per_row + tail_hot * d_hot;
    const double total = t_head + t_mid + t_tail;
    WeaveCostTerms out;
    out.T_hot = t_wave; out.T_reload = t_reload; out.T_GEMM = t_gemm;
    out.T_pull = t_pull_rem; out.T_scat = t_scat; out.T_head = t_head;
    out.T_tail = t_tail; out.T_rank = total;
    return out;
}
static constexpr int kHwMetaHeader = 4;
static constexpr int32_t kHwMetaMagic = 0x57455648;
static inline void weave_assert_packed_meta(const int32_t* meta, int world, int n_bm) {
    WEAVE_COST_ASSERT(meta != nullptr);
    WEAVE_COST_ASSERT(meta[0] == kHwMetaMagic);
    WEAVE_COST_ASSERT(meta[1] == world);
    WEAVE_COST_ASSERT(meta[2] >= 0);
    WEAVE_COST_ASSERT(meta[3] == n_bm);
}
static inline void weave_assert_hw_adtab(const int32_t* meta, int num_variants, int64_t adtab_size) {
    WEAVE_COST_ASSERT(meta != nullptr and num_variants > 0 and adtab_size >= 0);
    for (int v = 0; v < num_variants; ++v) {
        const int32_t* m = meta + kHwMetaHeader + static_cast<size_t>(v) * kHwMetaStride;
        const int32_t flags = m[2];
        const int64_t ad_off = static_cast<int64_t>(m[3]);
        const int64_t ad_slots = static_cast<int64_t>(m[8]);
        const bool hostbm = (flags & kHwFlagHostBm) != 0;
        const bool hostbm_cold = (flags & kHwFlagHostBmCold) != 0;
        WEAVE_COST_ASSERT(ad_off >= 0 and ad_slots > 0 and ad_off <= adtab_size);
        if (hostbm_cold)
            WEAVE_COST_ASSERT(hostbm and ad_slots == kHwAdLutLen);
        const int64_t per_slot = static_cast<int64_t>(kHwTileLutLen) + (hostbm_cold ? 1 : 0);
        const int64_t avail = adtab_size - ad_off;
        WEAVE_COST_ASSERT(ad_slots <= avail / per_slot);
    }
}
static inline void weave_assert_strict_rows(int row_stride, int n_bm) {
    WEAVE_COST_ASSERT(n_bm >= 0);
    WEAVE_COST_ASSERT(row_stride == 18 + n_bm);
}
// Feed candidates in table order on both host and device. Equal times retain
// the first candidate. The guard can change the winner, never the order statistics.
struct WeaveHwSelectionReducer {
    int best_idx = 0, ref_idx = -1;
    double best_us = std::numeric_limits<double>::infinity();
    double ref_us = std::numeric_limits<double>::infinity();
    double min1 = std::numeric_limits<double>::infinity();
    double min2 = std::numeric_limits<double>::infinity();
    WeaveCostTerms best_terms{}, ref_terms{};

    template <bool WithTerms>
    WEAVE_COST_HD void add_variant(
            int v, int bm1_val, double worst,
            const WeaveCostTerms& worst_terms,
            int default_idx, int default_block_m) {
        if (worst < best_us) {
            best_us = worst;
            best_idx = v;
            if constexpr (WithTerms) best_terms = worst_terms;
        }
        if (default_idx >= 0) {
            if (v == default_idx and worst < ref_us) {
                ref_us = worst;
                ref_idx = v;
                if constexpr (WithTerms) ref_terms = worst_terms;
            }
        } else if (default_block_m > 0 and bm1_val == default_block_m and worst < ref_us) {
            ref_us = worst;
            ref_idx = v;
            if constexpr (WithTerms) ref_terms = worst_terms;
        }
        if (worst < min1) {
            min2 = min1;
            min1 = worst;
        } else if (worst < min2) {
            min2 = worst;
        }
    }

    template <bool WithTerms>
    WEAVE_COST_HD WeaveSelectionTerms finish(
            int num_variants, double guard_residual) {
        if (guard_residual > 0.0 and ref_idx >= 0 and best_idx != ref_idx and ref_us > 0.0) {
            if (best_us > ref_us * (1.0 - guard_residual)) {
                best_idx = ref_idx;
                best_us = ref_us;
                if constexpr (WithTerms) best_terms = ref_terms;
            }
        }
        const double margin = (num_variants > 1)
            ? (best_us > 0.0 ? (min2 - best_us) / best_us
                             : std::numeric_limits<double>::infinity())
            : std::numeric_limits<double>::infinity();
        WeaveSelectionTerms out;
        out.index = best_idx;
        out.us = best_us;
        out.margin = margin;
        if constexpr (WithTerms) out.terms = best_terms;
        return out;
    }
};

template <bool WithTerms>
static WeaveSelectionTerms select_hwmodel_impl(
        const int64_t* feat_rows, int world, int row_stride, int n_bm,
        const double* params, const int32_t* meta, const double* adtab,
        const int32_t* bms, int num_variants, int default_idx,
        int default_block_m, double guard_residual,
        const int64_t* hists = nullptr, int hist_epr = 0) {
    WEAVE_COST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    const int tile_col = 7 + n_bm;
    WEAVE_COST_ASSERT(row_stride > tile_col);
    WeaveHwSelectionReducer selection;
    WeaveEvalLutCache lut_cache{};
    WeaveEvalLutCache* cache_ptr =
        (hists != nullptr and hist_epr > 0 and world <= WeaveEvalLutCache::kMaxRanks)
        ? &lut_cache : nullptr;
    for (int v = 0; v < num_variants; ++v) {
        const double* p = params + static_cast<size_t>(v) * kHwCoeffStride;
        const int32_t* m = meta + kHwMetaHeader + static_cast<size_t>(v) * kHwMetaStride;
        const int bm1_val = static_cast<int>(m[4]);
        double worst = 0.0;
        WeaveCostTerms worst_terms{};
        for (int j = 0; j < world; ++j) {
            const int64_t* row = feat_rows + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
            const int64_t* h = hists != nullptr
                ? hists + static_cast<size_t>(j) * static_cast<size_t>(hist_epr) : nullptr;
            const WeaveCostTerms t = weave_eval_hw_row_terms(
                p, m, adtab, bms, n_bm, row, h, hist_epr, cache_ptr, j);
            if (t.T_rank > worst) {
                worst = t.T_rank;
                if constexpr (WithTerms) worst_terms = t;
            }
        }
        selection.add_variant<WithTerms>(
            v, bm1_val, worst, worst_terms, default_idx, default_block_m);
    }
    return selection.finish<WithTerms>(num_variants, guard_residual);
}

#undef WEAVE_COST_HD
