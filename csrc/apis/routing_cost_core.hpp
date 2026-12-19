// Internal include fragment for the compact flat-table variant selector.
// Include inside namespace deep_gemm::routing_features after DG_HOST_ASSERT is
// defined.  The host parity test includes this same fragment without Torch/CUDA.

// =============================================================================
// Compact flat-table C++ variant selector (zero per-step heap allocations)
// =============================================================================
// Must stay bit-for-bit identical to weave_moe/mega/costmodel.py::pack_coeff_table
// and rank_cost_us / select_table_rows.
static constexpr int kCoeffStride = 19;
static constexpr int kMetaStride = 5;
static constexpr int32_t kFlagAdaptivePlan  = 1 << 0;
static constexpr int32_t kFlagAdaptiveSub64 = 1 << 1;
static constexpr int32_t kFlagGemm2Separate = 1 << 2;
static constexpr int32_t kFlagCommMeanRows  = 1 << 3;
static constexpr int32_t kFlagIsDefault     = 1 << 4;

static inline int64_t quant_tiles_i64(const int64_t k, const int64_t w) {
    return w > 0 ? w * ((k + w - 1) / w) : k;
}

static std::tuple<int, double, double> select_variant_core(
        const int64_t* feat_rows,
        int world,
        int row_stride,
        int n_bm,
        const double* params,
        const int32_t* meta,
        int num_variants,
        int default_idx,
        int default_block_m,
        double min_gain) {
    DG_HOST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    const int r_col = 2 + n_bm;
    const int u_col = 3 + n_bm;
    const int h_col = 4 + n_bm;
    const int flat_col = 5 + n_bm;
    const int pad_col = 6 + n_bm;
    const int tile_col = 7 + n_bm;
    DG_HOST_ASSERT(row_stride > h_col);
    const bool has_flat = row_stride > flat_col;
    const bool has_ext = row_stride > tile_col;

    double sum_rows = 0.0;
    for (int j = 0; j < world; ++j)
        sum_rows += static_cast<double>(feat_rows[static_cast<size_t>(j) * static_cast<size_t>(row_stride) + 1]);
    const double mean_rows = sum_rows / static_cast<double>(world);

    // High-block guard, identical to select_features / _select_table_rows_py: when every
    // active expert averages < 2 rows, a 64/128-row tile is almost pure padding and the
    // fitted tau no longer describes the work, so tall tiles are not candidates.
    double max_mean = 0.0;
    bool any_active = false;
    for (int j = 0; j < world; ++j) {
        const int64_t* row = feat_rows + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
        if (row[0] > 0) {
            any_active = true;
            const double m = static_cast<double>(row[1]) / static_cast<double>(row[0]);
            if (m > max_mean)
                max_mean = m;
        }
    }
    bool narrow_only = false;
    if (any_active and max_mean < 2.0) {
        for (int v = 0; v < num_variants; ++v) {
            if (meta[static_cast<size_t>(v) * kMetaStride + 2] <= 32) {
                narrow_only = true;
                break;
            }
        }
    }

    double totals_stack[64];
    std::vector<double> totals_heap;
    double* totals = totals_stack;
    if (num_variants > 64) {
        totals_heap.resize(static_cast<size_t>(num_variants));
        totals = totals_heap.data();
    }

    int best_idx = 0;
    double best_us = std::numeric_limits<double>::infinity();
    int ref_idx = -1;
    double ref_us = std::numeric_limits<double>::infinity();
    double min1 = std::numeric_limits<double>::infinity();
    double min2 = std::numeric_limits<double>::infinity();
    bool has_switch_guard = false;

    for (int v = 0; v < num_variants; ++v) {
        const double* p = params + static_cast<size_t>(v) * kCoeffStride;
        const int32_t* m = meta + static_cast<size_t>(v) * kMetaStride;
        const int c1 = 2 + static_cast<int>(m[0]);
        const int c2 = 2 + static_cast<int>(m[1]);
        const int bm = static_cast<int>(m[2]);
        const int64_t qw = static_cast<int64_t>(m[3]);
        const int32_t flags = m[4];
        const bool use_plan = (flags & kFlagAdaptivePlan) != 0;
        const bool sub64 = (flags & kFlagAdaptiveSub64) != 0;
        const bool sep = (flags & kFlagGemm2Separate) != 0;
        const bool use_mean_comm = (flags & kFlagCommMeanRows) != 0;

        if (narrow_only and bm > 32) {
            totals[v] = std::numeric_limits<double>::infinity();
            continue;
        }

        const double t0 = p[0];
        const double tau = p[1];
        const double tx1 = p[2];
        const double tx2 = p[3];
        const double gam = p[4];
        const double psi = p[5];
        const double dup = p[6];
        const double inv_p = p[7];
        const double hot_c = p[8];
        const double flat_c = p[9];
        const double imb_c = p[10];
        const double comp_r = p[11];
        const double span_c = p[12];
        const double span_cap = p[13];
        const double reg_cut = p[14];
        const double t0_low = p[15];
        const double tau_low = p[16];
        if (v != default_idx and p[17] > 0.0)
            has_switch_guard = true;

        // Three-segment real-GPU timeline: max(comp, comm) + c_cont * min(comp, comm).
        // ``inv_p`` is the packed c_cont slot retained for op-profile compatibility; the
        // historical Minkowski p-norm is gone: this selector does no exponentiation.
        const bool p_add = inv_p >= 0.999;
        const bool p_max = inv_p <= 0.02;
        const double c_cont = p_max ? 0.0 : (p_add ? 1.0 : inv_p);

        double worst = 0.0;
        for (int j = 0; j < world; ++j) {
            const int64_t* row = feat_rows + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
            const int64_t n_act = row[0];
            const int64_t r_rows = row[1];
            int64_t kx1 = 0;
            int64_t kx2 = 0;
            int64_t flat_v = 0;
            if (sub64) {
                const int64_t k1 = quant_tiles_i64(row[c1], qw);
                kx1 = k1 > n_act ? (k1 - n_act) : 0;
                const int64_t pt = has_ext ? row[tile_col] : 0;
                kx2 = pt > n_act ? (pt - n_act) : 0;
            } else if (use_plan) {
                const int64_t k1 = has_ext ? row[tile_col] : 0;
                kx1 = k1 > n_act ? (k1 - n_act) : 0;
                flat_v = has_ext ? row[pad_col] : 0;
            } else {
                const int64_t k1 = quant_tiles_i64(row[c1], qw);
                kx1 = k1 > n_act ? (k1 - n_act) : 0;
                if (sep) {
                    const int64_t k2 = quant_tiles_i64(row[c2], qw);
                    kx2 = k2 > n_act ? (k2 - n_act) : 0;
                }
                flat_v = has_flat ? row[flat_col] : 0;
            }
            const double d_act = static_cast<double>(n_act);
            const double d_rows = static_cast<double>(r_rows);
            const double d_rin = static_cast<double>(row[r_col]);
            const double d_uin = static_cast<double>(row[u_col]);
            const double d_hot = static_cast<double>(row[h_col]);
            const double excess = d_rows > mean_rows ? (d_rows - mean_rows) : 0.0;
            const bool use_low = reg_cut > 0.0 and n_act > 0 and (d_rows / d_act) <= reg_cut;
            const double t0_e = use_low ? t0_low : t0;
            const double tau_e = use_low ? tau_low : tau;

            double comp = tau_e * d_act + tx1 * static_cast<double>(kx1) + tx2 * static_cast<double>(kx2);
            if (flat_c != 0.0 and flat_v != 0)
                comp += flat_c * static_cast<double>(flat_v);
            if (comp_r != 0.0 and d_rows > 0.0)
                comp += comp_r * d_rows;
            if (span_c > 0.0 and d_hot > 0.0 and d_rows > 0.0) {
                const double h_cap = d_hot < span_cap ? d_hot : span_cap;
                const double strag = span_c * h_cap * (d_hot / d_rows);
                if (strag > comp)
                    comp = strag;
            }
            const double dup_in = d_rin > d_uin ? (d_rin - d_uin) : 0.0;
            const double c_rows = use_mean_comm ? mean_rows : d_rows;
            double comm = gam * c_rows + psi * d_uin + dup * dup_in;
            if (imb_c != 0.0 and excess > 0.0)
                comm += imb_c * excess;

            const double hi = comp >= comm ? comp : comm;
            const double lo = comp >= comm ? comm : comp;
            double c = hi + c_cont * lo;
            if (hot_c > 0.0 and d_hot > 0.0)
                c += hot_c * d_hot;
            const double total_j = t0_e + c;
            if (total_j > worst)
                worst = total_j;
        }
        totals[v] = worst;
        if (worst < best_us) {
            best_us = worst;
            best_idx = v;
        }
        if (default_block_m > 0 and bm == default_block_m and worst < ref_us) {
            ref_us = worst;
            ref_idx = v;
        }
        if (worst < min1) {
            min2 = min1;
            min1 = worst;
        } else if (worst < min2) {
            min2 = worst;
        }
    }

    const bool default_excluded =
        narrow_only and default_idx >= 0 and default_idx < num_variants and
        meta[static_cast<size_t>(default_idx) * kMetaStride + 2] > 32;
    if (has_switch_guard and default_idx >= 0 and default_idx < num_variants and not default_excluded) {
        int order_stack[64];
        std::vector<int> order_heap;
        int* order = order_stack;
        if (num_variants > 64) {
            order_heap.resize(static_cast<size_t>(num_variants));
            order = order_heap.data();
        }
        for (int v = 0; v < num_variants; ++v)
            order[v] = v;
        std::stable_sort(order, order + num_variants,
                         [totals](int a, int b) { return totals[a] < totals[b]; });
        const double dcost = totals[default_idx];
        for (int k = 0; k < num_variants; ++k) {
            const int v = order[k];
            if (narrow_only and meta[static_cast<size_t>(v) * kMetaStride + 2] > 32)
                continue;
            if (v == default_idx) {
                best_idx = v;
                best_us = totals[v];
                break;
            }
            const double mg = params[static_cast<size_t>(v) * kCoeffStride + 17];
            if (mg <= 0.0 or totals[v] <= dcost * (1.0 - mg)) {
                best_idx = v;
                best_us = totals[v];
                break;
            }
        }
    }

    if (default_block_m > 0 and ref_idx >= 0
            and static_cast<int>(meta[static_cast<size_t>(best_idx) * kMetaStride + 2]) != default_block_m
            and ref_us > 0.0) {
        double mg = min_gain;
        if (mg < 0.0) {
            mg = params[static_cast<size_t>(best_idx) * kCoeffStride + 18]
                 + params[static_cast<size_t>(ref_idx) * kCoeffStride + 18];
            if (mg <= 0.0)
                mg = 0.03;
        }
        if (not (best_us <= ref_us * (1.0 - mg))) {
            best_idx = ref_idx;
            best_us = ref_us;
        }
    }

    const double margin = (num_variants > 1)
        ? (best_us > 0.0 ? (min2 - best_us) / best_us : std::numeric_limits<double>::infinity())
        : std::numeric_limits<double>::infinity();
    return std::make_tuple(best_idx, best_us, margin);
}
