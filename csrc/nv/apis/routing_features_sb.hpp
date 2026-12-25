#pragma once

namespace deep_gemm::routing_features {

// ---------------------------------------------------------------------------
// Scheme B selector (per-expert dense curves + three-segment GPU timeline).
// Bit-identical to weave_moe/mega/sbtable.py::_select_sb_vec_py (zero std::pow).
// ---------------------------------------------------------------------------
struct SbScan {
    double tsum;
    double nblk;
    double kg;
};

static SbScan sb_scan_curve(const int64_t* hist, int epr, int cid, double rho,
                            int m_max, const double* curve_buf, const int32_t* curve_meta,
                            double num_sms) {
    SbScan out{0.0, 1.0, 0.0};
    if (cid < 0) return out;
    const int off = cid * 2 * (m_max + 1);
    const int bm = curve_meta[cid * 4];
    const int bn = curve_meta[cid * 4 + 1];
    const int n_cols = curve_meta[cid * 4 + 2];
    const int nblk = std::max(1, static_cast<int>(std::ceil(static_cast<double>(n_cols) / bn)));
    const double* base = curve_buf + off;
    const double* extra = curve_buf + off + (m_max + 1);
    double kg = 0.0;
    double tsum = 0.0;
    for (int e = 0; e < epr; ++e) {
        const int64_t m = hist[e];
        if (m <= 0) continue;
        const int mm = static_cast<int>(std::min<int64_t>(m, m_max));
        kg += static_cast<double>((m + bm - 1) / bm);
        tsum += base[mm] + rho * extra[mm];
    }
    if (kg <= 0.0) return out;
    const double j = kg * static_cast<double>(nblk);
    const double q = num_sms * std::ceil(j / num_sms) / j;
    out.tsum = tsum;
    out.nblk = q;
    out.kg = kg;
    return out;
}

// =============================================================================
// Measured-table selector: raw kernel timings, no fitted coefficient anywhere.
// Must stay bit-for-bit identical to weave_moe/mega/measured.py::select /
// ::no_sample, including the FP operation order (the Python parity contract
// checks it).  Missing timings are NaN in the packed table, None in Python.
// =============================================================================
static constexpr int kMtFeatLen = 7;
static constexpr int kMtPolicyLen = 10;
// policy slots, in measured.DEFAULT_POLICY insertion order
static constexpr int kMtK = 0, kMtDmax = 1, kMtSScale = 2, kMtHScale = 3,
                     kMtIScale = 4, kMtRScale = 5, kMtBw = 6, kMtSwitch = 7,
                     kMtRegret = 8, kMtSNear = 9;

// The 7-number routing summary of one (possibly scaled) all-reduced vector.
// ``scale`` rescales every lane with the same int(v*scale+0.5) rounding Python uses.
static inline void measured_summary(const int32_t* p32, const int64_t* p64,
                                    int num_experts, int world, double scale,
                                    double* f) {
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale) return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };
    const int epr = num_experts / world;
    int64_t rows = 0, hot = 0, nact = 0, rin = 0, uin = 0;
    int64_t recv[64];
    int64_t* recv_p = recv;
    std::vector<int64_t> recv_heap;
    if (world > 64) {
        recv_heap.resize(static_cast<size_t>(world), 0);
        recv_p = recv_heap.data();
    }
    for (int j = 0; j < world; ++j) recv_p[j] = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int64_t m = at_idx(e);
        rows += m;
        if (m > hot) hot = m;
        if (m > 0) ++nact;
        recv_p[e / epr] += m;
    }
    for (int j = 0; j < world; ++j) {
        rin += at_idx(num_experts + j);
        uin += at_idx(num_experts + world + j);
    }
    const double mean = static_cast<double>(rows) / static_cast<double>(world);
    int64_t rmax = recv_p[0], rmin = recv_p[0];
    for (int j = 1; j < world; ++j) {
        if (recv_p[j] > rmax) rmax = recv_p[j];
        if (recv_p[j] < rmin) rmin = recv_p[j];
    }
    f[0] = static_cast<double>(rows);
    f[1] = rows > 0 ? static_cast<double>(hot) / static_cast<double>(rows) : 0.0;
    f[2] = static_cast<double>(nact) / static_cast<double>(world * epr);
    f[3] = mean > 0 ? static_cast<double>(rmax) / mean : 1.0;
    f[4] = mean > 0 ? static_cast<double>(rmin) / mean : 1.0;
    f[5] = rows > 0 ? static_cast<double>(rin) / static_cast<double>(rows) : 0.0;
    f[6] = rin > 0 ? static_cast<double>(uin) / static_cast<double>(rin) : 0.0;
}

// CPython's sum() over floats is Neumaier-compensated, not a left-to-right add.  The
// no-sample means use sum(), so reproducing them bit-for-bit needs the same compensation
// (a naive add differs in the last bits on ~30% of random inputs).  The distance-weighted
// accumulator uses `+=` in Python and stays a plain add.
struct MtCompSum {
    double hi = 0.0, lo = 0.0;
    inline void add(double x) {
        const double t = hi + x;
        if (std::fabs(hi) >= std::fabs(x)) lo += (hi - t) + x;
        else lo += (x - t) + hi;
        hi = t;
    }
    inline double total() const { return hi + lo; }
};

static inline double mt_distance(const double* f, double s_q, const int32_t* s_buf,
                                 const double* pf, int i, const double* pol) {
    const double ds = std::log2(std::max(1.0, s_q) /
                                std::max(1.0, static_cast<double>(s_buf[i]))) / pol[kMtSScale];
    const double dh = (f[1] - pf[i * kMtFeatLen + 1]) / pol[kMtHScale];
    const double di = ((f[3] - f[4]) -
                       (pf[i * kMtFeatLen + 3] - pf[i * kMtFeatLen + 4])) / pol[kMtIScale];
    const double dr = (f[5] - pf[i * kMtFeatLen + 5]) / pol[kMtRScale];
    return std::sqrt(ds * ds + dh * dh + di * di + dr * dr);
}

// Distance-weighted pick (measured.select).  Returns (idx, us); idx -1 = DEFAULT.
static std::tuple<int, double> select_measured_core(
        const double* f, double tokens,
        const int32_t* s_buf, const double* pf, const double* us_buf,
        const double* pol, int num_points, int num_variants, int prev_idx) {
    if (f[0] <= 0.0) return {-1, 0.0};
    int order_stack[256];
    std::vector<int> order_heap;
    int* order = order_stack;
    if (num_points > 256) {
        order_heap.resize(static_cast<size_t>(num_points));
        order = order_heap.data();
    }
    double dist_stack[256];
    std::vector<double> dist_heap;
    double* dist = dist_stack;
    if (num_points > 256) {
        dist_heap.resize(static_cast<size_t>(num_points));
        dist = dist_heap.data();
    }
    for (int i = 0; i < num_points; ++i) {
        dist[i] = mt_distance(f, tokens, s_buf, pf, i, pol);
        order[i] = i;
    }
    std::stable_sort(order, order + num_points,
                     [dist](int a, int b) { return dist[a] < dist[b]; });
    if (dist[order[0]] > pol[kMtDmax]) return {-1, 0.0};

    const double* nearest = us_buf + static_cast<size_t>(order[0]) * num_variants;
    const int k = std::min(static_cast<int>(pol[kMtK]), num_points);
    const double bw = pol[kMtBw];
    double acc_stack[256 * 2];
    std::vector<double> acc_heap;
    double* acc = acc_stack;
    if (num_variants > 256) {
        acc_heap.resize(static_cast<size_t>(num_variants) * 2, 0.0);
        acc = acc_heap.data();
    }
    for (int v = 0; v < num_variants; ++v) { acc[2 * v] = 0.0; acc[2 * v + 1] = 0.0; }
    for (int n = 0; n < k; ++n) {
        const int i = order[n];
        const double d = dist[i];
        const double w = std::exp(-(d / bw) * (d / bw));
        const double* row = us_buf + static_cast<size_t>(i) * num_variants;
        for (int v = 0; v < num_variants; ++v) {
            const double u = row[v];
            if (not std::isnan(u) and not std::isnan(nearest[v])) {
                acc[2 * v] += w * u;
                acc[2 * v + 1] += w;
            }
        }
    }
    int best = -1;
    double best_us = 0.0;
    for (int v = 0; v < num_variants; ++v) {
        if (acc[2 * v + 1] <= 0.0) continue;
        const double s = acc[2 * v] / acc[2 * v + 1];
        if (best < 0 or s < best_us) { best = v; best_us = s; }
    }
    if (best < 0) return {-1, 0.0};
    if (prev_idx >= 0 and prev_idx != best and prev_idx < num_variants
            and acc[2 * prev_idx + 1] > 0.0) {
        const double pv = acc[2 * prev_idx] / acc[2 * prev_idx + 1];
        if (best_us >= pv * (1.0 - pol[kMtSwitch])) return {prev_idx, pv};
    }
    return {best, best_us};
}

// No-sample pick (measured.no_sample): nearest level, average-fastest with a
// minimax-relative-regret guard.  Returns (idx, us); idx -1 = DEFAULT.
static std::tuple<int, double> select_measured_no_sample_core(
        double tokens, const int32_t* s_buf, const double* us_buf,
        const int32_t* rt_buf, const double* pol,
        int num_points, int num_variants, int prev_idx) {
    // argmin over the distinct token levels of (|log2(tokens/S)|, S).  Scanning every point
    // rather than deduplicating adjacent ones: MeasuredTable keeps the document's point
    // order, which is not required to be sorted, and duplicates share the same key anyway.
    int lv = s_buf[0];
    double lv_key = std::fabs(std::log2(tokens / static_cast<double>(s_buf[0])));
    for (int i = 1; i < num_points; ++i) {
        const double key = std::fabs(std::log2(tokens / static_cast<double>(s_buf[i])));
        if (key < lv_key or (key == lv_key and s_buf[i] < lv)) { lv = s_buf[i]; lv_key = key; }
    }
    if (lv_key > pol[kMtSNear]) return {-1, 0.0};
    int idx_stack[256];
    std::vector<int> idx_heap;
    int* idxs = idx_stack;
    int npts = 0;
    for (int i = 0; i < num_points; ++i) if (s_buf[i] == lv) ++npts;
    if (npts > 256) {
        idx_heap.resize(static_cast<size_t>(npts));
        idxs = idx_heap.data();
    }
    npts = 0;
    for (int i = 0; i < num_points; ++i) if (s_buf[i] == lv) idxs[npts++] = i;
    if (npts == 0) return {-1, 0.0};

    double mean_stack[256];
    std::vector<double> mean_heap;
    double* mean = mean_stack;
    char have_stack[256];
    std::vector<char> have_heap;
    char* have = have_stack;
    if (num_variants > 256) {
        mean_heap.resize(static_cast<size_t>(num_variants), 0.0);
        mean = mean_heap.data();
        have_heap.resize(static_cast<size_t>(num_variants), 0);
        have = have_heap.data();
    }
    int n_mean = 0;
    for (int v = 0; v < num_variants; ++v) {
        MtCompSum s;
        int n = 0;
        for (int j = 0; j < npts; ++j) {
            const double u = us_buf[static_cast<size_t>(idxs[j]) * num_variants + v];
            if (not std::isnan(u)) { s.add(u); ++n; }
        }
        have[v] = (n > 0 and n * 2 >= npts);
        mean[v] = have[v] ? s.total() / static_cast<double>(n) : 0.0;
        if (have[v]) ++n_mean;
    }
    if (n_mean == 0) return {-1, 0.0};
    int avg_best = -1;
    for (int v = 0; v < num_variants; ++v) {
        if (not have[v]) continue;
        if (avg_best < 0 or mean[v] < mean[avg_best]) avg_best = v;
    }
    double regret_stack[256];
    std::vector<double> regret_heap;
    double* regret = regret_stack;
    if (num_variants > 256) {
        regret_heap.resize(static_cast<size_t>(num_variants), 0.0);
        regret = regret_heap.data();
    }
    for (int v = 0; v < num_variants; ++v) regret[v] = 0.0;
    // Routing classes in ascending id order; ids are assigned at pack time in the
    // sorted order of the Python rt strings, so this visits the same classes in the
    // same sequence as `for rt in sorted({p[1] for p in pts})`.
    int rt_seen[256];
    int n_rt = 0;
    for (int j = 0; j < npts; ++j) {
        const int r = rt_buf[idxs[j]];
        bool found = false;
        for (int t = 0; t < n_rt; ++t) if (rt_seen[t] == r) { found = true; break; }
        if (not found) {
            DG_HOST_ASSERT(n_rt < 256);
            rt_seen[n_rt++] = r;
        }
    }
    std::sort(rt_seen, rt_seen + n_rt);
    for (int t = 0; t < n_rt; ++t) {
        const int r = rt_seen[t];
        double b = 0.0;
        bool have_b = false;
        for (int v = 0; v < num_variants; ++v) {
            if (not have[v]) continue;
            MtCompSum s;
            int n = 0;
            for (int j = 0; j < npts; ++j) {
                if (rt_buf[idxs[j]] != r) continue;
                const double u = us_buf[static_cast<size_t>(idxs[j]) * num_variants + v];
                if (not std::isnan(u)) { s.add(u); ++n; }
            }
            if (n == 0) continue;
            const double a = s.total() / static_cast<double>(n);
            if (not have_b or a < b) { b = a; have_b = true; }
        }
        if (not have_b or b <= 0.0) continue;
        for (int v = 0; v < num_variants; ++v) {
            if (not have[v]) continue;
            MtCompSum s;
            int n = 0;
            for (int j = 0; j < npts; ++j) {
                if (rt_buf[idxs[j]] != r) continue;
                const double u = us_buf[static_cast<size_t>(idxs[j]) * num_variants + v];
                if (not std::isnan(u)) { s.add(u); ++n; }
            }
            if (n == 0) continue;
            const double a = s.total() / static_cast<double>(n);
            const double g = a / b - 1.0;
            if (g > regret[v]) regret[v] = g;
        }
    }
    int pick = avg_best;
    if (regret[avg_best] > pol[kMtRegret]) {
        pick = -1;
        for (int v = 0; v < num_variants; ++v) {
            if (not have[v]) continue;
            if (pick < 0 or regret[v] < regret[pick]
                    or (regret[v] == regret[pick] and mean[v] < mean[pick])) pick = v;
        }
    }
    if (prev_idx >= 0 and prev_idx != pick and prev_idx < num_variants and have[prev_idx]) {
        if (mean[pick] >= mean[prev_idx] * (1.0 - pol[kMtSwitch]))
            return {prev_idx, mean[prev_idx]};
    }
    return {pick, mean[pick]};
}

static std::tuple<int, double> select_measured_from_vec(
        const torch::Tensor& cpu_vec, int num_experts, int world, double tokens,
        const py::buffer& s_buf, const py::buffer& f_buf, const py::buffer& us_buf,
        const py::buffer& pol_buf, int num_points, int num_variants,
        int prev_idx, double scale) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    DG_HOST_ASSERT(cpu_vec.numel() >= num_experts + 2 * world);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const py::buffer_info si = s_buf.request();
    const py::buffer_info fi = f_buf.request();
    const py::buffer_info ui = us_buf.request();
    const py::buffer_info pi = pol_buf.request();
    DG_HOST_ASSERT(si.ndim == 1 and si.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(fi.ndim == 1 and fi.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(ui.ndim == 1 and ui.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pi.ndim == 1 and pi.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(si.size >= num_points);
    DG_HOST_ASSERT(fi.size >= static_cast<py::ssize_t>(num_points) * kMtFeatLen);
    DG_HOST_ASSERT(ui.size >= static_cast<py::ssize_t>(num_points) * num_variants);
    DG_HOST_ASSERT(pi.size >= kMtPolicyLen);
    double f[kMtFeatLen];
    measured_summary(is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr,
                     is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr,
                     num_experts, world, scale, f);
    return select_measured_core(f, tokens,
                                static_cast<const int32_t*>(si.ptr),
                                static_cast<const double*>(fi.ptr),
                                static_cast<const double*>(ui.ptr),
                                static_cast<const double*>(pi.ptr),
                                num_points, num_variants, prev_idx);
}

static std::tuple<int, double> select_measured_no_sample(
        double tokens, const py::buffer& s_buf, const py::buffer& us_buf,
        const py::buffer& rt_buf, const py::buffer& pol_buf,
        int num_points, int num_variants, int prev_idx) {
    const py::buffer_info si = s_buf.request();
    const py::buffer_info ui = us_buf.request();
    const py::buffer_info ri = rt_buf.request();
    const py::buffer_info pi = pol_buf.request();
    DG_HOST_ASSERT(si.ndim == 1 and si.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ui.ndim == 1 and ui.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(ri.ndim == 1 and ri.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(pi.ndim == 1 and pi.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(si.size >= num_points and ri.size >= num_points);
    DG_HOST_ASSERT(ui.size >= static_cast<py::ssize_t>(num_points) * num_variants);
    DG_HOST_ASSERT(pi.size >= kMtPolicyLen);
    return select_measured_no_sample_core(tokens,
                                          static_cast<const int32_t*>(si.ptr),
                                          static_cast<const double*>(ui.ptr),
                                          static_cast<const int32_t*>(ri.ptr),
                                          static_cast<const double*>(pi.ptr),
                                          num_points, num_variants, prev_idx);
}

}  // namespace deep_gemm::routing_features
