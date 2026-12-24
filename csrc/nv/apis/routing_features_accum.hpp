#pragma once

namespace deep_gemm::routing_features {

// ceil(m/bm) accumulated over every candidate tile height. This is the hot loop of the
// routing reduce: active_experts x n_bm integer divisions per rank, and a 64-bit divide
// costs about three times a 32-bit one. Rows per expert are bounded by S*K, so the
// numerator fits uint32 for any realistic batch; the wide path stays for the general case.
// Identical integer semantics either way, so the Python parity contract is unaffected.
struct BmLadder {
    uint32_t small[64];
    std::vector<uint32_t> large;
    uint32_t* p;
    int n;
    int64_t max_bm;
    explicit BmLadder(const std::vector<int>& bms)
        : n(static_cast<int>(bms.size())), max_bm(0) {
        p = small;
        if (n > 64) {
            large.resize(static_cast<size_t>(n));
            p = large.data();
        }
        for (int b = 0; b < n; ++b) {
            const int bm = bms[static_cast<size_t>(b)];
            p[b] = static_cast<uint32_t>(bm);
            if (bm > max_bm) max_bm = bm;
        }
    }
};

static inline void accum_k_tiles(int64_t* out, int64_t m, const BmLadder& ladder,
                                 const std::vector<int>& bms) {
    if (m + ladder.max_bm - 1 <= 0xFFFFFFFFLL) {
        const uint32_t m32 = static_cast<uint32_t>(m);
        for (int b = 0; b < ladder.n; ++b)
            out[b] += static_cast<int64_t>((m32 + ladder.p[b] - 1) / ladder.p[b]);
    } else {
        for (int b = 0; b < ladder.n; ++b) {
            const int64_t bm = static_cast<int64_t>(bms[static_cast<size_t>(b)]);
            out[b] += (m + bm - 1) / bm;
        }
    }
}

// The shared fragment owns the compact layout contract (kCoeffStride = 19;,
// kMetaStride = 5;) and the bit-exact selection arithmetic.

static std::tuple<int, double, double> select_variant_from_rows(
        const std::vector<std::vector<int64_t>>& rows,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        int num_variants,
        int n_bm,
        int default_idx,
        int default_block_m,
        double min_gain) {
    DG_HOST_ASSERT(not rows.empty());
    const int world = static_cast<int>(rows.size());
    const int row_stride = static_cast<int>(rows[0].size());
    DG_HOST_ASSERT(row_stride >= 5 + n_bm);

    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.strides[0] == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kCoeffStride);
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.strides[0] == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kMetaStride);

    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }
    for (int j = 0; j < world; ++j) {
        DG_HOST_ASSERT(static_cast<int>(rows[static_cast<size_t>(j)].size()) == row_stride);
        std::copy(rows[static_cast<size_t>(j)].begin(), rows[static_cast<size_t>(j)].end(),
                  flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride));
    }
    return select_variant_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        num_variants, default_idx, default_block_m, min_gain);
}

static std::tuple<int, double, double> select_variant_from_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const std::vector<int>& bms,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        int num_variants,
        int default_idx,
        int default_block_m,
        double min_gain,
        double scale = 1.0) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const int n_bm = static_cast<int>(bms.size());
    for (int bm : bms)
        DG_HOST_ASSERT(bm > 0);
    const BmLadder ladder(bms);

    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.strides[0] == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kCoeffStride);
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.strides[0] == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(minfo.size >= static_cast<py::ssize_t>(num_variants) * kMetaStride);

    const int epr = num_experts / world;
    const int row_stride = 8 + n_bm;
    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }

    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale)
            return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };

    for (int j = 0; j < world; ++j) {
        int64_t* out = flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
        for (int b = 0; b < n_bm; ++b)
            out[2 + b] = 0;
        int64_t experts = 0;
        int64_t total_rows = 0;
        int64_t hot_rows = 0;
        PlanAccum plan;
        const int base = j * epr;
        for (int e = 0; e < epr; ++e) {
            const int64_t m = at_idx(base + e);
            if (m > 0) {
                ++experts;
                total_rows += m;
                if (m > hot_rows)
                    hot_rows = m;
                accum_k_tiles(out + 2, m, ladder, bms);
                plan.add(m);
            }
        }
        const int64_t denom = std::max<int64_t>(1, experts * hot_rows);
        out[0] = experts;
        out[1] = total_rows;
        out[2 + n_bm] = at_idx(num_experts + j);
        out[3 + n_bm] = at_idx(num_experts + world + j);
        out[4 + n_bm] = hot_rows;
        out[5 + n_bm] = (total_rows * total_rows) / denom;
        out[6 + n_bm] = plan.pad();
        out[7 + n_bm] = plan.tiles();
    }

    return select_variant_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        num_variants, default_idx, default_block_m, min_gain);
}

}  // namespace deep_gemm::routing_features
