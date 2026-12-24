#pragma once

namespace deep_gemm::routing_features {

static std::tuple<int, double, double> select_hwmodel_from_rows(
        const std::vector<std::vector<int64_t>>& rows,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        const py::buffer& adtab_buf,
        const std::vector<int>& bms,
        int num_variants,
        int n_bm,
        int default_idx,
        int default_block_m,
        double guard_residual,
        const std::optional<std::vector<int64_t>>& hists_opt = std::nullopt,
        int hist_epr = 0) {
    DG_HOST_ASSERT(not rows.empty());
    DG_HOST_ASSERT(static_cast<int>(bms.size()) == n_bm);
    const int world = static_cast<int>(rows.size());
    const int row_stride = static_cast<int>(rows[0].size());
    DG_HOST_ASSERT(row_stride == 18 + n_bm);
    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    const py::buffer_info ainfo = adtab_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ainfo.ndim == 1 and ainfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kHwCoeffStride);
    DG_HOST_ASSERT(minfo.size >= kHwMetaHeader
                   + static_cast<py::ssize_t>(num_variants) * kHwMetaStride);
    const int32_t* meta = static_cast<const int32_t*>(minfo.ptr);
    DG_HOST_ASSERT(meta[0] == kHwMetaMagic);
    const int table_world = meta[1];
    DG_HOST_ASSERT(table_world > 0);
    DG_HOST_ASSERT(world == table_world);
    DG_HOST_ASSERT(meta[3] == n_bm);
    weave_assert_hw_adtab_rows(meta, num_variants, static_cast<int64_t>(ainfo.size));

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
    // A per-expert-curve candidate needs the expert histogram, which the reduced rows
    // do not carry.  Refuse an exact replay without it instead of scoring a different
    // (hist-free) curve, which silently changed the selected arm.
    const bool needs_hist = hwmodel_needs_per_expert_hist(meta, num_variants);
    if (needs_hist) {
        // The per-expert curve is indexed by experts-per-rank (params_buf[20]).  A
        // wrong hist_epr (0 disables the curve; expected-1 shifts every lane) silently
        // drifts the pick, so require the exact packed epr and len == world * epr.
        const int expected_epr = static_cast<int>(static_cast<const double*>(pinfo.ptr)[20]);
        DG_HOST_ASSERT(hists_opt.has_value() and hist_epr == expected_epr
                       and "select_hwmodel_from_rows: a per-expert-curve candidate requires "
                           "hists with hist_epr == params_buf[20] for an exact replay");
        DG_HOST_ASSERT(static_cast<int>(hists_opt->size()) == world * expected_epr);
    }
    return select_hwmodel_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        static_cast<const double*>(ainfo.ptr),
        bms.data(),
        num_variants, default_idx, default_block_m, guard_residual,
        hists_opt.has_value() ? hists_opt->data() : nullptr, hist_epr);
}
static std::tuple<int, double, double> select_hwmodel_from_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const std::vector<int>& bms,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        const py::buffer& adtab_buf,
        int num_variants,
        int default_idx,
        int default_block_m,
        double guard_residual,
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
    const py::buffer_info ainfo = adtab_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ainfo.ndim == 1 and ainfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(pinfo.size >= static_cast<py::ssize_t>(num_variants) * kHwCoeffStride);
    DG_HOST_ASSERT(minfo.size >= kHwMetaHeader
                   + static_cast<py::ssize_t>(num_variants) * kHwMetaStride);
    weave_assert_hw_adtab_vec(minfo, num_variants, static_cast<int64_t>(ainfo.size));

    const int epr = num_experts / world;
    const int row_stride = 8 + n_bm;
    int64_t flat_stack[64 * 24];
    std::vector<int64_t> flat_heap;
    int64_t* flat = flat_stack;
    if (world > 64 or row_stride > 24) {
        flat_heap.resize(static_cast<size_t>(world) * static_cast<size_t>(row_stride));
        flat = flat_heap.data();
    }
    int64_t hist_stack[1024];
    std::vector<int64_t> hist_heap;
    int64_t* hists = hist_stack;
    if (num_experts > 1024) {
        hist_heap.resize(static_cast<size_t>(num_experts));
        hists = hist_heap.data();
    }
    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale) return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };
    for (int j = 0; j < world; ++j) {
        int64_t* out = flat + static_cast<size_t>(j) * static_cast<size_t>(row_stride);
        for (int b = 0; b < n_bm; ++b) out[2 + b] = 0;
        int64_t experts = 0, total_rows = 0, hot_rows = 0;
        PlanAccum plan;
        const int base = j * epr;
        for (int e = 0; e < epr; ++e) {
            const int64_t m = at_idx(base + e);
            hists[base + e] = m;
            if (m > 0) {
                ++experts;
                total_rows += m;
                if (m > hot_rows) hot_rows = m;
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
    return select_hwmodel_compact_core(
        flat, world, row_stride, n_bm,
        static_cast<const double*>(pinfo.ptr),
        static_cast<const int32_t*>(minfo.ptr),
        static_cast<const double*>(ainfo.ptr),
        bms.data(),
        num_variants, default_idx, default_block_m, guard_residual,
        hists, epr);
}

static std::tuple<int, double, double> select_sbmodel_from_vec(
        const torch::Tensor& cpu_vec,
        int num_experts,
        int world,
        const py::buffer& params_buf,
        const py::buffer& meta_buf,
        const py::buffer& curve_buf,
        const py::buffer& curve_meta,
        const py::buffer& gparams_buf,
        const py::buffer& gints_buf,
        int default_idx,
        double guard_residual,
        double knob_guard,
        double scale = 1.0) {
    DG_HOST_ASSERT(cpu_vec.dim() == 1 and cpu_vec.is_cpu() and cpu_vec.is_contiguous());
    DG_HOST_ASSERT(num_experts > 0 and world > 0 and (num_experts % world == 0));
    const int vec_len = num_experts + 2 * world;
    DG_HOST_ASSERT(cpu_vec.numel() >= vec_len);
    const bool is_i32 = cpu_vec.scalar_type() == torch::kInt32;
    const bool is_i64 = cpu_vec.scalar_type() == torch::kInt64;
    DG_HOST_ASSERT(is_i32 or is_i64);
    const py::buffer_info pinfo = params_buf.request();
    const py::buffer_info minfo = meta_buf.request();
    const py::buffer_info cinfo = curve_buf.request();
    const py::buffer_info cminfo = curve_meta.request();
    const py::buffer_info ginfo = gparams_buf.request();
    const py::buffer_info giinfo = gints_buf.request();
    DG_HOST_ASSERT(pinfo.ndim == 1 and pinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(minfo.ndim == 1 and minfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(cinfo.ndim == 1 and cinfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(cminfo.ndim == 1 and cminfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    DG_HOST_ASSERT(ginfo.ndim == 1 and ginfo.itemsize == static_cast<py::ssize_t>(sizeof(double)));
    DG_HOST_ASSERT(giinfo.ndim == 1 and giinfo.itemsize == static_cast<py::ssize_t>(sizeof(int32_t)));
    const double* p = static_cast<const double*>(pinfo.ptr);
    const int32_t* meta = static_cast<const int32_t*>(minfo.ptr);
    const double* cb = static_cast<const double*>(cinfo.ptr);
    const int32_t* cm = static_cast<const int32_t*>(cminfo.ptr);
    const double* gp = static_cast<const double*>(ginfo.ptr);
    const int32_t* gi = static_cast<const int32_t*>(giinfo.ptr);
    const int num_variants = gi[0];
    const int m_max = gi[2];
    const double c_cont = gp[0], alpha = gp[1], s_sm = gp[2], t0 = gp[3];
    const double gemm_scale = gp[4], hbm_mult = gp[5], taskq_gain = gp[6];
    const double rho0 = gp[9], kappa = gp[10], c_l2 = gp[11], w_act = gp[12], num_sms = gp[13];
    const double hb_a = gp[14], hb_o = gp[15], c_str = gp[16];

    const int32_t* p32 = is_i32 ? cpu_vec.data_ptr<int32_t>() : nullptr;
    const int64_t* p64 = is_i64 ? cpu_vec.data_ptr<int64_t>() : nullptr;
    const bool do_scale = (scale != 1.0);
    auto at_idx = [p32, p64, do_scale, scale](int i) -> int64_t {
        const int64_t raw = p32 != nullptr ? static_cast<int64_t>(p32[i]) : p64[i];
        if (not do_scale) return raw;
        return static_cast<int64_t>(static_cast<double>(raw) * scale + 0.5);
    };
    const int epr = num_experts / world;
    const int SB_COEFF_STRIDE = 24;
    const int SB_META_STRIDE = 6;
    std::vector<double> preds(static_cast<size_t>(num_variants), 0.0);
    for (int v = 0; v < num_variants; ++v) {
        const double* pv = p + static_cast<size_t>(v) * SB_COEFF_STRIDE;
        const int32_t* mv = meta + static_cast<size_t>(v) * SB_META_STRIDE;
        const int c1 = static_cast<int>(pv[0]);
        const int c2 = static_cast<int>(pv[1]);
        const double bm2 = pv[3];
        const int flags = mv[2];
        const bool dedup = mv[4] != 0;
        const bool fused = (flags & 4) != 0;
        const bool owner_comm = (flags & 8) != 0;
        const bool hbm = (flags & 16) != 0;
        const bool taskq = (flags & 32) != 0;
        const double phi = std::max(0.2, std::min(1.0, 1.0 - s_sm * pv[14]));
        const double b_in = std::max(1.0, pv[10]);
        const double b_out = std::max(1.0, pv[11]);
        const double b_head = std::max(1.0, pv[12]);
        const double vhead = pv[13];
        const double cold2 = pv[15];
        double worst = 0.0;
        for (int j = 0; j < world; ++j) {
            std::vector<int64_t> hist(static_cast<size_t>(epr));
            int n_act = 0, hot = 0;
            for (int e = 0; e < epr; ++e) {
                const int64_t m = at_idx(j * epr + e);
                hist[static_cast<size_t>(e)] = m;
                if (m > 0) {
                    ++n_act;
                    if (m > hot) hot = static_cast<int>(m);
                }
            }
            const double rho = rho0 * (w_act * n_act) /
                               std::max(1e-9, w_act * n_act + kappa * c_l2);
            SbScan s1 = sb_scan_curve(hist.data(), epr, c1, rho, m_max, cb, cm, num_sms);
            double tg = s1.tsum * (1.0 + alpha * (s1.nblk - 1.0));
            if (c2 >= 0 and not fused) {
                SbScan s2 = sb_scan_curve(hist.data(), epr, c2, rho, m_max, cb, cm, num_sms);
                tg += s2.tsum * (1.0 + alpha * (s2.nblk - 1.0));
            }
            tg *= gemm_scale;
            if (taskq and taskq_gain != 0.0)
                tg = std::max(0.8 * tg, tg - taskq_gain * static_cast<double>(n_act));
            const double d_in = static_cast<double>(at_idx(num_experts + j));
            const double u_in = static_cast<double>(at_idx(num_experts + world + j));
            const double m_out = dedup ? u_in : d_in;
            const double m_first = vhead > 0.0 ? std::min(d_in, vhead) : 0.0;
            const double t_head = t0 + m_first * hb_a / b_head;
            const double t_pull = std::max(0.0, d_in - m_first) * hb_a / b_in;
            double t_scat = m_out * hb_o / b_out;
            if (hbm) t_scat *= hbm_mult;
            double comp, comm;
            if (owner_comm) {
                comp = tg * phi;
                comm = t_pull + t_scat;
            } else {
                comp = tg * phi + t_scat;
                comm = t_pull;
            }
            double mid = std::max(comp, comm) + c_cont * std::min(comp, comm);
            if (static_cast<double>(hot) > bm2) mid += c_str * cold2;
            const double total = t_head + mid;
            if (total > worst) worst = total;
        }
        preds[static_cast<size_t>(v)] = worst;
    }
    int best = -1, best_base = -1;
    double best_us = std::numeric_limits<double>::infinity();
    double best_base_us = std::numeric_limits<double>::infinity();
    for (int v = 0; v < num_variants; ++v) {
        const double u = preds[static_cast<size_t>(v)];
        if (u < best_us) { best = v; best_us = u; }
        if ((meta[static_cast<size_t>(v) * SB_META_STRIDE + 2] & 1) != 0 and u < best_base_us) {
            best_base = v;
            best_base_us = u;
        }
    }
    int idx = best;
    double us = best_us;
    if (best_base >= 0 and idx != best_base and best_base_us > 0.0 and
        (best_base_us - us) / best_base_us < knob_guard) {
        idx = best_base;
        us = best_base_us;
    }
    if (default_idx >= 0 and idx != default_idx and guard_residual > 0.0) {
        const double d_us = preds[static_cast<size_t>(default_idx)];
        if (us > d_us * (1.0 - guard_residual)) {
            idx = default_idx;
            us = d_us;
        }
    }
    return std::make_tuple(idx, us, 0.0);
}

// Lightweight side-stream CUDA runtime helpers for BatchedFeaturePipeline:
// issue raw cudaEventRecord / cudaStreamWaitEvent / cudaMemcpyAsync without
// per-flush PyTorch Tensor.copy_() / StreamContext dispatch overhead.
static void routing_prepare_side_flush(const torch::Tensor& dst_gpu,
                                       const torch::Tensor& src_gpu,
                                       int64_t side_stream_ptr,
                                       int64_t extract_event_ptr) {
    DG_HOST_ASSERT(dst_gpu.is_cuda() and src_gpu.is_cuda());
    DG_HOST_ASSERT(dst_gpu.is_contiguous() and src_gpu.is_contiguous());
    DG_HOST_ASSERT(dst_gpu.scalar_type() == torch::kInt32 and src_gpu.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(dst_gpu.numel() == src_gpu.numel());
    DG_HOST_ASSERT(side_stream_ptr != 0 and extract_event_ptr != 0);
    const cudaStream_t main_s = at::cuda::getCurrentCUDAStream().stream();
    const cudaStream_t side_s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(side_stream_ptr));
    const cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(extract_event_ptr));
    DG_CUDA_RUNTIME_CHECK(cudaEventRecord(ev, main_s));
    DG_CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(side_s, ev, 0));
    const size_t nbytes = static_cast<size_t>(dst_gpu.numel()) * sizeof(int32_t);
    if (nbytes > 0) {
        DG_CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
            dst_gpu.data_ptr(), src_gpu.data_ptr(), nbytes, cudaMemcpyDeviceToDevice, side_s));
    }
}

static void routing_finish_side_flush(const torch::Tensor& dst_cpu,
                                      const torch::Tensor& src_gpu,
                                      int64_t side_stream_ptr,
                                      int64_t done_event_ptr) {
    DG_HOST_ASSERT(dst_cpu.is_cpu() and dst_cpu.is_pinned() and src_gpu.is_cuda());
    DG_HOST_ASSERT(dst_cpu.is_contiguous() and src_gpu.is_contiguous());
    DG_HOST_ASSERT(dst_cpu.scalar_type() == torch::kInt32 and src_gpu.scalar_type() == torch::kInt32);
    DG_HOST_ASSERT(dst_cpu.numel() == src_gpu.numel());
    DG_HOST_ASSERT(side_stream_ptr != 0 and done_event_ptr != 0);
    const cudaStream_t side_s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(side_stream_ptr));
    const cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(done_event_ptr));
    const size_t nbytes = static_cast<size_t>(dst_cpu.numel()) * sizeof(int32_t);
    if (nbytes > 0) {
        DG_CUDA_RUNTIME_CHECK(cudaMemcpyAsync(
            dst_cpu.data_ptr(), src_gpu.data_ptr(), nbytes, cudaMemcpyDeviceToHost, side_s));
    }
    DG_CUDA_RUNTIME_CHECK(cudaEventRecord(ev, side_s));
}

// Non-blocking side-stream barrier on the caller's current stream.
// Returns true ONLY if cudaEventQuery succeeded (host-visible completion);
// otherwise enqueues cudaStreamWaitEvent on the current stream and returns false.
static bool routing_wait_side_event(int64_t event_ptr) {
    DG_HOST_ASSERT(event_ptr != 0);
    const cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(event_ptr));
    const cudaError_t q = cudaEventQuery(ev);
    if (q == cudaSuccess)
        return true;
    if (q != cudaErrorNotReady)
        DG_CUDA_RUNTIME_CHECK(q);
    DG_CUDA_RUNTIME_CHECK(cudaStreamWaitEvent(at::cuda::getCurrentCUDAStream().stream(), ev, 0));
    return false;
}

}  // namespace deep_gemm::routing_features
