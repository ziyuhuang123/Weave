#pragma once

namespace deep_gemm::gemm {

static void fp8_fp4_gemm_nt(const std::pair<torch::Tensor, torch::Tensor>& a,
                            const std::pair<torch::Tensor, torch::Tensor>& b,
                            const torch::Tensor& d,
                            const std::optional<torch::Tensor>& c,
                            std::optional<std::tuple<int, int, int>> recipe,
                            std::optional<std::tuple<int, int>> recipe_a,
                            std::optional<std::tuple<int, int>> recipe_b,
                            const std::string& compiled_dims,
                            const bool& disable_ue8m0_cast,
                            const std::optional<float>& alpha) {
    if (a.first.is_cuda() and at::cuda::getDeviceProperties(a.first.get_device())->major == 12) {
        const c10::cuda::CUDAGuard device_guard(a.first.device());
        DG_HOST_ASSERT(jit->device.get_arch_major() == 12);
        const auto major_a = get_major_type_ab(a.first), major_b = get_major_type_ab(b.first);
        if (fp8_fp4_requires_k_major(a.first, b.first)) {
            DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);
        }
        const auto [m, k] = check_ab_fp8_fp4(a.first, major_a, 12);
        const auto [n, bk] = check_ab_fp8_fp4(b.first, major_b, 12);
        const auto [dm, dn] = get_shape<2>(d);
        DG_HOST_ASSERT(m == dm and n == dn and k == bk);
        DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);
        DG_HOST_ASSERT(d.stride(1) == 1 and d.stride(0) >= n);
        for (const auto& tensor: {a.second, b.first, b.second, d})
            DG_HOST_ASSERT(tensor.is_cuda() and tensor.device() == a.first.device());
        if (c.has_value()) {
            DG_HOST_ASSERT(c->device() == d.device() and c->sizes() == d.sizes() and c->scalar_type() == d.scalar_type());
            DG_HOST_ASSERT(c->stride(1) == 1 and c->stride(0) >= n);
        }
        if (not recipe.has_value() and not recipe_a.has_value() and not recipe_b.has_value())
            recipe = get_default_recipe(a.second.scalar_type(), b.second.scalar_type());
        DG_HOST_ASSERT(recipe_a.has_value() == recipe_b.has_value() and recipe.has_value() != recipe_a.has_value());
        const auto ra = recipe.has_value() ? std::make_tuple(std::get<0>(*recipe), std::get<2>(*recipe)) : *recipe_a;
        const auto rb = recipe.has_value() ? std::make_tuple(std::get<1>(*recipe), std::get<2>(*recipe)) : *recipe_b;
        DG_HOST_ASSERT(std::get<0>(ra) > 0 and std::get<0>(rb) > 0);
        DG_HOST_ASSERT(a.second.scalar_type() != torch::kInt or std::get<0>(ra) == 1);
        DG_HOST_ASSERT(b.second.scalar_type() != torch::kInt or std::get<0>(rb) == 1);
        DG_HOST_ASSERT((std::get<1>(ra) == 32 or std::get<1>(ra) == 128) and
                       (std::get<1>(rb) == 32 or std::get<1>(rb) == 128));
        DG_HOST_ASSERT(not disable_ue8m0_cast or (a.second.scalar_type() == torch::kInt and b.second.scalar_type() == torch::kInt));
        DG_HOST_ASSERT(a.first.scalar_type() == b.first.scalar_type() or k % 128 == 0);
        if (early_return(m, n, k, d, c))
            return;
        fp8_fp4_gemm_nt_sm120(a, b, d, c, recipe, recipe_a, recipe_b, compiled_dims,
                              disable_ue8m0_cast, major_a, major_b, m, n, k, alpha);
        return;
    }

    // Shape must be `[M, K] @ [N, K].T`
    const auto major_a = get_major_type_ab(a.first);
    const auto major_b = get_major_type_ab(b.first);
    if (fp8_fp4_requires_k_major(a.first, b.first)) {
        DG_HOST_ASSERT(major_a == cute::UMMA::Major::K);
        DG_HOST_ASSERT(major_b == cute::UMMA::Major::K);
    }

    // C/D must be N-major
    check_major_type_cd(d);

    // Type and shape checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [m , k ] = check_ab_fp8_fp4(a.first, major_a, arch_major);
    const auto [n , k_] = check_ab_fp8_fp4(b.first, major_b, arch_major);
    const auto [m_, n_] = get_shape<2>(d);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16 or d.scalar_type() == torch::kFloat);

    // Early return for trivial cases
    if (early_return(m, n, k, d, c))
        return;

    // Transform SFA and SFB into compute-required layout
    const auto [sfa, sfb, gran_k_a, gran_k_b] = layout::transform_sf_pair_into_required_layout(
        a.second, b.second, m, n, k, recipe, recipe_a, recipe_b, std::nullopt, std::nullopt, disable_ue8m0_cast);

    // Dispatch into different implements
    if (arch_major == 9 and sfa.scalar_type() == torch::kFloat) {
        DG_HOST_ASSERT(not alpha.has_value() and "FP8 GEMM alpha requires SM100");
        const int gran_n = recipe.has_value() ? std::get<1>(recipe.value()) : std::get<0>(recipe_b.value());
        if (gran_n == 1) {
            sm90_fp8_gemm_1d1d(a.first, sfa, b.first, sfb, c, d, m, n, k, major_a, major_b, compiled_dims);
        } else {
            const auto major_sfb = get_major_type_ab(sfb);
            sm90_fp8_gemm_1d2d(a.first, sfa, b.first, sfb, c, d, m, n, k, major_a, major_b, major_sfb, compiled_dims);
        }
    } else if (arch_major == 10 and sfa.scalar_type() == torch::kInt) {
        sm100_fp8_fp4_gemm_1d1d(a.first, sfa, b.first, sfb, c, d, m, n, k, gran_k_a, gran_k_b,
                                major_a, major_b, compiled_dims, std::nullopt, alpha);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture or scaling factor types");
    }
}

static void m_grouped_fp8_fp4_gemm_nt_contiguous(const std::pair<torch::Tensor, torch::Tensor>& a,
                                                 const std::pair<torch::Tensor, torch::Tensor>& b,
                                                 const torch::Tensor& d,
                                                 const torch::Tensor& grouped_layout,
                                                 std::optional<std::tuple<int, int, int>> recipe,
                                                 std::optional<std::tuple<int, int>> recipe_a,
                                                 std::optional<std::tuple<int, int>> recipe_b,
                                                 const std::string& compiled_dims,
                                                 const bool& disable_ue8m0_cast,
                                                 const bool& use_psum_layout,
                                                 const bool& ensure_zero_padding,
                                                 const std::optional<int>& expected_m_for_psum_layout) {
    c10::cuda::OptionalCUDAGuard sm120_guard;
    if (a.first.is_cuda() and at::cuda::getDeviceProperties(a.first.get_device())->major == 12) {
        sm120_guard.set_device(a.first.device());
        DG_HOST_ASSERT(jit->device.get_arch_major() == 12);
        for (const auto& t: {a.second, b.first, b.second, d, grouped_layout})
            DG_HOST_ASSERT(t.is_cuda() and t.device() == a.first.device());
        DG_HOST_ASSERT(not disable_ue8m0_cast or (a.second.scalar_type() == torch::kInt and b.second.scalar_type() == torch::kInt));
    }
    // Shape must be `[M, K] @ [G, N, K].mT`
    const auto major_a = get_major_type_ab(a.first);
    const auto major_b = get_major_type_ab(b.first);
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K);
    if (fp8_fp4_requires_k_major(a.first, b.first))
        DG_HOST_ASSERT(major_b == cute::UMMA::Major::K);
    DG_HOST_ASSERT(grouped_layout.is_contiguous());

    // Type and shape checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [m , k ] = check_ab_fp8_fp4(a.first, major_a, arch_major);
    const auto [num_groups, n, k_] = check_grouped_ab_fp8_fp4(b.first, major_b, arch_major);
    const auto [m_, n_] = get_shape<2>(d);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    DG_HOST_ASSERT(n > 0 and k > 0 and num_groups > 0);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(grouped_layout.scalar_type() == torch::kInt);

    // Layout checks
    if (use_psum_layout) {
        const auto [num_groups_] = get_shape<1>(grouped_layout);
        DG_HOST_ASSERT(num_groups == num_groups_);
    } else {
        const auto [m__] = get_shape<1>(grouped_layout);
        DG_HOST_ASSERT(m == m__);
        DG_HOST_ASSERT(not expected_m_for_psum_layout.has_value());
    }

    // D must be N-major
    check_major_type_cd(d);

    // Do nothing if empty
    if (m == 0)
        return;

    // Pass PSUM layout so SFA packing skips gap rows
    const std::optional<torch::Tensor> psum_sfa_layout = use_psum_layout ? std::make_optional(grouped_layout) : std::nullopt;
    const auto [sfa, sfb, gran_k_a, gran_k_b] = layout::transform_sf_pair_into_required_layout(
        a.second, b.second, m, n, k, recipe, recipe_a, recipe_b, std::nullopt, num_groups, disable_ue8m0_cast,
        psum_sfa_layout);

    // Dispatch implementation
    if (arch_major == 9 and sfa.scalar_type() == torch::kFloat) {
        const auto major_sfb = get_major_type_ab(sfb);
        sm90_m_grouped_fp8_gemm_contiguous_1d2d(a.first, sfa, b.first, sfb, d, grouped_layout,
                                                num_groups, m, n, k, major_a, major_b, major_sfb,
                                                compiled_dims, use_psum_layout, expected_m_for_psum_layout);
    } else if (arch_major == 10 and sfa.scalar_type() == torch::kInt) {
        sm100_m_grouped_fp8_fp4_gemm_contiguous_1d1d(a.first, sfa, b.first, sfb, d, grouped_layout,
                                                     num_groups, m, n, k, gran_k_a, gran_k_b, major_a, major_b,
                                                     compiled_dims, use_psum_layout, ensure_zero_padding, expected_m_for_psum_layout);
    } else if (arch_major == 12) {

        const auto b_data = sm120_to_k_major(b.first, major_b, n);
        sm120_m_grouped_fp8_fp4_gemm_contiguous_1d1d(a.first, sfa, b_data, sfb, d, grouped_layout,
                                      num_groups, m, n, k, gran_k_a, gran_k_b, major_a, cute::UMMA::Major::K,
                                      compiled_dims, use_psum_layout, expected_m_for_psum_layout);
        if (ensure_zero_padding)
            sm120_clear_padding(d, grouped_layout, m, n, num_groups, false, use_psum_layout,
                                heuristics_runtime->get_mk_alignment_for_contiguous_layout());
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture or scaling factor types");
    }
}

static void m_grouped_fp8_fp4_gemm_nn_contiguous(const std::pair<torch::Tensor, torch::Tensor>& a,
                                                 const std::pair<torch::Tensor, torch::Tensor>& b,
                                                 const torch::Tensor& d,
                                                 const torch::Tensor& grouped_layout,
                                                 const std::optional<std::tuple<int, int, int>>& recipe,
                                                 const std::optional<std::tuple<int, int>>& recipe_a,
                                                 const std::optional<std::tuple<int, int>>& recipe_b,
                                                 const std::string& compiled_dims,
                                                 const bool& disable_ue8m0_cast,
                                                 const bool& use_psum_layout,
                                                 const bool& ensure_zero_padding) {
    m_grouped_fp8_fp4_gemm_nt_contiguous(a, {b.first.transpose(1, 2), b.second.transpose(1, 2)},
                                         d, grouped_layout, recipe, recipe_a, recipe_b, compiled_dims, disable_ue8m0_cast,
                                         use_psum_layout, ensure_zero_padding, std::nullopt);
}

static void m_grouped_fp8_fp4_gemm_nt_masked(const std::pair<torch::Tensor, torch::Tensor>& a,
                                             const std::pair<torch::Tensor, torch::Tensor>& b,
                                             const torch::Tensor& d,
                                             const torch::Tensor& masked_m,
                                             const int& expected_m,
                                             std::optional<std::tuple<int, int, int>> recipe,
                                             std::optional<std::tuple<int, int>> recipe_a,
                                             std::optional<std::tuple<int, int>> recipe_b,
                                             const std::string& compiled_dims,
                                             const bool& disable_ue8m0_cast) {
    c10::cuda::OptionalCUDAGuard sm120_guard;
    if (a.first.is_cuda() and at::cuda::getDeviceProperties(a.first.get_device())->major == 12) {
        sm120_guard.set_device(a.first.device());
        DG_HOST_ASSERT(jit->device.get_arch_major() == 12);
        for (const auto& t: {a.second, b.first, b.second, d, masked_m})
            DG_HOST_ASSERT(t.is_cuda() and t.device() == a.first.device());
        DG_HOST_ASSERT(not disable_ue8m0_cast or (a.second.scalar_type() == torch::kInt and b.second.scalar_type() == torch::kInt));
    }
    // Shape must be `[G, M, K] @ [G, N, K].mT`
    const auto major_a = get_major_type_ab(a.first);
    const auto major_b = get_major_type_ab(b.first);
    DG_HOST_ASSERT(major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K);
    DG_HOST_ASSERT(masked_m.is_contiguous());

    // Type and shape checks
    const auto arch_major = jit->device.get_arch_major();
    const auto [num_groups  , m , k ] = check_grouped_ab_fp8_fp4(a.first, major_a, arch_major);
    const auto [num_groups_ , n , k_] = check_grouped_ab_fp8_fp4(b.first, major_b, arch_major);
    const auto [num_groups__, m_, n_] = get_shape<3>(d);
    const auto num_groups___ = static_cast<int>(masked_m.numel());
    DG_HOST_ASSERT(num_groups == num_groups_ and num_groups == num_groups__ and num_groups == num_groups___);
    DG_HOST_ASSERT(m == m_ and n == n_ and k == k_);
    DG_HOST_ASSERT(expected_m > 0 and m > 0 and n > 0 and k > 0 and num_groups > 0);
    DG_HOST_ASSERT(d.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(masked_m.scalar_type() == torch::kInt);

    // D must be N-major
    check_major_type_cd(d);

    // Transform scaling factors
    const auto [sfa, sfb, gran_k_a, gran_k_b] = layout::transform_sf_pair_into_required_layout(
        a.second, b.second, m, n, k, recipe, recipe_a, recipe_b, num_groups, num_groups, disable_ue8m0_cast);

    // Dispatch implementation
    if (arch_major == 9 and sfa.scalar_type() == torch::kFloat) {
        const auto major_sfb = get_major_type_ab(sfb);
        sm90_m_grouped_fp8_gemm_masked_1d2d(a.first, sfa, b.first, sfb, d, masked_m,
                                            num_groups, m, n, k, expected_m, major_a, major_b, major_sfb, compiled_dims);
    } else if (arch_major == 10 and sfa.scalar_type() == torch::kInt) {
        sm100_m_grouped_fp8_fp4_gemm_masked_1d1d(a.first, sfa, b.first, sfb, d, masked_m,
                                                 num_groups, m, n, k, expected_m, gran_k_a, gran_k_b,
                                                 major_a, major_b, compiled_dims);
    } else if (arch_major == 12) {
        sm120_m_grouped_fp8_fp4_gemm_masked_1d1d(a.first, sfa, b.first, sfb, d, masked_m,
                                      num_groups, m, n, k, expected_m, gran_k_a, gran_k_b,
                                      major_a, major_b, compiled_dims);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture or scaling factor types");
    }
}

static void k_grouped_fp8_gemm_tn_contiguous(const std::pair<torch::Tensor, torch::Tensor>& a,
                                             const std::pair<torch::Tensor, torch::Tensor>& b,
                                             const torch::Tensor& d,
                                             const std::optional<std::vector<int>>& ks_cpu,
                                             const torch::Tensor& grouped_layout,
                                             const std::optional<torch::Tensor>& c,
                                             const std::tuple<int, int, int>& recipe,
                                             const std::string& compiled_dims,
                                             const bool& use_psum_layout) {
    c10::cuda::OptionalCUDAGuard sm120_guard;
    if (a.first.is_cuda() and at::cuda::getDeviceProperties(a.first.get_device())->major == 12) {
        sm120_guard.set_device(a.first.device());
        sm120_check_k_grouped_inputs(a.first, b.first, d, c, grouped_layout);
        DG_HOST_ASSERT(a.first.scalar_type() == torch::kFloat8_e4m3fn);
        for (const auto& sf: {a.second, b.second})
            DG_HOST_ASSERT(sf.is_cuda() and sf.device() == a.first.device());
    }
    // Must be 1D1D kernel
    DG_HOST_ASSERT(std::get<0>(recipe) == 1 and std::get<1>(recipe) == 1);

    // SM120 retains the legacy 32-element layout alignment; its host validates per-group kernel alignment.
    // All A/B padding must be zero, and the corresponding SF padding must be valid
    const int gran_k = std::get<2>(recipe);
    const int k_alignment = heuristics_runtime->get_mk_alignment_for_contiguous_layout();
    DG_HOST_ASSERT(gran_k == 32 or gran_k == 128);
    DG_HOST_ASSERT(k_alignment % (jit->device.get_arch_major() == 12 ? 32 : 128) == 0);

    // A/B use MN-major layouts `[sum_k, M]` and `[sum_k, N]`
    const auto [num_groups, m, n] = get_shape<3>(d);
    const auto [sum_k_ , m_] = get_shape<2>(a.first);
    const auto [sum_k__, n_] = get_shape<2>(b.first);

    // Without PSUM layout, `grouped_layout[i]` is the padded K size of group i;
    // With PSUM layout, it is the logical K end, and the group starts at `align(previous_end, k_alignment)`
    const int sum_k = check_k_grouped_args(ks_cpu, grouped_layout, num_groups,
                                           use_psum_layout, k_alignment, static_cast<int>(a.first.size(0)));
    DG_HOST_ASSERT(m == m_ and n == n_ and sum_k == sum_k_ and sum_k == sum_k__);
    // Contiguity checks
    DG_HOST_ASSERT(a.first.is_contiguous());
    DG_HOST_ASSERT(b.first.is_contiguous());
    DG_HOST_ASSERT(d.is_contiguous());
    DG_HOST_ASSERT(not c.has_value() or c.value().is_contiguous());

    // Early return for trivial cases
    if (early_return(m, n, sum_k, d, c))
        return;

    // Dispatch implementation
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major == 10) {
        const auto sfa = layout::transform_k_grouped_sf_into_required_layout(a.second, ks_cpu, grouped_layout, recipe, k_alignment, use_psum_layout);
        const auto sfb = layout::transform_k_grouped_sf_into_required_layout(b.second, ks_cpu, grouped_layout, recipe, k_alignment, use_psum_layout);
        sm100_k_grouped_fp8_gemm_1d1d(a.first, sfa, b.first, sfb, c, d, m, n, grouped_layout, gran_k, k_alignment,
                                       cute::UMMA::Major::MN, cute::UMMA::Major::MN, compiled_dims, use_psum_layout);
    } else if (arch_major == 12) {
        DG_HOST_ASSERT(use_psum_layout or ks_cpu.has_value());
        const auto sfa = layout::transform_k_grouped_sf_into_required_layout(a.second, ks_cpu, grouped_layout, recipe, k_alignment, use_psum_layout);
        const auto sfb = layout::transform_k_grouped_sf_into_required_layout(b.second, ks_cpu, grouped_layout, recipe, k_alignment, use_psum_layout);
        const auto a_data = a.first.t().contiguous();
        const auto b_data = b.first.t().contiguous();
        const auto tensor_map_buffer = torch::empty({runtime->get_num_sms() * 2 * static_cast<int>(sizeof(CUtensorMap))},
                                                   a.first.options().dtype(torch::kByte));
        sm120_k_grouped_fp8_fp4_gemm_1d1d(a_data, sfa, b_data, sfb, c, d, m, n,
                              ks_cpu.value_or(std::vector<int>{}), grouped_layout,
                              tensor_map_buffer, gran_k, gran_k, cute::UMMA::Major::K, cute::UMMA::Major::K,
                              compiled_dims, true, sum_k, use_psum_layout, k_alignment);
        if (not c.has_value())
            sm120_clear_padding(d, grouped_layout, m, n, num_groups, true, use_psum_layout, k_alignment);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}

static void k_grouped_fp8_gemm_nt_contiguous(const std::pair<torch::Tensor, torch::Tensor>& a,
                                             const std::pair<torch::Tensor, torch::Tensor>& b,
                                             const torch::Tensor& d,
                                             const std::optional<std::vector<int>>& ks_cpu,
                                             const torch::Tensor& grouped_layout,
                                             const std::optional<torch::Tensor>& c,
                                             const std::tuple<int, int, int>& recipe,
                                             const std::string& compiled_dims,
                                             const bool& use_psum_layout) {
    if (a.first.is_cuda() and at::cuda::getDeviceProperties(a.first.get_device())->major == 12) {
        const c10::cuda::CUDAGuard guard(a.first.device());
        sm120_check_k_grouped_inputs(a.first, b.first, d, c, grouped_layout);
        DG_HOST_ASSERT(a.first.scalar_type() == torch::kFloat8_e4m3fn);
        DG_HOST_ASSERT(not use_psum_layout and ks_cpu.has_value() and not ks_cpu->empty());
        DG_HOST_ASSERT(std::get<0>(recipe) == 1 and std::get<1>(recipe) == 1 and
                       (std::get<2>(recipe) == 32 or std::get<2>(recipe) == 128));
        const auto [groups, m, n] = get_shape<3>(d);
        const int total_k = check_k_grouped_args(ks_cpu, grouped_layout, groups, false, 128);
        DG_HOST_ASSERT(a.first.numel() == static_cast<int64_t>(total_k) * m and b.first.numel() == static_cast<int64_t>(total_k) * n);
        for (const auto& sf: {a.second, b.second})
            DG_HOST_ASSERT(sf.is_cuda() and sf.device() == a.first.device());
        if (early_return(m, n, total_k, d, c)) return;
        const auto sa = layout::transform_k_grouped_sf_into_required_layout(a.second, ks_cpu, grouped_layout, recipe, 128, false);
        const auto sb = layout::transform_k_grouped_sf_into_required_layout(b.second, ks_cpu, grouped_layout, recipe, 128, false);
        const auto tensor_map_buffer = torch::empty({runtime->get_num_sms() * 2 * static_cast<int>(sizeof(CUtensorMap))},
                                                   a.first.options().dtype(torch::kByte));
        sm120_k_grouped_fp8_fp4_gemm_1d1d(a.first, sa, b.first, sb, c, d, m, n, *ks_cpu, grouped_layout,
                              tensor_map_buffer, std::get<2>(recipe), std::get<2>(recipe),
                              cute::UMMA::Major::K, cute::UMMA::Major::K, compiled_dims);
        if (not c.has_value())
            sm120_clear_padding(d, grouped_layout, m, n, groups, true, false, 128);
        return;
    }
    // Must be 1D1D kernel
    DG_HOST_ASSERT(recipe == std::make_tuple(1, 1, 128));

    // No psum on FP8 NT
    DG_HOST_ASSERT(not use_psum_layout and ks_cpu.has_value() and not ks_cpu.value().empty());

    // Shape checks
    const auto [num_groups, m, n] = get_shape<3>(d);
    const auto sum_mk = a.first.numel();
    const auto sum_nk = b.first.numel();
    const int sum_k = check_k_grouped_args(ks_cpu, grouped_layout, num_groups,
                                           use_psum_layout, 128);
    DG_HOST_ASSERT(sum_mk == static_cast<int64_t>(sum_k) * m);
    DG_HOST_ASSERT(sum_nk == static_cast<int64_t>(sum_k) * n);

    // Contiguity checks
    DG_HOST_ASSERT(a.first.is_contiguous());
    DG_HOST_ASSERT(b.first.is_contiguous());
    DG_HOST_ASSERT(d.is_contiguous());
    DG_HOST_ASSERT(c.has_value() and c.value().is_contiguous());

    // Early return for trivial cases
    if (early_return(m, n, sum_k, d, c))
        return;

    // Transform SF with padding
    const auto sfa = layout::transform_k_grouped_sf_into_required_layout(a.second, ks_cpu, grouped_layout, recipe, 128, false);
    const auto sfb = layout::transform_k_grouped_sf_into_required_layout(b.second, ks_cpu, grouped_layout, recipe, 128, false);

    // Allocate tensormap buffer
    // `4` means the double buffering for both A and B operands (2 * 2)
    const auto num_sms = runtime->get_num_sms();
    const auto tensor_map_buffer = torch::empty({num_sms * 4 * static_cast<int>(sizeof(CUtensorMap))},
                                                a.first.options().dtype(torch::kByte));

    // Dispatch implementation
    const auto arch_major = jit->device.get_arch_major();
    if (arch_major == 9) {
        sm90_k_grouped_fp8_gemm_1d1d(a.first, sfa, b.first, sfb, c, d, m, n, ks_cpu.value(), grouped_layout, tensor_map_buffer,
                                     cute::UMMA::Major::K, cute::UMMA::Major::K, compiled_dims);
    } else {
        DG_HOST_UNREACHABLE("Unsupported architecture");
    }
}


} // namespace deep_gemm::gemm
