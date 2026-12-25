#pragma once

// Mirror the device kernel's pre-barrier alias region so invalid combine
// vectorization is rejected before NVRTC sees a shape specialization.
static uint32_t get_sm90_moe_pre_barrier_smem_size_for_combine(
    const Sm90MoeHeuristicInput& input,
    const MegaMoESM90Config& config,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    constexpr int kSmemAlignment = 1024;
    const int num_dispatch_warps = config.num_dispatch_threads / 32;
    const int num_epilogue_warpgroups = config.num_epilogue_threads / 128;
    const auto wg_layout = layout::get_sm90_moe_warpgroup_layout(
        config.block_m, config.block_n, num_epilogue_warpgroups);

    const int smem_expert_count = align(
        input.num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_send_buffers = align(
        static_cast<int>(layout::Buffer(
            layout::Data(input.hidden), num_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment);
    const auto weave = weave_opt != nullptr ? *weave_opt : get_weave_sm90_spec(input);
    const bool is_fused = weave.enabled and weave.get_int("fused", 0) > 0;
    const bool use_scat_disp = weave.enabled and weave.is_scatter_role_disp();
    const bool use_hbm_scat = weave.enabled and weave.resolved_scatter_staging() == 2;
    const bool use_fast_swap_l2 = weave.enabled and weave.get_int("fast_swap_l2", 0) > 0;
    int smem_disp = smem_expert_count + smem_send_buffers;
    if (weave.enabled) {
        if (weave.get_int("l2_nodisp", 0) > 0 and not is_fused) {
            smem_disp = 0;
        } else if (weave.get_int("alias", 0) > 0) {
            smem_disp = std::max(smem_expert_count, smem_send_buffers);
        }
    }
    const int wg_bm_c = static_cast<int>(wg_layout.block_m);
    const int wg_bn_c = static_cast<int>(wg_layout.block_n);
    const int l2_smem_stride_n =
        (use_fast_swap_l2 and config.swap_ab and wg_bn_c == 64) ? (wg_bn_c + 8) : wg_bn_c;
    const int raw_cd_l2 = (config.direct_l2_scatter and not use_scat_disp) ? 0 :
        num_epilogue_warpgroups * wg_bm_c *
        l2_smem_stride_n * static_cast<int>(sizeof(nv_bfloat16));
    // Second mirror of the device kScatStagingInDispatch (combine-alias budget).
    const bool scat_staging_in_dispatch = is_fused and use_scat_disp and not use_hbm_scat;
    if (scat_staging_in_dispatch) {
        const int raw_scat_l2 = num_epilogue_warpgroups * wg_bm_c * wg_bn_c *
            static_cast<int>(sizeof(nv_bfloat16));
        smem_disp = std::max(smem_disp, align(raw_scat_l2, kSmemAlignment));
    }
    const bool full_l2_smem_staging = (not use_scat_disp) or (use_hbm_scat and is_fused);
    const int smem_cd_l2 = full_l2_smem_staging ? raw_cd_l2 : std::max(0, raw_cd_l2 - smem_disp);
    const int smem_cd_swap_l1 = config.swap_ab ?
        config.block_m * (config.block_n / 2) *
            (static_cast<int>(sizeof(float)) + static_cast<int>(sizeof(uint8_t))) : 0;
    const int smem_gemm = config.num_stages *
        (config.block_m * config.block_k + config.block_n * config.block_k);
    const int smem_cd_l1_fused = is_fused
        ? (num_epilogue_warpgroups * wg_bm_c * (wg_bn_c / 2))
        : 0;
    const int smem_cd_actual = align(
        std::max(std::max(smem_cd_l1_fused, smem_cd_l2), smem_cd_swap_l1), kSmemAlignment);
    return static_cast<uint32_t>(smem_disp + smem_cd_actual + smem_gemm);
}

static bool supports_sm90_moe_bf16_scaled_accum(
    const MegaMoESM90Config& config,
    const bool weave_enabled_hint = false,
    const bool weave_enabled_known = false) {
    const int num_epilogue_warpgroups = config.num_epilogue_threads / 128;
    const bool weave_enabled = weave_enabled_known
        ? weave_enabled_hint
        : (weave_enabled_hint or get_weave_sm90_spec().enabled);
    if (config.swap_ab) {
        if (weave_enabled) {
            return (config.block_m == 16 or config.block_m == 32 or config.block_m == 64) and
                   (config.block_n / num_epilogue_warpgroups == 64) and
                   (config.block_k == 128 or config.block_k == 256) and
                   (num_epilogue_warpgroups == 2 or num_epilogue_warpgroups == 4);
        }
        return config.block_m == 64 and config.block_n == 128 and
               config.block_k == 128 and num_epilogue_warpgroups == 2;
    }
    const auto wg_layout = layout::get_sm90_moe_warpgroup_layout(
        config.block_m, config.block_n, num_epilogue_warpgroups);
    const int wg_block_m = static_cast<int>(wg_layout.block_m);
    const int wg_block_n = static_cast<int>(wg_layout.block_n);
    return (weave_enabled ? (wg_block_m == 64) : (config.block_m == 64)) and
           (wg_block_n == 128 or wg_block_n == 256) and
           (config.block_k == 128 or config.block_k == 256);
}

static bool is_sm90_moe_phase_config_legal(
    const Sm90MoeHeuristicInput& input,
    const MegaMoESM90Config& config,
    const int phase_n,
    const bool require_exact_pipeline,
    const bool is_linear2_phase = false,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    const auto weave = weave_opt != nullptr ? *weave_opt : get_weave_sm90_spec(input);
    const bool weave_enabled = weave.enabled;
    const bool legal_bm = (config.block_m == 64 or config.block_m == 128) or
                          (weave_enabled and config.swap_ab and (config.block_m == 32 or config.block_m == 16));
    if ((not legal_bm) or
        (config.block_n != 128 and config.block_n != 256 and config.block_n != 512) or
        (config.block_k != 128 and config.block_k != 256))
        return false;
    if (config.sf_pool_stride_tokens > input.num_padded_sf_pool_tokens)
        return false;
    if (phase_n % config.block_n != 0 or
        input.hidden % config.block_k != 0 or
        input.intermediate_hidden % config.block_k != 0)
        return false;
    if (config.num_sms <= 0 or config.num_sms > input.launch_num_sms)
        return false;
    if (config.num_experts_per_wave <= 0 or
        config.num_experts_per_wave > input.num_experts_per_rank or
        input.num_experts_per_rank % config.num_experts_per_wave != 0)
        return false;
    const bool legal_disp_threads =
        config.num_dispatch_threads == 64 or
        config.num_dispatch_threads == 128 or
        config.num_dispatch_threads == 192 or
        config.num_dispatch_threads == 256;
    if ((not legal_disp_threads) or
        ((config.num_dispatch_threads + config.num_non_epilogue_threads) % 128 != 0) or
        (config.num_non_epilogue_threads != 64 and config.num_non_epilogue_threads != 128) or
        config.num_epilogue_threads <= 0 or config.num_epilogue_threads % 128 != 0 or
        config.num_dispatch_threads + config.num_non_epilogue_threads +
            config.num_epilogue_threads > 1024)
        return false;

    const int num_epilogue_warpgroups = config.num_epilogue_threads / 128;
    const auto wg_layout = layout::get_sm90_moe_warpgroup_layout(
        config.block_m, config.block_n, num_epilogue_warpgroups);
    const int split_m = static_cast<int>(wg_layout.split_m);
    const int split_n_count = static_cast<int>(wg_layout.split_n_count);
    if (split_m <= 0 or split_n_count <= 0 or
        config.block_m % split_m != 0 or config.block_n % split_n_count != 0)
        return false;
    const int wg_block_m = static_cast<int>(wg_layout.block_m);
    const int wg_block_n = static_cast<int>(wg_layout.block_n);
    const bool legal_wg_bm = (wg_block_m == 64) or
                             (weave_enabled and config.swap_ab and (wg_block_m == 32 or wg_block_m == 16));
    if ((not legal_wg_bm) or
        (wg_block_n != 64 and wg_block_n != 128 and wg_block_n != 256))
        return false;
    // WG_BLOCK_N=64 is supported only by the swap-AB path.
    if (wg_block_n == 64 and not config.swap_ab)
        return false;
    const int epi_wg_knob = get_sm90_moe_weave_int_env("WEAVE_SWAPAB_EPI_WG", "DG_MOE_SWAPAB_EPI_WG", 4);
    const bool swap_ab_wide = config.swap_ab and (weave_enabled or epi_wg_knob == 4) and
                              config.block_n == 256 and
                              num_epilogue_warpgroups == 4;
    if (config.block_m == 64 and config.block_n == 256 and
        num_epilogue_warpgroups != 2 and not swap_ab_wide)
        return false;
    const int bk_knob = get_sm90_moe_weave_int_env("WEAVE_BLOCK_K", "DG_MOE_BLOCK_K", 128);
    const bool bk_ok = config.block_k == 128 or config.block_k == bk_knob;
    if (config.swap_ab) {
        if (weave_enabled) {
            if (not ((config.block_m == 16 or config.block_m == 32 or config.block_m == 64) and
                     wg_block_n == 64 and
                     (config.block_k == 128 or config.block_k == 256) and
                     ((config.block_n == 128 and num_epilogue_warpgroups == 2) or
                      swap_ab_wide)))
                return false;
        } else {
            if (not (config.block_m == 64 and bk_ok and
                     ((config.block_n == 128 and num_epilogue_warpgroups == 2) or
                      swap_ab_wide)))
                return false;
        }
    }
    if (config.direct_l2_scatter and (config.swap_ab or wg_block_n != 128))
        return false;
    if (config.smem_size <= 0 or config.smem_size > SM90ArchSpec::smem_capacity)
        return false;
    if (not require_exact_pipeline)
        return true;

    const auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe_sm90(
        SM90ArchSpec::smem_capacity,
        input.num_experts, input.hidden,
        config.block_m, config.block_n, config.block_k,
        config.num_dispatch_threads / 32, config.num_epilogue_threads / 32,
        config.direct_l2_scatter,
        config.num_stages,
        config.swap_ab,
        true,
        is_linear2_phase,
        input.num_ranks,
        &weave);
    return num_stages == config.num_stages and smem_size == config.smem_size;
}

static bool is_sm90_moe_launch_config_legal(
    const Sm90MoeHeuristicInput& input,
    const Sm90MoeLaunchConfig& config,
    const bool require_exact_pipeline = true,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    const auto weave = weave_opt != nullptr ? *weave_opt : get_weave_sm90_spec(input);
    if (config.l1.num_sms != input.launch_num_sms or
        config.l2.num_sms != input.launch_num_sms)
        return false;
    if (config.l1.block_m != config.l2.block_m) {
        // Decoupled BLOCK_M_L1 != BLOCK_M_L2 is a split L1/L2 launch whose kernels
        // share a max(BM) pool granularity and one SF pool stride.
        if (config.fused_single_kernel)
            return false;
        const int bm_lo = std::min(config.l1.block_m, config.l2.block_m);
        const int bm_hi = std::max(config.l1.block_m, config.l2.block_m);
        if (bm_lo <= 0 or bm_hi % bm_lo != 0 or
            config.l1.sf_pool_stride_tokens != config.l2.sf_pool_stride_tokens)
            return false;
    }
    if (config.fused_single_kernel) {
        if (config.l1.block_n != config.l2.block_n or
            config.l1.block_k != config.l2.block_k or
            config.l1.num_stages != config.l2.num_stages or
            config.l1.smem_size != config.l2.smem_size or
            config.l1.num_dispatch_threads != config.l2.num_dispatch_threads or
            config.l1.num_non_epilogue_threads != config.l2.num_non_epilogue_threads or
            config.l1.num_epilogue_threads != config.l2.num_epilogue_threads or
            config.l1.swap_ab != config.l2.swap_ab or
            config.l1.num_experts_per_wave != config.l2.num_experts_per_wave)
            return false;
    }
    if (not is_sm90_moe_phase_config_legal(
            input, config.l1, 2 * input.intermediate_hidden,
            require_exact_pipeline, false, &weave) or
        not is_sm90_moe_phase_config_legal(
            input, config.l2, input.hidden, require_exact_pipeline, true, &weave))
        return false;
    // The four-math-warpgroup BN512 L1 path relies on packed BF16 partial
    // accumulation to stay within the CTA register budget.
    if (config.l1.block_n == 512 and
        not config.numerical.bf16_scaled_accum)
        return false;
    return not config.numerical.bf16_scaled_accum or
           (supports_sm90_moe_bf16_scaled_accum(config.l1, weave.enabled, true) and
            supports_sm90_moe_bf16_scaled_accum(config.l2, weave.enabled, true));
}

static MegaMoESM90Config make_generic_mega_moe_config_sm90(
    const Sm90MoeHeuristicInput& input,
    const bool conservative = false,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    const int block_m = 64;
    const int num_max_pool_tokens = layout::nv_moe::get_num_max_pool_tokens(
        input.num_ranks, input.num_max_tokens_per_rank,
        input.num_topk, input.num_experts_per_rank);
    const int block_k = 128;
    const auto load = get_sm90_moe_load(input);
    const auto shape_family = classify_sm90_moe_shape(
        input.hidden, input.intermediate_hidden, weave_opt);

    const bool prefer_swap_ab_block =
        not conservative and
        should_use_swap_ab_for_mega_moe_sm90(
            load, shape_family, block_m, 256);
    const int eff_epi_wg = get_sm90_moe_effective_swapab_epi_wg(load, block_m);
    // kSwapSFSubBlocks: BLOCK_N=256 selects two 64-column activation-SF
    // sub-blocks; SWAPAB_FINE_LADDER selects the 8/16/24/32/40/48/56/64
    // token ladder at both L1 and L2 dispatch points.
    const int block_n =
        (prefer_swap_ab_block and eff_epi_wg == 4) ? 256 :
        (prefer_swap_ab_block ? 128 : (conservative ? 128 : 256));
    const bool prefer_swap_ab_shape = prefer_swap_ab_block and
        (block_n == 128 or eff_epi_wg == 4);
    const int swapab_epi_wg = eff_epi_wg;
    DG_HOST_ASSERT(swapab_epi_wg == 2 or swapab_epi_wg == 4);
    const int num_epilogue_warpgroups =
        (prefer_swap_ab_block and swapab_epi_wg == 4) ? 4 :
        ((block_n == 256 or prefer_swap_ab_shape) ? 2 : 1);
    DG_HOST_ASSERT(block_m % num_epilogue_warpgroups == 0);
    DG_HOST_ASSERT(block_m != 128 or
                   (block_n == 128 and num_epilogue_warpgroups == 2));
    // The 4-warpgroup epilogue is gated by DG_MOE_SWAPAB_EPI_WG and validated
    // by the full-tensor correctness gate, not by this assert.
    DG_HOST_ASSERT(block_m != 64 or block_n != 256 or
                   num_epilogue_warpgroups == 2 or
                   (num_epilogue_warpgroups == 4 and
                    get_sm90_moe_weave_int_env("WEAVE_SWAPAB_EPI_WG", "DG_MOE_SWAPAB_EPI_WG", 4) == 4));
    const int num_epilogue_threads = num_epilogue_warpgroups * 128;
    const bool swap_ab =
        not conservative and
        (block_n == 128 or
         get_sm90_moe_weave_int_env("WEAVE_SWAPAB_EPI_WG", "DG_MOE_SWAPAB_EPI_WG", 4) == 4) and
        should_use_swap_ab_for_mega_moe_sm90(
            load, shape_family, block_m, num_epilogue_threads);

    const bool compact_frontend = block_n >= 256 or swap_ab;
    const int num_dispatch_warps = compact_frontend ? 2 : 4;
    DG_HOST_ASSERT(not compact_frontend or num_dispatch_warps == 2);
    const int num_dispatch_threads = num_dispatch_warps * 32;
    const int num_non_epilogue_threads = compact_frontend ? 64 : 128;
    DG_HOST_ASSERT((num_dispatch_threads + num_non_epilogue_threads) % 128 == 0);

    constexpr bool direct_l2_scatter = false;
    constexpr bool l2_nmajor_schedule = false;
    constexpr bool one_warp_cleanup = false;

    const int64_t global_tokens = input.global_tokens();
    const int requested_num_experts_per_wave = conservative ?
        get_generic_num_experts_per_wave_for_mega_moe_sm90(
            input.num_experts_per_rank, global_tokens, input.num_topk, input.num_experts,
            input.intermediate_hidden, block_m, block_n, input.launch_num_sms) :
        get_num_experts_per_wave_for_mega_moe_sm90(
            load,
            input.num_experts_per_rank, global_tokens, input.num_topk, input.num_experts,
            input.intermediate_hidden, block_m, block_n, input.launch_num_sms);
    const int num_experts_per_wave =
        normalize_num_experts_per_wave_for_mega_moe_sm90(
            input.num_experts_per_rank, requested_num_experts_per_wave);
    DG_HOST_ASSERT(num_experts_per_wave > 0 and
                   num_experts_per_wave <= input.num_experts_per_rank and
                   input.num_experts_per_rank % num_experts_per_wave == 0);

    const auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe_sm90(
        SM90ArchSpec::smem_capacity,
        input.num_experts, input.hidden,
        block_m, block_n, block_k,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        direct_l2_scatter,
        0,
        swap_ab,
        false,
        false,
        input.num_ranks,
        weave_opt);
    DG_HOST_ASSERT(num_stages >= 2 and smem_size > 0);
    const int sf_pool_stride_tokens =
        layout::nv_moe::get_num_sf_ring_tokens(num_max_pool_tokens, block_m);
    return {
        block_m, block_n, block_k,
        num_max_pool_tokens, input.num_padded_sf_pool_tokens, sf_pool_stride_tokens,
        num_experts_per_wave,
        input.launch_num_sms,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        direct_l2_scatter, l2_nmajor_schedule, one_warp_cleanup, swap_ab
    };
}

static bool select_sm90_moe_high_sm_bf16_scaled_accum(
    const Sm90MoeShapeFamily shape_family,
    const Sm90MoeLoad& load) {
    if (shape_family == Sm90MoeShapeFamily::Compact) {
        return load.less_equal(3) or
               (load.greater_than(6) and load.less_equal(384));
    }
    if (shape_family == Sm90MoeShapeFamily::Wide) {
        return load.less_equal(4) or load.greater_than(8);
    }
    return false;
}
