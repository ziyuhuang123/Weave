#pragma once

static Sm90MoeShapeFamily classify_sm90_moe_shape(
    const int hidden, const int intermediate_hidden,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    const auto weave = weave_opt != nullptr ? *weave_opt : get_weave_sm90_spec();
    if (weave.enabled and weave.get_int("tune", 0) > 0) {
        if (hidden >= 5120 and hidden <= 8192 and
            intermediate_hidden >= 1536 and intermediate_hidden <= 4096)
            return Sm90MoeShapeFamily::Wide;
        if (hidden >= 2048 and hidden < 5120 and
            intermediate_hidden >= 512 and intermediate_hidden < 2560)
            return Sm90MoeShapeFamily::Compact;
    }
    if (hidden >= 3072 and hidden < 5120 and
        intermediate_hidden >= 1536 and intermediate_hidden < 2560)
        return Sm90MoeShapeFamily::Compact;
    if (hidden >= 5120 and hidden <= 8192 and
        intermediate_hidden >= 2560 and intermediate_hidden <= 4096)
        return Sm90MoeShapeFamily::Wide;
    return Sm90MoeShapeFamily::Generic;
}

static int get_sm90_moe_weave_int_env(const char* primary, const char* legacy,
                                             const int default_value,
                                             const WeaveLaunchConfig* cfg = nullptr) {
    const WeaveLaunchConfig& active = cfg != nullptr ? *cfg : WeaveLaunchConfig::startup_env();
    const int value = active.get<int>(primary, legacy, nullptr, default_value);
    DG_HOST_ASSERT(value >= 0 and value <= 1000000);
    return value;
}

static int get_sm90_moe_int_env(const char* name, const int default_value,
                                const WeaveLaunchConfig* cfg = nullptr) {
    const WeaveLaunchConfig& active = cfg != nullptr ? *cfg : WeaveLaunchConfig::startup_env();
    const int value = active.get_single<int>(name, default_value);
    DG_HOST_ASSERT(value >= 0 and value <= 1000000);
    return value;
}

// Padding-waste criterion for swap-AB.  swap_ab moves the token dimension from
// WGMMA's fixed M=64 onto its flexible N dimension (granularity 8), so the only
// recoverable waste is the M padding:
//   n            = routed_tokens / num_experts   (global, rank-consistent)
//   blocks       = ceil(n / block_m)
//   used_slots   = block_m*(blocks-1) + align_up(n - block_m*(blocks-1), 8)
//   padded_slots = block_m * blocks
//   pad_frac     = 1 - used_slots / padded_slots
// Measured on 8xH20 (H=8192, I=2048, E=512, topk=10, 11 token counts):
//   pad_frac >= 0.167 -> always a win (-2.21% .. -32.70%)
//   pad_frac == 0     -> always a loss (+0.15% .. +2.63%)
// Therefore the gate belongs on pad_frac, not on the official fixed "n <= 24".
static double get_sm90_moe_swapab_pad_frac(const Sm90MoeLoad& load, const int block_m) {
    if (not load.valid() or load.num_experts <= 0 or block_m <= 0)
        return 0.0;
    const double n = static_cast<double>(load.routed_tokens) /
                     static_cast<double>(load.num_experts);
    if (n <= 0.0)
        return 0.0;
    const double bm = static_cast<double>(block_m);
    const double blocks = std::ceil(n / bm);
    const double head = bm * (blocks - 1.0);
    const double tail_slots = std::min(bm, std::ceil((n - head) / 8.0) * 8.0);
    const double used = head + tail_slots;
    const double padded = bm * blocks;
    return padded > 0.0 ? 1.0 - used / padded : 0.0;
}

// pad_frac gate: only decides whether the wide tile (BN=256 + 4 epilogue WGs)
// is admissible.  Thresholds and the token floor come from the measured
// 8-point sweep documented above.
static bool get_sm90_moe_swapab_pad_ok(const Sm90MoeLoad& load, const int block_m) {
    const int pad_pct = get_sm90_moe_weave_int_env("WEAVE_SWAPAB_PAD_PCT", "DG_MOE_SWAPAB_PAD_PCT", 25);
    const int min_load = get_sm90_moe_weave_int_env("WEAVE_SWAPAB_MIN_LOAD", "DG_MOE_SWAPAB_MIN_LOAD", 8);
    const double pad_frac = get_sm90_moe_swapab_pad_frac(load, block_m);
    return load.greater_equal(min_load) and
           pad_frac * 100.0 >= static_cast<double>(pad_pct);
}

// Effective epilogue warpgroup count for the wide tile.  A request for 4 WGs
// still has to pass the pad criterion; otherwise it falls back to 2 WGs (the
// official BN=128 shape), so n<8 or low pad_frac remains bit-identical.
static int get_sm90_moe_effective_swapab_epi_wg(const Sm90MoeLoad& load, const int block_m) {
    // H20 Swap-AB default: the wide BN=256 tile with four epilogue warpgroups is
    // the measured winner (S=1024 1.489x, S=4096 1.183x).  WEAVE_SWAPAB_AUTO=1
    // still downgrades it to two warpgroups when the padding-waste gate fails.
    const int req = get_sm90_moe_weave_int_env("WEAVE_SWAPAB_EPI_WG", "DG_MOE_SWAPAB_EPI_WG", 4);
    DG_HOST_ASSERT(req == 2 or req == 4);
    if (req != 4)
        return req;
    if (get_sm90_moe_weave_int_env("WEAVE_SWAPAB_AUTO", "DG_MOE_SWAPAB_AUTO", 0) == 0)
        return 4;
    return get_sm90_moe_swapab_pad_ok(load, block_m) ? 4 : 2;
}

static bool should_use_swap_ab_for_mega_moe_sm90(
    const Sm90MoeLoad& load,
    const Sm90MoeShapeFamily shape_family,
    const int block_m,
    const int num_epilogue_threads) {
    const int default_max_load =
        shape_family == Sm90MoeShapeFamily::Compact ? 24 : 16;
    // Knob: swap-AB ceiling on tokens-per-expert.  The default reproduces the
    // official DeepGEMM decision exactly.
    const int max_load =
        get_sm90_moe_weave_int_env("WEAVE_SWAPAB_MAX_LOAD", "DG_MOE_SWAPAB_MAX_LOAD", default_max_load);
    // 4-warpgroup epilogue (512 threads) also satisfies the split-N shape:
    // each warpgroup still owns 64 columns of the weight N dimension, which is
    // what WGMMA's fixed M=64 requires after the A/B swap.
    const bool decode_split_n_path =
        block_m == 64 and
        (num_epilogue_threads == 256 or num_epilogue_threads == 512);
    // AUTO mode replaces the official fixed ceiling with the padding-waste
    // criterion.  0 = off (bit-identical to official), 1 = on.
    const int swapab_auto = get_sm90_moe_weave_int_env("WEAVE_SWAPAB_AUTO", "DG_MOE_SWAPAB_AUTO", 0);
    if (swapab_auto != 0) {
        // Real measured lesson (S=16 +56.08%, S=32 +58.24%): returning false
        // here does NOT mean "fall back to official".  The official path keeps
        // swap_ab enabled for n<=default_max_load (24); disabling it degrades
        // the slot from 8 back to 64 and multiplies compute 8x.  AUTO must be
        // a superset of the official decision.  pad_frac only gates the wide
        // tile, via get_sm90_moe_effective_swapab_epi_wg.
        const bool official_ok = load.greater_than(0) and
                                 load.less_equal(default_max_load);
        const bool pad_ok = get_sm90_moe_swapab_pad_ok(load, block_m);
        return decode_split_n_path and (official_ok or pad_ok);
    }
    return decode_split_n_path and load.greater_than(0) and
           load.less_equal(max_load);
}

static int get_generic_num_experts_per_wave_for_mega_moe_sm90(
    const int& num_experts_per_rank, const int64_t& global_tokens, const int& num_topk,
    const int& num_experts, const int& intermediate_hidden, const int& block_m,
    const int& block_n, const int& num_sms) {
    const float expected_tokens_per_expert =
        static_cast<float>(global_tokens) * num_topk / num_experts;
    if (expected_tokens_per_expert < 1)
        return num_experts_per_rank;

    constexpr int kImbalanceFactor = 2;
    const int num_m_blocks = ceil_div(
        static_cast<int>(std::ceil(expected_tokens_per_expert)), block_m);
    const int num_n_blocks = (2 * intermediate_hidden) / block_n;
    const int num_l1_blocks_per_expert = num_m_blocks * num_n_blocks;
    const int min_num_experts_per_wave = num_l1_blocks_per_expert > 0
        ? ceil_div(kImbalanceFactor * num_sms, num_l1_blocks_per_expert) : 1;
    if (min_num_experts_per_wave >= num_experts_per_rank)
        return num_experts_per_rank;
    if (num_l1_blocks_per_expert >= num_sms)
        return min_num_experts_per_wave;

    const int max_num_experts_per_wave = std::min(
        num_experts_per_rank, min_num_experts_per_wave * 2);
    int best_num_experts_per_wave = min_num_experts_per_wave;
    float best_tail_ratio = -1.0f;
    for (int num_experts_per_wave = min_num_experts_per_wave;
         num_experts_per_wave <= max_num_experts_per_wave;
         ++num_experts_per_wave) {
        const int remainder = num_experts_per_rank % num_experts_per_wave;
        const float tail_ratio = remainder == 0
            ? 1.0f : static_cast<float>(remainder) / num_experts_per_wave;
        if (tail_ratio > best_tail_ratio) {
            best_tail_ratio = tail_ratio;
            best_num_experts_per_wave = num_experts_per_wave;
        }
    }
    return best_num_experts_per_wave;
}

static int get_num_experts_per_wave_for_mega_moe_sm90(
    const Sm90MoeLoad& load,
    const int& num_experts_per_rank, const int64_t& global_tokens, const int& num_topk,
    const int& num_experts, const int& intermediate_hidden, const int& block_m,
    const int& block_n, const int& num_sms) {
    if (block_m == 64 and (load.less_than(1) or load.greater_than(4))) {
        return num_experts_per_rank;
    }
    return get_generic_num_experts_per_wave_for_mega_moe_sm90(
        num_experts_per_rank, global_tokens, num_topk, num_experts,
        intermediate_hidden, block_m, block_n, num_sms);
}

static int normalize_num_experts_per_wave_for_mega_moe_sm90(
    const int num_experts_per_rank,
    const int requested_num_experts_per_wave) {
    DG_HOST_ASSERT(num_experts_per_rank > 0);
    DG_HOST_ASSERT(requested_num_experts_per_wave > 0 and
                   requested_num_experts_per_wave <= num_experts_per_rank);
    if (num_experts_per_rank % requested_num_experts_per_wave == 0)
        return requested_num_experts_per_wave;

    // The tuned schedules use exact divisors. For a generic, previously unseen
    // expert count, round upward to the first divisor so the fallback remains
    // legal without reducing the amount of work available in a wave.
    for (int candidate = requested_num_experts_per_wave + 1;
         candidate < num_experts_per_rank; ++ candidate) {
        if (num_experts_per_rank % candidate == 0)
            return candidate;
    }
    return num_experts_per_rank;
}

static std::pair<int, int> get_pipeline_config_for_mega_moe_sm90(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const bool& direct_l2_scatter_enabled = false,
    const int& default_num_stages = 0,
    const bool& swap_ab = false,
    const bool& require_exact_default_stages = false,
    const bool& is_linear2_phase = false,
    const int& num_ranks = 8,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    constexpr int kSmemAlignment = 1024;

    // Dispatch region (same as SM100, or unioned / omitted in split L2 when WEAVE_H20_CONFIG requests)
    const int smem_expert_count_size = align(
        num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_send_buffers_size = align(
        static_cast<int>(layout::Buffer(layout::Data(hidden), num_dispatch_warps, 1).get_num_bytes()),
        kSmemAlignment);
    const auto weave = weave_opt != nullptr ? *weave_opt : get_weave_sm90_spec();
    const bool is_fused = weave.enabled and weave.get_int("fused", 0) > 0;
    int smem_dispatch_size = smem_expert_count_size + smem_send_buffers_size;
    if (weave.enabled) {
        if (weave.get_int("l2_nodisp", 0) > 0 and not is_fused) {
            smem_dispatch_size = is_linear2_phase ? 0 : std::max(smem_expert_count_size, smem_send_buffers_size);
        } else if (weave.get_int("alias", 0) > 0) {
            smem_dispatch_size = std::max(smem_expert_count_size, smem_send_buffers_size);
        }
    }

    // C/D output region: max of L1 FP8 (single-buffered, BLOCK_N/2 post-SwiGLU)
    // and L2 BF16, then 1024-byte aligned (matches kernel's SMEM_CD_SIZE).
    const auto num_epilogue_warpgroups = num_epilogue_warps / 4;
    const auto wg_layout = layout::get_sm90_moe_warpgroup_layout(
        block_m, block_n, num_epilogue_warpgroups);
    const int wg_block_m = static_cast<int>(wg_layout.block_m);
    const int wg_block_n = static_cast<int>(wg_layout.block_n);
    const int smem_cd_l1 = num_epilogue_warpgroups * wg_block_m * (wg_block_n / 2);  // 1 byte/elem (FP8)
    const int interleave_pipe = resolve_sm90_fused_interleave_mode(weave);
    const int hc_pipe = weave.enabled ? weave.get_int("l1_hot_cold", weave.get_int("hot_cold", 0)) : 0;
    const bool use_scat_disp = weave.enabled and weave.is_scatter_role_disp();
    const bool use_hbm_scat = weave.enabled and weave.resolved_scatter_staging() == 2;
    const bool direct_l2_scatter =
        direct_l2_scatter_enabled and not use_scat_disp and not swap_ab and wg_block_n == 128;
    const bool use_fast_swap_l2 = weave.enabled and weave.get_int("fast_swap_l2", 0) > 0;
    const int l2_smem_stride_n =
        (use_fast_swap_l2 and swap_ab and wg_block_n == 64) ? (wg_block_n + 8) : wg_block_n;
    const int raw_cd_l2 = direct_l2_scatter ? 0 :
        num_epilogue_warpgroups * wg_block_m * l2_smem_stride_n *
            static_cast<int>(sizeof(nv_bfloat16));
    // Mirror of the device kScatStagingInDispatch: on the fused comm-owned SMEM
    // handoff the L2 scatter staging tile lives entirely in the dispatch scratch
    // region (padded to the tile), disjoint from the CD region.
    const bool scat_staging_in_dispatch = is_fused and use_scat_disp and not use_hbm_scat;
    if (scat_staging_in_dispatch) {
        const int raw_scat_l2 = num_epilogue_warpgroups * wg_block_m * wg_block_n *
            static_cast<int>(sizeof(nv_bfloat16));
        smem_dispatch_size = std::max(smem_dispatch_size, align(raw_scat_l2, kSmemAlignment));
    }
    const bool full_l2_smem_staging = (not use_scat_disp) or (use_hbm_scat and is_fused);
    const int smem_cd_l2 = full_l2_smem_staging
        ? raw_cd_l2
        : std::max(0, raw_cd_l2 - smem_dispatch_size);
    const int smem_cd_swap_l1 = swap_ab
        ? block_m * (block_n / 2) *
              (static_cast<int>(sizeof(float)) + static_cast<int>(sizeof(uint8_t)))
        : 0;
    const int eff_cd_l1 = (weave.enabled and not is_fused and is_linear2_phase) ? 0 : smem_cd_l1;
    const int eff_cd_l2 = (weave.enabled and not is_fused and not is_linear2_phase) ? 0 : smem_cd_l2;
    const int smem_cd = align(
        std::max(std::max(eff_cd_l1, eff_cd_l2), smem_cd_swap_l1),
        kSmemAlignment);

    // SF on SM90:
    //   * SFA per stage must hold one aligned BLOCK_M-float vector for every
    //     per-64-K L2 scale group (two for BK128, four for BK256)
    //   * SFB is loaded directly from global by the math warpgroup (block-(128,128)
    //     weight quantization), so no SMEM is reserved for it.
    const int smem_sfa_half_stride_bytes = align(block_m * static_cast<int>(sizeof(float)), 128);
    const int smem_sfa_per_stage =
        (block_k / 64) * smem_sfa_half_stride_bytes;
    // Per-stage: A tile + B tile + SFA tile. Weight SF is loaded directly.
    const int smem_per_stage = block_m * block_k + block_n * block_k +
                               smem_sfa_per_stage;

    // Barriers (8 bytes each):
    //   * dispatch: num_dispatch_warps
    //   * GEMM full + empty: 2 * num_stages
    //   * combine: 2 * num_epilogue_warps
    const bool use_dyn_sched = weave.enabled and (weave.get_int("dyn", 0) > 0 or weave.get_int("adapt_bm_dev", 0) > 0 or weave.get_int("mcast", 1) == 2 or weave.get_int("static_stride", 0) > 0 or interleave_pipe > 0 or hc_pipe > 0);
    const bool use_rank_cache = weave.enabled and
        (weave.get_int("rank_cache", 0) > 0 or weave.get_int("cache_rank_counts", 0) > 0) and
        (not is_linear2_phase or is_fused);
    const bool use_expert_cache = weave.enabled and
        (weave.get_int("compact", 0) > 0 or use_dyn_sched or use_rank_cache);
    const bool use_dedup_disp = weave.enabled and weave.get_int("dedup_disp", 0) > 0 and
                                (not is_linear2_phase or is_fused);
    const int num_experts_per_rank = std::max(1, num_experts / std::max(1, num_ranks));
    const int expert_cache_base_bytes =
        (7 * num_experts_per_rank + 19) * static_cast<int>(sizeof(uint32_t));
    const int expert_cache_rank_bytes = use_rank_cache
        ? (num_experts_per_rank * num_ranks * static_cast<int>(sizeof(uint16_t)))
        : 0;
    const int smem_expert_cache_size = use_expert_cache
        ? align(expert_cache_base_bytes + expert_cache_rank_bytes, 128)
        : 0;
    const int smem_dedup_fifo_size = use_dedup_disp ? (num_dispatch_warps * 16 * 32) : 0;

    const bool use_tail_fuse = weave.enabled and weave.get_int("tail_fuse", 0) > 0 and
                               not swap_ab and block_m == 64 and block_k == 128 and
                               wg_layout.split_n and wg_block_m == 64 and wg_block_n == 128 and use_expert_cache and
                               weave.get_int("mcast", 1) != 2;
    const int smem_tail_a_bytes = use_tail_fuse ? (2 * block_m * block_k) : 0;
    const int smem_tail_sfa_bytes = use_tail_fuse ? (2 * smem_sfa_per_stage) : 0;

    const bool use_meta_ring = weave.enabled and weave.get_int("meta_g", 0) > 0 and
                               (not is_linear2_phase or is_fused);
    const bool use_tsync_state = weave.enabled and is_fused and
                                 (weave.get_int("tile_sync", 0) > 0) and (not use_meta_ring);
    const bool use_scat_disp_bars = use_scat_disp and (is_linear2_phase or is_fused);
    const int smem_barriers_fixed =
        (num_dispatch_warps + 2 * num_epilogue_warps +
         (use_dyn_sched ? 16 : 0) +
         (use_tail_fuse ? 2 : 0) +
         (use_meta_ring ? 14 : (use_tsync_state ? 2 : 0)) +
         (use_scat_disp_bars ? 4 : 0)) * 8;
    const int smem_barriers_per_stage = 2 * 8;

    const int smem_fixed = smem_dispatch_size + smem_cd +
                           smem_tail_a_bytes + smem_tail_sfa_bytes +
                           smem_expert_cache_size + smem_dedup_fifo_size +
                           smem_barriers_fixed;

    const int max_num_stages = (smem_capacity - smem_fixed) /
                               (smem_per_stage + smem_barriers_per_stage);
    if (max_num_stages < 2)
        return {0, 0};
    const bool prefer_bn256_n_tile = block_n == 256;
    if (require_exact_default_stages and default_num_stages > max_num_stages)
        return {0, 0};
    const int preferred_num_stages = default_num_stages > 0
        ? std::min(default_num_stages, max_num_stages)
        : (prefer_bn256_n_tile ? std::min(4, max_num_stages) : 0);
    const int num_stages = preferred_num_stages > 0 ?
        preferred_num_stages : max_num_stages;
    if (num_stages < 2 or num_stages > max_num_stages)
        return {0, 0};
    return {num_stages,
            smem_fixed + num_stages * (smem_per_stage + smem_barriers_per_stage)};
}
