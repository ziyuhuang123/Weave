#pragma once

struct Sm90MoePhaseTuning {
    int block_m, block_n, block_k;
    int num_experts_per_wave, num_stages;
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;
    bool direct_l2_scatter, nmajor_schedule, one_warp_cleanup, swap_ab;
};

struct Sm90MoeScheduleTuning {
    bool selected;
    Sm90MoePhaseTuning l1, l2;
};

static Sm90MoePhaseTuning make_sm90_moe_phase_tuning(
    const MegaMoESM90Config& config) {
    return {
        config.block_m, config.block_n, config.block_k,
        config.num_experts_per_wave, config.num_stages,
        config.num_dispatch_threads, config.num_non_epilogue_threads,
        config.num_epilogue_threads,
        config.direct_l2_scatter, config.nmajor_schedule,
        config.one_warp_cleanup, config.swap_ab,
    };
}

static void set_sm90_moe_specialized_phase_tuning(
    Sm90MoePhaseTuning& tuning,
    const int block_n,
    const int block_k,
    const int num_experts_per_wave,
    const int num_stages) {
    tuning.block_m = 64;
    tuning.block_n = block_n;
    tuning.block_k = block_k;
    tuning.num_experts_per_wave = num_experts_per_wave;
    tuning.num_stages = num_stages;
    tuning.num_dispatch_threads = block_n >= 256 ? 64 : 128;
    tuning.num_non_epilogue_threads = block_n >= 256 ? 64 : 128;
    tuning.num_epilogue_threads = block_n >= 256 ? block_n : 128;
    tuning.direct_l2_scatter = false;
    tuning.nmajor_schedule = false;
    tuning.one_warp_cleanup = false;
    tuning.swap_ab = false;
}

static int derive_sm90_moe_tuned_epw(
    const int num_experts_per_rank,
    const int target_num_experts_per_wave) {
    const int requested = std::min(
        num_experts_per_rank, target_num_experts_per_wave);
    return normalize_num_experts_per_wave_for_mega_moe_sm90(
        num_experts_per_rank, requested);
}

static Sm90MoeScheduleTuning make_sm90_moe_schedule_tuning(
    const Sm90MoeLaunchConfig& generic) {
    return {
        false,
        make_sm90_moe_phase_tuning(generic.l1),
        make_sm90_moe_phase_tuning(generic.l2),
    };
}

static bool uses_sm90_moe_bn256_frontend(
    const Sm90MoePhaseTuning& tuning) {
    return tuning.block_m == 64 and tuning.block_n == 256;
}

static Sm90MoeScheduleTuning select_sm90_moe_low_sm_tuning(
    const Sm90MoeHeuristicInput& input,
    const Sm90MoeShapeFamily shape_family,
    const Sm90MoeLoad& load,
    Sm90MoeScheduleTuning tuning) {
    if (shape_family == Sm90MoeShapeFamily::Compact and
        load.greater_than(8) and load.less_than(16)) {
        const int tuned_epw = derive_sm90_moe_tuned_epw(
            input.num_experts_per_rank, 16);
        tuning.selected = true;
        tuning.l1.num_experts_per_wave = tuned_epw;
        tuning.l2.num_experts_per_wave = tuned_epw;
    }

    if (not uses_sm90_moe_bn256_frontend(tuning.l1) or
        not uses_sm90_moe_bn256_frontend(tuning.l2))
        return tuning;

    int target_epw = 0;
    int num_stages = 4;
    bool direct_l2_scatter = false;
    bool l2_nmajor = false;
    bool one_warp_cleanup = false;
    bool range_selected = false;

    if (shape_family == Sm90MoeShapeFamily::Compact) {
        if (load.in_open_closed(16, 32)) {
            range_selected = true;
            num_stages = 5;
            direct_l2_scatter = true;
            one_warp_cleanup = true;
        } else if (load.greater_than(48) and load.less_than(96)) {
            range_selected = true;
            direct_l2_scatter = true;
            num_stages = 4;
        } else if (load.in_closed(96, 160)) {
            range_selected = true;
            target_epw = 8;
            num_stages = 5;
            direct_l2_scatter = true;
            one_warp_cleanup = true;
        } else if (load.in_open_closed(160, 384)) {
            range_selected = true;
            target_epw = 16;
            num_stages = 5;
            direct_l2_scatter = true;
            l2_nmajor = load.greater_equal(256);
        } else if (load.greater_than(384)) {
            range_selected = true;
            target_epw = 32;
            num_stages = 5;
            direct_l2_scatter = true;
            l2_nmajor = true;
        }
    } else if (shape_family == Sm90MoeShapeFamily::Wide) {
        if (load.in_open_closed(16, 48)) {
            range_selected = true;
            target_epw = 16;
        } else if (load.in_open_closed(48, 96)) {
            range_selected = true;
            target_epw = input.num_experts_per_rank;
            num_stages = 5;
            direct_l2_scatter = true;
            one_warp_cleanup = false;
        } else if (load.in_open_closed(96, 192)) {
            range_selected = true;
            target_epw = input.num_experts_per_rank;
            num_stages = 5;
            direct_l2_scatter = true;
            one_warp_cleanup = true;
        } else if (load.in_open_closed(192, 384)) {
            range_selected = true;
            target_epw = input.num_experts_per_rank;
            direct_l2_scatter = true;
        } else if (load.greater_than(384)) {
            range_selected = true;
            target_epw = input.num_experts_per_rank;
            num_stages = 5;
            direct_l2_scatter = true;
        }
    }

    if (not range_selected)
        return tuning;

    tuning.selected = true;
    if (target_epw > 0) {
        const int tuned_epw = derive_sm90_moe_tuned_epw(
            input.num_experts_per_rank, target_epw);
        tuning.l1.num_experts_per_wave = tuned_epw;
        tuning.l2.num_experts_per_wave = tuned_epw;
    }
    tuning.l1.num_stages = tuning.l2.num_stages = num_stages;
    tuning.l1.direct_l2_scatter = tuning.l2.direct_l2_scatter =
        direct_l2_scatter;
    tuning.l1.nmajor_schedule = false;
    tuning.l2.nmajor_schedule = l2_nmajor;
    tuning.l1.one_warp_cleanup = tuning.l2.one_warp_cleanup =
        one_warp_cleanup;
    return tuning;
}

static Sm90MoeScheduleTuning select_sm90_moe_high_sm_tuning(
    const Sm90MoeHeuristicInput& input,
    const Sm90MoeShapeFamily shape_family,
    const Sm90MoeLoad& load,
    Sm90MoeScheduleTuning tuning) {
    int l1_block_n = 256, l1_block_k = 128, l1_epw = 0, l1_stages = 0;
    int l2_block_n = 256, l2_block_k = 128, l2_epw = 0, l2_stages = 0;
    bool l1_nmajor = false, one_warp_cleanup = false;
    bool specialized = false;

    if (shape_family == Sm90MoeShapeFamily::Compact) {
        if (load.in_open_closed(12, 32)) {
            specialized = true;
            l1_epw = l2_epw = 4;
            l1_stages = l2_stages = 3;
        } else if (load.in_open_closed(128, 256)) {
            specialized = true;
            l1_epw = l2_epw = 32;
            l1_stages = l2_stages = 4;
        } else if (load.greater_than(1024)) {
            specialized = true;
            l1_epw = l2_epw = 32;
            l1_stages = l2_stages = 4;
        }
    } else if (shape_family == Sm90MoeShapeFamily::Wide) {
        if (load.in_open_closed(8, 24)) {
            specialized = true;
            l1_block_n = 512;
            l1_epw = l2_epw = 16;
            l1_stages = 2;
            l2_stages = 3;
        } else if (load.in_open_closed(24, 48)) {
            specialized = true;
            l1_block_k = 256;
            l1_epw = 8;
            l2_epw = 48;
            l1_stages = 2;
            l2_stages = 3;
        } else if (load.in_open_closed(48, 96)) {
            specialized = true;
            l1_block_n = 512;
            l1_epw = l2_epw = 16;
            l1_stages = 2;
            l2_stages = 3;
            l1_nmajor = true;
        } else if (load.in_open_closed(96, 192)) {
            specialized = true;
            l1_block_n = 512;
            l1_epw = l2_epw = 16;
            l1_stages = 2;
            l2_stages = 3;
            l1_nmajor = true;
            one_warp_cleanup = true;
        } else if (load.greater_than(192)) {
            specialized = true;
            l1_block_n = 512;
            l1_epw = l2_epw = 16;
            l1_stages = 2;
            l2_stages = 3;
            one_warp_cleanup = true;
        }
    }
    if (not specialized)
        return tuning;

    l1_epw = derive_sm90_moe_tuned_epw(
        input.num_experts_per_rank, l1_epw);
    l2_epw = derive_sm90_moe_tuned_epw(
        input.num_experts_per_rank, l2_epw);
    tuning.selected = true;
    set_sm90_moe_specialized_phase_tuning(
        tuning.l1, l1_block_n, l1_block_k, l1_epw, l1_stages);
    set_sm90_moe_specialized_phase_tuning(
        tuning.l2, l2_block_n, l2_block_k, l2_epw, l2_stages);
    tuning.l1.nmajor_schedule = l1_nmajor;
    tuning.l2.nmajor_schedule = true;
    tuning.l2.one_warp_cleanup = one_warp_cleanup;
    return tuning;
}

static Sm90MoeScheduleTuning select_sm90_moe_tuning(
    const Sm90MoeHeuristicInput& input,
    const Sm90MoeHardwareProfile hardware_profile,
    const Sm90MoeShapeFamily shape_family,
    const Sm90MoeLoad& load,
    const Sm90MoeLaunchConfig& generic) {
    auto tuning = make_sm90_moe_schedule_tuning(generic);
    if (hardware_profile == Sm90MoeHardwareProfile::LowSm) {
        return select_sm90_moe_low_sm_tuning(
            input, shape_family, load, tuning);
    }
    if (hardware_profile == Sm90MoeHardwareProfile::HighSm) {
        return select_sm90_moe_high_sm_tuning(
            input, shape_family, load, tuning);
    }
    return tuning;
}

static bool try_materialize_sm90_moe_phase_tuning(
    const Sm90MoeHeuristicInput& input,
    MegaMoESM90Config& config,
    const Sm90MoePhaseTuning& tuning,
    const bool is_linear2_phase = false,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    config.block_m = tuning.block_m;
    config.block_n = tuning.block_n;
    config.block_k = tuning.block_k;
    config.num_experts_per_wave = tuning.num_experts_per_wave;
    config.num_sms = input.launch_num_sms;
    config.num_dispatch_threads = tuning.num_dispatch_threads;
    config.num_non_epilogue_threads = tuning.num_non_epilogue_threads;
    config.num_epilogue_threads = tuning.num_epilogue_threads;
    config.direct_l2_scatter = tuning.direct_l2_scatter;
    config.nmajor_schedule = tuning.nmajor_schedule;
    config.one_warp_cleanup = tuning.one_warp_cleanup;
    config.swap_ab = tuning.swap_ab;
    config.sf_pool_stride_tokens = layout::nv_moe::get_num_sf_ring_tokens(
        config.num_max_pool_tokens, std::max(config.block_m, 64));

    const auto weave = weave_opt != nullptr ? *weave_opt : get_weave_sm90_spec(input);
    const bool strict_stages = not weave.enabled;
    const auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe_sm90(
        SM90ArchSpec::smem_capacity,
        input.num_experts, input.hidden,
        config.block_m, config.block_n, config.block_k,
        config.num_dispatch_threads / 32, config.num_epilogue_threads / 32,
        config.direct_l2_scatter,
        tuning.num_stages,
        config.swap_ab,
        strict_stages,
        is_linear2_phase,
        input.num_ranks,
        &weave);
    if (num_stages == 0 or smem_size == 0)
        return false;
    config.num_stages = num_stages;
    config.smem_size = smem_size;
    return true;
}

static bool try_apply_sm90_moe_tuning(
    const Sm90MoeHeuristicInput& input,
    Sm90MoeScheduleTuning tuning,
    Sm90MoeLaunchConfig& config,
    const WeaveSm90KnobSpec* weave_opt = nullptr) {
    if (not tuning.selected)
        return true;
    return try_materialize_sm90_moe_phase_tuning(input, config.l1, tuning.l1, false, weave_opt) and
           try_materialize_sm90_moe_phase_tuning(input, config.l2, tuning.l2, true, weave_opt);
}
