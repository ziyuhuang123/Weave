#pragma once

static Sm90MoeLaunchConfig select_mega_moe_sm90(
    const Sm90MoeHeuristicInput& input,
    const WeaveLaunchConfig* cfg = nullptr,
    const bool assert_legal = true) {
    const auto weave = get_weave_sm90_spec(&input, cfg);
    const WeaveSm90KnobSpec official_spec{};
    const auto hardware_profile = classify_sm90_moe_hardware(input.launch_num_sms);
    const auto shape_family = classify_sm90_moe_shape(
        input.hidden, input.intermediate_hidden, &weave);
    const auto load = get_sm90_moe_load(input);

    auto generic = make_generic_mega_moe_config_sm90(input, false, &official_spec);
    Sm90MoeLaunchConfig result {
        generic, generic,
        {}
    };
    result.l1.nmajor_schedule = false;

    // Shapes that cannot use the BN256 frontend fall back to the conservative
    // BN128 route before hardware-specific range tuning is applied.
    if (not is_sm90_moe_launch_config_legal(input, result, false, &official_spec)) {
        generic = make_generic_mega_moe_config_sm90(input, true, &official_spec);
        result.l1 = result.l2 = generic;
        result.l1.nmajor_schedule = false;
    }
    DG_HOST_ASSERT(is_sm90_moe_launch_config_legal(input, result, false, &official_spec));

    auto candidate = result;
    candidate.numerical.bf16_scaled_accum =
        hardware_profile == Sm90MoeHardwareProfile::HighSm and
        select_sm90_moe_high_sm_bf16_scaled_accum(shape_family, load);
    const auto tuning = select_sm90_moe_tuning(
        input, hardware_profile, shape_family, load, result);
    if (try_apply_sm90_moe_tuning(input, tuning, candidate, &official_spec) and
        is_sm90_moe_launch_config_legal(input, candidate, tuning.selected, &official_spec)) {
        result = candidate;
    }

    if (weave.enabled) {
        const int req_l1_bm = weave.get_int("l1_bm", 0);
        const int req_l2_bm = weave.get_int("l2_bm", 0);
        const bool decoupled_bm = (req_l1_bm > 0 and req_l2_bm > 0 and req_l1_bm != req_l2_bm);
        const bool is_fused = (weave.get_int("fused", 0) > 0) and not decoupled_bm;
        result.fused_single_kernel = is_fused;
        auto apply_phase = [&](MegaMoESM90Config& cfg, bool is_l2) {
            if (weave.get_int("adapt_bm_dev", 0) > 0) {
                if (not weave.has("bm")) cfg.block_m = 64;
                if (not weave.has("swap")) cfg.swap_ab = true;
            }
            const char* pfx_bm = is_l2 ? "l2_bm" : "l1_bm";
            // A fused single-kernel launch shares one BLOCK_M between GEMM1 and GEMM2:
            // a lone WEAVE_BLOCK_M_L1 or a lone WEAVE_BLOCK_M_L2 selects it for both
            // phases (setting both L1 and L2 to different values decouples them into
            // the split L1/L2 launch).  Both phases must resolve the same profile here,
            // because the fused pipeline depth below is min(L1 stages, L2 stages): an
            // L2 depth sized for the default BLOCK_M would starve the pre-barrier SMEM
            // that the Combine alias reuses.
            if (not is_l2 and is_fused and not weave.has("l1_bm") and weave.has("l2_bm"))
                pfx_bm = "l2_bm";
            if (is_l2 and is_fused and weave.has("l1_bm") and not weave.has("l2_bm"))
                pfx_bm = "l1_bm";
            const char* pfx_bn = is_l2 ? "l2_bn" : "l1_bn";
            const char* pfx_bk = is_l2 ? "l2_bk" : "l1_bk";
            const char* pfx_wgs = is_l2 ? "l2_wgs" : "l1_wgs";
            const char* pfx_st = is_l2 ? "l2_stages" : "l1_stages";
            const char* pfx_epw = is_l2 ? "l2_epw" : "l1_epw";
            const char* pfx_swap = is_l2 ? "l2_swap" : "l1_swap";

            if (weave.has("bm")) cfg.block_m = weave.get_int("bm", cfg.block_m);
            // Unified-skeleton relock: the skeleton's global tile keys
            // (bn / bk / swap / wgs) come from the default BLOCK_M=64 profile, not
            // an explicit user override.  When a public WEAVE_BLOCK_M_L1 / _L2 asks
            // this phase for a different BLOCK_M, those skeleton keys must yield
            // to the synchronous M -> blockN/K/swap/wgs lock below; otherwise a
            // BLOCK_M=128 phase keeps the BM=64 Swap-AB BN=256 4-WG tile and the
            // launch is illegal.  An explicit WEAVE_H20_CONFIG never sets
            // unified_skeleton, so its keys stay authoritative.
            const bool skeleton_relock = weave.unified_skeleton and weave.has(pfx_bm) and
                                    weave.get_int(pfx_bm, 0) != weave.get_int("bm", 64);
            const auto has_tile = [&](const char* key) {
                return weave.has(key) and not skeleton_relock;
            };
            if (weave.has(pfx_bm)) {
                cfg.block_m = weave.get_int(pfx_bm, cfg.block_m);
                // Synchronous M -> blockM profile lock when bn/swap/wgs are not
                // overridden.  BN is decided per phase from that phase's own (N, K)
                // (merged from 7e33e16): GEMM1 (N = 2I, K = H) and GEMM2 (N = H,
                // K = I) no longer share one BN decision -- each phase keeps the
                // widest BN its own N divides (the H20 golden shape keeps BN=256 on
                // both; shapes where only one phase divides 256 now differentiate).
                // BK stays at the machine-verified 128 unless pinned via l1_bk/l2_bk.
                const int phase_n = is_l2 ? input.hidden : 2 * input.intermediate_hidden;
                const bool can_phase_bn256 = (phase_n % 256 == 0);
                if (not has_tile("swap") and not weave.has(pfx_swap))
                    cfg.swap_ab = (cfg.block_m <= 32);
                if (not has_tile("bn") and not weave.has(pfx_bn))
                    cfg.block_n = (cfg.block_m >= 128 or not can_phase_bn256) ? 128 : 256;
                if (not has_tile("bk") and not weave.has(pfx_bk))
                    cfg.block_k = 128;
            }
            if (has_tile("bn")) cfg.block_n = weave.get_int("bn", cfg.block_n);
            if (weave.has(pfx_bn)) cfg.block_n = weave.get_int(pfx_bn, cfg.block_n);
            if (has_tile("bk")) cfg.block_k = weave.get_int("bk", cfg.block_k);
            if (weave.has(pfx_bk)) cfg.block_k = weave.get_int(pfx_bk, cfg.block_k);

            if (has_tile("swap")) cfg.swap_ab = weave.get_int("swap", cfg.swap_ab ? 1 : 0) > 0;
            if (weave.has(pfx_swap)) cfg.swap_ab = weave.get_int(pfx_swap, cfg.swap_ab ? 1 : 0) > 0;

            int wgs = cfg.num_epilogue_threads / 128;
            if (has_tile("wgs")) wgs = weave.get_int("wgs", wgs);
            if (weave.has(pfx_wgs)) wgs = weave.get_int(pfx_wgs, wgs);
            else if (not has_tile("wgs")) {
                if (cfg.swap_ab and (cfg.block_n / 64 == 2 or cfg.block_n / 64 == 4))
                    wgs = cfg.block_n / 64;
                else if (not cfg.swap_ab and cfg.block_m == 64 and cfg.block_n >= 256)
                    wgs = (cfg.block_n == 512) ? 4 : 2;
                else if (not cfg.swap_ab and cfg.block_m == 128 and cfg.block_n == 128)
                    wgs = 2;
            }
            if (not cfg.swap_ab and cfg.block_m == 64 and cfg.block_n == 512 and not weave.has(pfx_wgs))
                wgs = 4;
            cfg.num_epilogue_threads = wgs * 128;
            if (weave.has("epi_warps")) {
                const int ew = weave.get_int("epi_warps", wgs * 4);
                DG_HOST_ASSERT(ew > 0 and (ew % 4) == 0);
                wgs = ew / 4;
                cfg.num_epilogue_threads = wgs * 128;
            }

            const char* pfx_disp = is_l2 ? "l2_disp_warps" : "l1_disp_warps";
            const int req_d_mask = weave.get_int("d_mask_mode", 0);
            const bool non_swap_2wg_pipe = not cfg.swap_ab and cfg.block_m == 64 and
                cfg.block_n == 256 and wgs == 2 and weave.get_int("fp32_pipe", 0) > 0;
            const bool compact_fe = (cfg.block_n >= 256 or cfg.swap_ab or wgs == 4) and not non_swap_2wg_pipe;
            int disp_warps = compact_fe ? 2 : 4;
            if (req_d_mask > 0 and (not is_l2 or is_fused) and
                not weave.has("disp_warps") and not weave.has(pfx_disp)) {
                disp_warps = 6;
            }
            if (weave.has("dispatch_warps")) {
                disp_warps = weave.get_int("dispatch_warps", disp_warps);
            } else {
                // WEAVE_SCATTER_WARPS / WEAVE_REDUCE_WARPS size the CTA communication
                // warp group when WEAVE_DISPATCH_WARPS is unset: the scatter warps and
                // the (last) reduce warps must both fit into it.
                const int req_scat = (is_l2 or is_fused) ? weave.get_int("scatter_warps", 0) : 0;
                const int req_red = is_fused ? weave.resolved_comb_warps() : 0;
                int need = std::max(disp_warps, req_scat);
                if (req_red > 0) {
                    // The comm_owned SMEM engine only needs one scatter warp beside
                    // the Reduce warps, so R=1 keeps the V8 2-warp dispatch group --
                    // and with it the deeper TMA pipeline, because the dispatch
                    // send-buffer scratch grows with the dispatch warp count.  The
                    // HBM queue path keeps its wider floor: its Reduce warps also
                    // drain the queue.
                    const bool smem_stream = is_fused and weave.resolved_scatter_owner() == 1 and
                        weave.resolved_scatter_staging() == 1;
                    // v11: with WEAVE_SCATTER_WARPS unset every comm warp scatters and
                    // the Reduce warps are a subset of them (device kStreamGapReduce:
                    // they reduce in the scatter gaps), so R = 1 or 2 reuses W0/W1 of
                    // the V8 2-warp group instead of widening it to 4 warps (which cost
                    // registers and a TMA stage: R=2 measured +12.3% / +7.6% in v10).
                    const int floor = smem_stream
                        ? (req_scat == 0 ? std::max(2, req_red) : req_red + std::max(1, req_scat))
                        : (req_red <= 2 ? 4 : 8);
                    need = std::max(need, std::min(8, std::max(floor, req_scat + req_red)));
                }
                if (need > disp_warps)
                    disp_warps = need <= 4 ? 4 : 8;
            }
            if (weave.has("disp_warps"))
                disp_warps = weave.get_int("disp_warps", disp_warps);
            if (weave.has(pfx_disp))
                disp_warps = weave.get_int(pfx_disp, disp_warps);
            if (wgs == 4 and disp_warps > 2) {
                // Keep ALL four compute warpgroups whenever Hopper's quantized CTA
                // register grant can host them next to the requested comm warp group.
                // Mirrors the device budget in sm90_fp8_mega_moe.cuh (kNumDispatchRegisters
                // / kNumNonEpilogueRegisters / kNumEpilogueRegisters vs
                // kLaunchRegisterGrantUpperBound); dropping to 2 WGs also halves BN under
                // swap-AB, so it is the last resort, not the default.
                const int reg_bal = weave.get_int("reg_balance", 0);
                const int front_regs = weave.get_int("front_regs", reg_bal > 0 ? 40 : 0);
                const int non_epi_regs_ovr = weave.get_int("non_epi_regs", reg_bal > 0 ? 40 : 0);
                const int math_regs = weave.get_int("math_regs", 0);
                auto four_wg_regs_fit = [&](const int disp_try) {
                    const int disp_threads = disp_try * 32;
                    const int non_epi_warps_try = ((disp_try % 4) == 2) ? 2 : 4;
                    const int non_epi_threads = non_epi_warps_try * 32;
                    const int epi_threads = 512;
                    const int cta_threads = disp_threads + non_epi_threads + epi_threads;
                    const int grant = (65536 / cta_threads / 8) * 8 * cta_threads;
                    // Device expression is an if-else chain: with 512 epilogue threads the
                    // 192-thread / >=8-warp / boost-front branches are never reached.
                    const int d_regs = front_regs > 0 ? front_regs : (cta_threads > 640 ? 24 : 32);
                    const int ne_regs = (non_epi_warps_try == 2) ? d_regs
                        : (non_epi_regs_ovr > 0 ? non_epi_regs_ovr : 24);
                    const int e_regs = math_regs > 0 ? math_regs : (cta_threads > 640 ? 104 : 112);
                    return d_regs * disp_threads + ne_regs * non_epi_threads + e_regs * epi_threads <= grant;
                };
                // Ladder floor (merged from 7e33e16, adapted to the V9 stream
                // engine): never drop below the dispatch warp count published by
                // WEAVE_DISPATCH_WARPS, nor below the group the resolved Reduce
                // warps need (same sizing rule as above), so the emitted
                // WEAVE_REDUCE_WARPS / WEAVE_DISPATCH_WARPS defines always agree
                // with the launched thread layout.  Without it, R=4 could fall to
                // a 4-warp group with zero scatter warps left.
                int floor_w = 2;
                if (weave.has("dispatch_warps"))
                    floor_w = std::max(floor_w, weave.get_int("dispatch_warps", floor_w));
                if (is_fused and weave.resolved_comb_warps() > 0) {
                    const int req_red_f = weave.resolved_comb_warps();
                    const int req_scat_f = weave.get_int("scatter_warps", 0);
                    const bool smem_stream_f = weave.resolved_scatter_owner() == 1 and
                        weave.resolved_scatter_staging() == 1;
                    const int need_f = smem_stream_f
                        ? (req_scat_f == 0 ? std::max(2, req_red_f) : req_red_f + std::max(1, req_scat_f))
                        : (req_red_f <= 2 ? 4 : 8);
                    floor_w = std::max(floor_w, std::min(8, need_f));
                }
                int keep_disp = 0;
                for (int cand : {disp_warps, 4, 2}) {
                    if (cand >= floor_w and cand <= disp_warps and four_wg_regs_fit(cand)) { keep_disp = cand; break; }
                }
                if (keep_disp > 0) {
                    disp_warps = keep_disp;
                } else if (weave.has("dispatch_warps") or weave.has("scatter_warps") or weave.has("disp_warps") or
                           weave.has("comb_warps")) {
                    wgs = 2;
                    cfg.num_epilogue_threads = wgs * 128;
                } else {
                    disp_warps = 2;
                }
            }
            // Swap-AB puts the token dimension on WGMMA N with WG_BLOCK_N == 64:
            // keep BLOCK_N == 64 * wgs unless BLOCK_N was given explicitly
            // (e.g. ADAPT_BM's BN256 profile once wgs is forced to 2 -> BN128).
            if (cfg.swap_ab and cfg.block_n != 64 * wgs and
                not has_tile("bn") and not weave.has(pfx_bn) and (wgs == 2 or wgs == 4))
                cfg.block_n = 64 * wgs;

            int non_epi_warps = ((disp_warps % 4) == 2) ? 2 : 4;
            if (weave.has("non_epi_warps"))
                non_epi_warps = weave.get_int("non_epi_warps", non_epi_warps);

            cfg.num_dispatch_threads = disp_warps * 32;
            cfg.num_non_epilogue_threads = non_epi_warps * 32;

            if (weave.has("direct_l2"))
                cfg.direct_l2_scatter = weave.get_int("direct_l2", 0) > 0;
            const int ilv_req = resolve_sm90_fused_interleave_mode(weave);
            if ((weave.get_int("dedup_scat", 0) > 0 and ilv_req == 0) or weave.is_scatter_role_disp())
                cfg.direct_l2_scatter = false;
            if (cfg.swap_ab or (cfg.block_n / wgs) != 128)
                cfg.direct_l2_scatter = false;

            if (not is_l2 and weave.has("l1_nmajor"))
                cfg.nmajor_schedule = weave.get_int("l1_nmajor", 0) > 0;
            if (is_l2 and weave.has("l2_nmajor"))
                cfg.nmajor_schedule = weave.get_int("l2_nmajor", 0) > 0;
            if (weave.has("cleanup"))
                cfg.one_warp_cleanup = weave.get_int("cleanup", 0) > 0;

            if (weave.has("epw"))
                cfg.num_experts_per_wave = normalize_num_experts_per_wave_for_mega_moe_sm90(
                    input.num_experts_per_rank,
                    std::clamp(weave.get_int("epw", cfg.num_experts_per_wave), 1, input.num_experts_per_rank));
            if (weave.has(pfx_epw))
                cfg.num_experts_per_wave = normalize_num_experts_per_wave_for_mega_moe_sm90(
                    input.num_experts_per_rank,
                    std::clamp(weave.get_int(pfx_epw, cfg.num_experts_per_wave), 1, input.num_experts_per_rank));

            cfg.sf_pool_stride_tokens = layout::nv_moe::get_num_sf_ring_tokens(
                cfg.num_max_pool_tokens, std::max(cfg.block_m, 64));

            bool explicit_stages = weave.has("stages") or weave.has(pfx_st);
            int req_stages = cfg.num_stages;
            if (weave.has("stages")) req_stages = weave.get_int("stages", req_stages);
            if (weave.has(pfx_st)) req_stages = weave.get_int(pfx_st, req_stages);
            if (explicit_stages and req_stages == 0) {
                const int phase_k = is_fused
                    ? std::max(input.hidden, input.intermediate_hidden)
                    : (is_l2 ? input.intermediate_hidden : input.hidden);
                const int k_tiles = std::max(2, phase_k / cfg.block_k);
                const int max_auto_st = weave.get_int("max_st", 6);
                const int target_st = std::min(k_tiles, max_auto_st);
                const auto [max_st, max_smem] = get_pipeline_config_for_mega_moe_sm90(
                    SM90ArchSpec::smem_capacity,
                    input.num_experts, input.hidden,
                    cfg.block_m, cfg.block_n, cfg.block_k,
                    cfg.num_dispatch_threads / 32, cfg.num_epilogue_threads / 32,
                    cfg.direct_l2_scatter,
                    target_st,
                    cfg.swap_ab,
                    false,
                    is_l2,
                    input.num_ranks,
                    &weave);
                DG_HOST_ASSERT(max_st >= 2 and max_smem > 0);
                cfg.num_stages = max_st;
                cfg.smem_size = max_smem;
            } else {
                const auto [st, smem] = get_pipeline_config_for_mega_moe_sm90(
                    SM90ArchSpec::smem_capacity,
                    input.num_experts, input.hidden,
                    cfg.block_m, cfg.block_n, cfg.block_k,
                    cfg.num_dispatch_threads / 32, cfg.num_epilogue_threads / 32,
                    cfg.direct_l2_scatter,
                    req_stages,
                    cfg.swap_ab,
                    false,
                    is_l2,
                    input.num_ranks,
                    &weave);
                DG_HOST_ASSERT(st >= 2 and smem > 0);
                cfg.num_stages = st;
                cfg.smem_size = smem;
            }
        };
        apply_phase(result.l1, false);
        apply_phase(result.l2, true);
        if (decoupled_bm) {
            // L1 writes the post-SwiGLU SF that L2 reads: both phases must agree on
            // the SF pool stride (the larger of the two BLOCK_M-derived strides).
            const int sf_stride = std::max(result.l1.sf_pool_stride_tokens, result.l2.sf_pool_stride_tokens);
            result.l1.sf_pool_stride_tokens = result.l2.sf_pool_stride_tokens = sf_stride;
        }
        if (is_fused) {
            // Ensure identical CTA pipeline geometry between L1 and L2 in Fused mode
            result.l1.direct_l2_scatter = result.l2.direct_l2_scatter;
            result.l1.one_warp_cleanup = result.l2.one_warp_cleanup;
            result.l2.block_m = result.l1.block_m;
            result.l2.block_n = result.l1.block_n;
            result.l2.block_k = result.l1.block_k;
            result.l2.swap_ab = result.l1.swap_ab;
            result.l2.num_dispatch_threads = result.l1.num_dispatch_threads;
            result.l2.num_non_epilogue_threads = result.l1.num_non_epilogue_threads;
            result.l2.num_epilogue_threads = result.l1.num_epilogue_threads;
            result.l2.num_experts_per_wave = result.l1.num_experts_per_wave;
            const auto [f_st, f_smem] = get_pipeline_config_for_mega_moe_sm90(
                SM90ArchSpec::smem_capacity,
                input.num_experts, input.hidden,
                result.l1.block_m, result.l1.block_n, result.l1.block_k,
                result.l1.num_dispatch_threads / 32, result.l1.num_epilogue_threads / 32,
                result.l2.direct_l2_scatter,
                std::min(result.l1.num_stages, result.l2.num_stages),
                result.l1.swap_ab,
                false,
                false,
                input.num_ranks,
                &weave);
            DG_HOST_ASSERT(f_st >= 2 and f_smem > 0);
            result.l1.num_stages = result.l2.num_stages = f_st;
            result.l1.smem_size = result.l2.smem_size = f_smem;
        }
        if (weave.get_int("adapt_bm_dev", 0) > 0 and not weave.has("bf16_acc"))
            result.numerical.bf16_scaled_accum = true;
        if (weave.has("bf16_acc"))
            result.numerical.bf16_scaled_accum = weave.get_int("bf16_acc", 0) > 0;
        // assert_legal=false is the resolve-only path: it returns the resolved
        // config (legal or not) so the caller can check the jointly agreed launch
        // before any rank starts a collective kernel. The decision itself is
        // rank-consistent (global load), so an illegal combination raises the same
        // error on every rank instead of one rank throwing while another launches
        // and waits forever (the S=1 idle-rank hang).
        if (assert_legal) {
            if (not is_sm90_moe_launch_config_legal(input, result, true, &weave)) {
                std::cerr << "[SM90_MOE_ILLEGAL_CFG] weave=" << weave.raw
                          << " fused=" << result.fused_single_kernel
                          << " l1_legal=" << is_sm90_moe_phase_config_legal(input, result.l1, 2 * input.intermediate_hidden, true, false, &weave)
                          << " l2_legal=" << is_sm90_moe_phase_config_legal(input, result.l2, input.hidden, true, true, &weave)
                          << " padded_sf=" << input.num_padded_sf_pool_tokens
                          << " l1=" << result.l1
                          << " l2=" << result.l2
                          << " bf16_acc=" << result.numerical.bf16_scaled_accum
                          << std::endl;
            }
            if (not is_sm90_moe_launch_config_legal(input, result, true, &weave)) {
                // Rank-consistent text: the resolved geometry comes from the global
                // load, so every rank reports the same reason and none launches.
                const auto reason = std::format(
                    "WEAVE_H20_CONFIG produced an illegal SM90 MegaMoE launch configuration: "
                    "resolved BLOCK_M={}, BLOCK_N={}, epilogue_warpgroups={}, swap_ab={}. "
                    "Swap-AB needs (BLOCK_N=128, 2 warpgroups) or the wide (BLOCK_N=256, "
                    "4 warpgroups); without swap-AB, BLOCK_M=64 with BLOCK_N=256 needs 2 "
                    "warpgroups. Pin the geometry explicitly (e.g. add swap=0,bm=64, or "
                    "wgs=4 for the wide swap-AB tile) or use a config validated for this "
                    "shape. weave={}",
                    result.l1.block_m, result.l1.block_n,
                    result.l1.num_epilogue_threads / 128, result.l1.swap_ab, weave.raw);
                DG_HOST_UNREACHABLE(reason.c_str());
            }
        }
    }

    if (deep_jit::get_env<int>("WEAVE_JIT_DEBUG", 0) or deep_jit::get_env<int>("WEAVE_PRINT_CONFIGS", 0)) {
        const auto key = std::format(
            "Sm90MoeLaunchConfig(num_ranks={}, num_experts={}, hidden={}, intermediate_hidden={}, num_max_tokens_per_rank={}, num_tokens={}, num_topk={}, weave={})",
            input.num_ranks, input.num_experts, input.hidden,
            input.intermediate_hidden, input.num_max_tokens_per_rank,
            input.num_tokens, input.num_topk, weave.raw);
        static std::unordered_set<std::string> printed;
        if (printed.count(key) == 0) {
            std::cout << key << ": profile=" << static_cast<int>(hardware_profile)
                      << ", shape_family=" << static_cast<int>(shape_family)
                      << ", l1=" << result.l1
                      << ", l2=" << result.l2
                      << ", bf16_scaled_accum=" << result.numerical.bf16_scaled_accum
                      << std::endl;
            printed.insert(key);
        }
    }
    return result;
}
