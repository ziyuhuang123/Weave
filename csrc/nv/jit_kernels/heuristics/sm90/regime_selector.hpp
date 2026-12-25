#pragma once

// Single 1-line switch to enable __AUTO__ regime selection out-of-the-box when
// both WEAVE_FORCE_OFFICIAL and WEAVE_H20_CONFIG are unset.
#ifndef SM90_MOE_ENABLE_AUTO_REGIME
#define SM90_MOE_ENABLE_AUTO_REGIME 0
#endif

struct WeaveSm90AutoRegimeSelector {
    static constexpr bool kEnableAutoDefault = (SM90_MOE_ENABLE_AUTO_REGIME != 0);

    // R0: Ultra-sparse decode (routed_tokens <= num_experts or global_tokens <= 4/rank)
    static constexpr const char* kDecodeHighDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=16,bn=128,bk=128,wgs=2,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,dedup_scat=1,reg_comb=1";
    static constexpr const char* kDecodeLowDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=16,bn=128,bk=128,wgs=2,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,reg_comb=1";

    // R1: Small-batch / short-prefill (num_experts < routed_tokens <= 8 * num_experts)
    static constexpr const char* kSmallCompactHighDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=16,bn=128,bk=128,wgs=2,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,dedup_scat=1,reg_comb=1";
    static constexpr const char* kSmallCompactLowDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=16,bn=128,bk=128,wgs=2,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,reg_comb=1";
    static constexpr const char* kSmallWideHighDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=16,bn=256,bk=128,wgs=4,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,dedup_scat=1,reg_comb=1";
    static constexpr const char* kSmallWideLowDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,reg_comb=1";

    // R2: Medium prefill / crossover (8 * num_experts < routed_tokens <= 64 * num_experts)
    static constexpr const char* kMidShallowK =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=64,bn=256,bk=128,wgs=2,disp_warps=6,bf16_acc=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,dedup_scat=1,reg_comb=1";
    static constexpr const char* kMidSwapBm32HighDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,dedup_scat=1,reg_comb=1";
    static constexpr const char* kMidSwapBm32LowDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=32,bn=256,bk=128,wgs=4,swap=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,reg_comb=1";

    // R3: Compute-bound / heavy prefill (routed_tokens > 64 * num_experts)
    // BN=256 fused tiers carry the same measured H20 Swap-AB engine as the pure
    // 21-knob skeleton: 4 compute WGs, N-major L1+L2, swap_pipe=0, no bf16
    // accumulation.  WEAVE_SWIZZLE_TILES stays unset because the 2D group raster
    // measured slower once l1_nmajor/l2_nmajor were restored (S=1024: 2238 us ->
    // 2196 us with the swizzle off); it remains available for other shapes.
    static constexpr const char* kLargeShallowKBm128 =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=128,bn=128,bk=128,wgs=2,disp_warps=6,bf16_acc=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,dedup_scat=1,reg_comb=1";
    static constexpr const char* kLargeFusedBn256HighDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=64,adapt_bm=1,bf16_acc=0,bn=256,bk=128,wgs=2,swap=0,scat_disp=1,comb_warps=2,l1_nmajor=1,l2_nmajor=1,stages=0,fp32_pipe=3,hybrid_tail=24,tail_fuse=24,taskq_lag=8,rank_cache=1,fast_clean=1,fast_pull=1,dedup_disp=1,dedup_tier=1,reg_comb=1,fast_comb=1,all_idle_comb=1";
    static constexpr const char* kLargeFusedBn256LowDup =
        "fast_host=1,fused=1,compact=1,dyn=1,alias=1,bm=64,adapt_bm=1,bf16_acc=0,bn=256,bk=128,wgs=2,swap=0,scat_disp=1,comb_warps=2,l1_nmajor=1,l2_nmajor=1,stages=0,fp32_pipe=3,hybrid_tail=24,tail_fuse=24,taskq_lag=8,rank_cache=1,fast_clean=1,fast_pull=1,dedup_disp=1,dedup_tier=1,reg_comb=1,fast_comb=1,all_idle_comb=1";
    static constexpr const char* kLargeSplitL1Bn512 =
        "fast_host=1,dyn=1,alias=1,l2_nodisp=1,bm=64,l1_bn=512,l1_wgs=4,l2_bn=256,l2_wgs=2,bk=128,disp_warps=4,bf16_acc=1,direct_l2=1,l2_nmajor=1,cleanup=1,stages=0,pipe_wgmma=1,fast_pull=1,dedup_disp=1,reg_comb=1";

    // Conservative fallback when BN=256 divisibility is unavailable
    static constexpr const char* kFallbackBn128 =
        "fast_host=1,fused=1,alias=1,bm=64,bn=128,bk=128,wgs=1,disp_warps=4,stages=0,pipe_wgmma=1,fast_pull=1,reg_comb=1";
};

static WeaveSm90KnobSpec make_weave_sm90_auto_spec(
    const Sm90MoeHeuristicInput& input,
    const bool force_enable = false,
    const WeaveLaunchConfig* cfg = nullptr) {
    if (not WeaveSm90AutoRegimeSelector::kEnableAutoDefault and not force_enable)
        return {};
    if (input.launch_num_sms < 2 or input.num_ranks < 2 or
        input.num_experts_per_rank <= 0 or
        input.num_topk <= 0 or input.num_topk > 32 or
        input.hidden <= 0 or input.hidden > 8192 or input.hidden % 256 != 0 or
        input.intermediate_hidden <= 0 or input.intermediate_hidden % 128 != 0 or
        input.num_experts <= 0 or input.num_experts > 2048)
        return {};

    const bool can_bn256 =
        ((2 * input.intermediate_hidden) % 256 == 0) and (input.hidden % 256 == 0);
    if (not can_bn256)
        return parse_weave_sm90_spec_string(WeaveSm90AutoRegimeSelector::kFallbackBn128, cfg);

    // Global (rank-consistent) quantities: the auto regime picks a whole config
    // string, so a local token count would make idle/uneven ranks select different
    // kernels for the same collective launch.
    const int64_t global_tokens = input.global_tokens();
    const int64_t routed_tokens = global_tokens * input.num_topk;
    const int64_t num_experts = static_cast<int64_t>(input.num_experts);
    const bool high_dup_topk = (input.num_topk * 2) > input.num_ranks;
    const bool shallow_k = input.intermediate_hidden <= 512;
    const bool wide_expert = input.intermediate_hidden >= 2048;

    const char* selected_cfg = nullptr;
    if (global_tokens <= 4 * input.num_ranks or routed_tokens <= num_experts) {
        selected_cfg = high_dup_topk
            ? WeaveSm90AutoRegimeSelector::kDecodeHighDup
            : WeaveSm90AutoRegimeSelector::kDecodeLowDup;
    } else if (routed_tokens <= 8 * num_experts) {
        if (not wide_expert) {
            selected_cfg = high_dup_topk
                ? WeaveSm90AutoRegimeSelector::kSmallCompactHighDup
                : WeaveSm90AutoRegimeSelector::kSmallCompactLowDup;
        } else {
            selected_cfg = high_dup_topk
                ? WeaveSm90AutoRegimeSelector::kSmallWideHighDup
                : WeaveSm90AutoRegimeSelector::kSmallWideLowDup;
        }
    } else if (routed_tokens <= 64 * num_experts) {
        if (shallow_k) {
            selected_cfg = WeaveSm90AutoRegimeSelector::kMidShallowK;
        } else {
            selected_cfg = high_dup_topk
                ? WeaveSm90AutoRegimeSelector::kMidSwapBm32HighDup
                : WeaveSm90AutoRegimeSelector::kMidSwapBm32LowDup;
        }
    } else {
        if (shallow_k) {
            selected_cfg = WeaveSm90AutoRegimeSelector::kLargeShallowKBm128;
        } else {
            selected_cfg = high_dup_topk
                ? WeaveSm90AutoRegimeSelector::kLargeFusedBn256HighDup
                : WeaveSm90AutoRegimeSelector::kLargeFusedBn256LowDup;
        }
    }
    return parse_weave_sm90_spec_string(selected_cfg, cfg);
}

// First non-empty value among a new public name and its legacy aliases.
static const char* weave_env_first(std::initializer_list<const char*> names,
                                   const WeaveLaunchConfig* cfg = nullptr) {
    for (const char* name : names) {
        const char* v = WeaveSm90KnobSpec::lookup_env(cfg, name);
        if (v != nullptr and *v != '\0')
            return v;
    }
    return nullptr;
}

// v13 WEAVE_ADAPT_GEMM_CONFIG: host-side whole-tuple GEMM1 + GEMM2 selection.
//
// A "GEMM config tuple" is the complete per-phase GEMM geometry
//   (BM, BN, BK, swap_ab, #math WGs, smem stages, bf16_scaled_accum, setmaxnreg),
// named by its BM (the value WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG accept):
//   64  -> canonical Swap-AB 4-WG tile: BM=64, BN=256, BK=128, swap, 4 math WGs
//          (512 epilogue threads), 4 TMA stages, 96-register math WGs.
//   128 -> non-swap 2-WG tile: BM=128, BN=128, BK=128, no swap, 2 math WGs
//          (256 epilogue threads), max legal stages, 128-register math WGs.
//   16 / 32 -> Swap-AB small-M tiles (BN = widest of 256/128 the phase N divides).
// BK, stages and setmaxnreg are not separate knobs: BK is 128, stages are the
// SMEM-budget maximum for that tile, and the register split is the device's
// max legal setmaxnreg for that thread layout (kDefault*Registers), so pinning
// the BM pins the whole tuple.  fp32 accumulation (bf16_scaled_accum = 0) on
// every tuple, as the skeleton bakes bf16_acc=0.
//
// Selection input: M_expected = global_tokens * num_topk / num_experts
// (expected rows per expert; global_tokens is the rank-consistent count), H =
// hidden, I = intermediate_hidden:
//   I <= 1024 and M_expected >= 48            -> 128 / 128 (fused)
//   I >= 1536 and M_expected <= 24, split ok  -> 32 / 64  (decoupled split launch)
//   I >= 1536 and M_expected <= 24, fused req -> 64 / 64
//   otherwise                                 -> 64 / 64  (canonical)
// "fused required" = a knob that only exists on the fused single-kernel engine
// is set (WEAVE_CU_WAVE_SPLIT, WEAVE_REDUCE_WARPS > 0, WEAVE_COMBINE_SYNC_CHUNK > 0).
struct WeaveGemmConfigPick {
    int l1_bm = 64;
    int l2_bm = 64;
};

static bool weave_fused_engine_required(const WeaveLaunchConfig* cfg = nullptr) {
    if (parse_sm90_cu_wave_split_env(cfg).set)
        return true;
    const char* rw = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_REDUCE_WARPS");
    if (rw != nullptr and *rw != '\0' and std::atoi(rw) > 0)
        return true;
    const char* cs = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_COMBINE_SYNC_CHUNK");
    if (cs != nullptr and *cs != '\0' and std::atoi(cs) > 0)
        return true;
    return false;
}

static WeaveGemmConfigPick select_weave_gemm_config_tuple(const Sm90MoeHeuristicInput& input,
                                                          const bool fused_required) {
    WeaveGemmConfigPick pick;
    const int64_t routed = input.global_tokens() * input.num_topk;
    const int64_t m_expected = input.num_experts > 0 ? routed / input.num_experts : 0;
    const int inter = input.intermediate_hidden;
    if (m_expected <= 16 and inter >= 1024) {
        pick.l1_bm = pick.l2_bm = 32;
    } else if (m_expected <= 32) {
        if (not fused_required) {
            pick.l1_bm = 32;
            pick.l2_bm = 64;
        } else {
            pick.l1_bm = pick.l2_bm = 32;
        }
    }
    return pick;
}

static WeaveSm90KnobSpec get_weave_sm90_spec(const Sm90MoeHeuristicInput* input = nullptr,
                                             const WeaveLaunchConfig* cfg = nullptr) {
    const char* force_off = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_FORCE_OFFICIAL");
    if (force_off != nullptr and *force_off != '\0' and *force_off != '0')
        return {};
    const char* env_val = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_H20_CONFIG");
    if (env_val != nullptr and *env_val != '\0') {
        if (std::strcmp(env_val, "auto=1") == 0 or std::strcmp(env_val, "AUTO") == 0)
            return input != nullptr ? make_weave_sm90_auto_spec(*input, true, cfg) : WeaveSm90KnobSpec{};
        return parse_weave_sm90_spec_string(env_val, cfg);
    }
    if (has_any_public_weave_sm90_env(cfg)) {
        // Pure unified WEAVE_* tuning path: start from the SM90 fused MegaMoE
        // skeleton and apply the explicit WEAVE_* environment variables directly.
        //
        // kUnifiedWeaveSm90SkeletonSwap is the H20 Swap-AB engine measured on 4xH20
        // EP4 Qwen3.8-Max: S=1024 2177.5 us (1.489x) and S=4096 5248.7 us
        // (1.183x) versus the official kernel.
        // It only applies where BN=256 divides the phase N (can_bn256); every
        // other shape keeps the previous neutral BN=128-capable skeleton.
        //
        // swizzle (WEAVE_SWIZZLE_TILES) is deliberately absent: on the restored
        // N-major engine the L1 2D L2 group raster measured *slower* at S=1024
        // (2238 us with swizzle=4/2/8 vs 2196 us without, 4xH20 EP4 ABBA), so the
        // fastest measured combination is the plain N-major raster.  The swizzle
        // mechanism and its partial-group protection remain in the kernel and can
        // be re-enabled per shape with swizzle=N in an internal spec.
        // The L1/L2 wave interleave (interleave / epw) is NOT baked in.  With
        // it off the resolved epw equals E_local (kNumExpertWaves == 1, "all
        // L1, then all L2"), which is the fastest measured schedule.  A 276-arm
        // 4xH20 EP4 ABBA measured interleave=5,epw=8 at +9.9% (S=1024,
        // 2440.7 vs 2221.6 us) and +10.2% (S=4096, 5785.8 vs 5249.7 us) over
        // interleave off, so the wave split is opt-in through
        // WEAVE_CU_WAVE_SPLIT (E -> interleave=5,epw=E; M-E -> interleave=M,
        // epw=E), which parse_weave_sm90_spec_string appends below.
        static constexpr const char* kUnifiedWeaveSm90SkeletonSwap =
            "fast_host=1,fused=1,compact=1,dyn=1,alias=1,"
            "bm=64,adapt_bm=1,bf16_acc=0,bn=256,bk=128,wgs=4,swap=1,"
            "l1_nmajor=1,l2_nmajor=1,"
            "stages=0,swap_pipe=0,fast_swap_epi=1,rank_cache=1,fast_clean=1,"
            "fast_pull=1,dedup_disp=1,dedup_tier=1,reg_comb=1,fast_comb=1,"
            "all_idle_comb=1";
        static constexpr const char* kUnifiedWeaveSm90SkeletonC2C3 =
            "fast_host=1,fused=1,compact=1,dyn=1,alias=1,"
            "bm=64,adapt_bm=1,bf16_acc=0,bn=256,bk=128,wgs=2,swap=0,"
            "direct_l2=1,l1_nmajor=1,l2_nmajor=1,"
            "stages=0,fp32_pipe=3,rank_cache=1,fast_clean=1,"
            "fast_pull=1,dedup_disp=1,dedup_tier=1,reg_comb=1,fast_comb=1,"
            "all_idle_comb=1";
        static constexpr const char* kUnifiedWeaveSm90SkeletonFallback =
            "fast_host=1,fused=1,compact=1,dyn=1,alias=1,"
            "stages=0,swap_pipe=1,fast_swap_epi=1,rank_cache=1,fast_clean=1,"
            "fast_pull=1,dedup_tier=1,reg_comb=1,fast_comb=1,all_idle_comb=1";
        const bool can_bn256 =
            input != nullptr and
            ((2 * input->intermediate_hidden) % 256 == 0) and
            (input->hidden % 256 == 0);
        // The public knobs the skeleton bakes a value for must still win when
        // they are set explicitly -- including an explicit 0, which the env
        // appender would otherwise drop:
        //   * WEAVE_CU_WAVE_SPLIT -> interleave / epw (L1/L2 expert-wave split)
        //     is appended by parse_weave_sm90_spec_string, since the skeleton no
        //     longer pins either key;
        //   * WEAVE_ADAPT_BM=0 / WEAVE_DEDUP_MODE=0 turn the baked adapt_bm /
        //     dedup_disp off;
        //   * a decoupled WEAVE_BLOCK_M_L1 != WEAVE_BLOCK_M_L2 is a split L1/L2
        //     launch, where the fused BLOCK_M=64 adapt-BM table does not exist,
        //     so the baked adapt_bm=1 yields unless WEAVE_ADAPT_BM=1 is explicit
        //     (that mix stays fail-closed in get_weave_sm90_jit_defines).
        const auto env_is = [&](const char* name, const char* value) {
            const char* v = WeaveSm90KnobSpec::lookup_env(cfg, name);
            return v != nullptr and std::strcmp(v, value) == 0;
        };
        const auto env_set = [&](const char* name) {
            const char* v = WeaveSm90KnobSpec::lookup_env(cfg, name);
            return v != nullptr and *v != '\0';
        };
        const char* g1_env = weave_env_first({"WEAVE_GEMM1_CONFIG", "WEAVE_BLOCK_M_L1"}, cfg);
        const char* g2_env = weave_env_first({"WEAVE_GEMM2_CONFIG", "WEAVE_BLOCK_M_L2"}, cfg);
        const char* adapt_env = weave_env_first({"WEAVE_ADAPT_GEMM_CONFIG", "WEAVE_ADAPT_BM"}, cfg);
        const int req_l1_bm = g1_env != nullptr ? std::atoi(g1_env) : 0;
        const int req_l2_bm = g2_env != nullptr ? std::atoi(g2_env) : 0;
        const bool decoupled_bm = req_l1_bm > 0 and req_l2_bm > 0 and req_l1_bm != req_l2_bm;
        DG_HOST_ASSERT(not (can_bn256 and decoupled_bm and req_l1_bm == 64) and
                       "decoupled WEAVE_BLOCK_M_L1=64 split L1 kernel spills at the 4-WG cap; "
                       "use WEAVE_BLOCK_M_L1 16/32, or equal L1/L2 BLOCK_M (fused)");
        const bool adapt_off = adapt_env != nullptr and std::strcmp(adapt_env, "0") == 0;
        WeaveGemmConfigPick pick;
        const bool apply_auto_pick =
            input != nullptr and can_bn256 and not adapt_off and req_l1_bm == 0 and req_l2_bm == 0;
        if (apply_auto_pick)
            pick = select_weave_gemm_config_tuple(*input, weave_fused_engine_required(cfg));
        const int eff_l1_bm = req_l1_bm > 0 ? req_l1_bm : (req_l2_bm > 0 ? req_l2_bm : pick.l1_bm);
        const int eff_l2_bm = req_l2_bm > 0 ? req_l2_bm : (req_l1_bm > 0 ? req_l1_bm : pick.l2_bm);
        const bool eff_decoupled = decoupled_bm or (apply_auto_pick and pick.l1_bm != pick.l2_bm);
        const bool use_c2c3_bm64 =
            can_bn256 and not eff_decoupled and eff_l1_bm == 64 and eff_l2_bm == 64;
        std::string skeleton =
            not can_bn256 ? kUnifiedWeaveSm90SkeletonFallback :
            (use_c2c3_bm64 ? kUnifiedWeaveSm90SkeletonC2C3 : kUnifiedWeaveSm90SkeletonSwap);
        const auto replace_item = [&](const std::string& from, const std::string& to) {
            const auto pos = skeleton.find(from);
            DG_HOST_ASSERT(pos != std::string::npos);
            std::string rep = to;
            size_t len = from.size();
            if (rep.empty()) {
                // Drop the item together with one separating comma.
                if (pos + len < skeleton.size() and skeleton[pos + len] == ',')
                    ++len;
                else if (pos > 0 and skeleton[pos - 1] == ',')
                    return void(skeleton.erase(pos - 1, len + 1));
            }
            skeleton.replace(pos, len, rep);
        };
        if (skeleton.find("adapt_bm=1") != std::string::npos and
            (adapt_off or (eff_decoupled and adapt_env == nullptr)))
            replace_item("adapt_bm=1", "");
        if (apply_auto_pick and (pick.l1_bm != 64 or pick.l2_bm != 64))
            skeleton += std::format(",l1_bm={},l2_bm={}", pick.l1_bm, pick.l2_bm);
        if (use_c2c3_bm64) {
            const bool uses_hbm_scat_env =
                env_is("WEAVE_SCATTER_STAGING", "hbm_dedup") or env_is("WEAVE_SCATTER_STAGING", "2") or
                env_is("WEAVE_LOCAL_SCATTER_DEDUP", "1") or
                (env_set("WEAVE_SCATTER_ACTIVE_SMS") and not env_is("WEAVE_SCATTER_ACTIVE_SMS", "0"));
            if (input->intermediate_hidden >= 1024 and not uses_hbm_scat_env) {
                skeleton += ",hybrid_tail=24,tail_fuse=24";
            } else if (input->intermediate_hidden <= 512 and not uses_hbm_scat_env) {
                const bool comm_smem_req =
                    env_is("WEAVE_SCATTER_OWNER", "comm_only") or env_is("WEAVE_SCATTER_OWNER", "1") or
                    env_is("WEAVE_SCATTER_STAGING", "smem") or env_is("WEAVE_SCATTER_STAGING", "1");
                if (comm_smem_req and not env_set("WEAVE_DISPATCH_WARPS") and
                    not env_set("WEAVE_SCATTER_WARPS") and not env_set("WEAVE_REDUCE_WARPS")) {
                    skeleton += ",dispatch_warps=8,scatter_warps=4,comb_warps=4";
                }
            }
        }
        if (input != nullptr and not parse_sm90_cu_wave_split_env(cfg).set and
            input->num_experts_per_rank > 0) {
            const int e_local = input->num_experts_per_rank;
            // A wider L1 lead pays off only once there are enough local experts to keep
            // the queue full: on the 30-cell ShareGPT sweep lag=16 beat lag=8 by 3.2%/4.5%
            // (397b S=8192/16384) and 1.0%/0.9% (2.4t), while e_local<=32 models were
            // unchanged or slower, so the 64-expert rung gets its own lead.
            const int lag = use_c2c3_bm64
                ? std::min(e_local, e_local <= 16 ? 4 : (e_local >= 64 ? 16 : 8))
                : (input->intermediate_hidden <= 512 ? std::max(4, (3 * e_local) / 8) : e_local);
            skeleton += std::format(",taskq_lag={}", std::min(lag, 1024));
        }
        if (skeleton.find("dedup_disp=1") != std::string::npos and env_is("WEAVE_DEDUP_MODE", "0"))
            replace_item("dedup_disp=1", "");
        auto spec = parse_weave_sm90_spec_string(skeleton.c_str(), cfg);
        spec.unified_skeleton = spec.enabled;
        return spec;
    }
    if (input != nullptr)
        return make_weave_sm90_auto_spec(*input, false, cfg);
    return {};
}
