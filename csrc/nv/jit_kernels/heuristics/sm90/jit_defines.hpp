#pragma once

static std::string get_weave_sm90_tag_suffix(const WeaveSm90KnobSpec& spec,
                                             const WeaveLaunchConfig* cfg = nullptr) {
    const WeaveLaunchConfig& resolved = cfg != nullptr ? *cfg : WeaveLaunchConfig::startup_env();
    std::string out;
    if (spec.enabled)
        out += std::format("_weave_sm90_{:016x}", spec.raw_hash);
    if (weave_knobs::cta0_profile_has_cfg(resolved))
        out += std::format("_cta0_{:016x}", weave_knobs::cta0_profile_cfg_hash(resolved));
    return out;
}

static std::string get_weave_sm90_tag_suffix() {
    return get_weave_sm90_tag_suffix(get_weave_sm90_spec());
}

// Zero-grid_sync fused engine: the fused single-kernel SM90 MegaMoE has exactly
// ONE L1/L2 execution path, the barrier-free K-block-bitmap interleave (modes
// 5/6/7; every L2 tile waits only on the readiness bits of the L1 tiles it
// consumes).  The old "all L1 -> 78-SM grid_sync -> all L2" schedule
// (interleave 0) no longer exists, so an unset / "auto" / "0" request resolves
// to the default Lag-W task queue (mode 7).  This single resolver feeds the JIT
// defines AND both host SMEM mirrors, so host and device layouts cannot diverge.
static constexpr int kSm90FusedDefaultInterleave = 7;
static int resolve_sm90_fused_interleave_mode(const WeaveSm90KnobSpec& spec) {
    if (not spec.enabled or spec.get_int("fused", 0) == 0)
        return 0;
    int mode = spec.get_int("interleave", spec.get_int("interleave_l1_l2", 0));
    if (mode == 0 and spec.get_int("l2_kblock_dep", 0) > 0)
        mode = 5;
    if (mode == 0)
        mode = kSm90FusedDefaultInterleave;
    DG_HOST_ASSERT(mode >= 5 and mode <= 7 and
                   "fused SM90 MegaMoE only supports the barrier-free K-block interleave modes 5/6/7");
    return mode;
}

static std::string get_weave_sm90_jit_defines(const WeaveSm90KnobSpec& spec,
                                              const WeaveLaunchConfig* cfg = nullptr) {
    const WeaveLaunchConfig& resolved = cfg != nullptr ? *cfg : WeaveLaunchConfig::startup_env();
    std::ostringstream cta0_oss;
    cta0_oss << "#define WEAVE_PRECISION_MODE 2u\n";
    weave_knobs::emit_cta0_profile_macros(cta0_oss, resolved);
    if (not spec.enabled) return cta0_oss.str();
    const bool is_fused = spec.get_int("fused", 0) > 0;
    std::string defs = cta0_oss.str();
    if (spec.get_int("alias", 0) > 0)
        defs += "#define SM90_MOE_ALIAS_DISPATCH_SMEM 1\n";
    if (spec.get_int("l2_nodisp", 0) > 0 and not is_fused)
        defs += "#define SM90_MOE_L2_OMIT_DISPATCH_SMEM 1\n";
    if (spec.get_int("full_nswap", 0) > 0)
        defs += "#define SM90_MOE_FULL_NSWAP 1\n";
    const bool hbm_scat = spec.get_int("hbm_scat", spec.get_int("hbm_scatter_queue", 0)) > 0;
    const int scatter_sms = spec.get_int(
        "scatter_sms", spec.get_int("scatter_active_sms", 0));
    if (scatter_sms > 0)
        defs += std::format("#define WEAVE_SCATTER_ACTIVE_SMS {}\n", scatter_sms);
    const int dispatch_warps = spec.get_int("dispatch_warps", 0);
    if (dispatch_warps > 0) {
        DG_HOST_ASSERT(dispatch_warps == 4 or dispatch_warps == 8);
        defs += std::format("#define WEAVE_DISPATCH_WARPS {}\n", dispatch_warps);
    }
    if (spec.get_int("sm0_sched", 0) > 0 or spec.get_int("ready_queue", 0) > 0)
        defs += "#define WEAVE_SM0_STREAM_SCHED 1\n";
    const int v_head = spec.get_int("v_head", 0);
    if (v_head > 0)
        defs += std::format("#define WEAVE_V_HEAD {}u\n", v_head);
    const int l2_kblock_dep = spec.get_int("l2_kblock_dep", 0);
    if (l2_kblock_dep > 0)
        defs += "#define WEAVE_L2_KBLOCK_DEP 1\n";
    const int ring_blocks = spec.get_int("ring_blocks", 0);
    if (ring_blocks > 0)
        defs += std::format("#define WEAVE_RING_BLOCKS {}\n", ring_blocks);
    if (spec.get_int("early_stream", 0) > 0)
        defs += "#define WEAVE_EARLY_STREAM_REDUCE 1\n";
    const int head_pull_chunk = spec.get_int("head_pull_chunk", 0);
    if (head_pull_chunk > 0)
        defs += std::format("#define WEAVE_HEAD_PULL_CHUNK {}\n", head_pull_chunk);
    const bool local_dedup = spec.get_int("local_dedup", 0) > 0;
    const int staging = spec.resolved_scatter_staging();
    const int owner = spec.resolved_scatter_owner();
    const bool use_hbm_dedup = local_dedup or staging == 2;
    if (use_hbm_dedup)
        defs += "#define WEAVE_LOCAL_SCATTER_DEDUP 1\n";
    if (staging == 2)
        defs += "#define WEAVE_HBM_SCATTER_QUEUE 1\n";
    (void)hbm_scat;
    defs += std::format("#define WEAVE_SCATTER_OWNER {}\n", owner);
    defs += std::format("#define WEAVE_SCATTER_STAGING {}\n", staging);
    // WEAVE_REDUCE_WARPS streams the Reduce per ready chunk: default to 64-token
    // chunks when WEAVE_COMBINE_SYNC_CHUNK is unset.
    const int comb_sync_chunk = spec.get_int(
        "comb_sync_chunk", spec.resolved_comb_warps() > 0 ? 64 : 0);
    DG_HOST_ASSERT(comb_sync_chunk == 0 or comb_sync_chunk == 16 or comb_sync_chunk == 32 or
                   comb_sync_chunk == 64 or comb_sync_chunk == 128);
    if (comb_sync_chunk > 0 and use_hbm_dedup)
        defs += std::format("#define WEAVE_COMBINE_SYNC_CHUNK {}\n", comb_sync_chunk);
    // v10: the H20 SMEM streaming engine (comm_only + smem staging) honours an
    // explicitly set WEAVE_COMBINE_SYNC_CHUNK: 0 = global barrier only (no
    // middle streaming Reduce), C > 0 = C-token ownership chunks.  Unset keeps
    // the v9 token-major partition (the regime default of 64 above is never
    // written into the spec), so every instantiation without the knob is unchanged;
    // env and WEAVE_H20_CONFIG spellings stay byte-identical.
    if (spec.has("comb_sync_chunk") and not use_hbm_dedup and spec.resolved_comb_warps() > 0)
        defs += std::format("#define WEAVE_SMEM_COMB_CHUNK {}u\n", comb_sync_chunk);
    const int dispatch_sms = spec.get_int("dispatch_sms", 0);
    DG_HOST_ASSERT(dispatch_sms >= 0);
    if (dispatch_sms > 0)
        defs += std::format("#define WEAVE_DISPATCH_ACTIVE_SMS {}\n", dispatch_sms);
    const int epi_reg_stages = spec.get_int("epi_reg_stages", 0);
    DG_HOST_ASSERT(epi_reg_stages >= 0 and epi_reg_stages <= 2);
    if (epi_reg_stages > 0)
        defs += std::format("#define WEAVE_EPI_REG_STAGES {}\n", epi_reg_stages);
    if (spec.has("inline_roles"))
        defs += std::format("#define WEAVE_INLINE_ROLES {}\n", spec.get_int("inline_roles", 1));
    if (spec.get_int("adapt_bm_dev", 0) > 0) {
        defs += "#define WEAVE_ADAPT_BM 1\n";
        if (spec.get_int("full_nswap", 0) == 0)
            defs += "#define SM90_MOE_FULL_NSWAP 1\n";
    }
    if (is_fused)
        defs += "#define SM90_MOE_FUSED_1KERNEL 1\n";
    if (spec.get_int("compact", 0) > 0)
        defs += "#define SM90_MOE_COMPACT_NOTIFY 1\n";
    const bool force_formula = spec.get_int("ready_queue_formula", 0) > 0;
    if ((not force_formula) and
        (spec.get_int("dyn", 0) > 0 or spec.get_int("ready_queue", 0) > 0 or spec.get_int("adapt_bm_dev", 0) > 0))
        defs += "#define WEAVE_DYN_SCHED 1\n";
    if (spec.get_int("pipe_wgmma", 0) > 0)
        defs += "#define WEAVE_PIPE_WGMMA 1\n";
    const int hybrid_tail = spec.get_int("hybrid_tail", 0);
    if (hybrid_tail > 0) {
        DG_HOST_ASSERT(hybrid_tail <= 56);
        defs += std::format("#define SM90_MOE_HYBRID_TAIL {}u\n", hybrid_tail);
    }
    const int tail_fuse = spec.get_int("tail_fuse", 0);
    if (tail_fuse > 0) {
        DG_HOST_ASSERT(tail_fuse <= 32);
        defs += std::format("#define SM90_MOE_TAIL_FUSE_MAX {}u\n", tail_fuse);
    }
    const int fp32_pipe = spec.get_int("fp32_pipe", 0);
    if (fp32_pipe > 0) {
        DG_HOST_ASSERT(fp32_pipe >= 1 and fp32_pipe <= 3);
        defs += std::format("#define SM90_MOE_FP32_PIPE {}\n", fp32_pipe);
    }
    if (spec.get_int("defer_l1_tma", 0) > 0)
        defs += "#define SM90_MOE_DEFER_L1_TMA 1\n";
    if (spec.get_int("swap_pipe", 0) > 0)
        defs += "#define WEAVE_SWAP_PIPE 1\n";
    const int reg_pull_bytes = spec.get_int("reg_pull_bytes", 0);
    DG_HOST_ASSERT(reg_pull_bytes == 0 or reg_pull_bytes == 1024 or reg_pull_bytes == 2048 or
                   reg_pull_bytes == 4096);
    const bool reg_pull_off = spec.get_int("reg_pull_off", 0) > 0;
    if ((spec.get_int("fast_pull", 0) > 0 and not reg_pull_off) or reg_pull_bytes > 0)
        defs += "#define WEAVE_FAST_PULL 1\n";
    if (reg_pull_bytes > 0)
        defs += std::format("#define WEAVE_REG_PULL_BYTES {}u\n", reg_pull_bytes);
    const int scatter_warps = spec.get_int("scatter_warps", 0);
    DG_HOST_ASSERT(scatter_warps >= 0 and scatter_warps <= 8);
    if (scatter_warps > 0)
        defs += std::format("#define WEAVE_SCATTER_WARPS {}u\n", scatter_warps);
    {
        const int l1_bm = spec.get_int("l1_bm", 0), l2_bm = spec.get_int("l2_bm", 0);
        if (l1_bm > 0 and l2_bm > 0 and l1_bm != l2_bm) {
            DG_HOST_ASSERT(spec.get_int("adapt_bm_dev", 0) == 0 and
                           "device per-expert BLOCK_M sub-tiling (adapt_bm_dev=1) cannot be combined with decoupled WEAVE_BLOCK_M_L1 != WEAVE_BLOCK_M_L2");
            DG_HOST_ASSERT(std::max(l1_bm, l2_bm) % std::min(l1_bm, l2_bm) == 0 and
                           "Decoupled WEAVE_BLOCK_M_L1/L2 must divide each other");
            defs += std::format("#define WEAVE_BLOCK_M_L1 {}\n", l1_bm);
            defs += std::format("#define WEAVE_BLOCK_M_L2 {}\n", l2_bm);
            defs += std::format("#define WEAVE_POOL_BLOCK_M {}u\n", std::max(l1_bm, l2_bm));
        }
    }
    if (spec.get_int("dedup_disp", 0) > 0) {
        defs += "#define WEAVE_DEDUP_DISPATCH 1\n";
        defs += "#define WEAVE_DEDUP_MODE 1u\n";
    }
    if (spec.get_int("dedup_scat", 0) > 0 or use_hbm_dedup or scatter_sms > 0)
        defs += "#define WEAVE_DEDUP_SCATTER 1\n";
    if (spec.get_int("fast_comb", 0) > 0)
        defs += "#define SM90_MOE_FAST_COMB 1\n";
    const int reg_comb = spec.get_int("reg_comb", 0);
    if (reg_comb > 0)
        defs += std::format("#define WEAVE_REG_COMBINE {}\n", reg_comb);
    if (spec.get_int("fast_swap_epi", 0) > 0 or spec.get_int("swap_epi", 0) > 0)
        defs += "#define SM90_MOE_FAST_SWAP_EPI 1\n";
    if (spec.get_int("fast_swap_l2", 0) > 0)
        defs += "#define SM90_MOE_FAST_SWAP_L2 1\n";
    const int swizzle_val = spec.get_int("swizzle", spec.get_int("swizzle_tiles", 0));
    const int group_m_val = spec.get_int(
        "group_m", swizzle_val > 1 ? swizzle_val : (swizzle_val > 0 ? 4 : 0));
    const int l1_group_m = spec.get_int("l1_group_m", group_m_val);
    const int l2_group_m = spec.get_int("l2_group_m", group_m_val);
    if (swizzle_val > 0 or l1_group_m > 0 or l2_group_m > 0) {
        defs += "#define WEAVE_SWIZZLE_TILES 1\n";
        defs += std::format("#define SM90_MOE_GROUP_M {}\n", group_m_val > 0 ? group_m_val : 4);
        defs += std::format("#define SM90_MOE_L1_GROUP_M {}\n", l1_group_m);
        defs += std::format("#define SM90_MOE_L2_GROUP_M {}\n", l2_group_m);
    }
    if (spec.get_int("rank_cache", 0) > 0 or spec.get_int("cache_rank_counts", 0) > 0)
        defs += "#define SM90_MOE_CACHE_RANK_COUNTS 1\n";
    if (spec.get_int("fast_clean", 0) > 0)
        defs += "#define SM90_MOE_FAST_CLEAN 1\n";
    if (spec.get_int("static_stride", 0) > 0)
        defs += "#define SM90_MOE_STATIC_STRIDE 1\n";
    const int mcast_val = spec.get_int("mcast", 1);
    if (mcast_val == 2 and is_fused) {
        defs += "#define WEAVE_MCAST 2\n";
        if (spec.get_int("dyn", 0) == 0 and spec.get_int("adapt_bm_dev", 0) == 0)
            defs += "#define WEAVE_DYN_SCHED 1\n";
    }

    // MD P1: meta_g + tile_sync
    const int meta_g = spec.get_int("meta_g", 0);
    if (meta_g > 0) {
        DG_HOST_ASSERT(meta_g == 1 or meta_g == 2 or meta_g == 4 or meta_g == 8 or meta_g == 16);
        defs += std::format("#define SM90_MOE_META_GROUP_G {}\n", meta_g);
        defs += std::format("#define WEAVE_READY_GROUP_SIZE {}u\n", meta_g);
    }
    const int tile_sync = spec.get_int("tile_sync", 0);
    if (tile_sync > 0) {
        DG_HOST_ASSERT(tile_sync == 1 or tile_sync == 2 or tile_sync == 4 or tile_sync == 8 or tile_sync == 16);
        defs += std::format("#define SM90_MOE_TILE_SYNC_G {}\n", tile_sync);
    }

    // MD P2: d_mask_mode + register reconfig
    int d_mask_mode = spec.get_int("d_mask_mode", 0);
    if (d_mask_mode == 0 and spec.get_int("md_p2_auto", 0) > 0 and not spec.has("d_mask_mode"))
        d_mask_mode = 1;
    if (d_mask_mode > 0)
        defs += std::format("#define WEAVE_HETERO_MASK_MODE {}\n", d_mask_mode);
    const int reg_bal = spec.get_int("reg_balance", 0);
    if (reg_bal > 0)
        defs += "#define WEAVE_REG_BALANCE 1u\n";
    const int front_regs = spec.get_int("front_regs", reg_bal > 0 ? 40 : 0);
    if (front_regs > 0)
        defs += std::format("#define SM90_MOE_FRONT_REGS {}\n", front_regs);
    const int non_epi_regs = spec.get_int("non_epi_regs", reg_bal > 0 ? 40 : 0);
    if (non_epi_regs > 0)
        defs += std::format("#define SM90_MOE_NON_EPI_REGS {}\n", non_epi_regs);
    const int math_regs = spec.get_int("math_regs", 0);
    if (math_regs > 0)
        defs += std::format("#define SM90_MOE_MATH_REGS {}\n", math_regs);

    // MD P4: hot_cold + swizzle_l1/l2
    const int hc_base = spec.get_int("hot_cold", 0);
    const int hc_l1 = spec.get_int("l1_hot_cold", hc_base);
    const int hc_l2 = is_fused ? hc_l1 : spec.get_int("l2_hot_cold", hc_base);
    DG_HOST_ASSERT(hc_l1 >= 0 and hc_l1 <= 2 and hc_l2 >= 0 and hc_l2 <= 2);
    if (hc_l1 > 0)
        defs += std::format("#define WEAVE_HOT_COLD_MODE {}\n", hc_l1);
    if (hc_l2 > 0)
        defs += std::format("#define WEAVE_HOT_COLD_L2 {}\n", hc_l2);
    const int swz_base = spec.has("swizzle") ? spec.get_int("swizzle", 0) : spec.get_int("group_m", 0);
    const int swz_l1 = spec.get_int("l1_swizzle", swz_base);
    const int swz_l2 = spec.get_int("l2_swizzle", swz_base);
    if (swz_l1 > 1)
        defs += std::format("#define SM90_MOE_SWIZZLE_L1 {}\n", swz_l1);
    if (swz_l2 > 1)
        defs += std::format("#define SM90_MOE_SWIZZLE_L2 {}\n", swz_l2);

    // MD P5: dedup_tier + dedup_stats
    if (spec.get_int("dedup_tier", 0) > 0)
        defs += "#define SM90_MOE_DEDUP_TIER 1\n";
    if (spec.get_int("dedup_stats", 0) > 0)
        defs += "#define SM90_MOE_DEDUP_STATS 1\n";

    // MD P6: fine_comb_g + early_comb + comb_warps + all_idle_comb
    int fine_comb_g = spec.get_int("fine_comb_g", spec.get_int("comb_g", 0));
    if (fine_comb_g == 0 and comb_sync_chunk > 0 and not use_hbm_dedup)
        fine_comb_g = comb_sync_chunk / 16;
    const int early_comb = spec.get_int("early_comb", spec.get_int("early_stream", 0));
    const int comb_warps = spec.resolved_comb_warps();
    const int all_idle_comb = spec.get_int("all_idle_comb", 0);
    if (early_comb > 0 and fine_comb_g == 0)
        fine_comb_g = 2;
    if (fine_comb_g > 0) {
        DG_HOST_ASSERT(fine_comb_g == 1 or fine_comb_g == 2 or fine_comb_g == 4 or
                       fine_comb_g == 8 or fine_comb_g == 16);
        defs += std::format("#define SM90_MOE_FINE_COMB_G {}\n", fine_comb_g);
    }
    if (early_comb > 0)
        defs += "#define SM90_MOE_EARLY_COMB 1\n";
    DG_HOST_ASSERT(comb_warps >= 0 and comb_warps <= 8);
    if (comb_warps > 0) {
        defs += std::format("#define SM90_MOE_COMB_WARPS {}\n", comb_warps);
        defs += std::format("#define WEAVE_REDUCE_WARPS {}u\n", comb_warps);
    }
    if (all_idle_comb > 0)
        defs += "#define WEAVE_ALL_IDLE_COMBINE 1\n";

    // Expert-Granularity / Expert-Per-Wave / B300 L2KBlockDependency Interleaved L1+L2 atomicAdd (1..6)
    const int interleave_mode = resolve_sm90_fused_interleave_mode(spec);
    if (interleave_mode > 0 and is_fused) {
        defs += std::format("#define WEAVE_INTERLEAVE_L1_L2 {}\n", interleave_mode);
        if (interleave_mode == 7) {
            const int lag = spec.get_int("taskq_lag", 4);
            DG_HOST_ASSERT(lag >= 1 and lag <= 1024);
            defs += std::format("#define WEAVE_TASKQ_LAG {}u\n", lag);
        }
        if (spec.get_int("dyn", 0) == 0 and spec.get_int("adapt_bm_dev", 0) == 0)
            defs += "#define WEAVE_DYN_SCHED 1\n";
    }

    // MD P7: scatter_role=disp / scat_disp=1 (unlocked to run simultaneously with interleave=1..6!)
    if (spec.is_scatter_role_disp())
        defs += "#define WEAVE_SCATTER_ROLE_DISP 1\n";

    // Unified single-header kernel: NO SM90_MOE_ISO_Px multi-header split!
    // v10 internal bisection hook (never set by any public arm): WEAVE_DBG_DEFINES=
    // "A=1;B=0" appends #undef/#define overrides of kernel feature macros, so an A/B
    // arm is the public configuration plus exactly the listed macro changes.
    if (const char* dbg = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_DBG_DEFINES"); dbg != nullptr and dbg[0] != 0) {
        std::string rest(dbg);
        while (not rest.empty()) {
            const auto semi = rest.find(';');
            const std::string item = rest.substr(0, semi);
            rest = semi == std::string::npos ? std::string() : rest.substr(semi + 1);
            const auto eq = item.find('=');
            if (item.empty() or eq == std::string::npos) continue;
            const std::string name = item.substr(0, eq), val = item.substr(eq + 1);
            defs += std::format("#undef {}\n#define {} {}\n", name, name, val);
        }
    }
    return defs;
}

static std::string get_weave_sm90_jit_defines() {
    return get_weave_sm90_jit_defines(get_weave_sm90_spec());
}
