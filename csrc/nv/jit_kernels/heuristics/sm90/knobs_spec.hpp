#pragma once

// WEAVE_CU_WAVE_SPLIT on SM90 (H20).  The public knob is the per-unit "wave"
// split; MI308X reads it as the per-CU (comm - compute) wavefront ratio.  SM90
// has no CU wavefronts, so on the H20 host the same knob selects the fused
// engine's L1/L2 *expert-wave* split, i.e. the two internal spec keys
// interleave (L1/L2 wave interleave mode) and epw (experts per wave):
//   unset, "auto", "0"  -> engine default of the fused kernel: the barrier-free
//                          Lag-W task queue (interleave=7, see
//                          resolve_sm90_fused_interleave_mode) with a shape-derived
//                          lead W (taskq_lag, see get_weave_sm90_spec); there is no
//                          interleave-off (all-L1 -> grid_sync -> all-L2) schedule
//                          any more                               [schema: 0 = auto]
//   "E"  (E >= 4)       -> interleave=5 (per-wave [L1(w), L2(w)]), epw=E
//   "M-E" (M in 5/6,E>=1)-> interleave=M, epw=E ("0-E" = default mode, epw=E;
//                          modes 1..4 are rejected on the fused kernel)
//   "7-W" (W>=1)        -> v11 lag-W expert task queue: interleave=7 with ONE flat
//                          task stream L1(0..W-1), L2(0), L1(W), L2(1), ... (no expert
//                          waves, so epw stays E_local); W is the L1 lead in experts
//                          and rides the internal spec key taskq_lag
// The MI308X integer codes 1/2/3 have no SM90 meaning and fail closed, as does
// any other spelling ("8-0" parses as mode 8 and is rejected).  No new knob:
// the 21-knob surface is unchanged.
struct Sm90WaveSplitRequest {
    bool set = false;
    int interleave = 0;
    int epw = 0;
};

static Sm90WaveSplitRequest parse_sm90_cu_wave_split_env(const WeaveLaunchConfig* cfg = nullptr) {
    Sm90WaveSplitRequest req;
    const char* raw = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_CU_WAVE_SPLIT");
    if (raw == nullptr or *raw == '\0' or std::strcmp(raw, "auto") == 0 or std::strcmp(raw, "0") == 0)
        return req;
    char* end = nullptr;
    const long first = std::strtol(raw, &end, 10);
    DG_HOST_ASSERT(end != raw and "WEAVE_CU_WAVE_SPLIT must be auto, E or M-E on SM90");
    if (*end == '\0') {
        DG_HOST_ASSERT(first >= 4 and first <= 1024 and
                       "WEAVE_CU_WAVE_SPLIT=E on SM90 needs E >= 4 (1/2/3 are MI308X codes)");
        req.set = true;
        req.interleave = 5;
        req.epw = static_cast<int>(first);
        return req;
    }
    DG_HOST_ASSERT(*end == '-' and "WEAVE_CU_WAVE_SPLIT must be auto, E or M-E on SM90");
    const char* second_str = end + 1;
    char* end2 = nullptr;
    const long second = std::strtol(second_str, &end2, 10);
    DG_HOST_ASSERT(end2 != second_str and *end2 == '\0' and
                   "WEAVE_CU_WAVE_SPLIT must be auto, E or M-E on SM90");
    DG_HOST_ASSERT(first >= 0 and first <= 7 and second >= 1 and second <= 1024 and
                   "WEAVE_CU_WAVE_SPLIT=M-E on SM90 needs interleave mode 0..7 and epw (or lag) >= 1");
    req.set = true;
    req.interleave = static_cast<int>(first);
    req.epw = static_cast<int>(second);
    return req;
}

static WeaveSm90KnobSpec parse_weave_sm90_spec_string(const char* raw_str,
                                                      const WeaveLaunchConfig* cfg = nullptr) {
    WeaveSm90KnobSpec spec;
    if (const char* rw = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_REDUCE_WARPS");
        rw != nullptr and *rw != '\0' and std::strcmp(rw, "0") == 0)
        spec.explicit_comb_warps_zero = true;
    std::string combined = (raw_str != nullptr) ? std::string(raw_str) : std::string();
    auto append_env_knob = [&](const char* key, const char* val) {
        if (val == nullptr or *val == '\0' or (val[0] == '0' and val[1] == '\0'))
            return;
        const std::string needle = std::string(key) + "=";
        if (combined.find(needle) != std::string::npos)
            return;
        if (not combined.empty())
            combined += ",";
        combined += needle + std::string(val);
    };
    auto append_weave_env = [&](const char* key, const char* primary,
                                  const char* legacy1 = nullptr,
                                  const char* legacy2 = nullptr) {
        const char* val = WeaveSm90KnobSpec::lookup_env(cfg, primary);
        if ((val == nullptr or *val == '\0') and legacy1 != nullptr)
            val = WeaveSm90KnobSpec::lookup_env(cfg, legacy1);
        if ((val == nullptr or *val == '\0') and legacy2 != nullptr)
            val = WeaveSm90KnobSpec::lookup_env(cfg, legacy2);
        append_env_knob(key, val);
    };
    append_weave_env("meta_g", "WEAVE_READY_GROUP_SIZE", "SM90_MOE_META_GROUP_G");
    append_weave_env("tile_sync", "SM90_MOE_TILE_SYNC_G");
    append_weave_env("fine_comb_g", "SM90_MOE_FINE_COMB_G");
    append_weave_env("early_comb", "SM90_MOE_EARLY_COMB");
    append_weave_env("comb_warps", "WEAVE_REDUCE_WARPS", "SM90_MOE_COMB_WARPS");
    append_weave_env("v_head", "WEAVE_V_HEAD");
    append_weave_env("reg_balance", "WEAVE_REG_BALANCE");
    append_weave_env("scatter_warps", "WEAVE_SCATTER_WARPS");

    // Public H20 knobs: WEAVE_* wins; archived SM90_MOE_* spellings are fallback.
    append_weave_env("mcast", "WEAVE_MCAST", "SM90_MOE_MCAST");
    append_weave_env("swizzle_tiles", "WEAVE_SWIZZLE_TILES", "SM90_MOE_SWIZZLE_TILES");
    append_weave_env("dedup_disp", "WEAVE_DEDUP_MODE", "WEAVE_DEDUP_DISPATCH", "SM90_MOE_DEDUP_DISP");
    append_weave_env("dedup_scat", "WEAVE_DEDUP_SCATTER", "SM90_MOE_DEDUP_SCAT");
    append_weave_env("reg_comb", "WEAVE_REG_COMBINE", "SM90_MOE_REG_COMB");
    append_weave_env("all_idle_comb", "WEAVE_ALL_IDLE_COMBINE", "SM90_MOE_ALL_IDLE_COMB");
    append_weave_env("dyn", "WEAVE_DYN_SCHED", "SM90_MOE_DYN_SCHED");
    append_weave_env("interleave_l1_l2", "WEAVE_INTERLEAVE_L1_L2", "SM90_MOE_INTERLEAVE_L1_L2");
    append_weave_env("scatter_role", "WEAVE_SCATTER_ROLE_DISP", "SM90_MOE_SCATTER_ROLE_DISP");
    append_weave_env("d_mask_mode", "WEAVE_HETERO_MASK_MODE", "SM90_MOE_D_MASK_MODE");
    append_weave_env("pipe_wgmma", "WEAVE_PIPE_WGMMA", "SM90_MOE_PIPE_WGMMA");
    append_weave_env("swap_pipe", "WEAVE_SWAP_PIPE", "SM90_MOE_SWAP_PIPE");
    append_weave_env("fast_pull", "WEAVE_FAST_PULL", "SM90_MOE_FAST_PULL");
    // v13: WEAVE_ADAPT_GEMM_CONFIG (legacy alias WEAVE_ADAPT_BM) is a HOST-only
    // whole-tuple GEMM1/GEMM2 config selector (select_weave_gemm_config_tuple);
    // the device-side per-expert BLOCK_M sub-tiling it used to switch on is now
    // reachable only through the internal spec key adapt_bm_dev.
    append_weave_env("adapt_bm", "WEAVE_ADAPT_GEMM_CONFIG", "WEAVE_ADAPT_BM", "SM90_MOE_ADAPT_BM");
    append_weave_env("hbm_scat", "WEAVE_HBM_SCATTER_QUEUE", "SM90_MOE_HBM_SCAT");
    append_weave_env("scatter_sms", "WEAVE_SCATTER_ACTIVE_SMS", "SM90_MOE_SCATTER_ACTIVE_SMS");
    const auto warp_split = cfg != nullptr
        ? parse_warp_split_alias(*cfg)
        : parse_warp_split_alias(WeaveLaunchConfig::from_current_env());
    if (warp_split.communication_warps > 0) {
        const char* explicit_dispatch = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_DISPATCH_WARPS");
        DG_HOST_ASSERT((explicit_dispatch == nullptr or std::atoi(explicit_dispatch) == 0 or
                        std::atoi(explicit_dispatch) == warp_split.communication_warps) and
                       "WEAVE_WARP_SPLIT contradicts WEAVE_DISPATCH_WARPS");
        const std::string alias_value = std::to_string(warp_split.communication_warps);
        append_env_knob("dispatch_warps", alias_value.c_str());
    }
    append_weave_env("dispatch_warps", "WEAVE_DISPATCH_WARPS", "SM90_MOE_DISPATCH_WARPS");
    append_weave_env("sm0_sched", "WEAVE_SM0_STREAM_SCHED", "SM90_MOE_SM0_STREAM_SCHED");
    append_weave_env("l2_kblock_dep", "WEAVE_L2_KBLOCK_DEP", "SM90_MOE_L2_KBLOCK_DEP");
    append_weave_env("ring_blocks", "WEAVE_RING_BLOCKS", "SM90_MOE_RING_BLOCKS");
    append_weave_env("early_stream", "WEAVE_EARLY_STREAM_REDUCE", "SM90_MOE_EARLY_STREAM_REDUCE");
    append_weave_env("head_pull_chunk", "WEAVE_HEAD_PULL_CHUNK", "SM90_MOE_HEAD_PULL_CHUNK");
    // v10 internal A/B alias (not one of the 21 public knobs): hot/cold expert order.
    append_weave_env("hot_cold", "WEAVE_HOT_COLD", "SM90_MOE_HOT_COLD");
    append_weave_env("local_dedup", "WEAVE_LOCAL_SCATTER_DEDUP", "SM90_MOE_LOCAL_SCATTER_DEDUP");
    append_weave_env("dispatch_sms", "WEAVE_DISPATCH_ACTIVE_SMS");
    append_weave_env("comb_sync_chunk", "WEAVE_COMBINE_SYNC_CHUNK");
    append_weave_env("epi_reg_stages", "WEAVE_EPI_REG_STAGES");
    // v13: WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG (legacy aliases
    // WEAVE_BLOCK_M_L1 / _L2) pin a phase's whole matched GEMM tuple by its BM.
    append_weave_env("l1_bm", "WEAVE_GEMM1_CONFIG", "WEAVE_BLOCK_M_L1");
    append_weave_env("l2_bm", "WEAVE_GEMM2_CONFIG", "WEAVE_BLOCK_M_L2");
    append_weave_env("l1_bn", "WEAVE_BLOCK_N_L1");
    append_weave_env("l2_bn", "WEAVE_BLOCK_N_L2");
    append_weave_env("l1_wgs", "WEAVE_WAGS_L1");
    append_weave_env("l2_wgs", "WEAVE_WAGS_L2");
    append_weave_env("inline_roles", "WEAVE_INLINE_ROLES");
    // Named enum knobs: the spec carries the integer code.  Unlike the numeric
    // knobs, an explicit code 0 is meaningful (epilogue_only / reg_2stage /
    // formula), so it must be published instead of being treated as "unset".
    auto append_named_env = [&](const char* key, const char* primary,
                                std::initializer_list<const char*> names) {
        const char* val = WeaveSm90KnobSpec::lookup_env(cfg, primary);
        if (val == nullptr or *val == '\0')
            return;
        int code = 0;
        for (const char* candidate : names) {
            if (std::strcmp(val, candidate) == 0) {
                const std::string needle = std::string(key) + "=";
                if (combined.find(needle) == std::string::npos) {
                    if (not combined.empty())
                        combined += ",";
                    combined += needle + std::to_string(code);
                }
                return;
            }
            ++code;
        }
        append_env_knob(key, val);
    };
    append_named_env("scatter_owner", "WEAVE_SCATTER_OWNER", {"epilogue_only", "comm_only"});
    if (const char* st = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_SCATTER_STAGING"); st != nullptr and *st != '\0') {
        const auto emit_staging_code = [&](int code) {
            if (combined.find("scatter_staging=") == std::string::npos) {
                if (not combined.empty())
                    combined += ",";
                combined += "scatter_staging=" + std::to_string(code);
            }
        };
        if (std::strcmp(st, "reg") == 0 or std::strcmp(st, "reg_2stage") == 0) {
            emit_staging_code(0);
            append_env_knob("scatter_staging_reg", "1");
        } else if (std::strcmp(st, "0") == 0) {
            append_env_knob("scatter_staging_reg", "1");
        } else if (std::strcmp(st, "smem") == 0 or std::strcmp(st, "1") == 0) {
            emit_staging_code(1);
        } else if (std::strcmp(st, "hbm") == 0 or std::strcmp(st, "hbm_dedup") == 0 or std::strcmp(st, "2") == 0) {
            emit_staging_code(2);
        } else {
            append_env_knob("scatter_staging", st);
        }
    }
    if (const char* so = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_SCATTER_OWNER");
        so != nullptr and (std::strcmp(so, "0") == 0 or std::strcmp(so, "epilogue_only") == 0))
        append_env_knob("scatter_owner_epi", "1");
    if (const char* rp = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_REG_PULL_BYTES"); rp != nullptr and *rp != '\0') {
        if (std::strcmp(rp, "0") == 0)
            append_env_knob("reg_pull_off", "1");
        else
            append_env_knob("reg_pull_bytes", rp);
    }
    append_named_env("ready_queue", "WEAVE_READY_QUEUE", {"formula", "sm0_fifo"});
    const auto has_spec_key = [&](const char* key) {
        const std::string needle = std::string(key) + "=";
        return combined.rfind(needle, 0) == 0 or
               combined.find("," + needle) != std::string::npos;
    };
    if (const char* cs = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_COMBINE_SYNC_CHUNK");
        cs != nullptr and std::strcmp(cs, "0") == 0 and not has_spec_key("comb_sync_chunk")) {
        if (not combined.empty())
            combined += ",";
        combined += "comb_sync_chunk=0";
    }
    if (const auto wave = parse_sm90_cu_wave_split_env(cfg); wave.set) {
        if (not has_spec_key("interleave")) {
            if (not combined.empty())
                combined += ",";
            combined += "interleave=" + std::to_string(wave.interleave);
        }
        const char* e_key = wave.interleave == 7 ? "taskq_lag" : "epw";
        if (not has_spec_key(e_key)) {
            if (not combined.empty())
                combined += ",";
            combined += std::string(e_key) + "=" + std::to_string(wave.epw);
        }
    }
    if (const char* rq = WeaveSm90KnobSpec::lookup_env(cfg, "WEAVE_READY_QUEUE");
        rq != nullptr and (std::strcmp(rq, "0") == 0 or std::strcmp(rq, "formula") == 0)) {
        append_env_knob("ready_queue_formula", "1");
    }
    if (combined.empty())
        return spec;
    spec.enabled = true;
    spec.raw = std::move(combined);
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : spec.raw) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ull;
    }
    spec.raw_hash = hash;
    size_t pos = 0;
    while (pos < spec.raw.size()) {
        size_t comma = spec.raw.find(',', pos);
        std::string item = comma == std::string::npos ?
            spec.raw.substr(pos) : spec.raw.substr(pos, comma - pos);
        if (not item.empty()) {
            size_t eq = item.find('=');
            DG_HOST_ASSERT(eq != std::string::npos and eq > 0 and eq + 1 < item.size());
            std::string k_name = item.substr(0, eq);
            if (k_name == "dedup")
                k_name = "dedup_disp";
            spec.kv.emplace_back(std::move(k_name), item.substr(eq + 1));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    // Fail closed on the public WEAVE_* values carried by the spec.  The
    // internal auto-regime keys (bm / bn / wgs / disp_warps / ...) keep their
    // own historically validated ranges and are deliberately not restricted.
    for (const auto& item : spec.kv) {
        const std::string& key = item.first;
        const std::string& value = item.second;
        const auto one_of = [&](std::initializer_list<long> allowed) {
            char* end = nullptr;
            const long v = std::strtol(value.c_str(), &end, 10);
            DG_HOST_ASSERT(end != value.c_str() and *end == '\0');
            bool ok = false;
            for (const long a : allowed)
                ok = ok or (v == a);
            DG_HOST_ASSERT(ok);
        };
        const auto non_negative = [&]() {
            char* end = nullptr;
            const long v = std::strtol(value.c_str(), &end, 10);
            DG_HOST_ASSERT(end != value.c_str() and *end == '\0' and v >= 0);
        };
        if (key == "dispatch_warps" or key == "scatter_warps")
            one_of({0, 4, 8});
        else if (key == "comb_warps")
            one_of({0, 1, 2, 4, 8});
        else if (key == "comb_sync_chunk")
            one_of({0, 16, 32, 64, 128});
        else if (key == "scatter_owner" or key == "ready_queue" or
                 key == "adapt_bm" or key == "adapt_bm_dev" or key == "reg_balance" or
                 key == "local_dedup" or key == "dedup_disp" or key == "sm0_sched")
            one_of({0, 1});
        else if (key == "scatter_staging")
            one_of({0, 1, 2});
        else if (key == "l1_bm" or key == "l2_bm")
            // Must stay inside `layout::nv_moe::kCandidateBlockM`: the SM90 pool
            // padding and ring alignment are sized for that envelope only.
            one_of({0, 8, 16, 32, 64, 96, 128, 192});
        else if (key == "meta_g" or key == "v_head" or
                 key == "dispatch_sms" or key == "scatter_sms")
            non_negative();
    }
    return spec;
}
