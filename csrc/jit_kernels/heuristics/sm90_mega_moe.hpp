#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <string>
#include <array>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <unordered_set>
#include <vector>

#include "../../utils/exception.hpp"
#include "../../utils/system.hpp"
#include "../../utils/weave_launch_config.hpp"

#include <deep_jit/utils/env.hpp>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/nv_moe_workspace.cuh>
#include <deep_gemm/layout/sm90_mega_moe.cuh>
#include <deep_gemm/scheduler/weave_knobs.cuh>

#include "../../utils/math.hpp"
#include "sm90.hpp"
#include "weave_knob_config.hpp"

namespace deep_gemm {

// SM90 uses register-resident WGMMA accumulators and FP8 weights with per-128
// float scale factors; it has no TMEM, FP4, cluster MMA, or TMA multicast.

struct MegaMoESM90Config {
    // Block tiling (no STORE_BLOCK_M / SF_BLOCK_M concept on SM90)
    int block_m, block_n, block_k;

    // Pool capacity, allocated SF capacity, and per-config logical SF stride.
    int num_max_pool_tokens;
    int num_padded_sf_pool_tokens, sf_pool_stride_tokens;

    int num_experts_per_wave;

    int num_sms;

    int num_stages, smem_size;

    // Thread layout: dispatch + non-epilogue (TMA) + epilogue (math)
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;

    // Scheduler and epilogue modes selected for this phase.
    bool direct_l2_scatter, nmajor_schedule, one_warp_cleanup, swap_ab;

    friend std::ostream& operator << (std::ostream& os, const MegaMoESM90Config& config) {
        os << "MegaMoESM90Config("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", num_max_pool_tokens=" << config.num_max_pool_tokens
           << ", num_padded_sf_pool_tokens=" << config.num_padded_sf_pool_tokens
           << ", sf_pool_stride_tokens=" << config.sf_pool_stride_tokens
           << ", num_experts_per_wave=" << config.num_experts_per_wave
           << ", num_sms=" << config.num_sms
           << ", num_stages=" << config.num_stages << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads
           << ", direct_l2_scatter=" << config.direct_l2_scatter
           << ", nmajor_schedule=" << config.nmajor_schedule
           << ", one_warp_cleanup=" << config.one_warp_cleanup
           << ", swap_ab=" << config.swap_ab << ")";
        return os;
    }
};

enum class Sm90MoeHardwareProfile {
    LowSm,
    HighSm
};

struct Sm90MoeHeuristicInput {
    int launch_num_sms;

    int num_ranks, num_experts, num_experts_per_rank;
    int num_max_tokens_per_rank, num_tokens, num_topk;
    int hidden, intermediate_hidden;
    int num_padded_sf_pool_tokens;
    // Globally consistent token count (sum over ranks), or -1 when the caller
    // cannot supply one. Every rank must resolve the SAME launch geometry for a
    // collective kernel, so the load estimate is built from global_tokens(), never
    // from the local share.
    int num_global_tokens = -1;

    // A caller-supplied count (>= 0) is exact. Without one, assume uniform shares
    // (local * ranks), which is exact whenever the shares really are uniform, and
    // floor an idle rank at one token per rank so a 0-token rank does not resolve a
    // different geometry than the ranks that do hold tokens (the S=1 hang).
    int64_t global_tokens() const {
        if (num_global_tokens >= 0)
            return num_global_tokens;
        if (num_ranks <= 1)
            return num_tokens;
        const int64_t per_rank = num_tokens > 1 ? num_tokens : 1;
        return per_rank * num_ranks;
    }
};

struct Sm90MoeNumericalConfig {
    bool bf16_scaled_accum = false;
};

struct Sm90MoeLaunchConfig {
    MegaMoESM90Config l1;
    MegaMoESM90Config l2;
    Sm90MoeNumericalConfig numerical;
    bool fused_single_kernel = false;
};

static Sm90MoeHardwareProfile classify_sm90_moe_hardware(
    const int launch_num_sms) {
    DG_HOST_ASSERT(launch_num_sms > 0);
    return launch_num_sms < 100
        ? Sm90MoeHardwareProfile::LowSm
        : Sm90MoeHardwareProfile::HighSm;
}

enum class Sm90MoeShapeFamily {
    Generic,
    Compact,
    Wide
};

// Tokens-per-expert load, expressed in GLOBAL quantities (routed tokens over all
// ranks vs. all experts). Under uniform shares this is exactly the local ratio
// (local_tokens * topk / experts_per_rank), so the decision is unchanged there;
// under uneven shares it stays identical on every rank, which a local ratio cannot.
struct Sm90MoeLoad {
    int64_t routed_tokens;
    int64_t num_experts;

    bool valid() const {
        return routed_tokens >= 0 and num_experts > 0;
    }

    bool less_than(const int64_t value) const {
        return routed_tokens < value * num_experts;
    }

    bool less_equal(const int64_t value) const {
        return routed_tokens <= value * num_experts;
    }

    bool greater_than(const int64_t value) const {
        return routed_tokens > value * num_experts;
    }

    bool greater_equal(const int64_t value) const {
        return routed_tokens >= value * num_experts;
    }

    bool in_open_closed(const int64_t low, const int64_t high) const {
        return greater_than(low) and less_equal(high);
    }

    bool in_closed(const int64_t low, const int64_t high) const {
        return greater_equal(low) and less_equal(high);
    }
};

static Sm90MoeLoad get_sm90_moe_load(const Sm90MoeHeuristicInput& input) {
    const Sm90MoeLoad load {
        input.global_tokens() * input.num_topk,
        input.num_experts,
    };
    DG_HOST_ASSERT(load.valid());
    return load;
}

struct WeaveSm90KnobSpec {
    bool enabled = false;
    // True only for the unified SM90 skeleton path (kUnifiedWeaveSm90Skeleton*): its
    // global tile keys are the golden BLOCK_M=64 profile and must yield to an
    // explicit per-phase WEAVE_BLOCK_M_L1 / _L2 (see select_mega_moe_sm90).
    // Never part of raw / raw_hash, so it does not perturb the JIT cache tag.
    bool unified_skeleton = false;
    bool explicit_comb_warps_zero = false;
    std::string raw;
    uint64_t raw_hash = 0;
    std::vector<std::pair<std::string, std::string>> kv;

    static const char* lookup_env(const WeaveLaunchConfig* cfg, const char* name) {
        return cfg != nullptr ? cfg->raw(name) : std::getenv(name);
    }

    bool has(const char* k) const {
        for (const auto& p : kv)
            if (p.first == k) return true;
        return false;
    }

    int get_int(const char* k, int def_val) const {
        for (const auto& p : kv) {
            if (p.first == k) {
                char* end = nullptr;
                long v = std::strtol(p.second.c_str(), &end, 10);
                DG_HOST_ASSERT(end != p.second.c_str() and *end == '\0');
                return static_cast<int>(v);
            }
        }
        return def_val;
    }

    bool legacy_scatter_role_disp() const {
        if (not enabled) return false;
        for (const auto& p : kv) {
            if (p.first == "scat_disp") {
                char* end = nullptr;
                long v = std::strtol(p.second.c_str(), &end, 10);
                DG_HOST_ASSERT(end != p.second.c_str() and *end == '\0');
                return v > 0;
            }
            if (p.first == "scatter_role") {
                if (p.second == "1" or p.second == "disp" or p.second == "reuse_dispatch_warps")
                    return true;
                if (p.second == "0" or p.second == "epi" or p.second == "epi_warps")
                    return false;
                DG_HOST_ASSERT(false and "Invalid scatter_role knob");
            }
        }
        return false;
    }

    int resolved_scatter_staging() const {
        if (not enabled) return 0;
        const bool local_dedup = get_int("local_dedup", 0) > 0;
        const bool hbm_scat = get_int("hbm_scat", get_int("hbm_scatter_queue", 0)) > 0;
        const int scatter_sms = get_int("scatter_sms", get_int("scatter_active_sms", 0));
        const bool legacy_disp = legacy_scatter_role_disp();
        const bool explicit_epi_owner = get_int("scatter_owner_epi", 0) > 0;
        const bool explicit_reg_staging = get_int("scatter_staging_reg", 0) > 0;
        // comm_only (explicit, or implied by WEAVE_SCATTER_WARPS) needs a staged
        // handoff: default to the SMEM ring.  WEAVE_REDUCE_WARPS rides the same
        // SMEM ring: the streaming Reduce warps publish per-token NVLink arrival
        // counts straight from the comm-owned scatter, so they no longer need the
        // HBM dedup queue (which would drop the engine off the fastest path).
        const bool comm_req = not explicit_epi_owner and
            (get_int("scatter_owner", 0) == 1 or get_int("scatter_warps", 0) > 0 or
             get_int("comb_warps", 0) > 0);
        const int def_staging = (local_dedup or hbm_scat or (scatter_sms > 0 and not legacy_disp))
            ? 2 : ((legacy_disp or (comm_req and not explicit_reg_staging)) ? 1 : 0);
        const int staging = get_int("scatter_staging", def_staging);
        DG_HOST_ASSERT(staging >= 0 and staging <= 2);
        // The HBM queue / local dedup switches select hbm_dedup; an explicit
        // conflicting staging would make host SMEM sizing disagree with the
        // device layout, so reject it here.
        DG_HOST_ASSERT(staging == 2 or not (local_dedup or hbm_scat));
        // A throttled scatter SM subset without the legacy dispatch role uses
        // the HBM queue on the device unless smem staging is explicit.
        DG_HOST_ASSERT(not (scatter_sms > 0 and not legacy_disp and staging == 0));
        return staging;
    }

    int resolved_scatter_owner() const {
        if (not enabled) return 0;
        const int staging = resolved_scatter_staging();
        const int scatter_sms = get_int("scatter_sms", get_int("scatter_active_sms", 0));
        const bool legacy_disp = legacy_scatter_role_disp();
        const int def_owner = get_int("scatter_owner_epi", 0) > 0
            ? 0 : ((staging != 0 or legacy_disp or scatter_sms > 0) ? 1 : 0);
        const int owner = get_int("scatter_owner", def_owner);
        DG_HOST_ASSERT(owner == 0 or owner == 1);
        DG_HOST_ASSERT(staging == 0 or owner == 1);
        DG_HOST_ASSERT(owner == 0 or staging != 0);
        DG_HOST_ASSERT(scatter_sms == 0 or owner == 1);
        return owner;
    }

    bool is_scatter_role_disp() const {
        return enabled and resolved_scatter_owner() == 1;
    }

    // Dedicated streaming Reduce warps.  On the fused comm_owned SMEM engine the
    // scatter warps publish per-token NVLink arrival counts, so two Reduce warps
    // are the default of the private-spec engine: they fit the 4-WG register
    // grant while leaving the scatter warp count untouched.  The unified
    // skeleton (unified_skeleton) defaults to 0 instead: on 4xH20 EP4 (ABBA)
    // R=2 measured 3431.5 us vs 2221.6 us at S=1024 and the unset-knob
    // default 10285 us vs 5249.7 us at S=4096, so streaming Reduce is opt-in
    // there.  An explicit WEAVE_REDUCE_WARPS always wins.
    int resolved_comb_warps() const {
        if (not enabled) return 0;
        // The public knob documents 0 as "off (tail-only Combine)"; an explicit
        // zero must win over the engine default even though the spec parser
        // drops zero-valued env knobs.
        if (explicit_comb_warps_zero)
            return 0;
        const bool smem_stream_engine = get_int("fused", 0) > 0 and
            resolved_scatter_owner() == 1 and resolved_scatter_staging() == 1;
        const bool non_swap_2wg = get_int("fp32_pipe", 0) > 0 and get_int("swap", 0) == 0 and
            get_int("l1_bm", 64) == 64 and get_int("l2_bm", 64) == 64;
        const int warps = get_int("comb_warps",
            (smem_stream_engine and (not unified_skeleton or non_swap_2wg)) ? 2 : 0);
        // The comm-owned SMEM handoff needs at least one scatter warp left over,
        // and the CTA dispatch group caps at 8 warps: 8 Reduce warps would starve
        // the scatter.  Fail closed instead of emitting an unlaunchable kernel.
        DG_HOST_ASSERT(not smem_stream_engine or warps <= 4);
        return warps;
    }
};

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
    const bool force_enable = false) {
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
        return parse_weave_sm90_spec_string(WeaveSm90AutoRegimeSelector::kFallbackBn128);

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
    return parse_weave_sm90_spec_string(selected_cfg);
}

static bool has_any_public_weave_sm90_env(const WeaveLaunchConfig* cfg = nullptr) {
    for (const char* name : {
            "WEAVE_DISPATCH_ACTIVE_SMS", "WEAVE_SCATTER_ACTIVE_SMS",
            "WEAVE_SM0_STREAM_SCHED", "WEAVE_DISPATCH_WARPS",
            "WEAVE_SCATTER_WARPS", "WEAVE_REDUCE_WARPS", "WEAVE_REG_BALANCE",
            "WEAVE_CU_WAVE_SPLIT",
            "WEAVE_V_HEAD", "WEAVE_READY_GROUP_SIZE", "WEAVE_READY_QUEUE",
            "WEAVE_SCATTER_OWNER", "WEAVE_COMBINE_SYNC_CHUNK",
            "WEAVE_ADAPT_BM", "WEAVE_BLOCK_M_L1", "WEAVE_BLOCK_M_L2",
            "WEAVE_ADAPT_GEMM_CONFIG", "WEAVE_GEMM1_CONFIG", "WEAVE_GEMM2_CONFIG",
            "WEAVE_DEDUP_MODE", "WEAVE_SCATTER_STAGING", "WEAVE_LOCAL_SCATTER_DEDUP",
            "WEAVE_REG_PULL_BYTES"}) {
        const char* v = WeaveSm90KnobSpec::lookup_env(cfg, name);
        if (v != nullptr and *v != '\0')
            return true;
    }
    return false;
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
            return input != nullptr ? make_weave_sm90_auto_spec(*input, true) : WeaveSm90KnobSpec{};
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
        return make_weave_sm90_auto_spec(*input, false);
    return {};
}

static WeaveSm90KnobSpec get_weave_sm90_spec(const Sm90MoeHeuristicInput& input) {
    return get_weave_sm90_spec(&input);
}

static WeaveSm90KnobSpec get_weave_sm90_spec(const Sm90MoeHeuristicInput& input,
                                             const WeaveLaunchConfig& cfg) {
    return get_weave_sm90_spec(&input, &cfg);
}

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

// Mirror the device kernel's pre-barrier alias region so invalid combine
// vectorization is rejected before NVRTC sees a shape specialization.
static uint32_t get_sm90_moe_pre_barrier_smem_size_for_combine(
    const Sm90MoeHeuristicInput& input,
    const MegaMoESM90Config& config) {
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
    const auto weave = get_weave_sm90_spec(input);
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
    const bool weave_enabled_hint = false) {
    const int num_epilogue_warpgroups = config.num_epilogue_threads / 128;
    const bool weave_enabled = weave_enabled_hint or get_weave_sm90_spec().enabled;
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
           (supports_sm90_moe_bf16_scaled_accum(config.l1, weave.enabled) and
            supports_sm90_moe_bf16_scaled_accum(config.l2, weave.enabled));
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

} // namespace deep_gemm
