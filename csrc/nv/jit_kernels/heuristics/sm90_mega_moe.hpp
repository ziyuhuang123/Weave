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

#include "sm90/types.hpp"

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

// Fail closed on the public WEAVE_* values (the range gate lives in sm90/knobs_spec.hpp).
#if defined(WEAVE_SURFACE_SM90_SPEC_SLICE)
#include <jit_kernels/heuristics/sm90/knobs_spec.hpp>
#include <jit_kernels/heuristics/sm90/regime_selector.hpp>
#else
#include "sm90/knobs_spec.hpp"
#include "sm90/regime_selector.hpp"
#endif

static WeaveSm90KnobSpec get_weave_sm90_spec(const Sm90MoeHeuristicInput& input) {
    return get_weave_sm90_spec(&input);
}

static WeaveSm90KnobSpec get_weave_sm90_spec(const Sm90MoeHeuristicInput& input,
                                             const WeaveLaunchConfig& cfg) {
    return get_weave_sm90_spec(&input, &cfg);
}

#include "sm90/jit_defines.hpp"
#include "sm90/pipeline.hpp"
#include "sm90/legal_config.hpp"
#include "sm90/phase_tuning.hpp"
#include "sm90/select.hpp"

} // namespace deep_gemm
