#pragma once
// =============================================================================
// Host-side resolution of the unified Weave knob space.
//
// This header is the single host entry point that turns an immutable
// WeaveLaunchConfig (or, in standalone host surface tests, the environment)
// into a WeaveKnobs request.  Every field of WeaveKnobs is either read by the
// CTA-0 cost model or copied into a JIT define by a backend dispatcher; there
// are no inert fields.  Backends that cannot implement a knob reject the
// request at parse time instead of silently ignoring it.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <sstream>
#include <string>

#include <deep_gemm/scheduler/weave_knobs.cuh>

#include "../../utils/exception.hpp"
#include "../../utils/system.hpp"
#include "../../utils/weave_launch_config.hpp"
#include "weave_knob_config_parse.hpp"

namespace deep_gemm::weave_knobs {

// WEAVE_ADAPT_GEMM_CONFIG (legacy alias WEAVE_ADAPT_BM, plus DG_ADAPT_BM): NOT a public
// knob (the public surface is 14 knobs), kept for backward compatibility.  -1 = unset
// (adaptive default: host shape-adaptive tuple selection is always on), 0 = fixed
// canonical tuple (internal legacy/diagnostic override), 1 = adaptive host (M, N, K)
// selector.  A pinned WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG tuple wins over it.
static inline int adapt_gemm_config_cfg(const WeaveLaunchConfig& cfg) {
    for (const char* name : {"WEAVE_ADAPT_GEMM_CONFIG", "WEAVE_ADAPT_BM", "DG_ADAPT_BM"}) {
        const char* raw = cfg.raw(name);
        if (raw == nullptr or *raw == '\0')
            continue;
        const int v = cfg.get_single<int>(name, 0);
        DG_HOST_ASSERT(v == 0 or v == 1);
        return v;
    }
    return -1;
}

static inline int adapt_gemm_config_env() {
    return adapt_gemm_config_cfg(WeaveLaunchConfig::from_current_env());
}

static inline void validate(const weave::WeaveKnobs& knobs, const weave::HardwareArch arch);
static inline int precision_mode_cfg(const WeaveLaunchConfig& cfg, const int fallback);
static inline int precision_mode_env(const int fallback);

static inline weave::WeaveKnobs from_config(
        const weave::HardwareArch arch,
        const weave::PrecisionMode precision,
        const WeaveLaunchConfig& cfg) {
    weave::WeaveKnobs knobs = weave::default_weave_knobs(arch, precision);

    // Spatial
    knobs.dispatch_warps = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_DISPATCH_WARPS", "DG_DISPATCH_WARPS",
        static_cast<int>(knobs.dispatch_warps), 0, 8));
    knobs.reduce_warps = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_REDUCE_WARPS", "DG_REDUCE_WARPS",
        static_cast<int>(knobs.reduce_warps), 0, 8));
    knobs.scatter_active_sms = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_SCATTER_ACTIVE_SMS", "DG_SCATTER_ACTIVE_SMS",
        static_cast<int>(knobs.scatter_active_sms), 0, 1024));
    knobs.locality_domains = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_LOCALITY_DOMAINS", "DG_LOCALITY_DOMAINS",
        static_cast<int>(knobs.locality_domains), 0, 4));
    const int ready_queue_mode = named_cfg(
        cfg, "WEAVE_READY_QUEUE", {"formula", "sm0_fifo"}, 0);
    const bool sm0_explicit = cfg.is_set("WEAVE_SM0_STREAM_SCHED") or
                              cfg.is_set("DG_SM0_STREAM_SCHED");
    knobs.sm0_stream_sched = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_SM0_STREAM_SCHED", "DG_SM0_STREAM_SCHED",
        static_cast<int>(knobs.sm0_stream_sched), 0, 1));
    if (not sm0_explicit and ready_queue_mode == 1)
        knobs.sm0_stream_sched = 1u;
    knobs.cu_wave_split = static_cast<uint32_t>(named_cfg(
        cfg, "WEAVE_CU_WAVE_SPLIT", {"auto", "0-8", "4-4", "8-0"},
        static_cast<int>(knobs.cu_wave_split)));
    const auto warp_split = parse_warp_split_alias(cfg);
    if (warp_split.specified) {
        if (arch == weave::HardwareArch::MI308X_GFX942) {
            if (warp_split.cu_wave_split > 0) {
                DG_HOST_ASSERT((knobs.cu_wave_split == 0u or
                                knobs.cu_wave_split == static_cast<uint32_t>(warp_split.cu_wave_split)) and
                               "WEAVE_WARP_SPLIT contradicts WEAVE_CU_WAVE_SPLIT");
                knobs.cu_wave_split = static_cast<uint32_t>(warp_split.cu_wave_split);
            }
        } else if (warp_split.communication_warps > 0) {
            const int explicit_dispatch = cfg.get<int>("WEAVE_DISPATCH_WARPS", nullptr, nullptr, 0);
            DG_HOST_ASSERT((explicit_dispatch == 0 or
                            explicit_dispatch == warp_split.communication_warps) and
                           "WEAVE_WARP_SPLIT contradicts WEAVE_DISPATCH_WARPS");
            knobs.dispatch_warps = static_cast<uint32_t>(warp_split.communication_warps);
        }
    }
    knobs.amd_8wave_min_tok = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_AMD_8WAVE_MIN_TOK", "DG_AMD_8WAVE_MIN_TOK",
        static_cast<int>(knobs.amd_8wave_min_tok), 0, 65536));
    knobs.dispatch_active_sms = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_DISPATCH_ACTIVE_SMS", nullptr,
        static_cast<int>(knobs.dispatch_active_sms), 0, 1024));

    // Temporal
    const int v_head_env = cfg.get<int>("WEAVE_V_HEAD", "DG_V_HEAD", nullptr, -1);
    DG_HOST_ASSERT(v_head_env >= -1 and v_head_env <= 65536);
    if (v_head_env > 0) {
        knobs.override_v_head = static_cast<uint32_t>(v_head_env);
        knobs.override_mask |= weave::kOverrideVHead;
    } else if (v_head_env == 0) {
        knobs.override_v_head = weave::kAutoU32;
        knobs.override_mask &= ~static_cast<uint32_t>(weave::kOverrideVHead);
    }
    knobs.l2_kblock_dep = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_L2_KBLOCK_DEP", "DG_L2_KBLOCK_DEP",
        static_cast<int>(knobs.l2_kblock_dep), 0, 1));
    knobs.ring_blocks = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_RING_BLOCKS", "DG_RING_BLOCKS",
        static_cast<int>(knobs.ring_blocks), 0, 1 << 20));
    knobs.early_stream_reduce = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_EARLY_STREAM_REDUCE", "DG_EARLY_STREAM_REDUCE",
        static_cast<int>(knobs.early_stream_reduce), 0, 1));
    knobs.tmem_pipeline_mode = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_TMEM_PIPELINE_MODE", "DG_TMEM_PIPELINE_MODE",
        static_cast<int>(knobs.tmem_pipeline_mode), 0, 200));
    knobs.head_pull_chunk = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_HEAD_PULL_CHUNK", "DG_HEAD_PULL_CHUNK",
        static_cast<int>(knobs.head_pull_chunk), 0, 65536));
    knobs.combine_sync_chunk = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_COMBINE_SYNC_CHUNK", nullptr,
        static_cast<int>(knobs.combine_sync_chunk), 0, 896));
    knobs.epi_reg_stages = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_EPI_REG_STAGES", nullptr,
        static_cast<int>(knobs.epi_reg_stages), 0, 4));
    knobs.sched_l2_ratio = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_SCHED_L2_RATIO", nullptr,
        static_cast<int>(knobs.sched_l2_ratio), 1, 4));

    // Implementation
    // Precision is the dispatched backend's; the config (aliases accepted) only selects it in Python.
    (void) precision_mode_cfg(cfg, -1);  // rejects unknown WEAVE_PRECISION_MODE spellings everywhere
    knobs.precision_mode = static_cast<uint32_t>(precision);
    {
        const int adapt = adapt_gemm_config_cfg(cfg);
        knobs.adapt_bm = adapt >= 0 ? static_cast<uint32_t>(adapt) : knobs.adapt_bm;
    }
    knobs.block_m_l1 = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_BLOCK_M_L1", "DG_BLOCK_M_L1",
        static_cast<int>(knobs.block_m_l1), 0, 256));
    knobs.block_m_l2 = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_BLOCK_M_L2", "DG_BLOCK_M_L2",
        static_cast<int>(knobs.block_m_l2), 0, 256));
    knobs.store_block_m_l1 = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_STORE_BLOCK_M_L1", "DG_STORE_BLOCK_M_L1",
        static_cast<int>(knobs.store_block_m_l1), 0, 256));
    knobs.store_block_m_l2 = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_STORE_BLOCK_M_L2", "DG_STORE_BLOCK_M_L2",
        static_cast<int>(knobs.store_block_m_l2), 0, 256));
    // New whole-tuple spellings win over the legacy per-field names.
    {
        const auto g1 = gemm_phase_config_cfg(cfg, "WEAVE_GEMM1_CONFIG", nullptr);
        const auto g2 = gemm_phase_config_cfg(cfg, "WEAVE_GEMM2_CONFIG", nullptr);
        if (g1.set) {
            knobs.block_m_l1 = static_cast<uint32_t>(g1.bm);
            if (g1.store_bm != 0)
                knobs.store_block_m_l1 = static_cast<uint32_t>(g1.store_bm);
        }
        if (g2.set) {
            knobs.block_m_l2 = static_cast<uint32_t>(g2.bm);
            if (g2.store_bm != 0)
                knobs.store_block_m_l2 = static_cast<uint32_t>(g2.store_bm);
        }
    }
    knobs.local_scatter_dedup = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_LOCAL_SCATTER_DEDUP", "DG_LOCAL_SCATTER_DEDUP",
        static_cast<int>(knobs.local_scatter_dedup), 0, 1));
    knobs.reg_balance = static_cast<uint32_t>(bounded_cfg(
        cfg, "WEAVE_REG_BALANCE", nullptr,
        static_cast<int>(knobs.reg_balance), 0, 1));

    // Scatter ownership and staging.
    const bool owner_set = cfg.is_set("WEAVE_SCATTER_OWNER");
    const uint32_t requested_owner = static_cast<uint32_t>(named_cfg(
        cfg, "WEAVE_SCATTER_OWNER", {"epilogue_only", "comm_only"},
        static_cast<int>(knobs.scatter_owner)));
    const bool epilogue_owner_pinned = owner_set and requested_owner == 0u;
    const bool staging_set = cfg.is_set("WEAVE_SCATTER_STAGING");
    knobs.scatter_staging = static_cast<uint32_t>(scatter_staging_cfg(
        cfg, "WEAVE_SCATTER_STAGING",
        static_cast<int>(knobs.scatter_staging)));
    if (not staging_set and knobs.local_scatter_dedup != 0u and not epilogue_owner_pinned)
        knobs.scatter_staging = 2u;
    if (knobs.scatter_staging == 2u)
        knobs.local_scatter_dedup = 1u;
    knobs.scatter_owner = requested_owner;
    if (not owner_set and (knobs.scatter_staging != 0u or knobs.scatter_active_sms != 0u))
        knobs.scatter_owner = 1u;
    if (knobs.local_scatter_dedup != 0u and knobs.scatter_owner == 0u)
        DG_HOST_ASSERT(epilogue_owner_pinned);

    // Legacy primary spellings map onto the phase-specific fields.
    const int legacy_store_m = cfg.get<int>(
        "WEAVE_STORE_BLOCK_M", "DG_STORE_BLOCK_M", nullptr, 0);
    if (legacy_store_m > 0 and knobs.store_block_m_l1 == 0u)
        knobs.store_block_m_l1 = static_cast<uint32_t>(legacy_store_m);
    const int legacy_block_m = cfg.get<int>(
        "WEAVE_BLOCK_M", "DG_BLOCK_M", nullptr, 0);
    if (legacy_block_m > 0 and knobs.block_m_l1 == 0u)
        knobs.block_m_l1 = static_cast<uint32_t>(legacy_block_m);

    // Four public knobs are consumed directly by the backend JIT define blocks
    // instead of the CTA-0 ABI.  Validate them here so every public WEAVE_*
    // name is fail-closed at the single host entry point.
    const int scatter_warps = cfg.get<int>(
        "WEAVE_SCATTER_WARPS", "DG_TUNE_D7_WARPS", "DG_TUNE_D7_SCATTER_WARPS",
        cfg.get_single<int>("DG_SCATTER_WARPS", 0));
    DG_HOST_ASSERT(scatter_warps == 0 or scatter_warps == 4 or scatter_warps == 8);
    const int reg_pull_bytes = cfg.get<int>(
        "WEAVE_REG_PULL_BYTES", "DG_TUNE_D2_REG_PULL_BYTES",
        "DG_ISOLATED_D2_REG_PULL_BYTES", 0);
    DG_HOST_ASSERT(reg_pull_bytes == 0 or (reg_pull_bytes >= 512 and
                   reg_pull_bytes <= 4096 and reg_pull_bytes % 512 == 0));
    const int ready_group_size = cfg.get<int>(
        "WEAVE_READY_GROUP_SIZE", "DG_TUNE_D1_G", "DG_ISOLATED_D1_G", 0);
    DG_HOST_ASSERT(ready_group_size >= 0);
    knobs.ready_group_size = static_cast<uint32_t>(ready_group_size);
    const bool dedup_set = cfg.is_set("WEAVE_DEDUP_MODE");
    const int dedup_mode = cfg.get<int>("WEAVE_DEDUP_MODE", nullptr, nullptr, 0);
    DG_HOST_ASSERT(dedup_mode == 0 or dedup_mode == 1);
    knobs.dedup_mode = dedup_set ? static_cast<uint32_t>(dedup_mode)
                                 : weave::kAutoU32;

    validate(knobs, arch);
    return knobs;
}

static inline weave::WeaveKnobs from_env(
        const weave::HardwareArch arch,
        const weave::PrecisionMode precision) {
    return from_config(arch, precision, WeaveLaunchConfig::from_current_env());
}

static inline void validate(const weave::WeaveKnobs& knobs,
                            const weave::HardwareArch arch) {
    DG_HOST_ASSERT(knobs.dispatch_warps == 0u or
                   knobs.dispatch_warps == 4u or knobs.dispatch_warps == 8u);
    DG_HOST_ASSERT(knobs.reduce_warps == 0u or knobs.reduce_warps == 1u or
                   knobs.reduce_warps == 2u or knobs.reduce_warps == 4u or
                   knobs.reduce_warps == 8u);
    DG_HOST_ASSERT(knobs.sm0_stream_sched <= 1u);
    DG_HOST_ASSERT(knobs.cu_wave_split <= 3u);
    DG_HOST_ASSERT(knobs.l2_kblock_dep <= 1u);
    DG_HOST_ASSERT(knobs.early_stream_reduce <= 1u);
    DG_HOST_ASSERT(knobs.adapt_bm <= 1u);
    DG_HOST_ASSERT(knobs.local_scatter_dedup <= 1u);
    DG_HOST_ASSERT(knobs.locality_domains == 0u or knobs.locality_domains == 1u or
                   knobs.locality_domains == 2u or knobs.locality_domains == 4u);
    if (knobs.locality_domains == 2u)
        DG_HOST_ASSERT(arch == weave::HardwareArch::B300_SM100);
    if (knobs.locality_domains == 4u)
        DG_HOST_ASSERT(arch == weave::HardwareArch::MI308X_GFX942);
    DG_HOST_ASSERT(is_candidate_block_m(knobs.block_m_l1));
    DG_HOST_ASSERT(is_candidate_block_m(knobs.block_m_l2));
    DG_HOST_ASSERT(knobs.store_block_m_l1 == 0u or knobs.store_block_m_l1 % 8u == 0u);
    DG_HOST_ASSERT(knobs.store_block_m_l2 == 0u or knobs.store_block_m_l2 % 8u == 0u);
    DG_HOST_ASSERT(knobs.tmem_pipeline_mode == 0u or
                   knobs.tmem_pipeline_mode == 100u or
                   knobs.tmem_pipeline_mode == 175u or
                   knobs.tmem_pipeline_mode == 200u);
    if (knobs.tmem_pipeline_mode == 175u)
        DG_HOST_ASSERT(arch == weave::HardwareArch::B300_SM100);
    DG_HOST_ASSERT(knobs.scatter_owner <= 1u);
    DG_HOST_ASSERT(knobs.scatter_staging <= 2u);
    if (knobs.local_scatter_dedup != 0u and knobs.scatter_owner != 0u)
        DG_HOST_ASSERT(knobs.scatter_staging == 2u);
    if (knobs.local_scatter_dedup != 0u and knobs.scatter_owner == 0u) {
        DG_HOST_ASSERT(arch == weave::HardwareArch::B300_SM100);
        DG_HOST_ASSERT(knobs.scatter_staging == 0u);
        DG_HOST_ASSERT(knobs.combine_sync_chunk == 0u and knobs.early_stream_reduce == 0u and
                       knobs.reduce_warps == 0u);
    }
    if (knobs.scatter_staging != 0u)
        DG_HOST_ASSERT(knobs.scatter_owner == 1u);
    if (knobs.scatter_active_sms != 0u)
        DG_HOST_ASSERT(knobs.scatter_owner == 1u);
    DG_HOST_ASSERT(knobs.combine_sync_chunk == 0u or knobs.combine_sync_chunk == 16u or
                   knobs.combine_sync_chunk == 32u or knobs.combine_sync_chunk == 64u or
                   knobs.combine_sync_chunk == 128u or knobs.combine_sync_chunk == 896u);
    if (knobs.combine_sync_chunk != 0u and arch != weave::HardwareArch::B300_SM100)
        DG_HOST_ASSERT(knobs.local_scatter_dedup == 1u);
    DG_HOST_ASSERT(knobs.epi_reg_stages <= 4u);
    DG_HOST_ASSERT(knobs.sched_l2_ratio >= 1u and knobs.sched_l2_ratio <= 4u);
    DG_HOST_ASSERT(knobs.reg_balance <= 1u);
}

static inline uint32_t resolve_tmem_pipeline_mode(
        const weave::WeaveKnobs& knobs, const uint32_t block_m) {
    if (knobs.tmem_pipeline_mode != 0u)
        return knobs.tmem_pipeline_mode;
    // Auto: 2.0 stages below the 256-row tile, 1.75 overlapping at 256.
    return block_m >= 256u ? 175u : 200u;
}

static inline const char* tmem_pipeline_mode_name(const uint32_t mode) {
    return mode == 100u ? "1.0" : (mode == 175u ? "1.75" : "2.0");
}

}  // namespace deep_gemm::weave_knobs
