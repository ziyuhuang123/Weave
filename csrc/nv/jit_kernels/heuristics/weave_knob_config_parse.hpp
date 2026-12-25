#pragma once
// =============================================================================
// Parsing and validation helpers for the unified Weave knob space.
// Included by weave_knob_config.hpp.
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
#include "../../utils/weave_launch_config.hpp"

namespace deep_gemm::weave_knobs {

static inline int bounded_cfg(const WeaveLaunchConfig& cfg,
                              const char* primary, const char* legacy,
                              const int default_value, const int lo,
                              const int hi) {
    const int value = cfg.get<int>(primary, legacy, nullptr, default_value);
    DG_HOST_ASSERT(value >= lo and value <= hi);
    return value;
}

static inline int bounded_env(const char* primary, const char* legacy,
                              const int default_value, const int lo,
                              const int hi) {
    return bounded_cfg(WeaveLaunchConfig::from_current_env(), primary, legacy,
                       default_value, lo, hi);
}

static inline bool is_candidate_block_m(const uint32_t block_m) {
    if (block_m == 0u)
        return true;
    for (const uint32_t candidate : {16u, 32u, 64u, 80u, 96u, 128u, 192u, 240u, 256u})
        if (block_m == candidate)
            return true;
    return false;
}

// Named enum knobs accept either the documented name or its integer code.
// Returns `fallback` when the variable is unset or empty.
static inline int named_cfg(const WeaveLaunchConfig& cfg,
                            const char* name,
                            std::initializer_list<const char*> names,
                            const int fallback) {
    const char* raw = cfg.raw(name);
    if (raw == nullptr or *raw == '\0')
        return fallback;
    int code = 0;
    for (const char* candidate : names) {
        if (std::strcmp(raw, candidate) == 0)
            return code;
        ++code;
    }
    char* end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    DG_HOST_ASSERT(end != raw and *end == '\0' and value >= 0 and
                   value < static_cast<long>(names.size()));
    return static_cast<int>(value);
}

static inline int named_env(const char* name,
                            std::initializer_list<const char*> names,
                            const int fallback) {
    return named_cfg(WeaveLaunchConfig::from_current_env(), name, names, fallback);
}

// Scatter staging accepts canonical {"reg", "smem", "hbm"}, integer codes 0..2,
// and backward-compatible spellings {"reg_2stage", "hbm_dedup"}.
static inline int scatter_staging_cfg(const WeaveLaunchConfig& cfg,
                                      const char* name, const int fallback) {
    const char* raw = cfg.raw(name);
    if (raw == nullptr or *raw == '\0')
        return fallback;
    if (std::strcmp(raw, "reg") == 0 or std::strcmp(raw, "reg_2stage") == 0 or std::strcmp(raw, "0") == 0)
        return 0;
    if (std::strcmp(raw, "smem") == 0 or std::strcmp(raw, "1") == 0)
        return 1;
    if (std::strcmp(raw, "hbm") == 0 or std::strcmp(raw, "hbm_dedup") == 0 or std::strcmp(raw, "2") == 0)
        return 2;
    DG_HOST_ASSERT(false and "Invalid WEAVE_SCATTER_STAGING (expected reg, smem, hbm or 0..2)");
    return fallback;
}

static inline int scatter_staging_env(const char* name, const int fallback) {
    return scatter_staging_cfg(WeaveLaunchConfig::from_current_env(), name, fallback);
}

// Whole per-GEMM config tuple (SM103 FP8xFP4 MegaMoE):
//   WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG = "BM[:STORE_BM[:BK[:STAGES[:EPI_REG_STAGES]]]]"
// (',' is accepted as a separator too).  BM is the phase's M tile, STORE_BM
// the phase's epilogue TMA-store height; BK, smem STAGES and EPI_REG_STAGES are
// launch-wide (one kernel runs both GEMMs) and must agree when both phases set
// them.  A bare integer is the legacy WEAVE_BLOCK_M_L1 / _L2 spelling (BM only).
// The legacy names stay accepted as aliases: WEAVE_BLOCK_M_L1 -> GEMM1,
// WEAVE_BLOCK_M_L2 -> GEMM2.  WEAVE_ADAPT_BM -> WEAVE_ADAPT_GEMM_CONFIG is an alias of an
// accepted-but-not-public name (see adapt_gemm_config_cfg below).
struct GemmPhaseConfig {
    bool set = false;
    int bm = 0, store_bm = 0, bk = 0, stages = 0, epi_reg_stages = 0;
};

static inline GemmPhaseConfig gemm_phase_config_cfg(const WeaveLaunchConfig& lcfg,
                                                    const char* primary,
                                                    const char* legacy) {
    GemmPhaseConfig cfg;
    const char* raw = lcfg.raw(primary);
    if (raw == nullptr or *raw == '\0') {
        raw = legacy != nullptr ? lcfg.raw(legacy) : nullptr;
        if (raw == nullptr or *raw == '\0')
            return cfg;
    }
    int fields[5] = {0, 0, 0, 0, 0};
    int n = 0;
    const char* p = raw;
    while (true) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        DG_HOST_ASSERT(end != p and v >= 0 and v <= 4096 and n < 5);
        fields[n ++] = static_cast<int>(v);
        if (*end == '\0')
            break;
        DG_HOST_ASSERT(*end == ':' or *end == ',');
        p = end + 1;
    }
    cfg.bm = fields[0];
    cfg.store_bm = fields[1];
    cfg.bk = fields[2];
    cfg.stages = fields[3];
    cfg.epi_reg_stages = fields[4];
    cfg.set = cfg.bm != 0 or n > 1;
    DG_HOST_ASSERT(is_candidate_block_m(static_cast<uint32_t>(cfg.bm)));
    DG_HOST_ASSERT(cfg.store_bm == 0 or (cfg.store_bm % 8 == 0 and (cfg.bm == 0 or cfg.store_bm <= cfg.bm)));
    // BK counts elements of the MMA's A operand: 128/256 on the 8-bit paths, and
    // NVFP4 also tiles K at 512 (its packed E2M1 byte count is half of that).
    DG_HOST_ASSERT(cfg.bk == 0 or cfg.bk == 128 or cfg.bk == 256 or cfg.bk == 512);
    DG_HOST_ASSERT(cfg.stages == 0 or (cfg.stages >= 2 and cfg.stages <= 16));
    DG_HOST_ASSERT(cfg.epi_reg_stages >= 0 and cfg.epi_reg_stages <= 4);
    return cfg;
}

static inline GemmPhaseConfig gemm_phase_config_env(const char* primary, const char* legacy) {
    return gemm_phase_config_cfg(WeaveLaunchConfig::from_current_env(), primary, legacy);
}

static inline GemmPhaseConfig gemm1_config_cfg(const WeaveLaunchConfig& cfg) {
    return gemm_phase_config_cfg(cfg, "WEAVE_GEMM1_CONFIG", "WEAVE_BLOCK_M_L1");
}
static inline GemmPhaseConfig gemm2_config_cfg(const WeaveLaunchConfig& cfg) {
    return gemm_phase_config_cfg(cfg, "WEAVE_GEMM2_CONFIG", "WEAVE_BLOCK_M_L2");
}
static inline GemmPhaseConfig gemm1_config_env() {
    return gemm_phase_config_env("WEAVE_GEMM1_CONFIG", "WEAVE_BLOCK_M_L1");
}
static inline GemmPhaseConfig gemm2_config_env() {
    return gemm_phase_config_env("WEAVE_GEMM2_CONFIG", "WEAVE_BLOCK_M_L2");
}

// WEAVE_PRECISION_MODE (then the legacy WEAVE_KNOB_PRECISION_MODE) with the
// spellings of weave_moe/mega/precision.py, case-insensitive and blank-trimmed:
//   0/fp8xfp4, 1/fp4xfp4/nvfp4, 2/fp8xfp8/fp8, 3/bf16/bf16xbf16.
static inline int precision_mode_cfg(const WeaveLaunchConfig& cfg, const int fallback) {
    const char* raw = cfg.raw("WEAVE_PRECISION_MODE");
    if (raw == nullptr)
        raw = cfg.raw("WEAVE_KNOB_PRECISION_MODE");
    if (raw == nullptr)
        return fallback;
    std::string value(raw);
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return fallback;
    value = value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
    for (auto& c : value)
        if (c >= 'A' and c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    if (value == "auto")
        return fallback;
    struct Spelling { const char* name; int code; };
    static constexpr Spelling kSpellings[] = {
        {"0", 0}, {"fp8xfp4", 0},
        {"1", 1}, {"fp4xfp4", 1}, {"nvfp4", 1},
        {"2", 2}, {"fp8xfp8", 2}, {"fp8", 2},
        {"3", 3}, {"bf16", 3}, {"bf16xbf16", 3},
    };
    for (const auto& [name, code] : kSpellings)
        if (value == name)
            return code;
    DG_HOST_UNREACHABLE(std::string("WEAVE_PRECISION_MODE='") + raw +
                        "' is invalid; expected 0/fp8xfp4, 1/fp4xfp4 (nvfp4), "
                        "2/fp8xfp8 (fp8), 3/bf16 (bf16xbf16) or auto");
}

static inline int precision_mode_env(const int fallback) {
    return precision_mode_cfg(WeaveLaunchConfig::from_current_env(), fallback);
}

// ---------------------------------------------------------------------------
// Measured L0/L1 profile injection (from weave_moe/mega/costmodel.py) into
// JIT kernel macros for device-side CTA-0 policy.
// ---------------------------------------------------------------------------
static inline double cta0_parse_double(const char* raw) {
    if (raw == nullptr or *raw == '\0')
        return 0.0;
    char* end = nullptr;
    const double val = std::strtod(raw, &end);
    if (end == raw or *end != '\0' or not std::isfinite(val) or val < 0.0)
        return 0.0;
    return val;
}

static inline uint32_t cta0_parse_u32(const char* raw) {
    if (raw == nullptr or *raw == '\0')
        return 0u;
    char* end = nullptr;
    const unsigned long val = std::strtoul(raw, &end, 10);
    if (end == raw or *end != '\0')
        return 0u;
    return static_cast<uint32_t>(val);
}

static inline double cta0_float_cfg(const WeaveLaunchConfig& cfg, const char* name) {
    return cta0_parse_double(cfg.raw(name));
}

static inline uint32_t cta0_u32_cfg(const WeaveLaunchConfig& cfg, const char* name) {
    return cta0_parse_u32(cfg.raw(name));
}

static inline double cta0_float_env(const char* name) {
    return cta0_parse_double(std::getenv(name));
}

static inline uint32_t cta0_u32_env(const char* name) {
    return cta0_parse_u32(std::getenv(name));
}

static inline bool cta0_profile_has_cfg(const WeaveLaunchConfig& cfg) {
    return cta0_float_cfg(cfg, "WEAVE_CTA0_B_HBM_GBPS") > 0.0 and
           cta0_float_cfg(cfg, "WEAVE_CTA0_B_IN_FULL_GBPS") > 0.0;
}

static inline bool cta0_profile_has_env() {
    return cta0_profile_has_cfg(WeaveLaunchConfig::from_current_env());
}

static inline bool runtime_policy_enabled(const weave::WeaveKnobs& knobs,
                                          const WeaveLaunchConfig& cfg) {
    return knobs.sm0_stream_sched != 0u or
           knobs.reduce_warps != 0u or
           cfg.get_single<int>("WEAVE_CTA0_ENABLE", 0) != 0;
}

static inline bool runtime_policy_enabled(const weave::WeaveKnobs& knobs) {
    return runtime_policy_enabled(knobs, WeaveLaunchConfig::from_current_env());
}

static inline uint64_t cta0_profile_cfg_hash(const WeaveLaunchConfig& cfg) {
    static constexpr const char* kKeys[] = {
        "WEAVE_CTA0_B_HBM_GBPS", "WEAVE_CTA0_B_COPY_GBPS",
        "WEAVE_CTA0_B_IN_FULL_GBPS", "WEAVE_CTA0_B_IN_MID_GBPS",
        "WEAVE_CTA0_MID_WARPS", "WEAVE_CTA0_L_PEER_US", "WEAVE_CTA0_L_FLAG_US",
        "WEAVE_CTA0_TAU_US", "WEAVE_CTA0_TAU_EXTRA_US",
        "WEAVE_CTA0_GAMMA_US", "WEAVE_CTA0_T0_US",
    };
    uint64_t h = 14695981039346656037ull;
    for (const char* key : kKeys) {
        const char* v = cfg.raw(key);
        const char* s = v != nullptr ? v : "";
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(key); *p != 0; ++p)
            h = (h ^ *p) * 1099511628211ull;
        h = (h ^ '=') * 1099511628211ull;
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p != 0; ++p)
            h = (h ^ *p) * 1099511628211ull;
        h = (h ^ ';') * 1099511628211ull;
    }
    return h;
}

static inline uint64_t cta0_profile_env_hash() {
    return cta0_profile_cfg_hash(WeaveLaunchConfig::from_current_env());
}

static inline void emit_cta0_profile_macros(std::ostringstream& out,
                                            const WeaveLaunchConfig& cfg) {
    const bool valid = cta0_profile_has_cfg(cfg);
    out << "#define WEAVE_CTA0_PROFILE_VALID " << (valid ? 1 : 0) << "\n";
    if (not valid)
        return;
    const auto emit_f = [&](const char* macro, const char* env_name) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.9g", cta0_float_cfg(cfg, env_name));
        out << "#define " << macro << " " << buf << "\n";
    };
    emit_f("WEAVE_CTA0_B_HBM_GBPS", "WEAVE_CTA0_B_HBM_GBPS");
    emit_f("WEAVE_CTA0_B_COPY_GBPS", "WEAVE_CTA0_B_COPY_GBPS");
    emit_f("WEAVE_CTA0_B_IN_FULL_GBPS", "WEAVE_CTA0_B_IN_FULL_GBPS");
    emit_f("WEAVE_CTA0_B_IN_MID_GBPS", "WEAVE_CTA0_B_IN_MID_GBPS");
    out << "#define WEAVE_CTA0_MID_WARPS " << cta0_u32_cfg(cfg, "WEAVE_CTA0_MID_WARPS") << "u\n";
    emit_f("WEAVE_CTA0_L_PEER_US", "WEAVE_CTA0_L_PEER_US");
    emit_f("WEAVE_CTA0_L_FLAG_US", "WEAVE_CTA0_L_FLAG_US");
    emit_f("WEAVE_CTA0_TAU_US", "WEAVE_CTA0_TAU_US");
    emit_f("WEAVE_CTA0_TAU_EXTRA_US", "WEAVE_CTA0_TAU_EXTRA_US");
    emit_f("WEAVE_CTA0_GAMMA_US", "WEAVE_CTA0_GAMMA_US");
    emit_f("WEAVE_CTA0_T0_US", "WEAVE_CTA0_T0_US");
}

static inline void emit_cta0_profile_macros(std::ostringstream& out) {
    emit_cta0_profile_macros(out, WeaveLaunchConfig::from_current_env());
}

}  // namespace deep_gemm::weave_knobs
