#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include <deep_gemm/scheduler/weave_knobs.cuh>
#include <jit_kernels/heuristics/weave_knob_config.hpp>

namespace {

#if defined(_WIN32)
// MSVC / MinGW expose only the _putenv_s spelling; the empty value unsets.
int host_setenv(const char* name, const char* value, int) {
    return _putenv_s(name, value);
}
int host_unsetenv(const char* name) {
    return _putenv_s(name, "");
}
#else
int host_setenv(const char* name, const char* value, int overwrite) {
    return ::setenv(name, value, overwrite);
}
int host_unsetenv(const char* name) {
    return ::unsetenv(name);
}
#endif

int g_checks = 0;
int g_failures = 0;
bool g_quiet = false;
std::string g_section;

void section(const char* name) {
    g_section = name;
    if (not g_quiet)
        std::printf("\n== %s ==\n", name);
}

void check(bool ok, const std::string& label) {
    ++g_checks;
    if (not ok) {
        ++g_failures;
        std::printf("  [FAIL] %s :: %s\n", g_section.c_str(), label.c_str());
    }
}

// Every environment name read by from_env(), including the archived DG_*
// aliases, so each case starts from a pristine environment.
const std::vector<std::string>& all_env_names() {
    static const std::vector<std::string> names = {
        "WEAVE_DISPATCH_ACTIVE_SMS", "WEAVE_SCATTER_ACTIVE_SMS",
        "WEAVE_SM0_STREAM_SCHED", "WEAVE_DISPATCH_WARPS", "WEAVE_SCATTER_WARPS",
        "WEAVE_REDUCE_WARPS", "WEAVE_CU_WAVE_SPLIT", "WEAVE_REG_BALANCE",
        "WEAVE_V_HEAD", "WEAVE_READY_GROUP_SIZE", "WEAVE_READY_QUEUE",
        "WEAVE_SCATTER_OWNER", "WEAVE_COMBINE_SYNC_CHUNK", "WEAVE_PRECISION_MODE",
        "WEAVE_ADAPT_BM", "WEAVE_BLOCK_M_L1", "WEAVE_BLOCK_M_L2",
        "WEAVE_REG_PULL_BYTES", "WEAVE_DEDUP_MODE", "WEAVE_SCATTER_STAGING",
        "WEAVE_LOCAL_SCATTER_DEDUP",
        "WEAVE_ADAPT_GEMM_CONFIG", "WEAVE_GEMM1_CONFIG", "WEAVE_GEMM2_CONFIG",
        "WEAVE_LOCALITY_DOMAINS", "WEAVE_AMD_8WAVE_MIN_TOK", "WEAVE_L2_KBLOCK_DEP",
        "WEAVE_RING_BLOCKS", "WEAVE_EARLY_STREAM_REDUCE", "WEAVE_TMEM_PIPELINE_MODE",
        "WEAVE_HEAD_PULL_CHUNK", "WEAVE_EPI_REG_STAGES", "WEAVE_SCHED_L2_RATIO",
        "WEAVE_STORE_BLOCK_M", "WEAVE_STORE_BLOCK_M_L1", "WEAVE_STORE_BLOCK_M_L2",
        "WEAVE_BLOCK_M", "WEAVE_FORCE_OFFICIAL", "WEAVE_H20_CONFIG",
        "WEAVE_KNOB_PRECISION_MODE",
        "DG_DISPATCH_WARPS", "DG_REDUCE_WARPS", "DG_SCATTER_ACTIVE_SMS",
        "DG_LOCALITY_DOMAINS", "DG_SM0_STREAM_SCHED", "DG_AMD_8WAVE_MIN_TOK",
        "DG_V_HEAD", "DG_L2_KBLOCK_DEP", "DG_RING_BLOCKS", "DG_EARLY_STREAM_REDUCE",
        "DG_TMEM_PIPELINE_MODE", "DG_HEAD_PULL_CHUNK", "DG_ADAPT_BM",
        "DG_BLOCK_M_L1", "DG_BLOCK_M_L2", "DG_STORE_BLOCK_M_L1",
        "DG_STORE_BLOCK_M_L2", "DG_LOCAL_SCATTER_DEDUP", "DG_STORE_BLOCK_M",
        "DG_BLOCK_M", "DG_SCATTER_WARPS",
    };
    return names;
}

void clear_env() {
    for (const auto& name : all_env_names())
        host_unsetenv(name.c_str());
}

void set_env(const char* name, const std::string& value) {
    host_setenv(name, value.c_str(), 1);
}

weave::HardwareArch arch_of(const std::string& name) {
    if (name == "sm103" or name == "b300" or name == "sm100")
        return weave::HardwareArch::B300_SM100;
    if (name == "h20" or name == "sm90")
        return weave::HardwareArch::H20_SM90;
    if (name == "mi308x" or name == "gfx942")
        return weave::HardwareArch::MI308X_GFX942;
    std::fprintf(stderr, "unknown arch: %s\n", name.c_str());
    std::exit(2);
}

weave::PrecisionMode prec_of(const std::string& name) {
    if (name == "fp8xfp4") return weave::PrecisionMode::FP8xFP4;
    if (name == "fp4xfp4" or name == "nvfp4") return weave::PrecisionMode::NVFP4;
    if (name == "fp8xfp8" or name == "fp8") return weave::PrecisionMode::FP8xFP8;
    if (name == "bf16") return weave::PrecisionMode::BF16;
    std::fprintf(stderr, "unknown precision: %s\n", name.c_str());
    std::exit(2);
}

const std::vector<weave::HardwareArch>& all_arches() {
    static const std::vector<weave::HardwareArch> arches = {
        weave::HardwareArch::B300_SM100,
        weave::HardwareArch::H20_SM90,
        weave::HardwareArch::MI308X_GFX942,
    };
    return arches;
}

const char* arch_name(weave::HardwareArch arch) {
    switch (arch) {
        case weave::HardwareArch::B300_SM100: return "sm103";
        case weave::HardwareArch::H20_SM90: return "h20";
        default: return "mi308x";
    }
}

weave::WeaveKnobs resolve(weave::HardwareArch arch,
                          weave::PrecisionMode prec = weave::PrecisionMode::FP8xFP4) {
    return deep_gemm::weave_knobs::from_env(arch, prec);
}

// A request is fail-closed iff from_env() throws the repository DGException.
void expect_reject(const std::string& label, weave::HardwareArch arch) {
    try {
        (void) resolve(arch);
        check(false, label + " [" + arch_name(arch) + "] was accepted, expected rejection");
    } catch (const deep_gemm::DGException&) {
        check(true, label);
    } catch (const std::exception& e) {
        check(false, label + " threw a non-DGException: " + e.what());
    }
}

void expect_reject_all(const std::string& label) {
    for (auto arch : all_arches())
        expect_reject(label, arch);
}

// The 14 public knobs, in documentation order: Spatial 5, Temporal 3,
// Implementation 6 (identical to weave_moe/mega/knobs.py).
const std::vector<std::string>& public_knobs() {
    static const std::vector<std::string> names = {
        // Spatial
        "WEAVE_DISPATCH_ACTIVE_SMS", "WEAVE_SCATTER_ACTIVE_SMS",
        "WEAVE_DISPATCH_WARPS", "WEAVE_SCATTER_WARPS", "WEAVE_CU_WAVE_SPLIT",
        // Temporal
        "WEAVE_V_HEAD", "WEAVE_READY_GROUP_SIZE", "WEAVE_SCATTER_OWNER",
        // Implementation
        "WEAVE_PRECISION_MODE", "WEAVE_GEMM1_CONFIG",
        "WEAVE_GEMM2_CONFIG", "WEAVE_REG_PULL_BYTES", "WEAVE_DEDUP_MODE",
        "WEAVE_SCATTER_STAGING",
    };
    return names;
}

// Accepted by the host for backward compatibility but NOT public: WEAVE_ADAPT_GEMM_CONFIG
// (0 = fixed canonical tuple, internal legacy/diagnostic override; unset = adaptive, always on).
const std::vector<std::string>& internal_compat_knobs() {
    static const std::vector<std::string> names = {"WEAVE_ADAPT_GEMM_CONFIG"};
    return names;
}

// Six knobs retired from the public surface.  They remain internal compile-time
// macros (default 0) and internal environment diagnostics of the host parsers.
const std::vector<std::string>& retired_internal_knobs() {
    static const std::vector<std::string> names = {
        "WEAVE_REDUCE_WARPS", "WEAVE_COMBINE_SYNC_CHUNK", "WEAVE_REG_BALANCE",
        "WEAVE_LOCAL_SCATTER_DEDUP", "WEAVE_SM0_STREAM_SCHED", "WEAVE_READY_QUEUE",
    };
    return names;
}

// Legacy environment spellings (transparent aliases): WEAVE_ADAPT_BM aliases the internal compat
// name WEAVE_ADAPT_GEMM_CONFIG, the other two alias the public GEMM1/GEMM2 knobs.
const std::vector<std::pair<std::string, std::string>>& legacy_aliases() {
    static const std::vector<std::pair<std::string, std::string>> aliases = {
        {"WEAVE_ADAPT_BM", "WEAVE_ADAPT_GEMM_CONFIG"},
        {"WEAVE_BLOCK_M_L1", "WEAVE_GEMM1_CONFIG"},
        {"WEAVE_BLOCK_M_L2", "WEAVE_GEMM2_CONFIG"},
    };
    return aliases;
}

#define WEAVE_KNOB_FIELDS(X) \
    X(enable_runtime_cost_model) X(override_mask) X(override_r_mask) \
    X(override_scatter_mode) X(override_v_head) X(block_m_fixed) X(precision_mode) \
    X(dispatch_warps) X(scatter_active_sms) X(locality_domains) X(sm0_stream_sched) \
    X(cu_wave_split) X(amd_8wave_min_tok) X(dispatch_active_sms) X(scatter_owner) \
    X(reduce_warps) X(l2_kblock_dep) X(ring_blocks) X(early_stream_reduce) \
    X(tmem_pipeline_mode) X(head_pull_chunk) X(combine_sync_chunk) X(epi_reg_stages) \
    X(sched_l2_ratio) X(adapt_bm) X(block_m_l1) X(block_m_l2) X(store_block_m_l1) \
    X(store_block_m_l2) X(local_scatter_dedup) X(scatter_staging) X(reg_balance)

std::vector<std::pair<std::string, uint32_t>> fields_of(const weave::WeaveKnobs& k) {
    std::vector<std::pair<std::string, uint32_t>> out;
#define WEAVE_EMIT_FIELD(f) out.emplace_back(#f, k.f);
    WEAVE_KNOB_FIELDS(WEAVE_EMIT_FIELD)
#undef WEAVE_EMIT_FIELD
    return out;
}

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    out += buffer;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string knobs_json(const weave::WeaveKnobs& k) {
    std::string out = "{";
    bool first = true;
    for (const auto& [name, value] : fields_of(k)) {
        if (not first) out += ", ";
        first = false;
        out += "\"" + name + "\": " + std::to_string(value);
    }
    return out + "}";
}

}  // namespace
