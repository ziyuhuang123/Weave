#pragma once

#include "harness.hpp"

namespace {

// ---------------------------------------------------------------------------
// 1. Compiled defaults and the constexpr ABI.
// ---------------------------------------------------------------------------
void test_defaults() {
    section("compiled defaults / ABI");
    clear_env();
    for (auto arch : all_arches()) {
        for (auto prec : {weave::PrecisionMode::FP8xFP4, weave::PrecisionMode::NVFP4,
                          weave::PrecisionMode::FP8xFP8, weave::PrecisionMode::BF16}) {
            const auto knobs = resolve(arch, prec);
            const auto defaults = weave::default_weave_knobs(arch, prec);
            const auto a = fields_of(knobs);
            const auto b = fields_of(defaults);
            check(a.size() == b.size() and a.size() == 32, "WeaveKnobs exposes 32 fields");
            for (size_t i = 0; i < a.size() and i < b.size(); ++i)
                check(a[i] == b[i], std::string("unset env keeps compiled default ") +
                                    arch_name(arch) + "." + a[i].first);
            check(knobs.precision_mode == static_cast<uint32_t>(prec),
                  std::string("precision argument is honoured on ") + arch_name(arch));
        }
    }
    static_assert(WEAVE_DISPATCH_WARPS == 0u, "default dispatch warps is auto");
    static_assert(WEAVE_CU_WAVE_SPLIT <= 3u, "CU wave split stays inside the enum");
    static_assert(WEAVE_COMBINE_SYNC_CHUNK == 0u, "default combine sync is a global barrier");
    check(WEAVE_SCATTER_ACTIVE_SMS == 0u, "WEAVE_SCATTER_ACTIVE_SMS default 0");
    check(WEAVE_DISPATCH_ACTIVE_SMS == 0u, "WEAVE_DISPATCH_ACTIVE_SMS default 0");
    // Retired from the public surface: the internal `#ifndef` fallback is 0 and
    // must keep compiling (WEAVE_READY_QUEUE's fallback lives at the kernel use
    // sites; tests/test_weave_knobs_surface.py checks those statically).
    static_assert(WEAVE_SM0_STREAM_SCHED == 0u, "retired SM0 scheduler pin falls back to 0");
    static_assert(WEAVE_REDUCE_WARPS == 0u, "retired Reduce warp pin falls back to 0");
    static_assert(WEAVE_REG_BALANCE == 0u, "retired register-balance pin falls back to 0");
    static_assert(WEAVE_LOCAL_SCATTER_DEDUP == 0u, "retired local-dedup pin falls back to 0");
    check(WEAVE_SM0_STREAM_SCHED == 0u, "WEAVE_SM0_STREAM_SCHED internal fallback 0");
    check(WEAVE_REDUCE_WARPS == 0u, "WEAVE_REDUCE_WARPS internal fallback 0");
    check(WEAVE_CU_WAVE_SPLIT == 0u, "WEAVE_CU_WAVE_SPLIT default auto");
    check(WEAVE_REG_BALANCE == 0u, "WEAVE_REG_BALANCE default 0");
    check(WEAVE_ADAPT_BM == 0u, "WEAVE_ADAPT_BM default 0");
    check(WEAVE_BLOCK_M_L1 == 0u and WEAVE_BLOCK_M_L2 == 0u, "BLOCK_M_L1/L2 default auto");
    check(WEAVE_LOCAL_SCATTER_DEDUP == 0u, "WEAVE_LOCAL_SCATTER_DEDUP default 0");
    check(WEAVE_SCATTER_STAGING == 0u, "WEAVE_SCATTER_STAGING default reg_2stage");
    check(WEAVE_SCATTER_OWNER == 0u, "WEAVE_SCATTER_OWNER default epilogue_only");
    check(WEAVE_COMBINE_SYNC_CHUNK == 0u, "WEAVE_COMBINE_SYNC_CHUNK default global barrier");
    check(WEAVE_PRECISION_MODE == 0u, "WEAVE_PRECISION_MODE default fp8xfp4");
    check(WEAVE_V_HEAD == weave::kAutoU32, "WEAVE_V_HEAD default automatic");
    check(WEAVE_ENABLE_COST_MODEL == 1u, "preset 0 keeps the runtime cost model");
    check(WEAVE_ABLATION_PRESET == 0, "default ablation preset is 0 (Weave)");

    // r_mask packing: [7:0] comm, [15:8] compute, [23:16] groups, [31] hetero.
    constexpr uint32_t mask = weave::encode_r_mask(4u, 8u, 4u, true);
    static_assert(weave::r_comm_units(mask) == 4u, "r_mask comm lane");
    static_assert(weave::r_comp_units(mask) == 8u, "r_mask compute lane");
    static_assert(weave::r_groups(mask) == 4u, "r_mask group lane");
    static_assert(weave::r_heterogeneous(mask), "r_mask heterogeneous bit");
    static_assert(weave::default_r_mask_for_arch(weave::HardwareArch::H20_SM90) ==
                  weave::encode_r_mask(2u, 16u, 5u, false), "H20 default role mask");
    check(weave::default_r_mask_for_arch(weave::HardwareArch::B300_SM100) ==
              weave::encode_r_mask(4u, 8u, 4u, false), "SM103 default role mask");
    check(weave::default_r_mask_for_arch(weave::HardwareArch::MI308X_GFX942) ==
              weave::encode_r_mask(0u, 8u, 8u, false), "MI308X default role mask");
    for (auto mode : {weave::PrecisionMode::FP8xFP4, weave::PrecisionMode::NVFP4,
                      weave::PrecisionMode::FP8xFP8, weave::PrecisionMode::BF16})
        check(std::strlen(weave::precision_mode_name(mode)) > 0,
              "precision_mode_name is non-empty for every mode");
}

// ---------------------------------------------------------------------------
// 2. Every documented integer value of every host-resolved knob.
// ---------------------------------------------------------------------------
struct IntKnobCase {
    const char* env;
    uint32_t weave::WeaveKnobs::*field;
    std::vector<int> legal;
    std::vector<int> illegal;
};

void test_integer_values() {
    section("documented integer values");
    const std::vector<IntKnobCase> cases = {
        {"WEAVE_DISPATCH_ACTIVE_SMS", &weave::WeaveKnobs::dispatch_active_sms,
         {0, 1, 2, 4, 8, 16, 32, 64, 78, 148, 256, 1024}, {1025, 2048, -1, -1024}},
        {"WEAVE_SCATTER_ACTIVE_SMS", &weave::WeaveKnobs::scatter_active_sms,
         {0, 1, 2, 4, 8, 16, 32, 64, 78, 80, 148, 1024}, {1025, 2048, -1}},
        {"WEAVE_SM0_STREAM_SCHED", &weave::WeaveKnobs::sm0_stream_sched,
         {0, 1}, {2, 3, 8, -1}},
        {"WEAVE_DISPATCH_WARPS", &weave::WeaveKnobs::dispatch_warps,
         {0, 4, 8}, {1, 2, 3, 5, 6, 7, 9, 16, -1}},
        {"WEAVE_REDUCE_WARPS", &weave::WeaveKnobs::reduce_warps,
         {0, 1, 2, 4, 8}, {3, 5, 6, 7, 9, 16, -1}},
        {"WEAVE_REG_BALANCE", &weave::WeaveKnobs::reg_balance,
         {0, 1}, {2, 3, -1}},
        {"WEAVE_ADAPT_BM", &weave::WeaveKnobs::adapt_bm,
         {0, 1}, {2, 3, -1}},
        {"WEAVE_ADAPT_GEMM_CONFIG", &weave::WeaveKnobs::adapt_bm,
         {0, 1}, {2, 3, -1}},
        {"WEAVE_LOCAL_SCATTER_DEDUP", &weave::WeaveKnobs::local_scatter_dedup,
         {0, 1}, {2, 3, -1}},
        {"WEAVE_GEMM1_CONFIG", &weave::WeaveKnobs::block_m_l1,
         {0, 16, 32, 64, 80, 96, 128, 192, 240, 256},
         {1, 15, 17, 48, 63, 100, 127, 129, 200, 255, 257, 512, -1}},
        {"WEAVE_GEMM2_CONFIG", &weave::WeaveKnobs::block_m_l2,
         {0, 16, 32, 64, 80, 96, 128, 192, 240, 256},
         {1, 15, 17, 48, 63, 100, 127, 129, 200, 255, 257, 512, -1}},
        {"WEAVE_BLOCK_M_L1", &weave::WeaveKnobs::block_m_l1,
         {0, 16, 32, 64, 80, 96, 128, 192, 240, 256},
         {1, 15, 17, 48, 63, 100, 127, 129, 200, 255, 257, 512, -1}},
        {"WEAVE_BLOCK_M_L2", &weave::WeaveKnobs::block_m_l2,
         {0, 16, 32, 64, 80, 96, 128, 192, 240, 256},
         {1, 15, 17, 48, 63, 100, 127, 129, 200, 255, 257, 512, -1}},
    };
    for (const auto& c : cases) {
        for (int value : c.legal) {
            clear_env();
            set_env(c.env, std::to_string(value));
            for (auto arch : all_arches()) {
                try {
                    const auto knobs = resolve(arch);
                    check(knobs.*(c.field) == static_cast<uint32_t>(value),
                          std::string(c.env) + "=" + std::to_string(value) + " on " +
                              arch_name(arch) + " -> " + std::to_string(knobs.*(c.field)));
                } catch (const deep_gemm::DGException& e) {
                    check(false, std::string(c.env) + "=" + std::to_string(value) +
                                 " on " + arch_name(arch) + " rejected: " + e.what());
                }
            }
        }
        for (int value : c.illegal) {
            clear_env();
            set_env(c.env, std::to_string(value));
            expect_reject_all(std::string(c.env) + "=" + std::to_string(value));
        }
    }
    // Empty values mean "unset", not zero and not an error: for the 14 public
    // names, the internal compat name, the legacy aliases and the internal pins of the retired knobs.
    std::vector<std::string> empty_value_names = public_knobs();
    for (const auto& name : internal_compat_knobs())
        empty_value_names.push_back(name);
    for (const auto& name : retired_internal_knobs())
        empty_value_names.push_back(name);
    for (const auto& alias : legacy_aliases())
        empty_value_names.push_back(alias.first);
    for (const auto& name : empty_value_names) {
        clear_env();
        set_env(name.c_str(), "");
        try {
            const auto knobs = resolve(weave::HardwareArch::B300_SM100);
            const auto defaults = weave::default_weave_knobs(weave::HardwareArch::B300_SM100);
            check(knobs_json(knobs) == knobs_json(defaults),
                  name + "=\"\" falls back to the compiled default");
        } catch (const deep_gemm::DGException& e) {
            check(false, name + "=\"\" rejected: " + e.what());
        }
    }
    // Four public knobs are consumed by the backend JIT define blocks rather
    // than the CTA-0 ABI.  They have no WeaveKnobs field, but from_env() still
    // fail-closes on their documented domains.
    struct RangeCase {
        const char* env;
        std::vector<int> legal;
        std::vector<int> illegal;
    };
    const std::vector<RangeCase> range_cases = {
        {"WEAVE_SCATTER_WARPS", {0, 4, 8}, {1, 2, 3, 5, 6, 7, 9, 16, -1}},
        {"WEAVE_READY_GROUP_SIZE", {0, 1, 2, 4, 8, 16, 64, 256}, {-1}},
        {"WEAVE_REG_PULL_BYTES", {0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096},
         {1, 1025, 2047, 3073, 4097, 8192, -1}},
        {"WEAVE_DEDUP_MODE", {0, 1}, {2, 3, -1}},
    };
    for (const auto& c : range_cases) {
        for (int value : c.legal) {
            clear_env();
            set_env(c.env, std::to_string(value));
            for (auto arch : all_arches()) {
                try {
                    (void) resolve(arch);
                    check(true, std::string(c.env) + "=" + std::to_string(value) +
                                    " accepted on " + arch_name(arch));
                } catch (const deep_gemm::DGException& e) {
                    check(false, std::string(c.env) + "=" + std::to_string(value) +
                                     " on " + arch_name(arch) + " rejected: " + e.what());
                }
            }
        }
        for (int value : c.illegal) {
            clear_env();
            set_env(c.env, std::to_string(value));
            expect_reject_all(std::string(c.env) + "=" + std::to_string(value));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Named enum strings and their integer codes.
// ---------------------------------------------------------------------------
void test_named_enums() {
    section("named enum strings");
    namespace wk = deep_gemm::weave_knobs;
    struct EnumCase {
        const char* env;
        std::vector<const char*> names;
        int (*parse)(const char*, int);
    };
    // The tables below are the documented public spellings, written out
    // independently of the parser so a silent table edit is caught.
    // WEAVE_PRECISION_MODE has its own parser (precision_mode_env, with the
    // weave_moe/mega/precision.py aliases) and is covered by
    // test_precision_mode() below.
    const std::vector<EnumCase> cases = {
        {"WEAVE_READY_QUEUE", {"formula", "sm0_fifo"},
         [](const char* e, int fb) { return wk::named_env(e, {"formula", "sm0_fifo"}, fb); }},
        {"WEAVE_CU_WAVE_SPLIT", {"auto", "0-8", "4-4", "8-0"},
         [](const char* e, int fb) { return wk::named_env(e, {"auto", "0-8", "4-4", "8-0"}, fb); }},
        {"WEAVE_SCATTER_OWNER", {"epilogue_only", "comm_only"},
         [](const char* e, int fb) { return wk::named_env(e, {"epilogue_only", "comm_only"}, fb); }},
        {"WEAVE_SCATTER_STAGING", {"reg", "smem", "hbm"},
         [](const char* e, int fb) { return wk::scatter_staging_env(e, fb); }},
    };
    for (const auto& c : cases) {
        for (size_t code = 0; code < c.names.size(); ++code) {
            clear_env();
            set_env(c.env, c.names[code]);
            check(c.parse(c.env, 0) == static_cast<int>(code),
                  std::string(c.env) + "=" + c.names[code] + " -> code " + std::to_string(code));
            clear_env();
            set_env(c.env, std::to_string(code));
            check(c.parse(c.env, 0) == static_cast<int>(code),
                  std::string(c.env) + "=" + std::to_string(code) + " -> code " + std::to_string(code));
        }
        const std::vector<std::string> garbage = {
            std::to_string(c.names.size()), "-1", "99", "auto=1", "FORMULA", "Sm0_Fifo",
            "comm", "epilogue", "fp8", "fp4", "bf16x2", "2-6", "8-8", "1-7",
        };
        for (const auto& bad : garbage) {
            clear_env();
            set_env(c.env, bad);
            bool threw = false;
            try {
                (void) c.parse(c.env, 0);
            } catch (const deep_gemm::DGException&) {
                threw = true;
            }
            check(threw, std::string(c.env) + "=" + bad + " must be rejected");
        }
    }
    // End-to-end: the named string reaches the resolved ABI field.
    struct FieldEnum {
        const char* env;
        uint32_t weave::WeaveKnobs::*field;
        std::vector<std::pair<const char*, uint32_t>> mapping;
    };
    const std::vector<FieldEnum> field_cases = {
        {"WEAVE_CU_WAVE_SPLIT", &weave::WeaveKnobs::cu_wave_split,
         {{"auto", 0}, {"0-8", 1}, {"4-4", 2}, {"8-0", 3}, {"0", 0}, {"1", 1}, {"2", 2}, {"3", 3}}},
        {"WEAVE_SCATTER_OWNER", &weave::WeaveKnobs::scatter_owner,
         {{"epilogue_only", 0}, {"comm_only", 1}, {"0", 0}, {"1", 1}}},
        {"WEAVE_SCATTER_STAGING", &weave::WeaveKnobs::scatter_staging,
         {{"reg", 0}, {"smem", 1}, {"hbm", 2},
          {"reg_2stage", 0}, {"hbm_dedup", 2},
          {"0", 0}, {"1", 1}, {"2", 2}}},
    };
    for (const auto& c : field_cases) {
        for (const auto& [text, code] : c.mapping) {
            clear_env();
            set_env(c.env, text);
            if (std::strcmp(c.env, "WEAVE_SCATTER_STAGING") == 0 and code != 0)
                set_env("WEAVE_SCATTER_OWNER", "comm_only");
            for (auto arch : all_arches()) {
                try {
                    const auto knobs = resolve(arch);
                    check(knobs.*(c.field) == code,
                          std::string(c.env) + "=" + text + " on " + arch_name(arch) +
                              " -> " + std::to_string(knobs.*(c.field)));
                } catch (const deep_gemm::DGException& e) {
                    check(false, std::string(c.env) + "=" + text + " rejected: " + e.what());
                }
            }
        }
    }
    // WEAVE_READY_QUEUE has no ABI field of its own: it selects the CTA-0 lane.
    clear_env();
    set_env("WEAVE_READY_QUEUE", "formula");
    check(resolve(weave::HardwareArch::B300_SM100).sm0_stream_sched == 0u,
          "READY_QUEUE=formula keeps CTA-0 comm warps in the normal pull");
    clear_env();
    set_env("WEAVE_READY_QUEUE", "sm0_fifo");
    check(resolve(weave::HardwareArch::B300_SM100).sm0_stream_sched == 1u,
          "READY_QUEUE=sm0_fifo promotes CTA-0 to the streaming scheduler");
    clear_env();
    set_env("WEAVE_READY_QUEUE", "1");
    check(resolve(weave::HardwareArch::H20_SM90).sm0_stream_sched == 1u,
          "READY_QUEUE=1 is the sm0_fifo code");
    clear_env();
    set_env("WEAVE_READY_QUEUE", "sm0_fifo");
    set_env("WEAVE_SM0_STREAM_SCHED", "0");
    check(resolve(weave::HardwareArch::B300_SM100).sm0_stream_sched == 0u,
          "an explicit WEAVE_SM0_STREAM_SCHED overrides the READY_QUEUE inference");
}

}  // namespace
