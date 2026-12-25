#pragma once

#include "harness.hpp"

namespace {

// ---------------------------------------------------------------------------
// 3b. WEAVE_PRECISION_MODE: backend selector, fail-closed on the host.
//
// The env value is the Python dispatcher's backend selector
// (weave_moe/mega/precision.py).  On the host it is parsed only to reject
// unknown spellings; the resolved precision_mode is always the precision of
// the backend actually being launched (the from_env() argument), so the CTA-0
// cost-model spec can never disagree with the compiled kernel.
// ---------------------------------------------------------------------------
void test_precision_mode() {
    section("WEAVE_PRECISION_MODE backend selector");
    namespace wk = deep_gemm::weave_knobs;
    // Documented spellings (codes, names, aliases; case-insensitive, trimmed),
    // written out independently of the parser table.
    const std::vector<std::pair<std::string, int>> spellings = {
        {"0", 0}, {"fp8xfp4", 0}, {"FP8xFP4", 0},
        {"1", 1}, {"fp4xfp4", 1}, {"nvfp4", 1}, {"NVFP4", 1},
        {"2", 2}, {"fp8xfp8", 2}, {"fp8", 2},
        {"3", 3}, {"bf16", 3}, {"bf16xbf16", 3}, {"BF16", 3},
        {" nvfp4 ", 1}, {"\tbf16\n", 3},
    };
    for (const auto& [text, code] : spellings) {
        clear_env();
        set_env("WEAVE_PRECISION_MODE", text);
        try {
            check(wk::precision_mode_env(-1) == code,
                  "WEAVE_PRECISION_MODE='" + text + "' -> code " + std::to_string(code));
        } catch (const deep_gemm::DGException& e) {
            check(false, "WEAVE_PRECISION_MODE='" + text + "' rejected: " + e.what());
        }
    }
    clear_env();
    check(wk::precision_mode_env(-7) == -7, "unset WEAVE_PRECISION_MODE -> fallback");
    for (const char* text : {"auto", "AUTO", " auto "}) {
        clear_env();
        set_env("WEAVE_PRECISION_MODE", text);
        check(wk::precision_mode_env(-7) == -7,
              std::string("WEAVE_PRECISION_MODE='") + text + "' -> fallback");
    }
    // Legacy alias, read only when the public name is unset.
    clear_env();
    set_env("WEAVE_KNOB_PRECISION_MODE", "bf16");
    check(wk::precision_mode_env(-1) == 3, "legacy WEAVE_KNOB_PRECISION_MODE is honoured");
    set_env("WEAVE_PRECISION_MODE", "nvfp4");
    check(wk::precision_mode_env(-1) == 1, "WEAVE_PRECISION_MODE wins over the legacy alias");

    // Unknown spellings fail closed in the parser and in from_env() on every arch.
    const std::vector<std::string> garbage = {
        "4", "-1", "99", "fp4", "fp16", "nfp4", "bf16x2", "fp8xfp16", "auto=1",
        "0x1", "1.0", "fp8 xfp4", "int8",
    };
    for (const auto& bad : garbage) {
        clear_env();
        set_env("WEAVE_PRECISION_MODE", bad);
        bool threw = false;
        try {
            (void) wk::precision_mode_env(-1);
        } catch (const deep_gemm::DGException&) {
            threw = true;
        }
        check(threw, "WEAVE_PRECISION_MODE=" + bad + " must be rejected");
        expect_reject_all("from_env with WEAVE_PRECISION_MODE=" + bad);
    }

    // End-to-end: a valid selector never overrides the launched backend.
    const std::vector<weave::PrecisionMode> backends = {
        weave::PrecisionMode::FP8xFP4, weave::PrecisionMode::NVFP4,
        weave::PrecisionMode::FP8xFP8, weave::PrecisionMode::BF16,
    };
    for (const auto& [text, code] : spellings) {
        (void) code;
        for (auto arch : all_arches()) {
            for (auto prec : backends) {
                clear_env();
                set_env("WEAVE_PRECISION_MODE", text);
                try {
                    const auto knobs = resolve(arch, prec);
                    check(knobs.precision_mode == static_cast<uint32_t>(prec),
                          "WEAVE_PRECISION_MODE='" + text + "' keeps the launched backend " +
                              weave::precision_mode_name(prec) + " on " + arch_name(arch));
                } catch (const deep_gemm::DGException& e) {
                    check(false, "WEAVE_PRECISION_MODE='" + text + "' rejected on " +
                                     arch_name(arch) + ": " + e.what());
                }
            }
        }
    }
    clear_env();
}

// ---------------------------------------------------------------------------
// 4. WEAVE_V_HEAD: -1 sentinel, 0 auto, positive quota.
// ---------------------------------------------------------------------------
void test_v_head() {
    section("WEAVE_V_HEAD quota");
    for (int value : {1, 2, 16, 64, 128, 256, 1024, 4096, 65536}) {
        clear_env();
        set_env("WEAVE_V_HEAD", std::to_string(value));
        for (auto arch : all_arches()) {
            const auto knobs = resolve(arch);
            check(knobs.override_v_head == static_cast<uint32_t>(value),
                  "V_HEAD=" + std::to_string(value) + " override value");
            check((knobs.override_mask & weave::kOverrideVHead) != 0u,
                  "V_HEAD=" + std::to_string(value) + " sets kOverrideVHead");
        }
    }
    clear_env();
    set_env("WEAVE_V_HEAD", "0");
    for (auto arch : all_arches()) {
        const auto knobs = resolve(arch);
        check(knobs.override_v_head == weave::kAutoU32, "V_HEAD=0 means automatic");
        check((knobs.override_mask & weave::kOverrideVHead) == 0u,
              "V_HEAD=0 clears kOverrideVHead");
    }
    clear_env();
    set_env("WEAVE_V_HEAD", "-1");
    for (auto arch : all_arches()) {
        const auto knobs = resolve(arch);
        check(knobs.override_v_head == weave::kAutoU32, "V_HEAD=-1 keeps the compiled default");
    }
    for (const char* bad : {"-2", "-65536", "65537", "100000"}) {
        clear_env();
        set_env("WEAVE_V_HEAD", bad);
        expect_reject_all(std::string("WEAVE_V_HEAD=") + bad);
    }
}

// ---------------------------------------------------------------------------
// 5. WEAVE_COMBINE_SYNC_CHUNK and its architecture / dedup coupling.
// ---------------------------------------------------------------------------
void test_combine_sync_chunk() {
    section("WEAVE_COMBINE_SYNC_CHUNK");
    for (int value : {0, 16, 32, 64, 128}) {
        clear_env();
        set_env("WEAVE_COMBINE_SYNC_CHUNK", std::to_string(value));
        const auto knobs = resolve(weave::HardwareArch::B300_SM100);
        check(knobs.combine_sync_chunk == static_cast<uint32_t>(value),
              "COMBINE_SYNC_CHUNK=" + std::to_string(value) + " on SM103");
    }
    for (int value : {1, 7, 8, 15, 17, 31, 33, 63, 65, 127, 129, 256, -1}) {
        clear_env();
        set_env("WEAVE_COMBINE_SYNC_CHUNK", std::to_string(value));
        expect_reject_all("COMBINE_SYNC_CHUNK=" + std::to_string(value));
    }
    // Off SM103 the chunked sync needs the local dedup path.
    for (auto arch : {weave::HardwareArch::H20_SM90, weave::HardwareArch::MI308X_GFX942}) {
        for (int value : {16, 32, 64, 128}) {
            clear_env();
            set_env("WEAVE_COMBINE_SYNC_CHUNK", std::to_string(value));
            expect_reject("COMBINE_SYNC_CHUNK=" + std::to_string(value) +
                          " without LOCAL_SCATTER_DEDUP", arch);
            clear_env();
            set_env("WEAVE_COMBINE_SYNC_CHUNK", std::to_string(value));
            set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
            try {
                const auto knobs = resolve(arch);
                check(knobs.combine_sync_chunk == static_cast<uint32_t>(value) and
                          knobs.local_scatter_dedup == 1u and knobs.scatter_staging == 2u and
                          knobs.scatter_owner == 1u,
                      "COMBINE_SYNC_CHUNK=" + std::to_string(value) +
                          " + LOCAL_SCATTER_DEDUP=1 on " + arch_name(arch));
            } catch (const deep_gemm::DGException& e) {
                check(false, std::string("chunked dedup combine rejected: ") + e.what());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Scatter ownership / staging / dedup coupling (fail-closed, never mixed).
// ---------------------------------------------------------------------------
void test_scatter_coupling() {
    section("scatter ownership / staging coupling");
    for (const char* staging : {"smem", "hbm_dedup", "1", "2"}) {
        clear_env();
        set_env("WEAVE_SCATTER_OWNER", "epilogue_only");
        set_env("WEAVE_SCATTER_STAGING", staging);
        expect_reject_all(std::string("SCATTER_OWNER=epilogue_only + SCATTER_STAGING=") + staging);
        clear_env();
        set_env("WEAVE_SCATTER_OWNER", "0");
        set_env("WEAVE_SCATTER_STAGING", staging);
        expect_reject_all(std::string("SCATTER_OWNER=0 + SCATTER_STAGING=") + staging);
    }
    for (const char* sms : {"1", "8", "78"}) {
        clear_env();
        set_env("WEAVE_SCATTER_OWNER", "epilogue_only");
        set_env("WEAVE_SCATTER_ACTIVE_SMS", sms);
        expect_reject_all(std::string("SCATTER_OWNER=epilogue_only + SCATTER_ACTIVE_SMS=") + sms);
    }
    // Local bf16x2 dedup requires the HBM dedup staging path: the SM100
    // dispatcher forces scatter mode 3 here, so accepting reg_2stage / smem
    // would make the host sizing disagree with the emitted kernel macro.
    for (const char* staging : {"reg_2stage", "smem", "0", "1"}) {
        clear_env();
        set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
        set_env("WEAVE_SCATTER_STAGING", staging);
        expect_reject_all(std::string("LOCAL_SCATTER_DEDUP=1 + SCATTER_STAGING=") + staging);
    }
    clear_env();
    set_env("WEAVE_SCATTER_STAGING", "smem");
    {
        const auto k = resolve(weave::HardwareArch::B300_SM100);
        check(k.scatter_staging == 1u and k.scatter_owner == 1u,
              "staging=smem auto-selects the comm owner");
    }
    clear_env();
    set_env("WEAVE_SCATTER_ACTIVE_SMS", "8");
    {
        const auto k = resolve(weave::HardwareArch::B300_SM100);
        check(k.scatter_active_sms == 8u and k.scatter_owner == 1u,
              "a throttled scatter subset auto-selects the comm owner");
    }
    clear_env();
    set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
    {
        const auto k = resolve(weave::HardwareArch::H20_SM90);
        check(k.local_scatter_dedup == 1u and k.scatter_staging == 2u and k.scatter_owner == 1u,
              "LOCAL_SCATTER_DEDUP=1 auto-selects hbm_dedup + comm owner");
    }
    clear_env();
    set_env("WEAVE_SCATTER_STAGING", "hbm_dedup");
    {
        const auto k = resolve(weave::HardwareArch::B300_SM100);
        check(k.scatter_staging == 2u and k.local_scatter_dedup == 1u and k.scatter_owner == 1u,
              "hbm_dedup forces the bf16x2 local dedup and the comm owner");
    }
    clear_env();
    set_env("WEAVE_SCATTER_OWNER", "comm_only");
    {
        const auto k = resolve(weave::HardwareArch::B300_SM100);
        check(k.scatter_owner == 1u and k.scatter_staging == 0u,
              "comm_only alone keeps the register two-stage path");
    }
    clear_env();
    set_env("WEAVE_SCATTER_OWNER", "epilogue_only");
    {
        const auto k = resolve(weave::HardwareArch::B300_SM100);
        check(k.scatter_owner == 0u and k.scatter_staging == 0u,
              "epilogue_only is only legal with reg_2stage");
    }
    // Epilogue-owned local dedup (D7 mode 2): only an explicit
    // WEAVE_SCATTER_OWNER=epilogue_only selects it, only the B300/SM100
    // FP8xFP4 kernel implements it, and it excludes every D6 group.
    for (const char* owner : {"epilogue_only", "0"}) {
        for (const char* staging : {static_cast<const char*>(nullptr), "reg_2stage", "0"}) {
            clear_env();
            set_env("WEAVE_SCATTER_OWNER", owner);
            set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
            if (staging != nullptr)
                set_env("WEAVE_SCATTER_STAGING", staging);
            const std::string label = std::string("SCATTER_OWNER=") + owner +
                " + LOCAL_SCATTER_DEDUP=1" +
                (staging != nullptr ? std::string(" + SCATTER_STAGING=") + staging : std::string());
            const auto k = resolve(weave::HardwareArch::B300_SM100);
            check(k.scatter_owner == 0u and k.scatter_staging == 0u and k.local_scatter_dedup == 1u,
                  label + " selects epilogue-owned local dedup (D7 mode 2) on sm103");
            expect_reject(label + " (D7 mode 2 is SM100-only)", weave::HardwareArch::H20_SM90);
            expect_reject(label + " (D7 mode 2 is SM100-only)", weave::HardwareArch::MI308X_GFX942);
        }
    }
    struct Mode2Conflict { const char* env; const char* value; };
    for (const Mode2Conflict& c : {Mode2Conflict{"WEAVE_COMBINE_SYNC_CHUNK", "16"},
                                   Mode2Conflict{"WEAVE_COMBINE_SYNC_CHUNK", "32"},
                                   Mode2Conflict{"WEAVE_EARLY_STREAM_REDUCE", "1"},
                                   Mode2Conflict{"WEAVE_REDUCE_WARPS", "4"},
                                   Mode2Conflict{"WEAVE_SCATTER_STAGING", "hbm_dedup"},
                                   Mode2Conflict{"WEAVE_SCATTER_STAGING", "smem"},
                                   Mode2Conflict{"WEAVE_SCATTER_ACTIVE_SMS", "8"}}) {
        clear_env();
        set_env("WEAVE_SCATTER_OWNER", "epilogue_only");
        set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
        set_env(c.env, c.value);
        expect_reject_all(std::string("SCATTER_OWNER=epilogue_only + LOCAL_SCATTER_DEDUP=1 + ") +
                          c.env + "=" + c.value);
    }
    // An explicit comm owner keeps local dedup on the HBM dedup queue (mode 3).
    clear_env();
    set_env("WEAVE_SCATTER_OWNER", "comm_only");
    set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
    for (auto arch : all_arches()) {
        const auto k = resolve(arch);
        check(k.scatter_owner == 1u and k.scatter_staging == 2u and k.local_scatter_dedup == 1u,
              std::string("SCATTER_OWNER=comm_only + LOCAL_SCATTER_DEDUP=1 selects hbm_dedup on ") +
              arch_name(arch));
    }
}

}  // namespace
