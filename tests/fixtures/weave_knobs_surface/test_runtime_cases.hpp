#pragma once

#include "harness.hpp"

namespace {

// ---------------------------------------------------------------------------
// 6b. The internal compat name WEAVE_ADAPT_GEMM_CONFIG (not public) and the renamed
//     Implementation knobs (WEAVE_GEMM1_CONFIG, WEAVE_GEMM2_CONFIG): whole-tuple grammar, transparent
//     legacy aliases (WEAVE_ADAPT_BM / WEAVE_BLOCK_M_L1 / WEAVE_BLOCK_M_L2) and
//     "the new name wins" precedence.
// ---------------------------------------------------------------------------
void test_gemm_config_surface() {
    section("renamed GEMM config knobs: tuple grammar and legacy aliases");
    namespace wk = deep_gemm::weave_knobs;
    const auto sm103 = weave::HardwareArch::B300_SM100;

    // Whole-tuple grammar BM[:STORE_BM[:BK[:STAGES[:EPI]]]] (':' or ',').
    for (const char* sep : {":", ","}) {
        clear_env();
        const std::string tuple = std::string("64") + sep + "32" + sep + "128" + sep + "6" + sep + "2";
        set_env("WEAVE_GEMM1_CONFIG", tuple);
        const auto cfg = wk::gemm1_config_env();
        check(cfg.set and cfg.bm == 64 and cfg.store_bm == 32 and cfg.bk == 128 and
                  cfg.stages == 6 and cfg.epi_reg_stages == 2,
              "WEAVE_GEMM1_CONFIG=" + tuple + " parses every field");
        const auto knobs = resolve(sm103);
        check(knobs.block_m_l1 == 64u and knobs.store_block_m_l1 == 32u,
              "GEMM1 tuple " + tuple + " drives block_m_l1 / store_block_m_l1");
        check(knobs.block_m_l2 == 0u and knobs.store_block_m_l2 == 0u,
              "GEMM1 tuple " + tuple + " leaves GEMM2 untouched");
    }
    clear_env();
    set_env("WEAVE_GEMM2_CONFIG", "96:16:256:4:1");
    {
        const auto cfg = wk::gemm2_config_env();
        check(cfg.set and cfg.bm == 96 and cfg.store_bm == 16 and cfg.bk == 256 and
                  cfg.stages == 4 and cfg.epi_reg_stages == 1,
              "WEAVE_GEMM2_CONFIG=96:16:256:4:1 parses every field");
        const auto knobs = resolve(sm103);
        check(knobs.block_m_l2 == 96u and knobs.store_block_m_l2 == 16u and knobs.block_m_l1 == 0u,
              "GEMM2 tuple drives only the GEMM2 fields (decoupled from GEMM1)");
    }
    clear_env();
    set_env("WEAVE_GEMM1_CONFIG", "128");
    check(wk::gemm1_config_env().set and wk::gemm1_config_env().bm == 128 and
              wk::gemm1_config_env().store_bm == 0, "a bare BM is a valid GEMM1 config");
    clear_env();
    set_env("WEAVE_GEMM1_CONFIG", "0");
    check(not wk::gemm1_config_env().set, "WEAVE_GEMM1_CONFIG=0 means auto (not pinned)");
    clear_env();
    check(not wk::gemm1_config_env().set and not wk::gemm2_config_env().set,
          "unset GEMM1/GEMM2 config is auto");

    // Malformed or out-of-range tuples are fail-closed for both phases.
    for (const char* env : {"WEAVE_GEMM1_CONFIG", "WEAVE_GEMM2_CONFIG"}) {
        for (const char* bad : {"64:100", "64:72", "64:32:64", "64:32:128:1", "64:32:128:17",
                                "64:32:128:6:5", "64:32:128:6:2:1", "abc", "64:", ":32",
                                "100", "-1", "4097", "1.5", "64;32"}) {
            clear_env();
            set_env(env, bad);
            expect_reject_all(std::string(env) + "=" + bad);
        }
    }

    // BK / STAGES / EPI are launch-wide fields of one kernel: the two phases
    // may pin them independently here, the planner rejects a disagreement.
    clear_env();
    set_env("WEAVE_GEMM1_CONFIG", "64:32:128:6:2");
    set_env("WEAVE_GEMM2_CONFIG", "64:32:256:6:2");
    check(wk::gemm1_config_env().bk != wk::gemm2_config_env().bk,
          "GEMM1 / GEMM2 tuples are parsed independently");

    // Legacy aliases: WEAVE_BLOCK_M_L1/L2 carry a bare BM and resolve like the new names.
    for (int bm : {16, 32, 64, 80, 96, 128, 192, 240, 256}) {
        clear_env();
        set_env("WEAVE_BLOCK_M_L1", std::to_string(bm));
        set_env("WEAVE_BLOCK_M_L2", std::to_string(bm == 16 ? 32 : 16));
        const auto legacy = resolve(sm103);
        check(wk::gemm1_config_env().bm == bm, "WEAVE_BLOCK_M_L1=" + std::to_string(bm) +
              " is read by the GEMM1 config accessor");
        clear_env();
        set_env("WEAVE_GEMM1_CONFIG", std::to_string(bm));
        set_env("WEAVE_GEMM2_CONFIG", std::to_string(bm == 16 ? 32 : 16));
        const auto fresh = resolve(sm103);
        check(knobs_json(legacy) == knobs_json(fresh),
              "WEAVE_BLOCK_M_L1/L2 == WEAVE_GEMM1/2_CONFIG for BM " + std::to_string(bm));
    }
    // The new name outranks the legacy one, per phase.
    clear_env();
    set_env("WEAVE_GEMM1_CONFIG", "64");
    set_env("WEAVE_BLOCK_M_L1", "128");
    set_env("WEAVE_GEMM2_CONFIG", "32");
    set_env("WEAVE_BLOCK_M_L2", "96");
    {
        const auto knobs = resolve(sm103);
        check(knobs.block_m_l1 == 64u and wk::gemm1_config_env().bm == 64,
              "WEAVE_GEMM1_CONFIG outranks WEAVE_BLOCK_M_L1");
        check(knobs.block_m_l2 == 32u and wk::gemm2_config_env().bm == 32,
              "WEAVE_GEMM2_CONFIG outranks WEAVE_BLOCK_M_L2");
    }
    // An empty new name falls through to the legacy one.
    clear_env();
    set_env("WEAVE_GEMM1_CONFIG", "");
    set_env("WEAVE_BLOCK_M_L1", "96");
    check(resolve(sm103).block_m_l1 == 96u and wk::gemm1_config_env().bm == 96,
          "an empty WEAVE_GEMM1_CONFIG falls back to WEAVE_BLOCK_M_L1");

    // WEAVE_ADAPT_GEMM_CONFIG: -1 = unset (adaptive default), 0 fixed, 1 adaptive.
    clear_env();
    check(wk::adapt_gemm_config_env() == -1, "unset WEAVE_ADAPT_GEMM_CONFIG reports -1 (adaptive default)");
    for (int v : {0, 1}) {
        clear_env();
        set_env("WEAVE_ADAPT_GEMM_CONFIG", std::to_string(v));
        check(wk::adapt_gemm_config_env() == v and resolve(sm103).adapt_bm == static_cast<uint32_t>(v),
              "WEAVE_ADAPT_GEMM_CONFIG=" + std::to_string(v));
        clear_env();
        set_env("WEAVE_ADAPT_BM", std::to_string(v));
        check(wk::adapt_gemm_config_env() == v and resolve(sm103).adapt_bm == static_cast<uint32_t>(v),
              "legacy WEAVE_ADAPT_BM=" + std::to_string(v) + " is a transparent alias");
        clear_env();
        set_env("DG_ADAPT_BM", std::to_string(v));
        check(wk::adapt_gemm_config_env() == v,
              "archived DG_ADAPT_BM=" + std::to_string(v) + " is still accepted");
        clear_env();
        set_env("WEAVE_ADAPT_GEMM_CONFIG", std::to_string(v));
        set_env("WEAVE_ADAPT_BM", std::to_string(1 - v));
        check(wk::adapt_gemm_config_env() == v, "WEAVE_ADAPT_GEMM_CONFIG outranks WEAVE_ADAPT_BM");
    }
    clear_env();
    set_env("WEAVE_ADAPT_GEMM_CONFIG", "");
    set_env("WEAVE_ADAPT_BM", "1");
    check(wk::adapt_gemm_config_env() == 1, "an empty WEAVE_ADAPT_GEMM_CONFIG falls back to WEAVE_ADAPT_BM");
    for (const char* bad : {"2", "-1", "abc", "1.5"}) {
        clear_env();
        set_env("WEAVE_ADAPT_GEMM_CONFIG", bad);
        expect_reject_all(std::string("WEAVE_ADAPT_GEMM_CONFIG=") + bad);
        clear_env();
        set_env("WEAVE_ADAPT_BM", bad);
        expect_reject_all(std::string("WEAVE_ADAPT_BM=") + bad);
    }
}

// ---------------------------------------------------------------------------
// 6c. Retired knobs: not public, but still honoured as internal pins so that
//     existing launch scripts and recorded winner presets keep resolving.
// ---------------------------------------------------------------------------
void test_retired_internal_knobs() {
    section("retired knobs: internal macros and env diagnostics only");
    const auto sm103 = weave::HardwareArch::B300_SM100;
    clear_env();
    {
        const auto knobs = resolve(sm103);
        check(knobs.reduce_warps == 0u and knobs.combine_sync_chunk == 0u and
                  knobs.reg_balance == 0u and knobs.local_scatter_dedup == 0u and
                  knobs.sm0_stream_sched == 0u,
              "unset retired knobs keep their internal default 0");
    }
    check(retired_internal_knobs().size() == 6, "exactly six knobs are retired");
    for (const auto& retired : retired_internal_knobs())
        for (const auto& pub : public_knobs())
            check(retired != pub, retired + " is not a public knob");
    for (const auto& alias : legacy_aliases())
        for (const auto& pub : public_knobs())
            check(alias.first != pub, alias.first + " is a legacy alias, not a public knob");
    check(public_knobs().size() == 14, "the public surface has exactly 14 knobs");
    for (const auto& compat : internal_compat_knobs())
        for (const auto& pub : public_knobs())
            check(compat != pub, compat + " is an accepted internal compat name, not a public knob");

    struct Pin { const char* env; const char* value; uint32_t weave::WeaveKnobs::*field; uint32_t expect; };
    const std::vector<Pin> pins = {
        {"WEAVE_REDUCE_WARPS", "4", &weave::WeaveKnobs::reduce_warps, 4u},
        {"WEAVE_COMBINE_SYNC_CHUNK", "0", &weave::WeaveKnobs::combine_sync_chunk, 0u},
        {"WEAVE_REG_BALANCE", "1", &weave::WeaveKnobs::reg_balance, 1u},
        {"WEAVE_SM0_STREAM_SCHED", "1", &weave::WeaveKnobs::sm0_stream_sched, 1u},
        {"WEAVE_READY_QUEUE", "sm0_fifo", &weave::WeaveKnobs::sm0_stream_sched, 1u},
        {"WEAVE_READY_QUEUE", "formula", &weave::WeaveKnobs::sm0_stream_sched, 0u},
    };
    for (const auto& pin : pins) {
        clear_env();
        set_env(pin.env, pin.value);
        check(resolve(sm103).*(pin.field) == pin.expect,
              std::string("internal pin ") + pin.env + "=" + pin.value + " is still honoured");
    }
    clear_env();
    set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
    {
        const auto knobs = resolve(sm103);
        check(knobs.local_scatter_dedup == 1u and knobs.scatter_staging == 2u and knobs.scatter_owner == 1u,
              "internal WEAVE_LOCAL_SCATTER_DEDUP=1 still selects the comm-owned hbm_dedup path");
    }
}

// ---------------------------------------------------------------------------
// 7. Environment spelling: empty = unset, malformed = fail-closed, and the
//    archived DG_* aliases never outrank the public WEAVE_* name.
// ---------------------------------------------------------------------------
void test_env_parsing() {
    section("environment spelling / legacy aliases");
    for (const char* bad : {"abc", "4x", "0x10", "1.5", "+", "-",
                            "2147483648", "99999999999999999999"}) {
        clear_env();
        set_env("WEAVE_DISPATCH_WARPS", bad);
        expect_reject_all(std::string("WEAVE_DISPATCH_WARPS=") + bad + " (malformed integer)");
    }
    clear_env();
    set_env("WEAVE_DISPATCH_WARPS", " 8 ");
    check(resolve(weave::HardwareArch::B300_SM100).dispatch_warps == 8u,
          "surrounding whitespace is tolerated");
    struct Alias { const char* primary; const char* legacy; const char* value; };
    const std::vector<Alias> aliases = {
        {"WEAVE_DISPATCH_WARPS", "DG_DISPATCH_WARPS", "8"},
        {"WEAVE_REDUCE_WARPS", "DG_REDUCE_WARPS", "4"},
        {"WEAVE_SCATTER_ACTIVE_SMS", "DG_SCATTER_ACTIVE_SMS", "16"},
        {"WEAVE_ADAPT_BM", "DG_ADAPT_BM", "1"},
        {"WEAVE_BLOCK_M_L1", "DG_BLOCK_M_L1", "128"},
        {"WEAVE_BLOCK_M_L2", "DG_BLOCK_M_L2", "96"},
        {"WEAVE_LOCAL_SCATTER_DEDUP", "DG_LOCAL_SCATTER_DEDUP", "1"},
        {"WEAVE_V_HEAD", "DG_V_HEAD", "64"},
    };
    for (const auto& a : aliases) {
        clear_env();
        set_env(a.legacy, a.value);
        const auto legacy_only = resolve(weave::HardwareArch::B300_SM100);
        clear_env();
        set_env(a.primary, a.value);
        const auto primary_only = resolve(weave::HardwareArch::B300_SM100);
        check(knobs_json(legacy_only) == knobs_json(primary_only),
              std::string(a.legacy) + " is equivalent to " + a.primary);
        clear_env();
        set_env(a.legacy, "0");
        set_env(a.primary, a.value);
        const auto both = resolve(weave::HardwareArch::B300_SM100);
        check(knobs_json(both) == knobs_json(primary_only),
              std::string(a.primary) + " outranks " + a.legacy);
    }
}

// ---------------------------------------------------------------------------
// 8. Constexpr resolvers used by the dispatchers and the cost model.
// ---------------------------------------------------------------------------
void test_resolvers() {
    section("constexpr resolvers");
    clear_env();
    auto k = weave::default_weave_knobs(weave::HardwareArch::B300_SM100);
    check(weave::resolve_dispatch_warps(k, 4u) == 4u, "auto dispatch warps");
    k.dispatch_warps = 8u;
    check(weave::resolve_dispatch_warps(k, 4u) == 8u, "explicit dispatch warps");
    k = weave::default_weave_knobs(weave::HardwareArch::B300_SM100);
    check(weave::resolve_scatter_active_sms(k, 148u) == 148u, "auto scatter SMs = all");
    k.scatter_active_sms = 32u;
    check(weave::resolve_scatter_active_sms(k, 148u) == 32u, "throttled scatter SMs");
    k.scatter_active_sms = 200u;
    check(weave::resolve_scatter_active_sms(k, 148u) == 148u, "over-subscribed scatter SMs clamp");
    k = weave::default_weave_knobs(weave::HardwareArch::B300_SM100);
    check(weave::resolve_dispatch_active_sms(k, 148u) == 148u, "auto dispatch SMs = all");
    k.dispatch_active_sms = 16u;
    check(weave::resolve_dispatch_active_sms(k, 148u) == 16u, "throttled dispatch SMs");
    k = weave::default_weave_knobs(weave::HardwareArch::MI308X_GFX942);
    check(weave::resolve_locality_domains(k, weave::HardwareArch::MI308X_GFX942) == 4u,
          "MI308X auto locality = 4 XCDs");
    check(weave::resolve_locality_domains(k, weave::HardwareArch::B300_SM100) == 2u,
          "SM103 auto locality = 2 dies");
    check(weave::resolve_locality_domains(k, weave::HardwareArch::H20_SM90) == 1u,
          "H20 auto locality = 1");
    k = weave::default_weave_knobs(weave::HardwareArch::B300_SM100);
    check(weave::resolve_block_m(k, 0u, 0u, 64u) == 64u, "auto blockM");
    check(weave::resolve_block_m(k, 32u, 0u, 64u) == 32u, "L1 blockM override");
    check(weave::resolve_block_m(k, 32u, 128u, 64u) == 128u, "L2 blockM wins for GEMM2");
    check(weave::resolve_store_block_m(k, 0u, 0u, 16u, 32u) == 32u, "auto store height");
    check(weave::resolve_store_block_m(k, 24u, 0u, 16u, 32u) == 24u, "L1 store height");
    check(weave::resolve_store_block_m(k, 24u, 40u, 16u, 32u) == 40u, "L2 store height");
    check(weave::resolve_epi_reg_stages(k, 64u, 200u) == 1u, "small tile keeps one reg stage");
    check(weave::resolve_epi_reg_stages(k, 240u, 200u) == 2u, "BM=240 auto two reg stages");
    check(weave::resolve_epi_reg_stages(k, 256u, 175u) == 2u, "BM=256 @1.75 two reg stages");
    check(weave::resolve_epi_reg_stages(k, 256u, 100u) == 1u, "BM=256 @1.0 one reg stage");
    k.epi_reg_stages = 2u;
    check(weave::resolve_epi_reg_stages(k, 16u, 100u) == 2u, "explicit reg stages win");
    check(deep_gemm::weave_knobs::resolve_tmem_pipeline_mode(k, 128u) == 200u,
          "auto TMEM depth below BM=256 is 2.0");
    check(deep_gemm::weave_knobs::resolve_tmem_pipeline_mode(k, 256u) == 175u,
          "auto TMEM depth at BM=256 is 1.75");
    k.tmem_pipeline_mode = 100u;
    check(deep_gemm::weave_knobs::resolve_tmem_pipeline_mode(k, 256u) == 100u,
          "explicit TMEM depth wins");
    check(std::strcmp(deep_gemm::weave_knobs::tmem_pipeline_mode_name(100u), "1.0") == 0 and
              std::strcmp(deep_gemm::weave_knobs::tmem_pipeline_mode_name(175u), "1.75") == 0 and
              std::strcmp(deep_gemm::weave_knobs::tmem_pipeline_mode_name(200u), "2.0") == 0,
          "TMEM depth names");
    check(weave::resolve_ring_blocks(k, 7u) == 7u, "auto ring blocks");
    k.ring_blocks = 3u;
    check(weave::resolve_ring_blocks(k, 7u) == 3u, "explicit ring blocks");
    check(weave::resolve_amd_8wave_min_tok(k, 64u) == 64u, "auto AMD 8-wave floor");
    k.amd_8wave_min_tok = 128u;
    check(weave::resolve_amd_8wave_min_tok(k, 64u) == 128u, "explicit AMD 8-wave floor");
}

}  // namespace
