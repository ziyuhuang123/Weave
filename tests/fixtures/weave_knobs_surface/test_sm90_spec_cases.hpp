#pragma once

#include "harness.hpp"

namespace {

// ---------------------------------------------------------------------------
// 9. SM90 spec parser (verbatim slice of sm90_mega_moe.hpp).
// ---------------------------------------------------------------------------
#ifdef WEAVE_SURFACE_SM90_SPEC_SLICE
std::string spec_json(const deep_gemm::WeaveSm90KnobSpec& spec) {
    std::string out = "{\"enabled\": " + std::string(spec.enabled ? "true" : "false") +
                      ", \"raw\": \"" + json_escape(spec.raw) + "\", \"kv\": {";
    bool first = true;
    for (const auto& [key, value] : spec.kv) {
        if (not first) out += ", ";
        first = false;
        out += "\"" + json_escape(key) + "\": \"" + json_escape(value) + "\"";
    }
    return out + "}}";
}

void test_sm90_spec_parser() {
    section("SM90 spec parser: public knob mapping");
    clear_env();
    check(not deep_gemm::has_any_public_weave_sm90_env(),
          "no public WEAVE_* env -> the unified SM90 path stays off");
    check(not deep_gemm::get_weave_sm90_spec().enabled,
          "no env -> no spec (auto regime is opt-in)");

    struct Mapping { const char* env; const char* value; const char* key; const char* code; };
    const std::vector<Mapping> mappings = {
        {"WEAVE_DISPATCH_ACTIVE_SMS", "16", "dispatch_sms", "16"},
        {"WEAVE_SCATTER_ACTIVE_SMS", "8", "scatter_sms", "8"},
        {"WEAVE_SM0_STREAM_SCHED", "1", "sm0_sched", "1"},
        {"WEAVE_DISPATCH_WARPS", "8", "dispatch_warps", "8"},
        {"WEAVE_SCATTER_WARPS", "4", "scatter_warps", "4"},
        {"WEAVE_REDUCE_WARPS", "4", "comb_warps", "4"},
        {"WEAVE_REG_BALANCE", "1", "reg_balance", "1"},
        {"WEAVE_V_HEAD", "64", "v_head", "64"},
        {"WEAVE_READY_GROUP_SIZE", "2", "meta_g", "2"},
        {"WEAVE_READY_QUEUE", "sm0_fifo", "ready_queue", "1"},
        {"WEAVE_SCATTER_OWNER", "comm_only", "scatter_owner", "1"},
        {"WEAVE_COMBINE_SYNC_CHUNK", "32", "comb_sync_chunk", "32"},
        {"WEAVE_ADAPT_BM", "1", "adapt_bm", "1"},
        {"WEAVE_BLOCK_M_L1", "32", "l1_bm", "32"},
        {"WEAVE_BLOCK_M_L2", "64", "l2_bm", "64"},
        {"WEAVE_ADAPT_GEMM_CONFIG", "1", "adapt_bm", "1"},
        {"WEAVE_GEMM1_CONFIG", "32", "l1_bm", "32"},
        {"WEAVE_GEMM2_CONFIG", "64", "l2_bm", "64"},
        {"WEAVE_DEDUP_MODE", "1", "dedup_disp", "1"},
        {"WEAVE_SCATTER_STAGING", "hbm_dedup", "scatter_staging", "2"},
        {"WEAVE_LOCAL_SCATTER_DEDUP", "1", "local_dedup", "1"},
    };
    for (const auto& m : mappings) {
        clear_env();
        set_env(m.env, m.value);
        check(deep_gemm::has_any_public_weave_sm90_env(),
              std::string(m.env) + " is recognised as a public SM90 knob");
        const auto spec = deep_gemm::get_weave_sm90_spec();
        check(spec.enabled, std::string(m.env) + " enables the unified SM90 spec");
        check(spec.get_int(m.key, -1) == std::atoi(m.code),
              std::string(m.env) + "=" + m.value + " -> " + m.key + "=" + m.code);
        check(spec.raw.find("fast_host=1") != std::string::npos and
                  spec.raw.find("fused=1") != std::string::npos,
              "the unified SM90 skeleton is preserved");
    }
    for (const auto& m : std::vector<Mapping>{
             {"WEAVE_READY_QUEUE", "1", "ready_queue", "1"},
             {"WEAVE_SCATTER_OWNER", "1", "scatter_owner", "1"},
             {"WEAVE_SCATTER_STAGING", "2", "scatter_staging", "2"}}) {
        clear_env();
        set_env(m.env, m.value);
        const auto spec = deep_gemm::get_weave_sm90_spec();
        check(spec.get_int(m.key, -1) == std::atoi(m.code),
              std::string(m.env) + "=" + m.value + " (code form)");
    }
    clear_env();
    set_env("WEAVE_READY_QUEUE", "formula");
    {
        const auto spec = deep_gemm::get_weave_sm90_spec();
        check(spec.enabled and spec.get_int("ready_queue_formula", 0) == 1,
              "READY_QUEUE=formula publishes ready_queue_formula=1");
    }
    clear_env();
    set_env("WEAVE_SCATTER_ACTIVE_SMS", "0");
    {
        const auto spec = deep_gemm::get_weave_sm90_spec();
        check(spec.enabled and not spec.has("scatter_sms"),
              "an explicit zero opts into the unified skeleton without a numeric override");
    }
    for (const char* bad : {"foo", "a=", "=1", "scatter_warps=6", "scatter_warps=2",
                            "dispatch_warps=6", "meta_g=-1", "comb_sync_chunk=7",
                            "comb_warps=3", "l1_bm=100", "l2_bm=257", "adapt_bm=2",
                            "reg_balance=2", "local_dedup=2", "dedup_disp=2",
                            "scatter_owner=2", "scatter_staging=3", "ready_queue=2",
                            "v_head=-1", "dispatch_sms=-1", "scatter_sms=-1"}) {
        clear_env();
        bool threw = false;
        try {
            (void) deep_gemm::parse_weave_sm90_spec_string(bad);
        } catch (const deep_gemm::DGException&) {
            threw = true;
        }
        check(threw, std::string("SM90 spec \"") + bad + "\" must be rejected");
    }
    clear_env();
    set_env("WEAVE_SCATTER_STAGING", "smem");
    set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
    {
        bool threw = false;
        try {
            (void) deep_gemm::get_weave_sm90_spec().resolved_scatter_staging();
        } catch (const deep_gemm::DGException&) { threw = true; }
        check(threw, "SM90 rejects smem staging with local dedup");
    }
    clear_env();
    set_env("WEAVE_SCATTER_OWNER", "epilogue_only");
    set_env("WEAVE_SCATTER_STAGING", "smem");
    {
        bool threw = false;
        try {
            (void) deep_gemm::get_weave_sm90_spec().resolved_scatter_owner();
        } catch (const deep_gemm::DGException&) { threw = true; }
        check(threw, "SM90 rejects epilogue_only + smem staging");
    }
    clear_env();
    set_env("WEAVE_SCATTER_ACTIVE_SMS", "8");
    set_env("WEAVE_SCATTER_STAGING", "reg_2stage");
    {
        bool threw = false;
        try {
            (void) deep_gemm::get_weave_sm90_spec().resolved_scatter_staging();
        } catch (const deep_gemm::DGException&) { threw = true; }
        check(threw, "SM90 rejects a throttled scatter subset on reg_2stage");
    }
    clear_env();
    set_env("WEAVE_SCATTER_ACTIVE_SMS", "8");
    {
        const auto spec = deep_gemm::get_weave_sm90_spec();
        check(spec.resolved_scatter_staging() == 2 and spec.resolved_scatter_owner() == 1,
              "SM90 auto-selects hbm_dedup + comm owner for a throttled scatter subset");
    }
    clear_env();
    set_env("WEAVE_LOCAL_SCATTER_DEDUP", "1");
    {
        const auto spec = deep_gemm::get_weave_sm90_spec();
        check(spec.resolved_scatter_staging() == 2 and spec.resolved_scatter_owner() == 1,
              "SM90 auto-selects hbm_dedup for local dedup");
    }
    clear_env();
    set_env("WEAVE_READY_QUEUE", "sm0_fifo");
    set_env("WEAVE_FORCE_OFFICIAL", "1");
    check(not deep_gemm::get_weave_sm90_spec().enabled, "WEAVE_FORCE_OFFICIAL=1 disables the spec");
    clear_env();
    set_env("WEAVE_H20_CONFIG", "bm=64,bn=128,dedup=1");
    {
        const auto spec = deep_gemm::get_weave_sm90_spec();
        check(spec.enabled and spec.get_int("bm", 0) == 64 and
                  spec.get_int("dedup_disp", 0) == 1,
              "WEAVE_H20_CONFIG parses and aliases dedup -> dedup_disp");
    }
    clear_env();
    set_env("WEAVE_BLOCK_M_L1", "32");
    const auto a = deep_gemm::get_weave_sm90_spec();
    clear_env();
    set_env("WEAVE_BLOCK_M_L1", "32");
    const auto b = deep_gemm::get_weave_sm90_spec();
    clear_env();
    set_env("WEAVE_BLOCK_M_L1", "64");
    const auto c = deep_gemm::get_weave_sm90_spec();
    check(a.raw_hash == b.raw_hash and a.raw_hash != c.raw_hash,
          "identical knob requests share a JIT tag hash; different ones do not");
}
#endif  // WEAVE_SURFACE_SM90_SPEC_SLICE

}  // namespace
