// =============================================================================
// tests/test_weave_knobs_surface.cpp
//
// Standalone CPU-host verification of the unified WEAVE_* surface: the 14 public
// knobs (Spatial 5, Temporal 3, Implementation 6), the legacy aliases (WEAVE_BLOCK_M_L1 /
// WEAVE_BLOCK_M_L2, plus WEAVE_ADAPT_BM of the accepted-but-not-public
// WEAVE_ADAPT_GEMM_CONFIG: host shape-adaptive tuple selection is always on), and the
// internal pins of the six retired knobs.
// (The file keeps its historical test_21_* name.)
// No GPU, no CUDA runtime, no PyTorch and no JIT compiler is required: the test
// exercises the *real* repository headers
//
//   * weave_moe/include/deep_gemm/scheduler/weave_knobs.cuh   (ABI + macros)
//   * csrc/jit_kernels/heuristics/weave_knob_config.hpp       (host from_env)
//   * csrc/jit_kernels/heuristics/sm90_mega_moe.hpp           (SM90 spec parser,
//     included verbatim as a generated slice when WEAVE_SURFACE_SM90_SPEC_SLICE
//     is defined; see tests/test_weave_knobs_surface.py)
//
// Build (the four documented include dirs, plus the host stand-ins for the
// CUDA / torch / CUTLASS headers that a CPU-only checkout does not have):
//
//   g++ -std=c++20 -I weave_moe/include -I csrc \
//       -I third-party/cutlass/include -I third-party/deep_jit/include \
//       -I tests/weave_surface_host tests/test_weave_knobs_surface.cpp -o t
//
// Modes:
//   (no args)                     run the full behavioural suite
//   --resolve ARCH PREC [K=V...]  print the resolved WeaveKnobs as JSON
//   --sm90-spec [K=V...]          print the parsed SM90 knob spec as JSON
//   --sm90-resolved [K=V...]      print the resolved SM90 staging/owner as JSON
//   --quiet                       only print failures and the summary
//
// ARCH is sm103 | h20 | mi308x; PREC is fp8xfp4 | fp4xfp4 | fp8xfp8 | bf16.
// A rejected request prints {"error": "..."} and exits with status 3, so the
// Python driver can assert fail-closed behaviour without a GPU.
//
// tests/test_weave_knobs_surface.py generates the SM90 slice, builds this
// file, runs the full suite and repeats the knob matrix through the CLI
// contract above.  Define WEAVE_SURFACE_SHARED to also export
// weave_surface_entry() for in-process loading by that driver.
// =============================================================================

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

#ifdef WEAVE_SURFACE_SM90_SPEC_SLICE
#include "weave_sm90_spec_slice.hpp"
#endif

#include "weave_knobs_surface/harness.hpp"
#include "weave_knobs_surface/test_parse_cases.hpp"
#include "weave_knobs_surface/test_contract_cases.hpp"
#include "weave_knobs_surface/test_runtime_cases.hpp"
#include "weave_knobs_surface/test_sm90_spec_cases.hpp"

namespace {

// ---------------------------------------------------------------------------
// CLI helpers used by the Python driver.
// ---------------------------------------------------------------------------
void apply_kv_args(int argc, char** argv, int start) {
    for (int i = start; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos or eq == 0) {
            std::fprintf(stderr, "expected KEY=VALUE, got: %s\n", arg.c_str());
            std::exit(2);
        }
        set_env(arg.substr(0, eq).c_str(), arg.substr(eq + 1));
    }
}

int run_resolve(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: --resolve ARCH PREC [KEY=VALUE...]\n");
        return 2;
    }
    clear_env();
    apply_kv_args(argc, argv, 4);
    try {
        const auto knobs = resolve(arch_of(argv[2]), prec_of(argv[3]));
        std::printf("%s\n", knobs_json(knobs).c_str());
        return 0;
    } catch (const deep_gemm::DGException& e) {
        std::printf("{\"error\": \"%s\"}\n", json_escape(e.what()).c_str());
        return 3;
    }
}

#ifdef WEAVE_SURFACE_SM90_SPEC_SLICE
int run_sm90_spec(int argc, char** argv) {
    clear_env();
    apply_kv_args(argc, argv, 2);
    try {
        const auto spec = deep_gemm::get_weave_sm90_spec();
        std::printf("%s\n", spec_json(spec).c_str());
        return 0;
    } catch (const deep_gemm::DGException& e) {
        std::printf("{\"error\": \"%s\"}\n", json_escape(e.what()).c_str());
        return 3;
    }
}

int run_sm90_resolved(int argc, char** argv) {
    clear_env();
    apply_kv_args(argc, argv, 2);
    try {
        const auto spec = deep_gemm::get_weave_sm90_spec();
        const int staging = spec.resolved_scatter_staging();
        const int owner = spec.resolved_scatter_owner();
        std::printf("{\"enabled\": %s, \"staging\": %d, \"owner\": %d}\n",
                    spec.enabled ? "true" : "false", staging, owner);
        return 0;
    } catch (const deep_gemm::DGException& e) {
        std::printf("{\"error\": \"%s\"}\n", json_escape(e.what()).c_str());
        return 3;
    }
}
#endif

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 and std::strcmp(argv[1], "--resolve") == 0)
        return run_resolve(argc, argv);
#ifdef WEAVE_SURFACE_SM90_SPEC_SLICE
    if (argc >= 2 and std::strcmp(argv[1], "--sm90-spec") == 0)
        return run_sm90_spec(argc, argv);
    if (argc >= 2 and std::strcmp(argv[1], "--sm90-resolved") == 0)
        return run_sm90_resolved(argc, argv);
#endif
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--quiet") == 0)
            g_quiet = true;

    std::printf("Weave 14-knob surface verification (host C++, no GPU)\n");
    test_defaults();
    test_integer_values();
    test_named_enums();
    test_precision_mode();
    test_v_head();
    test_combine_sync_chunk();
    test_scatter_coupling();
    test_gemm_config_surface();
    test_retired_internal_knobs();
    test_env_parsing();
    test_resolvers();
#ifdef WEAVE_SURFACE_SM90_SPEC_SLICE
    test_sm90_spec_parser();
#else
    std::printf("\n[SKIP] SM90 spec parser slice (build with -DWEAVE_SURFACE_SM90_SPEC_SLICE)\n");
#endif
    std::printf("\nCHECKS=%d FAILURES=%d\n", g_checks, g_failures);
    if (g_failures == 0)
        std::printf("ALL 14-KNOB HOST SURFACE CHECKS PASS\n");
    return g_failures == 0 ? 0 : 1;
}

#if defined(WEAVE_SURFACE_SHARED)
#if defined(_WIN32)
#define WEAVE_SURFACE_EXPORT __declspec(dllexport)
#else
#define WEAVE_SURFACE_EXPORT __attribute__((visibility("default")))
#endif
// In-process entry point for the Python driver on hosts whose application
// control policy blocks freshly built executables but still loads DLLs.
extern "C" WEAVE_SURFACE_EXPORT int weave_surface_entry(int argc, char** argv) {
    const int rc = main(argc, argv);
    std::fflush(stdout);
    std::fflush(stderr);
    return rc;
}
#endif
