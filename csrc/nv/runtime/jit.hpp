#pragma once

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#if defined(__linux__)
#include <unistd.h>
#endif

#include <cutlass/version.h>
#include <deep_jit/backend/cuda/backend.hpp>
#include <deep_jit/utils/env.hpp>

#include "../jit/compile_only.hpp"

namespace deep_gemm {

namespace detail {

#if defined(__linux__)
inline int query_gcc_major_version(const std::string& compiler_cmd) {
    const std::string cmd = compiler_cmd + " -dumpversion 2>/dev/null";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (pipe == nullptr)
        return -1;
    char buf[64] = {};
    const char* got = std::fgets(buf, sizeof(buf), pipe);
    const int status = ::pclose(pipe);
    if (status != 0 or got == nullptr)
        return -1;
    char* end = nullptr;
    const long major = std::strtol(buf, &end, 10);
    return (end != buf and major > 0) ? static_cast<int>(major) : -1;
}

// SM90/SM100 MegaMoE kernels use C++20 floating-point non-type template parameters
// (e.g. `float kActivationClamp`), which require GCC >= 12 as the NVCC host compiler.
// On enterprise Linux hosts where `/usr/bin/g++` is GCC 8-11, automatically select an
// installed gcc-toolset-12+ / g++-12+ unless the user already set NVCC_CCBIN.
inline std::string select_nvcc_host_compiler() {
    if (const char* ccbin = std::getenv("NVCC_CCBIN"); ccbin != nullptr and *ccbin != '\0')
        return {};
    if (const int def_major = query_gcc_major_version("g++"); def_major >= 12)
        return {};

    auto check_candidate = [](const std::filesystem::path& p) -> std::string {
        if (::access(p.c_str(), X_OK) == 0 and query_gcc_major_version(p.string()) >= 12)
            return p.string();
        return {};
    };

    if (const char* cxx = std::getenv("CXX"); cxx != nullptr and *cxx != '\0') {
        if (const auto ok = check_candidate(cxx); not ok.empty())
            return ok;
    }
    for (const int ver : {15, 14, 13, 12}) {
        const auto scl = std::filesystem::path("/opt") / "rh" /
            ("gcc-toolset-" + std::to_string(ver)) / "root" / "usr" / "bin" / "g++";
        if (const auto ok = check_candidate(scl); not ok.empty())
            return ok;
    }
    for (const char* prefix : {"/usr/bin", "/usr/local/bin"}) {
        for (const int ver : {15, 14, 13, 12}) {
            const auto bin = std::filesystem::path(prefix) / ("g++-" + std::to_string(ver));
            if (const auto ok = check_candidate(bin); not ok.empty())
                return ok;
        }
    }
    return {};
}
#else
inline std::string select_nvcc_host_compiler() { return {}; }
#endif

}  // namespace detail

inline deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>> jit(nullptr);

inline void init_jit(const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path);
    const auto include_dir = library_root / "include" / "nv";
    // `<deep_gemm/...>` lives under include/nv; the vendored `<cute/...>` / `<cutlass/...>`
    // headers live under include/.  A clean wheel install needs both search roots.
    const auto public_include_dir = library_root / "include";
    const auto config = deep_jit::Config(
        library_root,
        "WEAVE",
        "weave-cutlass-" + std::to_string(CUTLASS_VERSION),
        {include_dir, public_include_dir},
        {"deep_gemm/", "weave_moe/"});

    jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>>([config] {
        auto runtime = std::make_shared<deep_jit::Runtime<deep_jit::CUDA>>(config);
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--diag-suppress=39,161,174,177,186,940");
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--compiler-options=-Wno-deprecated-declarations,-Wno-abi");
        if (const auto host_cxx = detail::select_nvcc_host_compiler(); not host_cxx.empty())
            runtime->default_compiler_options.nvcc_flags->
                emplace_back("--compiler-bindir=" + host_cxx);
        // Preserve the existing 12.x family target when DeepJIT derives a different minor target.
        if (runtime->device.get_arch_major() == 12 and runtime->device.get_arch_minor() != 0)
            runtime->default_compiler_options.arch = "120f";
        // Keep the SM100 family target for SM100/SM102, but let SM103 use its
        // own family target: the upstream reference cubin is built as sm_103f,
        // and forcing sm_100f costs a 192 B stack frame plus 180 local loads.
        if (runtime->device.get_arch_major() == 10 and runtime->device.get_arch_minor() != 1)
            runtime->default_compiler_options.arch =
                runtime->device.get_arch_minor() == 3 ? "103f" : "100f";
        // Compile-only target override (WEAVE_JIT_COMPILE_ONLY=1 + WEAVE_JIT_TARGET_ARCH).
        if (const auto target_arch = compile_only_target_arch(); target_arch.has_value())
            runtime->default_compiler_options.arch = *target_arch;
        // Surface ptxas resource usage / local-memory warnings when asked.
        // WEAVE_JIT_PTXAS_CHECK=2: fail the build on register spills only (a non-spill stack frame is allowed).
        if (deep_jit::get_env<int>("WEAVE_JIT_PTXAS_CHECK", 0) == 2) {
            runtime->default_compiler_options.ptxas_verbose = true;
            runtime->default_compiler_options.check_no_spills = true;
        } else if (deep_jit::get_env<int>("WEAVE_JIT_PTXAS_VERBOSE", 0) or deep_jit::get_env<int>("WEAVE_JIT_PTXAS_CHECK", 0)) {
            runtime->default_compiler_options.ptxas_verbose = true;
            runtime->default_compiler_options.extra_nvcc_flags.emplace_back(
                "--ptxas-options=--warn-on-local-memory-usage");
        }
        return runtime;
    });
}

}  // namespace deep_gemm
