#pragma once

#include <cstdlib>
#include <optional>
#include <string>

namespace deep_gemm {

// Thread-scoped compile-only override.  A process-global `WEAVE_JIT_COMPILE_ONLY=1`
// set by a startup precompile is visible to every *other* thread, so a concurrent
// real forward could enter the build-but-never-launch branch and return no output.
// Precompile workers set this instead; it cannot leak into another thread.
inline thread_local bool t_compile_only = false;

inline void set_thread_compile_only(bool enabled) {
    t_compile_only = enabled;
}

inline bool thread_compile_only_enabled() {
    return t_compile_only;
}

// Internal compile-only overrides.  They are honored ONLY when compile-only mode is
// active for this thread (or `WEAVE_JIT_COMPILE_ONLY=1` is set process-wide), and are
// silently ignored otherwise:
//   WEAVE_JIT_TARGET_ARCH     e.g. `100a` / `103a` / `100f` / `103f`: the nvcc
//                          `--gpu-architecture=sm_<value>` target
//   WEAVE_JIT_TARGET_NUM_SMS  the SM count seen by the host (may exceed the
//                          physical SM count)
// Because the arch is part of the nvcc flags and the SM count is part of the
// generated source / launch config, the JIT cache key differs per target.
inline bool compile_only_enabled() {
    if (t_compile_only)
        return true;
    const char* value = std::getenv("WEAVE_JIT_COMPILE_ONLY");
    return value != nullptr and std::atoi(value) != 0;
}

inline std::optional<std::string> compile_only_target_arch() {
    if (not compile_only_enabled())
        return std::nullopt;
    const char* value = std::getenv("WEAVE_JIT_TARGET_ARCH");
    if (value == nullptr or *value == '\0')
        return std::nullopt;
    return std::string(value);
}

inline std::optional<int> compile_only_target_num_sms() {
    if (not compile_only_enabled())
        return std::nullopt;
    const char* value = std::getenv("WEAVE_JIT_TARGET_NUM_SMS");
    if (value == nullptr or *value == '\0')
        return std::nullopt;
    const int num_sms = std::atoi(value);
    return num_sms > 0 ? std::optional<int>(num_sms) : std::nullopt;
}

}  // namespace deep_gemm
