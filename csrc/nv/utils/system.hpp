#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <vector>
#include <limits>
#include <string>
#ifndef WEAVE_SURFACE_HOST
#include <filesystem>
#include <functional>
#include <random>
#include <memory>
#include <unistd.h>
#endif

#include "exception.hpp"
#include "format.hpp"

namespace deep_gemm {

// ReSharper disable once CppNotAllPathsReturnValue
template <typename dtype_t>
static dtype_t get_env(const std::string& name, const dtype_t& default_value = dtype_t()) {
    const auto c_str = std::getenv(name.c_str());
    if (c_str == nullptr)
        return default_value;

    // Read the env and convert to the desired type
    if constexpr (std::is_same_v<dtype_t, std::string>) {
        return std::string(c_str);
    } else if constexpr (std::is_same_v<dtype_t, int>) {
        // Fail closed on a malformed integer: the previous sscanf() left the
        // value indeterminate, so a typo silently produced a random knob.
        char* end = nullptr;
        errno = 0;
        const long parsed = std::strtol(c_str, &end, 10);
        DG_HOST_ASSERT(errno != ERANGE and end != c_str and
                       parsed >= std::numeric_limits<int>::min() and
                       parsed <= std::numeric_limits<int>::max());
        while (*end != '\0' and std::isspace(static_cast<unsigned char>(*end)))
            ++end;
        DG_HOST_ASSERT(*end == '\0');
        return static_cast<int>(parsed);
    } else {
        DG_HOST_ASSERT(false and "Unexpected type");
    }
}

// Unified public environment binding.
//
// WEAVE_* is always probed first. Two legacy names may be supplied for
// source-compatible execution of archived launch scripts; they are consulted
// only when the public name is absent. New documentation and launchers must
// use the WEAVE_* spelling.
template <typename dtype_t>
static dtype_t get_weave_env(const char* primary,
                             const char* legacy1 = nullptr,
                             const char* legacy2 = nullptr,
                             const dtype_t& default_val = dtype_t()) {
    for (const char* name : {primary, legacy1, legacy2}) {
        // An empty value means "unset", matching named_env() and the SM90 spec
        // parser, so `export WEAVE_X=` never shadows a legacy alias.
        const char* value = name != nullptr ? std::getenv(name) : nullptr;
        if (value != nullptr and *value != '\0')
            return get_env<dtype_t>(name, default_val);
    }
    return default_val;
}


#ifndef WEAVE_SURFACE_HOST
static std::tuple<int, std::string> call_external_command(std::string command) {
    command = command + " 2>&1";
    const auto deleter = [](FILE* f) { if (f) pclose(f); };
    std::unique_ptr<FILE, decltype(deleter)> pipe(popen(command.c_str(), "r"), deleter);
    DG_HOST_ASSERT(pipe != nullptr);

    std::array<char, 512> buffer;
    std::string output;
    while (fgets(buffer.data(), buffer.size(), pipe.get()))
        output += buffer.data();
    const auto status = pclose(pipe.release());
#if defined(_WIN32)
    // pclose() returns the child exit code directly on Windows; the POSIX
    // status macros are unavailable there.
    const auto exit_code = status;
#else
    // NOTES: if the child was killed by a signal (e.g., SIGINT from Ctrl+C),
    // WEXITSTATUS would incorrectly return 0. Treat signal death as failure.
    const auto exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
    return {exit_code, output};
}

static std::filesystem::path make_dirs(const std::filesystem::path& path) {
    // OK if existed
    std::error_code capture;
    const bool created = std::filesystem::create_directories(path, capture);
    if (not (created or capture.value() == 0)) {
        DG_HOST_UNREACHABLE(fmt::format("Failed to make directory: {}, created: {}, value: {}",
                                        path.string(), created, capture.value()));
    }
    if (created and get_env<int>("WEAVE_JIT_DEBUG"))
        printf("Create directory: %s\n", path.string().c_str());
    return path;
}

static std::string get_uuid() {
    static std::random_device rd;
    static std::mt19937 gen([]() {
        return rd() ^ std::chrono::steady_clock::now().time_since_epoch().count();
    }());
    static std::uniform_int_distribution<uint32_t> dist;

    std::stringstream ss;
    ss << getpid() << "-"
       << std::hex << std::setfill('0')
       << std::setw(8) << dist(gen) << "-"
       << std::setw(8) << dist(gen) << "-"
       << std::setw(8) << dist(gen);
    return ss.str();
}

static void safe_remove_all(const std::filesystem::path& path) {
    std::error_code ec;
    if (not std::filesystem::exists(path, ec) or ec)
        return;

    // A single file
    if (not std::filesystem::is_directory(path, ec) or ec) {
        std::filesystem::remove(path, ec);
        return;
    }

    // Remove directory
    auto it = std::filesystem::directory_iterator(path,
        std::filesystem::directory_options::skip_permission_denied, ec);
    for (auto end = std::filesystem::directory_iterator(); it != end and not ec;) {
        const auto entry_path = it->path();

        // Increase firstly to avoid failures
        it.increment(ec);
        if (ec)
            break;

        // Recursively clean
        safe_remove_all(entry_path);
    }
    std::filesystem::remove(path, ec);
}

#endif  // WEAVE_SURFACE_HOST

} // deep_gemm
