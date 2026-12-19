#pragma once
// =============================================================================
// Immutable per-launch Weave configuration passed explicitly from Python to C++
// and hashed into JIT kernel cache keys.
//
// Design invariants:
//   1. Runtime launches read WEAVE_* knobs exclusively from WeaveLaunchConfig;
//      never from std::getenv() at launch time (eliminates process-global
//      os.environ mutation and multithreaded data races).
//   2. Process environment variables are snapshotted ONCE at startup via
//      WeaveLaunchConfig::startup_env() as explicit user overrides.
//   3. cache_key() and key_hash() are canonical, deterministic, and computed
//      once on construction so they enter every JIT compiler cache key.
// =============================================================================

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "exception.hpp"

#if !defined(_WIN32)
extern char** environ;
#endif

namespace deep_gemm {

class WeaveLaunchConfig {
public:
    WeaveLaunchConfig() = default;

    explicit WeaveLaunchConfig(std::vector<std::pair<std::string, std::string>> pairs) {
        init_from_pairs(std::move(pairs));
    }

    static WeaveLaunchConfig from_map(const std::unordered_map<std::string, std::string>& kv) {
        std::vector<std::pair<std::string, std::string>> pairs;
        pairs.reserve(kv.size());
        for (const auto& [k, v] : kv) {
            if (not k.empty() and not v.empty())
                pairs.emplace_back(k, v);
        }
        return WeaveLaunchConfig(std::move(pairs));
    }

    // Snapshot of tuning-relevant environment variables read ONCE per process.
    static const WeaveLaunchConfig& startup_env() {
        static const WeaveLaunchConfig snapshot = capture_process_env();
        return snapshot;
    }

    // Live environment scan: re-reads the process environment on every call, so it
    // observes setenv() changes made after startup_env() took its snapshot.
    static WeaveLaunchConfig from_current_env() {
        return capture_process_env();
    }

    bool empty() const noexcept { return entries_.empty(); }
    const std::string& cache_key() const noexcept { return cache_key_; }
    uint64_t key_hash() const noexcept { return key_hash_; }
    const std::vector<std::pair<std::string, std::string>>& entries() const noexcept {
        return entries_;
    }

    bool operator==(const WeaveLaunchConfig& other) const noexcept {
        return key_hash_ == other.key_hash_ and entries_ == other.entries_;
    }
    bool operator!=(const WeaveLaunchConfig& other) const noexcept {
        return not (*this == other);
    }

    const char* raw(const char* name) const noexcept {
        if (name == nullptr or *name == '\0' or entries_.empty())
            return nullptr;
        for (const auto& [k, v] : entries_) {
            if (k == name)
                return v.empty() ? nullptr : v.c_str();
        }
        return nullptr;
    }

    const char* first(std::initializer_list<const char*> names) const noexcept {
        for (const char* name : names) {
            if (const char* v = raw(name); v != nullptr)
                return v;
        }
        return nullptr;
    }

    bool is_set(const char* name) const noexcept {
        return raw(name) != nullptr;
    }

    bool equals(const char* name, const char* expected) const noexcept {
        const char* v = raw(name);
        return v != nullptr and expected != nullptr and std::strcmp(v, expected) == 0;
    }

    template <typename dtype_t>
    dtype_t get_single(const char* name, const dtype_t& default_value = dtype_t()) const {
        const char* c_str = raw(name);
        if (c_str == nullptr)
            return default_value;
        return parse_value<dtype_t>(c_str);
    }

    template <typename dtype_t>
    dtype_t get(const char* primary,
                const char* legacy1 = nullptr,
                const char* legacy2 = nullptr,
                const dtype_t& default_val = dtype_t()) const {
        for (const char* name : {primary, legacy1, legacy2}) {
            const char* value = raw(name);
            if (value != nullptr)
                return parse_value<dtype_t>(value);
        }
        return default_val;
    }

    std::unordered_map<std::string, std::string> to_map() const {
        std::unordered_map<std::string, std::string> out;
        out.reserve(entries_.size());
        for (const auto& [k, v] : entries_)
            out.emplace(k, v);
        return out;
    }

private:
    std::vector<std::pair<std::string, std::string>> entries_;
    std::string cache_key_;
    uint64_t key_hash_ = 14695981039346656037ull;

    template <typename dtype_t>
    static dtype_t parse_value(const char* c_str) {
        if constexpr (std::is_same_v<dtype_t, std::string>) {
            return std::string(c_str);
        } else if constexpr (std::is_same_v<dtype_t, int>) {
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
            DG_HOST_ASSERT(false and "Unexpected type in WeaveLaunchConfig::parse_value");
            return dtype_t();
        }
    }

    static bool is_launch_knob_env_key(const char* key, size_t len) noexcept {
        auto starts_with = [key, len](const char* prefix) {
            const size_t plen = std::strlen(prefix);
            return len >= plen and std::memcmp(key, prefix, plen) == 0;
        };
        if (starts_with("WEAVE_")) {
            if (starts_with("WEAVE_COSTMODEL") or starts_with("WEAVE_PROFILER") or
                starts_with("WEAVE_JIT_") or starts_with("WEAVE_USE_") or
                starts_with("WEAVE_COMM_KERNEL_DEBUG") or starts_with("WEAVE_PRINT_CONFIGS"))
                return false;
            return true;
        }
        if (starts_with("AGY_")) {
            if (starts_with("AGY_PROF"))
                return false;
            return true;
        }
        if (starts_with("DG_")) {
            if (starts_with("DG_JIT_") or starts_with("DG_USE_") or
                starts_with("DG_COMM_KERNEL_DEBUG") or starts_with("DG_PRINT_CONFIGS"))
                return false;
            return true;
        }
        return false;
    }

    static WeaveLaunchConfig capture_process_env() {
        std::vector<std::pair<std::string, std::string>> pairs;
#if defined(_WIN32)
        char** envp = _environ;
#else
        char** envp = ::environ;
#endif
        if (envp != nullptr) {
            for (char** it = envp; *it != nullptr; ++it) {
                const char* entry = *it;
                const char* eq = std::strchr(entry, '=');
                if (eq == nullptr or eq == entry)
                    continue;
                const size_t klen = static_cast<size_t>(eq - entry);
                const char* val = eq + 1;
                if (*val == '\0')
                    continue;
                if (is_launch_knob_env_key(entry, klen))
                    pairs.emplace_back(std::string(entry, klen), std::string(val));
            }
        }
        return WeaveLaunchConfig(std::move(pairs));
    }

    void init_from_pairs(std::vector<std::pair<std::string, std::string>> pairs) {
        std::vector<std::pair<std::string, std::string>> filtered;
        filtered.reserve(pairs.size());
        for (auto& kv : pairs) {
            if (not kv.first.empty() and not kv.second.empty())
                filtered.emplace_back(std::move(kv));
        }
        std::sort(filtered.begin(), filtered.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        entries_.clear();
        entries_.reserve(filtered.size());
        for (auto& kv : filtered) {
            if (not entries_.empty() and entries_.back().first == kv.first)
                entries_.back().second = std::move(kv.second);
            else
                entries_.emplace_back(std::move(kv));
        }
        cache_key_.clear();
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (i > 0)
                cache_key_.push_back(';');
            cache_key_.append(entries_[i].first);
            cache_key_.push_back('=');
            cache_key_.append(entries_[i].second);
        }
        for (unsigned char c : cache_key_) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ull;
        }
        key_hash_ = h;
    }
};

struct WarpSplitAlias {
    bool specified = false;
    int communication_warps = 0;
    int cu_wave_split = 0;
};

static inline WarpSplitAlias parse_warp_split_alias(const WeaveLaunchConfig& cfg) {
    WarpSplitAlias out;
    const char* raw = cfg.raw("WEAVE_WARP_SPLIT");
    if (raw == nullptr)
        return out;
    out.specified = true;
    if (std::strcmp(raw, "auto") == 0 or std::strcmp(raw, "0") == 0)
        return out;
    if (std::strcmp(raw, "0-8") == 0) {
        out.communication_warps = 4;
        out.cu_wave_split = 1;
    } else if (std::strcmp(raw, "4-4") == 0) {
        out.communication_warps = 4;
        out.cu_wave_split = 2;
    } else if (std::strcmp(raw, "8-0") == 0) {
        out.communication_warps = 8;
        out.cu_wave_split = 3;
    } else {
        DG_HOST_ASSERT(false and "WEAVE_WARP_SPLIT must be auto, 0-8, 4-4, or 8-0");
    }
    // NVIDIA fused kernels have no compute-only pull SM; 0-8 therefore selects the
    // minimum four-warp communication gear rather than a zero-warp launch.
    return out;
}

}  // namespace deep_gemm
