#pragma once

// Minimal {fmt}-compatible facade backed by C++20 <format>, avoiding an
// external third-party {fmt} dependency while matching fmt::format call sites.
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace fmt {
template <typename... Args>
inline std::string format(std::string_view fmt_str, Args&&... args) {
    return std::vformat(fmt_str, std::make_format_args(args...));
}
}  // namespace fmt
