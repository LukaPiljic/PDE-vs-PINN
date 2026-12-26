#pragma once

#include <chrono>
#include <format>
#include <string>

// How and when a program was built and run, for its JSON output. PDE_COMPILER_ID and
// PDE_BUILD_TYPE are set in CMakeLists.txt.

inline std::string compiler() {
    return PDE_COMPILER_ID " " __VERSION__;
}

inline std::string build_type() {
    return PDE_BUILD_TYPE;
}

inline std::string utc_timestamp() {
    const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
    return std::format("{:%Y-%m-%dT%H:%M:%SZ}", now);
}
