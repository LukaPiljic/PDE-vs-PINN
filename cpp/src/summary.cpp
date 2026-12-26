//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/summary.hpp"

#include "atomic_file.hpp"

#include <cmath>
#include <filesystem>
#include <format>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pde {

namespace {

std::string json_string(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) { // control characters
            out += std::format("\\u{:04x}", static_cast<unsigned int>(c));
        } else {
            out += c;
        }
    }
    return out + '"';
}

// "{}" prints the shortest text that reads back as exactly the same double.
std::string json_number(double value) {
    return std::isfinite(value) ? std::format("{}", value) : "null";
}

std::string json_string_or_null(const std::optional<std::string>& text) {
    return text ? json_string(*text) : "null";
}

std::string json_array(const std::vector<double>& values) {
    std::string out = "[";
    std::string_view separator;
    for (const double value : values) {
        out += separator;
        out += json_number(value);
        separator = ", ";
    }
    return out + ']';
}

using JsonFields = std::vector<std::pair<std::string_view, std::string>>; // key, JSON value

void write_json_object(const std::filesystem::path& path, const JsonFields& fields) {
    write_atomically(path, [&fields](std::ostream& out) {
        std::string_view separator = "{\n";
        for (const auto& [key, value] : fields) {
            out << separator << "  " << json_string(key) << ": " << value;
            separator = ",\n";
        }
        out << "\n}\n";
    });
}

} // namespace

void write_summary_json(const std::filesystem::path& path, const RunSummary& s) {
    write_json_object(path, {
                                {"git_sha", json_string(s.git_sha)},
                                {"compiler", json_string(s.compiler)},
                                {"build_type", json_string(s.build_type)},
                                {"timestamp_utc", json_string(s.timestamp_utc)},
                                {"problem", json_string(s.problem)},
                                {"solver", json_string(s.solver)},
                                {"nx", std::to_string(s.nx)},
                                {"ny", std::to_string(s.ny)},
                                {"rtol", json_number(s.rtol)},
                                {"max_iters", std::to_string(s.max_iters)},
                                {"threads", std::to_string(s.threads)},
                                {"iterations", std::to_string(s.iterations)},
                                {"converged", s.converged ? "true" : "false"},
                                {"final_rel_residual", json_number(s.final_rel_residual)},
                                {"error_l2", json_number(s.error_l2)},
                                {"error_max", json_number(s.error_max)},
                                {"t_setup_s", json_number(s.t_setup_s)},
                                {"t_solve_s", json_number(s.t_solve_s)},
                                {"t_reconstruct_s", json_number(s.t_reconstruct_s)},
                            });
}

void write_bench_json(const std::filesystem::path& path, const BenchSummary& s) {
    write_json_object(path, {
                                {"git_sha", json_string(s.git_sha)},
                                {"compiler", json_string(s.compiler)},
                                {"build_type", json_string(s.build_type)},
                                {"timestamp_utc", json_string(s.timestamp_utc)},
                                {"threads", std::to_string(s.threads)},
                                {"omp_proc_bind", json_string_or_null(s.omp_proc_bind)},
                                {"omp_places", json_string_or_null(s.omp_places)},
                                {"kernel", json_string(s.kernel)},
                                {"nx", std::to_string(s.nx)},
                                {"ny", std::to_string(s.ny)},
                                {"warmup", std::to_string(s.warmup)},
                                {"reps", std::to_string(s.reps)},
                                {"calls_per_rep", std::to_string(s.calls_per_rep)},
                                {"iterations", std::to_string(s.iterations)},
                                {"bytes_per_call", std::to_string(s.bytes_per_call)},
                                {"t_median_s", json_number(s.t_median_s)},
                                {"t_min_s", json_number(s.t_min_s)},
                                {"t_max_s", json_number(s.t_max_s)},
                                {"bandwidth_gb_per_s", json_number(s.bandwidth_gb_per_s)},
                                {"times_s", json_array(s.times_s)},
                            });
}

} // namespace pde
