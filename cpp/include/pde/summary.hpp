//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

namespace pde {

// Everything needed to understand and repeat one solver run. The JSON keys are the member names.
struct RunSummary {
    // How it was built and when it ran
    std::string git_sha;
    std::string compiler; // id and version
    std::string build_type;
    std::string timestamp_utc; // ISO 8601
    // Input
    std::string problem;
    std::string solver;
    std::size_t nx = 0;
    std::size_t ny = 0;
    double rtol = 0.0;
    std::size_t max_iters = 0;
    std::size_t threads = 1; // available to the run; small grids use only one (parallel.hpp)
    // Result
    std::size_t iterations = 0;
    bool converged = false;
    double final_rel_residual = 0.0;
    double error_l2 = 0.0;
    double error_max = 0.0;
    // Wall-clock times in seconds, without file output
    double t_setup_s = 0.0;
    double t_solve_s = 0.0;
    double t_reconstruct_s = 0.0;
};

// Writes s as one flat JSON object. Numbers keep full precision; NaN and infinity become null,
// because JSON has neither. The write is atomic. Throws std::runtime_error if it fails.
void write_summary_json(const std::filesystem::path& path, const RunSummary& s);

} // namespace pde
