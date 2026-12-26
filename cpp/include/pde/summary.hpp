//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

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

// One measurement by pde_bench. The JSON keys are the member names.
struct BenchSummary {
    // How it was built and when it ran
    std::string git_sha;
    std::string compiler; // id and version
    std::string build_type;
    std::string timestamp_utc; // ISO 8601
    // Threads
    std::size_t threads = 1; // available to the run; small grids use only one (parallel.hpp)
    std::optional<std::string> omp_proc_bind; // OMP_PROC_BIND, null if not set
    std::optional<std::string> omp_places;    // OMP_PLACES, null if not set
    // Input
    std::string kernel;
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t warmup = 0; // repetitions that were not timed
    std::size_t reps = 0;
    // Result
    std::size_t calls_per_rep = 0;
    std::size_t iterations = 0;     // of CG in one call; 0 for the other kernels
    std::size_t bytes_per_call = 0; // moved, according to the model in pde_bench.cpp
    // Wall-clock times of one call in seconds
    double t_median_s = 0.0;
    double t_min_s = 0.0;
    double t_max_s = 0.0;
    double bandwidth_gb_per_s = 0.0; // bytes_per_call / t_median_s, with 1 GB = 10⁹ bytes
    std::vector<double> times_s;     // one value per repetition
};

// Like write_summary_json.
void write_bench_json(const std::filesystem::path& path, const BenchSummary& s);

} // namespace pde
