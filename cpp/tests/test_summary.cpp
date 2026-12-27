//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/summary.hpp"
#include "scratch_dir.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <string>

using pde::BenchSummary;
using pde::RunSummary;

namespace {

std::string summary_json(const RunSummary& s) {
    const ScratchDir dir;
    pde::write_summary_json(dir.path() / "summary.json", s);
    return read_file(dir.path() / "summary.json");
}

std::string bench_json(const BenchSummary& s) {
    const ScratchDir dir;
    pde::write_bench_json(dir.path() / "bench.json", s);
    return read_file(dir.path() / "bench.json");
}

void expect_contains(const std::string& json, const std::string& text) {
    EXPECT_NE(json.find(text), std::string::npos) << text << " is missing in\n" << json;
}

} // namespace

TEST(Summary, ContainsAllKeys) {
    const std::string json = summary_json({});
    for (const char* key :
         {"git_sha", "compiler", "build_type", "timestamp_utc", "problem", "solver", "nx", "ny",
          "rtol", "max_iters", "threads", "iterations", "converged", "final_rel_residual",
          "error_l2", "error_max", "t_setup_s", "t_solve_s", "t_reconstruct_s"}) {
        expect_contains(json, "\"" + std::string(key) + "\": ");
    }
}

TEST(Summary, WritesValues) {
    RunSummary s;
    s.solver = "cg";
    s.nx = 7;
    s.ny = 13;
    s.rtol = 1e-10;
    s.max_iters = 500;
    s.threads = 4;
    s.iterations = 28;
    s.converged = true;
    s.final_rel_residual = 0.5;
    s.error_l2 = 1.5;
    s.error_max = 2.5;
    s.t_setup_s = 3.5;
    s.t_solve_s = 4.5;
    s.t_reconstruct_s = 5.5;
    const std::string json = summary_json(s);
    expect_contains(json, R"("solver": "cg")");
    expect_contains(json, R"("nx": 7,)");
    expect_contains(json, R"("ny": 13,)");
    expect_contains(json, R"("rtol": 1e-10)");
    expect_contains(json, R"("max_iters": 500,)");
    expect_contains(json, R"("threads": 4,)");
    expect_contains(json, R"("iterations": 28,)");
    expect_contains(json, R"("converged": true)");
    expect_contains(json, R"("final_rel_residual": 0.5,)");
    expect_contains(json, R"("error_l2": 1.5,)");
    expect_contains(json, R"("error_max": 2.5,)");
    expect_contains(json, R"("t_setup_s": 3.5,)");
    expect_contains(json, R"("t_solve_s": 4.5,)");
    expect_contains(json, R"("t_reconstruct_s": 5.5)");
}

TEST(Summary, EscapesStrings) {
    RunSummary s;
    s.compiler = "a\"b\\c\nd";
    expect_contains(summary_json(s), R"("compiler": "a\"b\\c\u000ad")");
}

// JSON has no NaN or infinity.
TEST(Summary, NonFiniteBecomesNull) {
    RunSummary s;
    s.error_l2 = std::numeric_limits<double>::quiet_NaN();
    s.error_max = std::numeric_limits<double>::infinity();
    const std::string json = summary_json(s);
    expect_contains(json, R"("error_l2": null)");
    expect_contains(json, R"("error_max": null)");
}

TEST(BenchSummary, ContainsAllKeys) {
    const std::string json = bench_json({});
    for (const char* key : {"git_sha",
                            "compiler",
                            "build_type",
                            "timestamp_utc",
                            "threads",
                            "omp_proc_bind",
                            "omp_places",
                            "kernel",
                            "nx",
                            "ny",
                            "warmup",
                            "reps",
                            "calls_per_rep",
                            "iterations",
                            "bytes_per_call",
                            "t_median_s",
                            "t_min_s",
                            "t_max_s",
                            "bandwidth_gb_per_s",
                            "times_s"}) {
        expect_contains(json, "\"" + std::string(key) + "\": ");
    }
}

TEST(BenchSummary, WritesListsAndMissingValues) {
    BenchSummary s;
    expect_contains(bench_json(s), R"("omp_places": null)");
    expect_contains(bench_json(s), R"("times_s": [])");
    s.omp_places = "cores";
    s.times_s = {0.5, 0.25};
    expect_contains(bench_json(s), R"("omp_places": "cores")");
    expect_contains(bench_json(s), R"("times_s": [0.5, 0.25])");
}
