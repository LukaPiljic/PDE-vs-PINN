//
// Created by luka-piljic on 24/12/2026.
//

// pde_solve: solves -Δu = f on the unit square and writes summary.json and solution.npy.
//
// Exit codes: 0 converged, 2 not converged (summary.json only), 1 bad input or other error.

#include "pde/grid.hpp"
#include "pde/npy.hpp"
#include "pde/parallel.hpp"
#include "pde/pipeline.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"
#include "pde/summary.hpp"
#include "pde/version.hpp"

#include <CLI/CLI.hpp>

#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <string>

namespace {

constexpr int exit_converged = 0;
constexpr int exit_error = 1;
constexpr int exit_not_converged = 2;

struct CliOptions {
    std::size_t nx = 0;
    std::optional<std::size_t> ny; // default: nx
    std::string problem = "sine";
    std::string solver = "cg";
    pde::SolverOptions solver_options{.record_history = false}; // not part of the output
    std::filesystem::path out_dir;
};

void add_options(CLI::App& app, CliOptions& options) {
    // The upper limit keeps (nx + 2) * (ny + 2) far away from integer overflow.
    const CLI::Range grid_size(std::size_t{1}, std::size_t{1'000'000});
    app.add_option("--nx", options.nx, "Interior points in x")->required()->check(grid_size);
    app.add_option("--ny", options.ny, "Interior points in y (default: nx)")->check(grid_size);
    app.add_option("--problem", options.problem, "sine or poly")->capture_default_str();
    app.add_option("--solver", options.solver, "cg or jacobi")->capture_default_str();
    app.add_option("--rtol", options.solver_options.rtol, "Relative residual to reach")
        ->capture_default_str();
    app.add_option("--max-iters", options.solver_options.max_iters, "Iteration limit")
        ->capture_default_str();
    app.add_option("--out-dir", options.out_dir, "Output directory, created if missing")
        ->required();
}

std::string utc_timestamp() {
    const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
    return std::format("{:%Y-%m-%dT%H:%M:%SZ}", now);
}

int solve_and_write(const CliOptions& options) {
    // Everything that can reject the input comes first, so that a bad call writes nothing.
    const pde::Problem problem = pde::make_problem(options.problem);
    const pde::SolverKind solver = pde::parse_solver(options.solver);
    const pde::Grid grid = pde::Grid::make(options.nx, options.ny.value_or(options.nx));
    const pde::SolverOptions& solver_options = options.solver_options;
    pde::check_options(solver_options);

    // Remove the results of an earlier run: if this one fails, they must not look like its output.
    const std::filesystem::path solution_path = options.out_dir / "solution.npy";
    const std::filesystem::path summary_path = options.out_dir / "summary.json";
    std::filesystem::create_directories(options.out_dir);
    std::filesystem::remove(solution_path);
    std::filesystem::remove(summary_path);

    const pde::PipelineResult result = pde::run_pipeline(problem, grid, solver, solver_options);

    const pde::RunSummary summary{
        .git_sha = std::string(pde::git_sha()),
        .compiler = PDE_COMPILER_ID " " __VERSION__,
        .build_type = PDE_BUILD_TYPE,
        .timestamp_utc = utc_timestamp(),
        .problem = options.problem,
        .solver = options.solver,
        .nx = grid.nx,
        .ny = grid.ny,
        .rtol = solver_options.rtol,
        .max_iters = solver_options.max_iters,
        .threads = static_cast<std::size_t>(pde::max_threads()),
        .iterations = result.solve.iterations,
        .converged = result.solve.converged,
        .final_rel_residual = result.solve.final_rel_residual,
        .error_l2 = result.error_l2,
        .error_max = result.error_max,
        .t_setup_s = result.t_setup_s,
        .t_solve_s = result.t_solve_s,
        .t_reconstruct_s = result.t_reconstruct_s,
    };
    // summary.json comes last: once it says "converged": true, solution.npy is complete.
    if (result.solve.converged) {
        pde::write_npy(solution_path, result.u);
    }
    pde::write_summary_json(summary_path, summary);

    std::cout << std::format("{} {}x{} {}: {} after {} iterations, error_l2 = {:.3e}, {:.3g} s\n",
                             summary.problem, summary.nx, summary.ny, summary.solver,
                             summary.converged ? "converged" : "NOT converged", summary.iterations,
                             summary.error_l2, summary.t_solve_s);
    return result.solve.converged ? exit_converged : exit_not_converged;
}

} // namespace

int main(int argc, char** argv) {
    try {
        CLI::App app{"Finite-difference solver for -Δu = f on the unit square"};
        CliOptions options;
        add_options(app, options);
        try {
            app.parse(argc, argv);
        } catch (const CLI::ParseError& error) {
            // Prints the message (or the --help text). CLI11 has its own error codes; ours is 1.
            return app.exit(error) == 0 ? exit_converged : exit_error;
        }
        return solve_and_write(options);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return exit_error;
    }
}
