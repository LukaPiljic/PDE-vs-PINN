//
// Created by luka-piljic on 24/12/2026.
//

// pde_solve: solves -Δu = f on the unit square and writes summary.json and solution.npy.
//
// Exit codes: 0 converged, 2 not converged (summary.json only), 1 bad input or other error.

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/lifting.hpp"
#include "pde/npy.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"
#include "pde/summary.hpp"
#include "pde/version.hpp"

#include <CLI/CLI.hpp>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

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

double seconds(Clock::duration duration) {
    return std::chrono::duration<double>(duration).count();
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
    if (!std::isfinite(solver_options.rtol) || solver_options.rtol <= 0.0) {
        throw std::invalid_argument("--rtol must be a positive number");
    }

    // Remove the results of an earlier run: if this one fails, they must not look like its output.
    const std::filesystem::path solution_path = options.out_dir / "solution.npy";
    const std::filesystem::path summary_path = options.out_dir / "summary.json";
    std::filesystem::create_directories(options.out_dir);
    std::filesystem::remove(solution_path);
    std::filesystem::remove(summary_path);

    const auto start = Clock::now();
    const pde::Field2D u_g = pde::boundary_lift(grid, problem);
    const pde::Field2D b = pde::lifted_rhs(grid, problem);
    pde::Field2D w(grid);

    const auto setup_done = Clock::now();
    const pde::SolveResult result = pde::solve(solver, b, w, solver_options);

    const auto solve_done = Clock::now();
    pde::Field2D u = u_g;
    pde::axpy(1.0, w, u); // u = w + u_g
    const auto reconstruct_done = Clock::now();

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
        .threads = 1,
        .iterations = result.iterations,
        .converged = result.converged,
        .final_rel_residual = result.final_rel_residual,
        .error_l2 = pde::error_l2(u, problem.exact),
        .error_max = pde::error_max(u, problem.exact),
        .t_setup_s = seconds(setup_done - start),
        .t_solve_s = seconds(solve_done - setup_done),
        .t_reconstruct_s = seconds(reconstruct_done - solve_done),
    };
    // summary.json comes last: once it says "converged": true, solution.npy is complete.
    if (result.converged) {
        pde::write_npy(solution_path, u);
    }
    pde::write_summary_json(summary_path, summary);

    std::cout << std::format("{} {}x{} {}: {} after {} iterations, error_l2 = {:.3e}, {:.3g} s\n",
                             summary.problem, summary.nx, summary.ny, summary.solver,
                             summary.converged ? "converged" : "NOT converged", summary.iterations,
                             summary.error_l2, summary.t_solve_s);
    return result.converged ? exit_converged : exit_not_converged;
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
