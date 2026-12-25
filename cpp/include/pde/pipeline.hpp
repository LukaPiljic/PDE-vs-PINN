#pragma once

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"

namespace pde {

struct PipelineResult {
    Field2D u; // the solution, boundary included
    SolveResult solve;
    // Against problem.exact
    double error_l2 = 0.0;
    double error_max = 0.0;
    // Wall-clock times in seconds. t_solve_s includes any time spent in on_iteration.
    double t_setup_s = 0.0;
    double t_solve_s = 0.0;
    double t_reconstruct_s = 0.0;
};

// A complete run, shared by pde_solve and the Python module: lift the boundary values, solve for
// w starting from 0, then put u = w + u_g back together and measure its error.
// Throws std::invalid_argument if opt is invalid. Not converging is reported in the result.
[[nodiscard]] PipelineResult run_pipeline(const Problem& problem, const Grid& grid,
                                          SolverKind solver, const SolverOptions& opt);

} // namespace pde
