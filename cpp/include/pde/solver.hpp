//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include "pde/field.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace pde {

struct SolverOptions {
    double rtol = 1e-10; // stop once ‖b − Aw‖₂ ≤ rtol ‖b‖₂
    std::size_t max_iters = 200'000;
    bool record_history = true;
    // CG only: recompute the true residual b − Aw every this many iterations; 0 means never.
    std::size_t residual_refresh = 50;
    // If set, called after every iteration with its number (1, 2, ...) and the current w. The
    // solver overwrites w afterwards, so copy what you want to keep.
    std::function<void(std::size_t iter, const Field2D& w)> on_iteration = nullptr;
};

// Throws std::invalid_argument unless rtol is a positive number.
void check_options(const SolverOptions& opt);

struct SolveResult {
    std::size_t iterations = 0;
    bool converged = false;
    double final_rel_residual = 0.0;      // ‖b − Aw‖₂ / ‖b‖₂; for cg see below
    std::vector<double> residual_history; // rel. residual after each iteration (if recorded)
};

// Every solver below solves A w = b with w = 0 on the boundary, where A = -Δ_h.
// w is the initial guess on entry and the solution on exit. Boundary values of b and of the
// initial guess are ignored. b and w must share a grid. Spans taken from w.data() before the
// call are invalid after it. Not converging is reported in the result, never thrown.
//
// cg takes its residuals, and so final_rel_residual and converged, from the updated r. Close to
// round-off (large grids or a very small rtol), the true ‖b − Aw‖₂ / ‖b‖₂ can be several times
// larger, so it can still be above rtol when converged is true.
//
// The smallest residual that round-off allows grows with the grid: about 4e-10 at 2047 × 2047, so
// the default rtol is out of reach there. cg then stops before max_iters and reports that it did
// not converge, unless residual_refresh is 0, which hides the problem.

SolveResult jacobi(const Field2D& b, Field2D& w, const SolverOptions& opt);

SolveResult cg(const Field2D& b, Field2D& w, const SolverOptions& opt);

// An experiment: the same algorithm as cg, but the threads are started once for the whole solve
// and not once per kernel. Only pde_bench uses it. opt.on_iteration must not throw.
SolveResult cg_fused(const Field2D& b, Field2D& w, const SolverOptions& opt);

enum class SolverKind : std::uint8_t { Jacobi, CG };

// name is "jacobi" or "cg"; anything else throws std::invalid_argument.
[[nodiscard]] SolverKind parse_solver(std::string_view name);

// Runs the chosen solver.
SolveResult solve(SolverKind kind, const Field2D& b, Field2D& w, const SolverOptions& opt);

} // namespace pde
