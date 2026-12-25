#include "pde/pipeline.hpp"

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/lifting.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"

#include <chrono>
#include <utility>

namespace pde {

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::duration duration) {
    return std::chrono::duration<double>(duration).count();
}

} // namespace

PipelineResult run_pipeline(const Problem& problem, const Grid& grid, SolverKind solver,
                            const SolverOptions& opt) {
    check_options(opt);

    const auto start = Clock::now();
    Field2D u = boundary_lift(grid, problem); // u_g for now
    const Field2D b = lifted_rhs(grid, problem);
    Field2D w(grid);

    const auto setup_done = Clock::now();
    SolveResult result = solve(solver, b, w, opt);

    const auto solve_done = Clock::now();
    axpy(1.0, w, u); // u = w + u_g
    const auto reconstruct_done = Clock::now();

    const double l2 = error_l2(u, problem.exact);
    const double max = error_max(u, problem.exact);
    return {
        .u = std::move(u),
        .solve = std::move(result),
        .error_l2 = l2,
        .error_max = max,
        .t_setup_s = seconds(setup_done - start),
        .t_solve_s = seconds(solve_done - setup_done),
        .t_reconstruct_s = seconds(reconstruct_done - solve_done),
    };
}

} // namespace pde
