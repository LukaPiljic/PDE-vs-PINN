//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/lifting.hpp"
#include "pde/parallel.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

using pde::Field2D;
using pde::Grid;
using pde::Problem;
using pde::SolveResult;
using pde::SolverKind;
using pde::SolverOptions;

namespace {

// Every value of f, boundary included.
void expect_all_zero(const Field2D& f) {
    for (const double value : f.data()) {
        EXPECT_EQ(value, 0.0);
    }
}

// f plus a boundary full of NaN; the interior is kept.
Field2D with_nan_boundary(const Field2D& f) {
    const Grid& g = f.grid();
    Field2D out(g, std::numeric_limits<double>::quiet_NaN());
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            out(i, j) = f(i, j);
        }
    }
    return out;
}

} // namespace

// RF 3. The non-zero initial guess must be replaced by the solution w = 0.
TEST(CG, ZeroRhs) {
    const Grid g = Grid::make(7, 13);
    const Field2D b(g);
    Field2D w(g, 1.0);
    const SolveResult result = pde::cg(b, w, {});
    EXPECT_EQ(result.iterations, 0U);
    EXPECT_TRUE(result.converged);
    expect_all_zero(w);
}

// RF 3. With one unknown, A is just the number D = 2/hx² + 2/hy² = 16.
TEST(CG, OneByOne) {
    const Grid g = Grid::make(1, 1);
    const Field2D b(g, 3.0);
    Field2D w(g);
    const SolveResult result = pde::cg(b, w, {});
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.iterations, 1U);
    EXPECT_DOUBLE_EQ(w(1, 1), 3.0 / 16.0);
}

TEST(CG, MaxItersReported) {
    const Grid g = Grid::make(15, 15);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    Field2D w(g);
    const SolveResult result = pde::cg(b, w, {.max_iters = 3});
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.iterations, 3U);
    EXPECT_EQ(result.residual_history.size(), 3U);
    EXPECT_EQ(result.residual_history.back(), result.final_rel_residual);
}

// RF 2: garbage in the boundary of b or of the initial guess must not reach the solution.
TEST(CG, IgnoresBoundaryOfInputs) {
    const Grid g = Grid::make(7, 13);
    const Problem p = pde::make_problem("poly");
    const Field2D b = with_nan_boundary(pde::lifted_rhs(g, p));
    Field2D w = with_nan_boundary(Field2D(g));
    EXPECT_TRUE(pde::cg(b, w, {}).converged);
    EXPECT_EQ(w(0, 0), 0.0);
    EXPECT_LT(pde::error_l2(w, p.exact), 1e-9);
}

// The stencil is exact for poly, so only the solver's own error is left. g = 0, so u = w.
TEST(CG, PolySolvedToRoundoff) {
    const Grid g = Grid::make(7, 13);
    const Problem p = pde::make_problem("poly");
    Field2D w(g);
    const SolveResult result = pde::cg(pde::lifted_rhs(g, p), w, {.rtol = 1e-12});
    EXPECT_TRUE(result.converged);
    EXPECT_LT(pde::error_max(w, p.exact), 1e-10);
    EXPECT_LT(pde::error_l2(w, p.exact), 1e-10); // unlike error_max, this one notices NaN
}

// 3 unknowns, so at most 3 distinct eigenvalues and at most 3 steps. b is not symmetric, so it
// contains all 3 eigenvectors.
TEST(CG, FiniteTermination) {
    const Grid g = Grid::make(3, 1);
    Field2D b(g);
    b(1, 1) = 1.0;
    b(2, 1) = 2.0;
    b(3, 1) = 5.0;
    Field2D w(g);
    const SolveResult result = pde::cg(b, w, {});
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.iterations, 3U);
}

// Sampled sine is an eigenvector of A, so its Krylov space is one-dimensional.
TEST(CG, SineInOneIteration) {
    const Grid g = Grid::make(15, 15);
    Field2D w(g);
    const SolveResult result = pde::cg(pde::lifted_rhs(g, pde::make_problem("sine")), w, {});
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(result.iterations, 1U);
}

// The reason for this problem: like most problems, and unlike sine, it makes CG work.
TEST(CG, MixedNeedsManyIterations) {
    const Grid g = Grid::make(15, 15);
    Field2D w(g);
    const SolveResult result = pde::cg(pde::lifted_rhs(g, pde::make_problem("mixed")), w, {});
    EXPECT_TRUE(result.converged);
    EXPECT_GT(result.iterations, 20U);
}

// Uses poly because its right-hand side is not an eigenvector.
TEST(CG, FarFewerIterations) {
    const Grid g = Grid::make(31, 31);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    Field2D w_jacobi(g);
    Field2D w_cg(g);
    const SolveResult by_jacobi = pde::jacobi(b, w_jacobi, {.rtol = 1e-8});
    const SolveResult by_cg = pde::cg(b, w_cg, {.rtol = 1e-8});
    EXPECT_TRUE(by_jacobi.converged);
    EXPECT_TRUE(by_cg.converged);
    EXPECT_GE(by_jacobi.iterations, 10 * by_cg.iterations);
}

TEST(CG, AgreesWithJacobiOnSine) {
    const Grid g = Grid::make(15, 15);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("sine"));
    Field2D w_jacobi(g);
    Field2D w_cg(g);
    EXPECT_TRUE(pde::jacobi(b, w_jacobi, {.rtol = 1e-12}).converged);
    EXPECT_TRUE(pde::cg(b, w_cg, {.rtol = 1e-12}).converged);
    pde::axpy(-1.0, w_cg, w_jacobi); // now the difference
    EXPECT_LT(pde::norm_max(w_jacobi), 1e-9);
}

// Refreshing never, always or sometimes must lead to the same solution. Most other tests finish
// before the default refresh at iteration 50.
TEST(CG, ResidualRefreshKeepsSolution) {
    const Grid g = Grid::make(7, 13);
    const Problem p = pde::make_problem("poly");
    const Field2D b = pde::lifted_rhs(g, p);
    for (const std::size_t refresh : {0U, 1U, 3U}) {
        Field2D w(g);
        const SolveResult result = pde::cg(b, w, {.rtol = 1e-12, .residual_refresh = refresh});
        EXPECT_TRUE(result.converged) << "refresh=" << refresh;
        EXPECT_LT(pde::error_l2(w, p.exact), 1e-10) << "refresh=" << refresh;
    }
}

// Runs on a non-square grid, records what the hook sees and compares it with the result.
TEST(CG, HookCalledEveryIteration) {
    const Grid g = Grid::make(7, 13);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    std::vector<std::size_t> iterations;
    Field2D last(g);
    Field2D w(g);
    const SolveResult result =
        pde::cg(b, w, {.on_iteration = [&](std::size_t iter, const Field2D& current) {
                    iterations.push_back(iter);
                    last = current;
                }});
    ASSERT_GT(result.iterations, 1U);
    ASSERT_EQ(iterations.size(), result.iterations);
    for (std::size_t k = 0; k < iterations.size(); ++k) {
        EXPECT_EQ(iterations[k], k + 1);
    }
    EXPECT_TRUE(std::ranges::equal(last.data(), w.data()));
}

// One thread, because a parallel dot can round differently in each run.
TEST(CG, NoHookNoChange) {
    const int threads_before = pde::max_threads();
    pde::set_threads(1);
    const Grid g = Grid::make(7, 13);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    Field2D w_without(g);
    Field2D w_with(g);
    const SolveResult without = pde::cg(b, w_without, {});
    const SolveResult with =
        pde::cg(b, w_with, {.on_iteration = [](std::size_t /*iter*/, const Field2D& /*w*/) {}});
    EXPECT_EQ(without.iterations, with.iterations);
    EXPECT_EQ(without.residual_history, with.residual_history);
    EXPECT_TRUE(std::ranges::equal(w_without.data(), w_with.data()));
    pde::set_threads(threads_before);
}

TEST(Solve, ParseNames) {
    EXPECT_EQ(pde::parse_solver("jacobi"), SolverKind::Jacobi);
    EXPECT_EQ(pde::parse_solver("cg"), SolverKind::CG);
}

TEST(Solve, UnknownNameThrows) {
    EXPECT_THROW(static_cast<void>(pde::parse_solver("gauss")), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(pde::parse_solver("")), std::invalid_argument);
}

// On sine, CG needs 1 iteration and Jacobi hundreds, so the count shows which one ran.
TEST(Solve, RunsTheChosenSolver) {
    const Grid g = Grid::make(15, 15);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("sine"));
    Field2D w_cg(g);
    EXPECT_EQ(pde::solve(SolverKind::CG, b, w_cg, {}).iterations, 1U);
    Field2D w_jacobi(g);
    EXPECT_GT(pde::solve(SolverKind::Jacobi, b, w_jacobi, {}).iterations, 100U);
}

// "No limit" must work with the history switched on, which is the default.
TEST(AllSolvers, HugeMaxIters) {
    const Grid g = Grid::make(7, 13);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    const SolverOptions no_limit{.max_iters = std::numeric_limits<std::size_t>::max()};
    for (auto* const solver : {pde::jacobi, pde::cg, pde::cg_fused}) {
        Field2D w(g);
        EXPECT_TRUE(solver(b, w, no_limit).converged);
    }
}

// The norm of b is then NaN or infinite. That must not count as converged.
TEST(AllSolvers, NonFiniteRhsDoesNotConverge) {
    const Grid g = Grid::make(7, 13);
    for (const double bad :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        Field2D b(g, 1.0);
        b(3, 5) = bad;
        for (auto* const solver : {pde::jacobi, pde::cg, pde::cg_fused}) {
            Field2D w(g);
            EXPECT_FALSE(solver(b, w, {.max_iters = 10}).converged);
        }
    }
}

// Round-off keeps the true residual above this rtol. Without a check, CG would use all iterations.
TEST(AllSolvers, CgStopsWhenRtolIsOutOfReach) {
    const Grid g = Grid::make(127, 127);
    const Problem p = pde::make_problem("poly");
    const Field2D b = pde::lifted_rhs(g, p);
    for (auto* const solver : {pde::cg, pde::cg_fused}) {
        Field2D w(g);
        const SolveResult result = solver(b, w, {.rtol = 1e-15, .max_iters = 10'000});
        EXPECT_FALSE(result.converged);
        EXPECT_LT(result.iterations, 5'000);
        EXPECT_LT(pde::error_max(w, p.exact), 1e-13); // as good as it gets
    }
}

// The residual of CG first grows, here for more than 20 iterations. That is not a stall, even if
// every iteration refreshes the residual.
TEST(AllSolvers, CgKeepsGoingWhileTheResidualGrows) {
    const Grid g = Grid::make(127, 127);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    for (auto* const solver : {pde::cg, pde::cg_fused}) {
        Field2D w(g);
        const SolveResult result = solver(b, w, {.residual_refresh = 1});
        ASSERT_GT(result.iterations, 30U);
        for (std::size_t k = 0; k < 30; ++k) {
            EXPECT_GT(result.residual_history[k], 1.0); // where it started
        }
        EXPECT_TRUE(result.converged);
    }
}

// Starting from the solution, there is nothing left to do.
TEST(AllSolvers, UseTheInitialGuess) {
    const Grid g = Grid::make(7, 13);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    for (auto* const solver : {pde::jacobi, pde::cg, pde::cg_fused}) {
        Field2D w(g);
        ASSERT_TRUE(solver(b, w, {.rtol = 1e-12}).converged);
        const Field2D solution = w;
        const SolveResult again = solver(b, w, {.rtol = 1e-10});
        EXPECT_TRUE(again.converged);
        EXPECT_EQ(again.iterations, 0U);
        EXPECT_TRUE(std::ranges::equal(w.data(), solution.data()));
    }
}
