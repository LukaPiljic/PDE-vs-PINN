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
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

using pde::Field2D;
using pde::Grid;
using pde::Problem;
using pde::SolveResult;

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
TEST(Jacobi, ZeroRhs) {
    const Grid g = Grid::make(7, 13);
    const Field2D b(g);
    Field2D w(g, 1.0);
    const SolveResult result = pde::jacobi(b, w, {});
    EXPECT_EQ(result.iterations, 0U);
    EXPECT_TRUE(result.converged);
    expect_all_zero(w);
}

// RF 3. With one unknown, A is just the number D = 2/hx² + 2/hy² = 16.
TEST(Jacobi, OneByOne) {
    const Grid g = Grid::make(1, 1);
    const Field2D b(g, 3.0);
    Field2D w(g);
    const SolveResult result = pde::jacobi(b, w, {});
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.iterations, 1U);
    EXPECT_DOUBLE_EQ(w(1, 1), 3.0 / 16.0);
}

TEST(Jacobi, MaxItersReported) {
    const Grid g = Grid::make(15, 15);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    Field2D w(g);
    const SolveResult result = pde::jacobi(b, w, {.max_iters = 3});
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.iterations, 3U);
    EXPECT_EQ(result.residual_history.size(), 3U);
    EXPECT_EQ(result.residual_history.back(), result.final_rel_residual);
}

// RF 2: garbage in the boundary of b or of the initial guess must not reach the solution.
TEST(Jacobi, IgnoresBoundaryOfInputs) {
    const Grid g = Grid::make(7, 13);
    const Problem p = pde::make_problem("poly");
    const Field2D b = with_nan_boundary(pde::lifted_rhs(g, p));
    Field2D w = with_nan_boundary(Field2D(g));
    EXPECT_TRUE(pde::jacobi(b, w, {}).converged);
    EXPECT_EQ(w(0, 0), 0.0);
    EXPECT_LT(pde::error_l2(w, p.exact), 1e-9);
}

// The stencil is exact for poly, so only the solver's own error is left. g = 0, so u = w.
TEST(Jacobi, PolySolvedToRoundoff) {
    const Grid g = Grid::make(7, 13);
    const Problem p = pde::make_problem("poly");
    Field2D w(g);
    const SolveResult result = pde::jacobi(pde::lifted_rhs(g, p), w, {.rtol = 1e-12});
    EXPECT_TRUE(result.converged);
    EXPECT_LT(pde::error_max(w, p.exact), 1e-10);
    EXPECT_LT(pde::error_l2(w, p.exact), 1e-10); // unlike error_max, this one notices NaN
}

// D is a constant multiple of I, so the residual iteration matrix is symmetric with spectral
// radius < 1 and no step can increase the residual. CG does not have this property.
TEST(Jacobi, ResidualNonIncreasing) {
    const Grid g = Grid::make(7, 13);
    Field2D w(g);
    const SolveResult result = pde::jacobi(pde::lifted_rhs(g, pde::make_problem("poly")), w, {});
    ASSERT_GT(result.residual_history.size(), 1U);
    double previous = 1.0; // w = 0 at the start, so the relative residual is 1
    for (const double current : result.residual_history) {
        EXPECT_LE(current, previous);
        previous = current;
    }
}

// Sampled sin(πx) sin(πy) is an eigenvector of A, so every step shrinks the residual by exactly
// cos(πh) and k = ln(rtol) / ln(cos(πh)), about 1200 for h = 1/16.
TEST(Jacobi, IterationEstimate15x15) {
    const Grid g = Grid::make(15, 15);
    const double rtol = 1e-10;
    const double estimate = std::log(rtol) / std::log(std::cos(std::numbers::pi * g.hx));
    Field2D w(g);
    const SolveResult result =
        pde::jacobi(pde::lifted_rhs(g, pde::make_problem("sine")), w, {.rtol = rtol});
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(static_cast<double>(result.iterations), estimate, 0.1 * estimate);
}

// Runs on a non-square grid, records what the hook sees and compares it with the result.
TEST(Jacobi, HookCalledEveryIteration) {
    const Grid g = Grid::make(7, 13);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    std::vector<std::size_t> iterations;
    Field2D last(g);
    Field2D w(g);
    const SolveResult result =
        pde::jacobi(b, w, {.on_iteration = [&](std::size_t iter, const Field2D& current) {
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
TEST(Jacobi, NoHookNoChange) {
    const int threads_before = pde::max_threads();
    pde::set_threads(1);
    const Grid g = Grid::make(7, 13);
    const Field2D b = pde::lifted_rhs(g, pde::make_problem("poly"));
    Field2D w_without(g);
    Field2D w_with(g);
    const SolveResult without = pde::jacobi(b, w_without, {});
    const SolveResult with =
        pde::jacobi(b, w_with, {.on_iteration = [](std::size_t /*iter*/, const Field2D& /*w*/) {}});
    EXPECT_EQ(without.iterations, with.iterations);
    EXPECT_EQ(without.residual_history, with.residual_history);
    EXPECT_TRUE(std::ranges::equal(w_without.data(), w_with.data()));
    pde::set_threads(threads_before);
}
