#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/lifting.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

// cg_fused must behave like cg. These grids are small, so they run on one thread; test_omp.cpp
// has the comparison with several threads.

using pde::Field2D;
using pde::Grid;
using pde::SolveResult;
using pde::SolverOptions;

namespace {

Field2D poly_rhs(const Grid& g) {
    return pde::lifted_rhs(g, pde::make_problem("poly"));
}

struct System {
    Field2D b;
    Field2D guess; // initial value of w
};

void expect_same_as_cg(const System& system, const SolverOptions& opt) {
    const Field2D& b = system.b;
    Field2D w = system.guess;
    Field2D w_fused = system.guess;
    const SolveResult expected = pde::cg(b, w, opt);
    const SolveResult fused = pde::cg_fused(b, w_fused, opt);
    EXPECT_EQ(fused.converged, expected.converged);
    EXPECT_EQ(fused.iterations, expected.iterations);
    EXPECT_EQ(fused.residual_history.size(), expected.residual_history.size());
    // On one thread, both do the same operations in the same order.
    EXPECT_DOUBLE_EQ(fused.final_rel_residual, expected.final_rel_residual);
    EXPECT_TRUE(std::ranges::equal(w_fused.data(), w.data()));
}

} // namespace

TEST(CgFused, SameAsCg) {
    const Grid g = Grid::make(63, 31);
    const System system{.b = poly_rhs(g), .guess = Field2D(g)};
    expect_same_as_cg(system, {}); // more than 50 iterations, so it includes a refresh
    expect_same_as_cg(system, {.residual_refresh = 0});
    expect_same_as_cg(system, {.residual_refresh = 1});
    expect_same_as_cg(system, {.max_iters = 3});
    expect_same_as_cg(system, {.max_iters = 0});
}

TEST(CgFused, SmallestGridAndZeroRhs) {
    const Grid g = Grid::make(1, 1);
    expect_same_as_cg({.b = poly_rhs(g), .guess = Field2D(g)}, {});
    expect_same_as_cg({.b = Field2D(g), .guess = Field2D(g, 1.0)}, {});
}

TEST(CgFused, IgnoresBoundaryOfInputs) {
    const Grid g = Grid::make(7, 13);
    constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
    System system{.b = Field2D(g, not_a_number), .guess = Field2D(g, not_a_number)};
    const Field2D inner = poly_rhs(g);
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            system.b(i, j) = inner(i, j);
            system.guess(i, j) = 1.0;
        }
    }
    expect_same_as_cg(system, {});
}

TEST(CgFused, HookCalledEveryIteration) {
    const Grid g = Grid::make(15, 15);
    std::vector<std::size_t> calls;
    Field2D w(g);
    const SolveResult result = pde::cg_fused(
        poly_rhs(g), w,
        {.on_iteration = [&](std::size_t iter, const Field2D&) { calls.push_back(iter); }});
    ASSERT_EQ(calls.size(), result.iterations);
    for (std::size_t k = 0; k < calls.size(); ++k) {
        EXPECT_EQ(calls[k], k + 1);
    }
}
