#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/pipeline.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>

using pde::Grid;
using pde::PipelineResult;
using pde::Problem;
using pde::SolverKind;

namespace {

bool rejects_rtol(double rtol) {
    try {
        static_cast<void>(pde::run_pipeline(pde::make_problem("poly"), Grid::make(3, 2),
                                            SolverKind::CG, {.rtol = rtol}));
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

} // namespace

// sine and poly are 0 on the boundary, so only a problem like this one notices a missing u_g.
// The stencil is exact for u = x + 10y.
TEST(Pipeline, AddsBoundaryValuesBack) {
    const auto exact = [](double x, double y) { return x + (10.0 * y); };
    const Problem problem{.name = "linear",
                          .exact = exact,
                          .rhs = [](double /*x*/, double /*y*/) { return 0.0; },
                          .boundary = exact};
    const Grid g = Grid::make(7, 13);
    const PipelineResult result = pde::run_pipeline(problem, g, SolverKind::CG, {.rtol = 1e-12});
    EXPECT_TRUE(result.solve.converged);
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        for (std::size_t i = 0; i < g.nx + 2; ++i) {
            EXPECT_NEAR(result.u(i, j), exact(g.x(i), g.y(j)), 1e-10);
        }
    }
    EXPECT_LT(result.error_l2, 1e-10);
    EXPECT_LT(result.error_max, 1e-10);
}

// RF 1. sine, poly and the problem above cannot notice x and y swapped in f, but f = -6x - 2 can.
// The stencil is exact for u = x³ + y².
TEST(Pipeline, RhsUsesXAndYInOrder) {
    const auto exact = [](double x, double y) { return (x * x * x) + (y * y); };
    const Problem problem{.name = "cubic",
                          .exact = exact,
                          .rhs = [](double x, double /*y*/) { return (-6.0 * x) - 2.0; },
                          .boundary = exact};
    const PipelineResult result =
        pde::run_pipeline(problem, Grid::make(7, 13), SolverKind::CG, {.rtol = 1e-12});
    EXPECT_TRUE(result.solve.converged);
    EXPECT_LT(result.error_l2, 1e-10);
}

TEST(Pipeline, NotConvergedIsReported) {
    const PipelineResult result = pde::run_pipeline(pde::make_problem("poly"), Grid::make(7, 13),
                                                    SolverKind::Jacobi, {.max_iters = 3});
    EXPECT_FALSE(result.solve.converged);
    EXPECT_EQ(result.solve.iterations, 3U);
    EXPECT_GT(result.error_l2, 0.0);
}

TEST(Pipeline, BadRtolThrows) {
    EXPECT_TRUE(rejects_rtol(0.0));
    EXPECT_TRUE(rejects_rtol(-1e-8));
    EXPECT_TRUE(rejects_rtol(std::numeric_limits<double>::quiet_NaN()));
    EXPECT_TRUE(rejects_rtol(std::numeric_limits<double>::infinity()));
    EXPECT_FALSE(rejects_rtol(1e-8));
}
