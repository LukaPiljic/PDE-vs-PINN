//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/lifting.hpp"
#include "pde/operator.hpp"
#include "pde/problems.hpp"

#include <gtest/gtest.h>

#include <cstddef>

using pde::Field2D;
using pde::Grid;
using pde::Problem;

namespace {

// u = x² + y², f = -4. Unlike sine and poly, g is not 0 here, so lifting has work to do.
Problem quadratic_problem() {
    const auto u = [](double x, double y) { return (x * x) + (y * y); };
    const auto f = [](double /*x*/, double /*y*/) { return -4.0; };
    return {.name = "quadratic", .exact = u, .rhs = f, .boundary = u};
}

bool on_boundary(const Grid& g, std::size_t i, std::size_t j) {
    return i == 0 || i == g.nx + 1 || j == 0 || j == g.ny + 1;
}

// Compares every node, boundary included.
void expect_fields_near(const Field2D& actual, const Field2D& expected, double tolerance) {
    const Grid& g = expected.grid();
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        for (std::size_t i = 0; i < g.nx + 2; ++i) {
            EXPECT_NEAR(actual(i, j), expected(i, j), tolerance) << "at i=" << i << ", j=" << j;
        }
    }
}

} // namespace

// Checks the boundary too: a lift that is 0 everywhere must not pass.
TEST(Lifting, BoundaryLiftIsZeroInside) {
    const Grid g = Grid::make(7, 13);
    const Problem p = quadratic_problem();
    const Field2D u_g = pde::boundary_lift(g, p);
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        for (std::size_t i = 0; i < g.nx + 2; ++i) {
            const double expected = on_boundary(g, i, j) ? p.boundary(g.x(i), g.y(j)) : 0.0;
            EXPECT_EQ(u_g(i, j), expected) << "at i=" << i << ", j=" << j;
        }
    }
}

// With g = 0 there is nothing to subtract: b is f inside and 0 on the boundary. Only near,
// not equal, because sin(π) is about 1e-16 in floating point.
TEST(Lifting, ZeroBoundaryMeansRhsIsF) {
    const Grid g = Grid::make(7, 13);
    const Problem p = pde::make_problem("sine");
    Field2D expected(g);
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            expected(i, j) = p.rhs(g.x(i), g.y(j));
        }
    }
    expect_fields_near(pde::lifted_rhs(g, p), expected, 1e-12);
}

// The stencil is exact for quadratics, so the sampled exact u solves the discrete system:
// w = u - u_g must satisfy A w = b.
TEST(Lifting, ConsistentWithExactSolve) {
    const Grid g = Grid::make(7, 13);
    const Problem p = quadratic_problem();
    const Field2D u_g = pde::boundary_lift(g, p);
    Field2D w = pde::sample(g, p.exact);
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        for (std::size_t i = 0; i < g.nx + 2; ++i) {
            w(i, j) -= u_g(i, j);
        }
    }
    Field2D a_w(g);
    pde::apply_neg_laplacian(w, a_w);
    expect_fields_near(a_w, pde::lifted_rhs(g, p), 1e-12);
}
