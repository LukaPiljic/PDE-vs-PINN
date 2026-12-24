//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/operator.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <vector>

using pde::apply_neg_laplacian;
using pde::Field2D;
using pde::Grid;
using pde::sample;

namespace {

void expect_interior_near(const Field2D& f, double expected, double tolerance) {
    const Grid& g = f.grid();
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            EXPECT_NEAR(f(i, j), expected, tolerance) << "at i=" << i << ", j=" << j;
        }
    }
}

// Row by row, i fastest.
std::vector<double> interior_values(const Field2D& f) {
    const Grid& g = f.grid();
    std::vector<double> values;
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            values.push_back(f(i, j));
        }
    }
    return values;
}

std::vector<double> boundary_values(const Field2D& f) {
    const Grid& g = f.grid();
    std::vector<double> values;
    for (std::size_t i = 0; i < g.nx + 2; ++i) {
        values.push_back(f(i, 0));
        values.push_back(f(i, g.ny + 1));
    }
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        values.push_back(f(0, j));
        values.push_back(f(g.nx + 1, j));
    }
    return values;
}

} // namespace

// The 5-point stencil is exact for quadratics, whatever hx and hy are.
// RF 1: 7×13 makes hx != hy, so mixing up the two directions fails.
TEST(Operator, QuadraticGivesConstant) {
    const Grid g = Grid::make(7, 13);
    const Field2D u = sample(g, [](double x, double y) { return (x * x) + (y * y); });
    Field2D out(g);
    apply_neg_laplacian(u, out);
    expect_interior_near(out, -4.0, 1e-12);
}

TEST(Operator, AnisotropicQuadratic) {
    const Grid g = Grid::make(7, 13);
    const Field2D u = sample(g, [](double x, double y) { return (x * x) + (3.0 * y * y); });
    Field2D out(g);
    apply_neg_laplacian(u, out);
    expect_interior_near(out, -8.0, 1e-12);
}

TEST(Operator, LinearGivesZero) {
    const Grid g = Grid::make(7, 13);
    const Field2D u = sample(g, [](double x, double y) { return (2.0 * x) - y + 1.0; });
    Field2D out(g);
    apply_neg_laplacian(u, out);
    expect_interior_near(out, 0.0, 1e-12);
}

// out starts as NaN, so a boundary entry that is not overwritten fails the test.
TEST(Operator, BoundaryOfOutputIsZero) {
    const Grid g = Grid::make(7, 13);
    const Field2D u(g, 1.0);
    Field2D out(g, std::numeric_limits<double>::quiet_NaN());
    apply_neg_laplacian(u, out);
    for (const double value : boundary_values(out)) {
        EXPECT_EQ(value, 0.0);
    }
}

// u is 0 inside and 1 on the boundary. h = 1/4, so each boundary neighbour contributes
// -1/h² = -16: interior corners touch two of them, edges one, the centre none.
TEST(Operator, UsesBoundaryValues) {
    const Grid g = Grid::make(3, 3);
    Field2D u(g, 1.0);
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            u(i, j) = 0.0;
        }
    }
    Field2D out(g);
    apply_neg_laplacian(u, out);

    const std::vector<double> expected{
        -32.0, -16.0, -32.0, //
        -16.0, 0.0,   -16.0, //
        -32.0, -16.0, -32.0, //
    };
    EXPECT_EQ(interior_values(out), expected);
}
