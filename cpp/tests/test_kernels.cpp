//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>

using pde::Field2D;
using pde::Grid;

namespace {

constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

bool on_boundary(const Grid& g, std::size_t i, std::size_t j) {
    return i == 0 || i == g.nx + 1 || j == 0 || j == g.ny + 1;
}

// Returns f with every boundary value replaced; the interior is kept.
Field2D with_boundary(Field2D f, double value) {
    const Grid g = f.grid();
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        for (std::size_t i = 0; i < g.nx + 2; ++i) {
            f(i, j) = on_boundary(g, i, j) ? value : f(i, j);
        }
    }
    return f;
}

void expect_values(const Field2D& f, double inside, double edge) {
    const Grid& g = f.grid();
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        for (std::size_t i = 0; i < g.nx + 2; ++i) {
            EXPECT_DOUBLE_EQ(f(i, j), on_boundary(g, i, j) ? edge : inside)
                << "at i=" << i << ", j=" << j;
        }
    }
}

} // namespace

// Σ 2² = 4·7·13 and hx·hy = 1/(8·14), so norm_l2 = 2·sqrt(91/112) = sqrt(13)/2.
TEST(Norms, ConstantField) {
    const Grid g = Grid::make(7, 13);
    const Field2D f(g, 2.0);
    EXPECT_DOUBLE_EQ(pde::norm_l2(f), std::sqrt(13.0) / 2.0);
    EXPECT_DOUBLE_EQ(pde::norm2(f), 2.0 * std::sqrt(91.0));
    EXPECT_DOUBLE_EQ(pde::norm_max(f), 2.0);
    EXPECT_DOUBLE_EQ(pde::norm_max(Field2D(g, -2.0)), 2.0);
}

// RF 2: same interior, but a boundary full of NaN. Equality also proves the norms are finite,
// because NaN never compares equal.
TEST(Norms, IgnoreBoundary) {
    const Grid g = Grid::make(7, 13);
    const Field2D clean(g, 2.0);
    const Field2D dirty = with_boundary(Field2D(g, 2.0), not_a_number);
    EXPECT_EQ(pde::norm2(dirty), pde::norm2(clean));
    EXPECT_EQ(pde::norm_l2(dirty), pde::norm_l2(clean));
    EXPECT_EQ(pde::norm_max(dirty), pde::norm_max(clean));
    // norm_max skips NaN values, so it needs a large boundary to prove the same thing.
    EXPECT_EQ(pde::norm_max(with_boundary(Field2D(g, 2.0), 100.0)), 2.0);
}

// 3 interior points, each contributing 2·3.
TEST(Kernels, DotKnownValue) {
    const Grid g = Grid::make(3, 1);
    EXPECT_DOUBLE_EQ(pde::dot(Field2D(g, 2.0), Field2D(g, 3.0)), 18.0);
}

// RF 2
TEST(Kernels, DotIgnoresBoundary) {
    const Grid g = Grid::make(3, 1);
    const Field2D a = with_boundary(Field2D(g, 2.0), not_a_number);
    const Field2D b = with_boundary(Field2D(g, 3.0), not_a_number);
    EXPECT_DOUBLE_EQ(pde::dot(a, b), 18.0);
}

// 5 + 3·2 = 11 inside; the boundary of y keeps its 7.
TEST(Kernels, AxpyInteriorOnly) {
    const Grid g = Grid::make(7, 13);
    const Field2D x(g, 2.0);
    Field2D y = with_boundary(Field2D(g, 5.0), 7.0);
    pde::axpy(3.0, x, y);
    expect_values(y, 11.0, 7.0);
}

// 2 + 3·5 = 17 inside; the boundary of y keeps its 7.
TEST(Kernels, XpayFormula) {
    const Grid g = Grid::make(7, 13);
    const Field2D x(g, 2.0);
    Field2D y = with_boundary(Field2D(g, 5.0), 7.0);
    pde::xpay(x, 3.0, y);
    expect_values(y, 17.0, 7.0);
}

TEST(Error, ExactSampleIsZero) {
    const Grid g = Grid::make(7, 13);
    const auto fn = [](double x, double y) { return x + (10.0 * y); };
    const Field2D u = pde::sample(g, fn);
    EXPECT_EQ(pde::error_l2(u, fn), 0.0);
    EXPECT_EQ(pde::error_max(u, fn), 0.0);
}

// u is 2 below fn everywhere inside, so the errors are the norms of a field of 2s. A large
// boundary value must not count.
TEST(Error, ConstantOffset) {
    const Grid g = Grid::make(7, 13);
    const auto fn = [](double /*x*/, double /*y*/) { return 3.0; };
    const Field2D u = with_boundary(Field2D(g, 1.0), 100.0);
    EXPECT_DOUBLE_EQ(pde::error_l2(u, fn), std::sqrt(13.0) / 2.0);
    EXPECT_DOUBLE_EQ(pde::error_max(u, fn), 2.0);
}
