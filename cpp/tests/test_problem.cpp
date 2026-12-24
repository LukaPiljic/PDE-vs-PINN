//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/problems.hpp"

#include <gtest/gtest.h>

#include <numbers>
#include <stdexcept>

using pde::make_problem;
using pde::Problem;

// u = sin(πx) sin(πy), f = 2π² u.
TEST(Problem, SineValues) {
    const Problem p = make_problem("sine");
    EXPECT_DOUBLE_EQ(p.exact(0.5, 0.5), 1.0);
    EXPECT_DOUBLE_EQ(p.rhs(0.5, 0.5), 2.0 * std::numbers::pi * std::numbers::pi);
    for (const double y : {0.0, 0.25, 0.5, 1.0}) {
        EXPECT_NEAR(p.exact(0.0, y), 0.0, 1e-15) << "at y=" << y;
    }
}

// u = x(1-x) y(1-y), f = 2 [y(1-y) + x(1-x)]; at the centre f = 2 (1/4 + 1/4) = 1.
TEST(Problem, PolyValues) {
    const Problem p = make_problem("poly");
    EXPECT_DOUBLE_EQ(p.exact(0.5, 0.5), 1.0 / 16);
    EXPECT_DOUBLE_EQ(p.rhs(0.5, 0.5), 1.0);
}

TEST(Problem, UnknownNameThrows) {
    EXPECT_THROW(static_cast<void>(make_problem("cosine")), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(make_problem("")), std::invalid_argument);
}
