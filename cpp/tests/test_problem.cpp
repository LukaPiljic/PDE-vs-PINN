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

// u = x(1-x) y(1-y) + sin(2πx) sin(2πy) / 160, where both sines are 1 at (1/4, 1/4). There,
// x(1-x) = 3/16, so u = (3/16)² + 1/160 = 0.04140625 and f = 2 (3/16 + 3/16) + π²/20 = 3/4 + π²/20.
TEST(Problem, MixedValues) {
    const Problem p = make_problem("mixed");
    EXPECT_DOUBLE_EQ(p.exact(0.25, 0.25), 0.04140625);
    EXPECT_DOUBLE_EQ(p.rhs(0.25, 0.25), 0.75 + (std::numbers::pi * std::numbers::pi / 20.0));
    for (const double y : {0.0, 0.25, 0.5, 1.0}) {
        EXPECT_NEAR(p.exact(1.0, y), 0.0, 1e-15) << "at y=" << y;
    }
}

TEST(Problem, UnknownNameThrows) {
    EXPECT_THROW(static_cast<void>(make_problem("cosine")), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(make_problem("")), std::invalid_argument);
}
