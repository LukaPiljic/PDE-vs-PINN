//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/lifting.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <string_view>

using pde::Field2D;
using pde::Grid;
using pde::Problem;

namespace {

struct Errors {
    double l2;
    double max;
};

// Discretisation errors on an n×n grid. rtol is far below them, so that the solver's own error does
// not disturb the measured order. The problem needs g = 0, so that u = w.
Errors errors(std::string_view problem, std::size_t n) {
    const Grid g = Grid::make(n, n);
    const Problem p = pde::make_problem(problem);
    Field2D w(g);
    EXPECT_TRUE(pde::cg(pde::lifted_rhs(g, p), w, {.rtol = 1e-12}).converged) << "n=" << n;
    return {.l2 = pde::error_l2(w, p.exact), .max = pde::error_max(w, p.exact)};
}

// If the error behaves like C h^p, halving h gives p = log2(e_h / e_{h/2}).
void expect_second_order(const Errors& coarse, const Errors& fine) {
    EXPECT_NEAR(std::log2(coarse.l2 / fine.l2), 2.0, 0.1);
    EXPECT_NEAR(std::log2(coarse.max / fine.max), 2.0, 0.1);
}

void expect_second_order(std::string_view problem) {
    // h = 1/16, 1/32, 1/64
    const Errors e15 = errors(problem, 15);
    const Errors e31 = errors(problem, 31);
    const Errors e63 = errors(problem, 63);
    expect_second_order(e15, e31);
    expect_second_order(e31, e63);
}

} // namespace

TEST(Convergence, SineIsSecondOrder) {
    expect_second_order("sine");
}

TEST(Convergence, MixedIsSecondOrder) {
    expect_second_order("mixed");
}
