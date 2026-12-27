//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/problems.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

namespace pde {

namespace {

using std::numbers::pi;

// u = sin(πx) sin(πy), so -Δu = 2π² u.
double sine_exact(double x, double y) {
    return std::sin(pi * x) * std::sin(pi * y);
}

double sine_rhs(double x, double y) {
    return 2.0 * pi * pi * sine_exact(x, y);
}

// u = x(1-x) y(1-y), so -Δu = 2 [y(1-y) + x(1-x)].
double poly_exact(double x, double y) {
    return x * (1.0 - x) * y * (1.0 - y);
}

double poly_rhs(double x, double y) {
    return 2.0 * ((y * (1.0 - y)) + (x * (1.0 - x)));
}

// u = poly + sin(2πx) sin(2πy) / 160. The first part makes CG work, because it is not an
// eigenvector of the stencil. The second part gives the stencil an error, and it has a higher
// frequency, which is harder to learn for a PINN.
double mixed_exact(double x, double y) {
    return poly_exact(x, y) + (std::sin(2.0 * pi * x) * std::sin(2.0 * pi * y) / 160.0);
}

double mixed_rhs(double x, double y) {
    return poly_rhs(x, y) + (pi * pi / 20.0 * std::sin(2.0 * pi * x) * std::sin(2.0 * pi * y));
}

} // namespace

Problem make_problem(std::string_view name) {
    if (name == "sine") {
        return {.name = "sine", .exact = sine_exact, .rhs = sine_rhs, .boundary = sine_exact};
    }
    if (name == "poly") {
        return {.name = "poly", .exact = poly_exact, .rhs = poly_rhs, .boundary = poly_exact};
    }
    if (name == "mixed") {
        return {.name = "mixed", .exact = mixed_exact, .rhs = mixed_rhs, .boundary = mixed_exact};
    }
    throw std::invalid_argument("make_problem: unknown problem '" + std::string(name) +
                                "' (expected 'sine', 'poly' or 'mixed')");
}

} // namespace pde
