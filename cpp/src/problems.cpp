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

} // namespace

Problem make_problem(std::string_view name) {
    if (name == "sine") {
        return {.name = "sine", .exact = sine_exact, .rhs = sine_rhs, .boundary = sine_exact};
    }
    if (name == "poly") {
        return {.name = "poly", .exact = poly_exact, .rhs = poly_rhs, .boundary = poly_exact};
    }
    throw std::invalid_argument("make_problem: unknown problem '" + std::string(name) +
                                "' (expected 'sine' or 'poly')");
}

} // namespace pde
