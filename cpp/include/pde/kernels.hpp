//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include "pde/field.hpp"
#include "pde/grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace pde {

// Every kernel reads and writes interior points only. Fields passed together must share a grid.

[[nodiscard]] double dot(const Field2D& a, const Field2D& b); // unweighted Σ a·b

[[nodiscard]] double norm2(const Field2D& a); // sqrt(dot(a,a)), unweighted

[[nodiscard]] double norm_l2(const Field2D& a); // sqrt(hx·hy·Σ a²)

// max |a|. Skips NaN values, unlike the other norms, so it cannot be used to detect them.
[[nodiscard]] double norm_max(const Field2D& a);

void axpy(double alpha, const Field2D& x, Field2D& y); // y += α x

void xpay(const Field2D& x, double beta, Field2D& y); // y = x + β y  (CG's p-update)

// ‖u − exact‖_{L2,h}
// exact is called many times, so it is deliberately not std::forward-ed.
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
template <class F> [[nodiscard]] double error_l2(const Field2D& u, F&& exact) {
    const Grid& g = u.grid();
    double sum = 0.0;
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            const double error = u(i, j) - exact(g.x(i), g.y(j));
            sum += error * error;
        }
    }
    return std::sqrt(g.hx * g.hy * sum);
}

// max |u − exact|. Skips NaN values, like norm_max.
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
template <class F> [[nodiscard]] double error_max(const Field2D& u, F&& exact) {
    const Grid& g = u.grid();
    double largest = 0.0;
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            largest = std::max(largest, std::abs(u(i, j) - exact(g.x(i), g.y(j))));
        }
    }
    return largest;
}

} // namespace pde
