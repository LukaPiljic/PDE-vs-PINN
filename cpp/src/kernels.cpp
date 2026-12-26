//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/kernels.hpp"

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/parallel.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>

namespace pde {

// Only the outer loop is parallel: each thread gets one block of whole rows, and the inner loop
// still runs over adjacent values. dot can differ in the last digits between thread counts, and
// even between runs, because the threads' partial sums are rounded and added in no fixed order.

double dot(const Field2D& a, const Field2D& b) {
    const Grid& g = a.grid();
    assert(b.grid().nx == g.nx && b.grid().ny == g.ny);
    double sum = 0.0;
#pragma omp parallel for schedule(static) if (g.interior_size() >= parallel_min_points)            \
    reduction(+ : sum)
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            sum += a(i, j) * b(i, j);
        }
    }
    return sum;
}

double norm2(const Field2D& a) {
    return std::sqrt(dot(a, a));
}

double norm_l2(const Field2D& a) {
    return std::sqrt(a.grid().hx * a.grid().hy * dot(a, a));
}

double norm_max(const Field2D& a) {
    const Grid& g = a.grid();
    double largest = 0.0;
#pragma omp parallel for schedule(static) if (g.interior_size() >= parallel_min_points)            \
    reduction(max : largest)
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            largest = std::max(largest, std::abs(a(i, j)));
        }
    }
    return largest;
}

void axpy(double alpha, const Field2D& x, Field2D& y) {
    const Grid& g = y.grid();
    assert(x.grid().nx == g.nx && x.grid().ny == g.ny);
#pragma omp parallel for schedule(static) if (g.interior_size() >= parallel_min_points)
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            y(i, j) += alpha * x(i, j);
        }
    }
}

void xpay(const Field2D& x, double beta, Field2D& y) {
    const Grid& g = y.grid();
    assert(x.grid().nx == g.nx && x.grid().ny == g.ny);
#pragma omp parallel for schedule(static) if (g.interior_size() >= parallel_min_points)
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            y(i, j) = x(i, j) + (beta * y(i, j));
        }
    }
}

} // namespace pde
