//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/parallel.hpp"
#include "pde/solver.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>

namespace pde {

namespace {

// Writes next = w + D⁻¹ r and returns ‖r‖₂, with r = b − A w and D = 2/hx² + 2/hy².
// The norm belongs to w, not to next. Like dot, it can differ in the last digits between thread
// counts; next cannot, because each of its values depends only on w and b.
double sweep(const Field2D& w, Field2D& next, const Field2D& b) {
    const Grid& g = b.grid();
    const double inv_hx2 = 1.0 / (g.hx * g.hx);
    const double inv_hy2 = 1.0 / (g.hy * g.hy);
    const double inv_d = 1.0 / (2.0 * (inv_hx2 + inv_hy2));
    double sum = 0.0;
#pragma omp parallel for schedule(static) if (g.interior_size() >= parallel_min_points)            \
    reduction(+ : sum)
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            const double twice_w = 2.0 * w(i, j);
            const double a_w = ((twice_w - w(i - 1, j) - w(i + 1, j)) * inv_hx2) +
                               ((twice_w - w(i, j - 1) - w(i, j + 1)) * inv_hy2);
            const double r = b(i, j) - a_w;
            next(i, j) = w(i, j) + (inv_d * r);
            sum += r * r;
        }
    }
    return std::sqrt(sum);
}

} // namespace

SolveResult jacobi(const Field2D& b, Field2D& w, const SolverOptions& opt) {
    const Grid& g = b.grid();
    assert(w.grid().nx == g.nx && w.grid().ny == g.ny);

    SolveResult result;
    const double norm_b = norm2(b);
    if (norm_b == 0.0) {
        w = Field2D(g);
        result.converged = true;
        return result;
    }
    if (opt.record_history) {
        // max_iters can be huge, for "no limit".
        result.residual_history.reserve(std::min<std::size_t>(opt.max_iters, 200'000));
    }

    // Keep only the interior of the initial guess, so that w is 0 on the boundary.
    Field2D guess(g);
    axpy(1.0, w, guess);
    w = std::move(guess);

    // Each sweep measures the residual of w and prepares the next iterate at the same time.
    Field2D next(g);
    double rel_residual = sweep(w, next, b) / norm_b;
    while (rel_residual > opt.rtol && result.iterations < opt.max_iters) {
        std::swap(w, next);
        ++result.iterations;
        rel_residual = sweep(w, next, b) / norm_b;
        if (opt.record_history) {
            result.residual_history.push_back(rel_residual);
        }
        if (opt.on_iteration) {
            opt.on_iteration(result.iterations, w);
        }
    }

    result.final_rel_residual = rel_residual;
    result.converged = rel_residual <= opt.rtol; // false for NaN
    return result;
}

} // namespace pde
