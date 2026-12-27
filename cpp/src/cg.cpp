//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/operator.hpp"
#include "pde/solver.hpp"
#include "stall.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>

namespace pde {

// Per iteration: 1 operator apply, 2 dots, 3 axpy/xpay (plus 1 apply when r is refreshed).
SolveResult cg(const Field2D& b, Field2D& w, const SolverOptions& opt) {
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

    Field2D r(g);
    const auto compute_residual = [&] { // r = b − A w
        apply_neg_laplacian(w, r);
        xpay(b, -1.0, r);
    };
    compute_residual();
    // The search direction starts as r. Copying r directly would touch all of p on one thread.
    Field2D p(g);
    axpy(1.0, r, p);
    Field2D a_p(g);
    double r_dot_r = dot(r, r);
    double rel_residual = std::sqrt(r_dot_r) / norm_b;
    StallCheck stall_check;
    bool stalled = false;

    while (rel_residual > opt.rtol && result.iterations < opt.max_iters && !stalled) {
        apply_neg_laplacian(p, a_p);
        const double alpha = r_dot_r / dot(p, a_p);
        axpy(alpha, p, w);
        ++result.iterations;

        // The cheap update of r slowly drifts away from b − A w through round-off.
        const bool refresh =
            opt.residual_refresh != 0 && result.iterations % opt.residual_refresh == 0;
        if (refresh) {
            compute_residual();
        } else {
            axpy(-alpha, a_p, r);
        }

        const double r_dot_r_new = dot(r, r);
        xpay(r, r_dot_r_new / r_dot_r, p);
        r_dot_r = r_dot_r_new;
        if (refresh) {
            stalled = stall_check.stalled(r_dot_r, w);
        }

        rel_residual = std::sqrt(r_dot_r) / norm_b;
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
