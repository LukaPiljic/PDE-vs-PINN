#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/parallel.hpp"
#include "pde/solver.hpp"
#include "stall.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>

namespace pde {

namespace {

// These loops do the same as the kernels, but they share the work among the threads of a parallel
// region that is already running, instead of starting one each.
//
// nowait: a thread does not wait for the others at the end of the loop. The next loop may then
// only use rows that the same thread has just written. That holds for all loops over the same rows
// with schedule(static), because OpenMP gives each thread the same rows every time. It does not
// hold for the stencil, which also reads the rows of the neighbouring threads.

// out = A u inside. u must be complete before the call.
void apply_nowait(const Field2D& u, Field2D& out) {
    const Grid& g = u.grid();
    const double inv_hx2 = 1.0 / (g.hx * g.hx);
    const double inv_hy2 = 1.0 / (g.hy * g.hy);
#pragma omp for schedule(static) nowait
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            const double twice_u = 2.0 * u(i, j);
            out(i, j) = ((twice_u - u(i - 1, j) - u(i + 1, j)) * inv_hx2) +
                        ((twice_u - u(i, j - 1) - u(i, j + 1)) * inv_hy2);
        }
    }
}

// y += alpha x
void axpy_nowait(double alpha, const Field2D& x, Field2D& y) {
    const Grid& g = y.grid();
#pragma omp for schedule(static) nowait
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            y(i, j) += alpha * x(i, j);
        }
    }
}

// y = x + beta y
void xpay_nowait(const Field2D& x, double beta, Field2D& y) {
    const Grid& g = y.grid();
#pragma omp for schedule(static) nowait
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            y(i, j) = x(i, j) + (beta * y(i, j));
        }
    }
}

// sum += Σ a·b. sum is shared by all threads and complete when the function returns.
// Clang does not allow reduction(+ : sum) here, because sum is a reference.
void add_dot(const Field2D& a, const Field2D& b, double& sum) {
    const Grid& g = a.grid();
    double part = 0.0; // of this thread
#pragma omp for schedule(static) nowait
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            part += a(i, j) * b(i, j);
        }
    }
#pragma omp atomic
    sum += part;
#pragma omp barrier
}

} // namespace

SolveResult cg_fused(const Field2D& b, Field2D& w, const SolverOptions& opt) {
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
    Field2D p(g); // search direction
    Field2D a_p(g);

    // Shared by all threads. Only changed by one thread (omp single) or by add_dot.
    double r_dot_r = 0.0;
    double r_dot_r_new = 0.0;
    double p_dot_a_p = 0.0;
    double alpha = 0.0;
    double beta = 0.0;
    double rel_residual = 0.0;
    StallCheck stall_check;
    bool stalled = false;
    bool refresh = false; // compute r = b − A w in this iteration, instead of updating it
    bool running = true;

    // Every omp single ends with a barrier. After it, all threads see the new values, so they all
    // take the same branches.
#pragma omp parallel if (g.interior_size() >= parallel_min_points)
    {
        apply_nowait(w, r);
        xpay_nowait(b, -1.0, r); // r = b − A w
        xpay_nowait(r, 0.0, p);  // p = r
        add_dot(r, r, r_dot_r);
#pragma omp single
        {
            rel_residual = std::sqrt(r_dot_r) / norm_b;
            running = rel_residual > opt.rtol && opt.max_iters > 0;
        }

        while (running) {
            apply_nowait(p, a_p);
            add_dot(p, a_p, p_dot_a_p);
#pragma omp single
            {
                alpha = r_dot_r / p_dot_a_p;
                p_dot_a_p = 0.0;
                ++result.iterations;
                refresh =
                    opt.residual_refresh != 0 && result.iterations % opt.residual_refresh == 0;
            }

            axpy_nowait(alpha, p, w);
            if (refresh) {
#pragma omp barrier // the stencil needs all of w
                apply_nowait(w, r);
                xpay_nowait(b, -1.0, r);
            } else {
                axpy_nowait(-alpha, a_p, r);
            }
            add_dot(r, r, r_dot_r_new);
#pragma omp single
            {
                beta = r_dot_r_new / r_dot_r;
                r_dot_r = r_dot_r_new;
                r_dot_r_new = 0.0;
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
                running = rel_residual > opt.rtol && result.iterations < opt.max_iters && !stalled;
            }

            xpay_nowait(r, beta, p);
#pragma omp barrier // the stencil needs all of p
        }
    }

    result.final_rel_residual = rel_residual;
    result.converged = rel_residual <= opt.rtol; // false for NaN
    return result;
}

} // namespace pde
