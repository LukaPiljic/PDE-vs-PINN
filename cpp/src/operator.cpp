//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/operator.hpp"

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/parallel.hpp"

#include <cassert>
#include <cstddef>

namespace pde {

void apply_neg_laplacian(const Field2D& u, Field2D& out) {
    const Grid& g = u.grid();
    assert(&u != &out);
    assert(out.grid().nx == g.nx && out.grid().ny == g.ny);

    const double inv_hx2 = 1.0 / (g.hx * g.hx);
    const double inv_hy2 = 1.0 / (g.hy * g.hy);

    // Threads share only u, which nobody writes. Each one writes its own rows of out, so the
    // result does not depend on the number of threads.
#pragma omp parallel for schedule(static) if (g.interior_size() >= parallel_min_points)
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            const double twice_u = 2.0 * u(i, j);
            out(i, j) = ((twice_u - u(i - 1, j) - u(i + 1, j)) * inv_hx2) +
                        ((twice_u - u(i, j - 1) - u(i, j + 1)) * inv_hy2);
        }
    }

    // Clear the boundary so that dot(out, ...) can never pick up stale values.
    for (std::size_t i = 0; i < g.nx + 2; ++i) {
        out(i, 0) = 0.0;
        out(i, g.ny + 1) = 0.0;
    }
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        out(0, j) = 0.0;
        out(g.nx + 1, j) = 0.0;
    }
}

} // namespace pde
