//
// Created by luka-piljic on 24/12/2026.
//

#include "pde/lifting.hpp"

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/operator.hpp"
#include "pde/problems.hpp"

#include <cstddef>

namespace pde {

Field2D boundary_lift(const Grid& g, const Problem& p) {
    Field2D u_g(g);
    for (std::size_t i = 0; i < g.nx + 2; ++i) {
        u_g(i, 0) = p.boundary(g.x(i), g.y(0));
        u_g(i, g.ny + 1) = p.boundary(g.x(i), g.y(g.ny + 1));
    }
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        u_g(0, j) = p.boundary(g.x(0), g.y(j));
        u_g(g.nx + 1, j) = p.boundary(g.x(g.nx + 1), g.y(j));
    }
    return u_g;
}

Field2D lifted_rhs(const Grid& g, const Problem& p) {
    // Apply A to u_g, then subtract the result from f. The operator leaves b's boundary at 0.
    Field2D b(g);
    apply_neg_laplacian(boundary_lift(g, p), b);
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            b(i, j) = p.rhs(g.x(i), g.y(j)) - b(i, j);
        }
    }
    return b;
}

} // namespace pde
