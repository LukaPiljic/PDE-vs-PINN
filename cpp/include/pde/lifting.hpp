//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/problems.hpp"

namespace pde {

// Lifting splits u = w + u_g, so that the unknown w is 0 on the boundary and solves
// A w = b in the interior, where A = -Δ_h and b = f - A u_g.

// u_g: the boundary data g on the boundary, 0 inside.
[[nodiscard]] Field2D boundary_lift(const Grid& g, const Problem& p);

// b: f - A u_g inside, 0 on the boundary.
[[nodiscard]] Field2D lifted_rhs(const Grid& g, const Problem& p);

} // namespace pde
