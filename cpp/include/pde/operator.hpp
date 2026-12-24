//
// Created by luka-piljic on 24/12/2026.
//

#pragma once

#include "pde/field.hpp"

namespace pde {

// 5-point stencil for -Δu:
//   out(i,j) = (2u - u_W - u_E) / hx² + (2u - u_S - u_N) / hy²   at interior (i,j)
//   out      = 0                                                 on the boundary
// Reads u's boundary values. Precondition: u and out are distinct and share the same grid.
void apply_neg_laplacian(const Field2D& u, Field2D& out);

} // namespace pde
