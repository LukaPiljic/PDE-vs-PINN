//
// Created by luka-piljic on 23/12/2026.
//

#include "pde/field.hpp"

#include <cstddef>
#include <span>

namespace pde {

Field2D::Field2D(const Grid& grid, double init)
    : grid_(grid), data_((grid.nx + 2) * (grid.ny + 2), init) {}

const Grid& Field2D::grid() const noexcept {
    return grid_;
}

std::span<double> Field2D::data() noexcept {
    return data_;
}

std::span<const double> Field2D::data() const noexcept {
    return data_;
}

} // namespace pde
