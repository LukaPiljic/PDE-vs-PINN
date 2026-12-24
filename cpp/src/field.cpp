//
// Created by luka-piljic on 23/12/2026.
//

#include "pde/field.hpp"

#include <cassert>
#include <cstddef>
#include <span>

namespace pde {

Field2D::Field2D(const Grid& grid, double init)
    : grid_(grid), data_((grid.nx + 2) * (grid.ny + 2), init) {}

const Grid& Field2D::grid() const noexcept {
    return grid_;
}

std::size_t Field2D::index(std::size_t i, std::size_t j) const noexcept {
    // Both checks are needed: i = nx + 2 would silently land in the next row.
    assert(i < grid_.nx + 2);
    assert(j < grid_.ny + 2);
    return (j * (grid_.nx + 2)) + i;
}

double& Field2D::operator()(std::size_t i, std::size_t j) {
    return data_[index(i, j)];
}

double Field2D::operator()(std::size_t i, std::size_t j) const {
    return data_[index(i, j)];
}

std::span<double> Field2D::data() noexcept {
    return data_;
}

std::span<const double> Field2D::data() const noexcept {
    return data_;
}

} // namespace pde
