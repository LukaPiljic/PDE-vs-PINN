//
// Created by luka-piljic on 23/12/2026.
//

#include "pde/grid.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace pde {

Grid Grid::make(std::size_t nx, std::size_t ny) {

    if (nx == 0 || ny == 0) {
        throw std::invalid_argument("Grid::make: nx and ny must be at least 1");
    }

    // The bytes of a field, boundary included, must not overflow.
    constexpr std::size_t max_nodes = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
    if (nx > max_nodes - 2 || ny > max_nodes - 2 || nx + 2 > max_nodes / (ny + 2)) {
        throw std::invalid_argument("Grid::make: too many points");
    }

    return Grid{
        .nx = nx,
        .ny = ny,
        .hx = 1.0 / static_cast<double>(nx + 1),
        .hy = 1.0 / static_cast<double>(ny + 1),

    };
}

double Grid::x(std::size_t i) const noexcept {
    return static_cast<double>(i) * hx;
}

double Grid::y(std::size_t j) const noexcept {
    return static_cast<double>(j) * hy;
}

std::size_t Grid::interior_size() const noexcept {
    return nx * ny;
}

} // namespace pde
