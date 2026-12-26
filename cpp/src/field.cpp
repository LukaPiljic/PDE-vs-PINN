//
// Created by luka-piljic on 23/12/2026.
//

#include "pde/field.hpp"

#include "pde/grid.hpp"
#include "pde/parallel.hpp"

#include <algorithm>
#include <cstddef>
#include <span>

namespace pde {

Field2D::Field2D(const Grid& grid, double init)
    : grid_(grid), data_((grid.nx + 2) * (grid.ny + 2)) {
    const std::size_t width = grid.nx + 2;
    const std::span<double> values = data_;
    const auto fill_row = [=](std::size_t j) {
        std::ranges::fill(values.subspan(j * width, width), init);
    };
    // The same loop as in the kernels, so each thread first touches the rows it works on later.
#pragma omp parallel for schedule(static) if (grid.interior_size() >= parallel_min_points)
    for (std::size_t j = 1; j <= grid.ny; ++j) {
        fill_row(j);
    }
    fill_row(0);
    fill_row(grid.ny + 1);
}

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
