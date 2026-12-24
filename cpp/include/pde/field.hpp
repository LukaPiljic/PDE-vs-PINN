//
// Created by luka-piljic on 23/12/2026.
//

#pragma once

#include "pde/grid.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace pde {

// Values at every node of a Grid, boundary included: (nx + 2) * (ny + 2) doubles.
// Row-major with i fastest, so inner loops should run over i.
class Field2D {
public:
    explicit Field2D(const Grid& grid, double init = 0.0);

    [[nodiscard]] const Grid& grid() const noexcept;

    // Position of node (i, j) in data(), with i in [0, nx + 1] and j in [0, ny + 1].
    [[nodiscard]] std::size_t index(std::size_t i, std::size_t j) const noexcept;

    double& operator()(std::size_t i, std::size_t j);

    double operator()(std::size_t i, std::size_t j) const;

    [[nodiscard]] std::span<double> data() noexcept;

    [[nodiscard]] std::span<const double> data() const noexcept;

private:
    Grid grid_;
    std::vector<double> data_;
};

// Evaluates fn(x, y) at every node of the grid, boundary included.
// fn is called many times, so it is deliberately not std::forward-ed.
// NOLINTNEXTLINE(cppcoreguidelines-missing-std-forward)
template <class F> [[nodiscard]] Field2D sample(const Grid& grid, F&& fn) {
    Field2D field(grid);
    for (std::size_t j = 0; j < grid.ny + 2; ++j) {
        for (std::size_t i = 0; i < grid.nx + 2; ++i) {
            field(i, j) = fn(grid.x(i), grid.y(j));
        }
    }
    return field;
}

} // namespace pde
