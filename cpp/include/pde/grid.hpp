//
// Created by luka-piljic on 22/12/2026.
//

#pragma once
#include <cstddef>

namespace pde {

struct Grid {

    std::size_t nx;

    std::size_t ny;

    double hx;

    double hy;

    [[nodiscard]] static Grid make(std::size_t nx, std::size_t ny);

    [[nodiscard]] double x(std::size_t i) const noexcept;

    [[nodiscard]] double y(std::size_t j) const noexcept;

    [[nodiscard]] std::size_t interior_size() const noexcept;
};

} // namespace pde
