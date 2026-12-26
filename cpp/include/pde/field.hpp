//
// Created by luka-piljic on 23/12/2026.
//

#pragma once

#include "pde/grid.hpp"

#include <cassert>
#include <cstddef>
#include <memory>
#include <new>
#include <span>
#include <utility>
#include <vector>

namespace pde {

// Lets std::vector<double> v(n) skip writing zeros. The operating system places each memory page
// next to the thread that writes to it first ("first touch"), and Field2D wants to do that
// itself, in parallel.
template <class T> struct UninitializedAllocator : std::allocator<T> {
    template <class U> struct rebind {
        using other = UninitializedAllocator<U>;
    };

    template <class U> void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }

    template <class U, class... Args> void construct(U* p, Args&&... args) {
        std::construct_at(p, std::forward<Args>(args)...);
    }
};

// Values at every node of a Grid, boundary included: (nx + 2) * (ny + 2) doubles.
// Row-major with i fastest, so inner loops should run over i.
class Field2D {
public:
    explicit Field2D(const Grid& grid, double init = 0.0);

    [[nodiscard]] const Grid& grid() const noexcept;

    // index() and operator() are defined here, not in field.cpp, so that the compiler can inline
    // them into the solver loops. This makes the solvers about 10 times faster.

    // Position of node (i, j) in data(), with i in [0, nx + 1] and j in [0, ny + 1].
    [[nodiscard]] std::size_t index(std::size_t i, std::size_t j) const noexcept {
        // Both checks are needed: i = nx + 2 would silently land in the next row.
        assert(i < grid_.nx + 2);
        assert(j < grid_.ny + 2);
        return (j * (grid_.nx + 2)) + i;
    }

    double& operator()(std::size_t i, std::size_t j) { return data_[index(i, j)]; }

    double operator()(std::size_t i, std::size_t j) const { return data_[index(i, j)]; }

    [[nodiscard]] std::span<double> data() noexcept;

    [[nodiscard]] std::span<const double> data() const noexcept;

private:
    Grid grid_;
    std::vector<double, UninitializedAllocator<double>> data_;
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
