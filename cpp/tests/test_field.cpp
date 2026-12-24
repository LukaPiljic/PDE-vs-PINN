//
// Created by luka-piljic on 23/12/2026.
//

#include "pde/field.hpp"
#include "pde/grid.hpp"

#include <gtest/gtest.h>

#include <cstddef>

using pde::Field2D;
using pde::Grid;

// Storage holds the interior plus one boundary layer on each side: (nx + 2) * (ny + 2).
TEST(Field2D, SizeIncludesBoundary) {
    const Grid g = Grid::make(7, 13);
    const Field2D f(g);
    EXPECT_EQ(f.data().size(), 9U * 15U);
}

// RF 1: i is contiguous in memory; one step in j jumps a whole row of nx + 2 entries.
TEST(Field2D, IFastestInMemory) {
    const Grid g = Grid::make(7, 13);
    Field2D f(g);
    // The memory layout is what is being tested, so pointer arithmetic is the point here.
    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    EXPECT_EQ(&f(3, 5) + 1, &f(4, 5));
    EXPECT_EQ(&f(3, 5) + (g.nx + 2), &f(3, 6));
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

TEST(Field2D, InitValue) {
    const Grid g = Grid::make(7, 13);
    const Field2D f(g, 2.5);
    ASSERT_FALSE(f.data().empty()); // otherwise the loop below would check nothing
    for (const double value : f.data()) {
        EXPECT_DOUBLE_EQ(value, 2.5);
    }
}

// A copy owns its own storage, so writing to it must not reach the original.
TEST(Field2D, CopyIsDeep) {
    const Grid g = Grid::make(7, 13);
    const Field2D original(g, 1.0);
    Field2D copy = original;
    copy(3, 5) = 2.0;
    EXPECT_DOUBLE_EQ(copy(3, 5), 2.0);
    EXPECT_DOUBLE_EQ(original(3, 5), 1.0);
}

// RF 1: x goes with i and y with j, at every node including the boundary.
TEST(Sample, MatchesFunctionEverywhere) {
    const Grid g = Grid::make(3, 1);
    const Field2D f = pde::sample(g, [](double x, double y) { return x + (10 * y); });
    for (std::size_t j = 0; j < g.ny + 2; ++j) {
        for (std::size_t i = 0; i < g.nx + 2; ++i) {
            EXPECT_DOUBLE_EQ(f(i, j), g.x(i) + (10 * g.y(j))) << "at i=" << i << ", j=" << j;
        }
    }
}
