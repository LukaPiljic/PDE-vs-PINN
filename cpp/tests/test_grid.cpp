#include "pde/grid.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

using pde::Grid;

// RF 1: spacing is 1 / (n + 1), separately in x and y.
TEST(Grid, SpacingNonSquare) {
    const Grid g = Grid::make(7, 13);
    EXPECT_DOUBLE_EQ(g.hx, 1.0 / 8);
    EXPECT_DOUBLE_EQ(g.hy, 1.0 / 14);
}

// Index 0 and index n + 1 are the boundary nodes of the unit square.
TEST(Grid, CoordinatesHitBoundary) {
    const Grid g = Grid::make(7, 13);
    EXPECT_DOUBLE_EQ(g.x(0), 0.0);
    EXPECT_DOUBLE_EQ(g.x(g.nx + 1), 1.0);
    EXPECT_DOUBLE_EQ(g.y(0), 0.0);
    EXPECT_DOUBLE_EQ(g.y(g.ny + 1), 1.0);
}

TEST(Grid, ThreeByOne) {
    const Grid g = Grid::make(3, 1);
    EXPECT_DOUBLE_EQ(g.hx, 0.25);
    EXPECT_DOUBLE_EQ(g.hy, 0.5);
}

// RF 3: a grid needs at least one interior point in each direction.
TEST(Grid, RejectsZero) {
    EXPECT_THROW(static_cast<void>(Grid::make(0, 5)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(Grid::make(5, 0)), std::invalid_argument);
}
