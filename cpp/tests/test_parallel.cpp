#include "pde/parallel.hpp"

#include <gtest/gtest.h>

#ifdef PDE_HAVE_OPENMP

TEST(Parallel, SetThreadsChangesMaxThreads) {
    const int before = pde::max_threads();
    pde::set_threads(3);
    EXPECT_EQ(pde::max_threads(), 3);
    pde::set_threads(2);
    EXPECT_EQ(pde::max_threads(), 2);
    pde::set_threads(before);
}

#else

TEST(Parallel, SerialBuildReportsOneThread) {
    EXPECT_EQ(pde::max_threads(), 1);
    pde::set_threads(4);
    EXPECT_EQ(pde::max_threads(), 1);
}

#endif
