#include "pde/version.hpp"

#include <gtest/gtest.h>

TEST(Smoke, VersionIsNonEmpty) {
    EXPECT_FALSE(pde::version().empty());
}

TEST(Smoke, GitShaIsNonEmpty) {
    EXPECT_FALSE(pde::git_sha().empty());
}
