#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/parallel.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

using pde::Field2D;
using pde::Grid;

namespace {

// Values in [0.5, 1.5), boundary included. All positive, so sums do not cancel and a relative
// tolerance makes sense for dot.
Field2D random_field(std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.5, 1.5);
    Field2D f(Grid::make(127, 95));
    std::ranges::generate(f.data(), [&] { return uniform(rng); });
    return f;
}

// Returns kernel(), run with n threads. Without OpenMP it always runs with one.
template <class Kernel> auto with_threads(int n, const Kernel& kernel) {
    const int before = pde::max_threads();
    pde::set_threads(n);
    auto result = kernel();
    pde::set_threads(before);
    return result;
}

// The threads' partial sums are rounded differently from one long sum, so only nearly equal.
template <class Kernel> void expect_nearly_equal(const Kernel& kernel) {
    const double serial = with_threads(1, kernel);
    const double parallel = with_threads(4, kernel);
    EXPECT_NEAR(parallel, serial, 1e-13 * std::abs(serial));
}

// Compares the boundary too. No value is 0 or NaN here, so == means the same bits.
template <class Kernel> void expect_identical_fields(const Kernel& kernel) {
    const Field2D serial = with_threads(1, kernel);
    const Field2D parallel = with_threads(4, kernel);
    EXPECT_TRUE(std::ranges::equal(parallel.data(), serial.data()));
}

} // namespace

TEST(Omp, DotMatchesSerial) {
    const Field2D a = random_field(1);
    const Field2D b = random_field(2);
    expect_nearly_equal([&] { return pde::dot(a, b); });
}

TEST(Omp, Norm2MatchesSerial) {
    const Field2D a = random_field(1);
    expect_nearly_equal([&] { return pde::norm2(a); });
}

TEST(Omp, NormL2MatchesSerial) {
    const Field2D a = random_field(1);
    expect_nearly_equal([&] { return pde::norm_l2(a); });
}

// max does not round, so the order does not matter.
TEST(Omp, NormMaxIsIdentical) {
    const Field2D a = random_field(1);
    const auto kernel = [&] { return pde::norm_max(a); };
    EXPECT_EQ(with_threads(4, kernel), with_threads(1, kernel));
}

TEST(Omp, AxpyIsIdentical) {
    const Field2D x = random_field(1);
    const Field2D y = random_field(2);
    expect_identical_fields([&] {
        Field2D out = y;
        pde::axpy(0.3, x, out);
        return out;
    });
}

TEST(Omp, XpayIsIdentical) {
    const Field2D x = random_field(1);
    const Field2D y = random_field(2);
    expect_identical_fields([&] {
        Field2D out = y;
        pde::xpay(x, 0.3, out);
        return out;
    });
}
