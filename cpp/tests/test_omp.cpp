#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/parallel.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>

using pde::Field2D;
using pde::Grid;

namespace {

constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

// Large enough for the kernels to use threads; otherwise these tests would prove nothing.
constexpr std::size_t large_nx = 639;
constexpr std::size_t large_ny = 511;
static_assert(large_nx * large_ny >= pde::parallel_min_points);

Grid large_grid() {
    return Grid::make(large_nx, large_ny);
}

// Values in [0.5, 1.5), boundary included. All positive, so sums do not cancel and a relative
// tolerance makes sense for dot.
Field2D random_field(const Grid& g, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uniform(0.5, 1.5);
    Field2D f(g);
    std::ranges::generate(f.data(), [&] { return uniform(rng); });
    return f;
}

// Returns f with every boundary value replaced; the interior is kept.
Field2D with_boundary(const Field2D& f, double value) {
    const Grid& g = f.grid();
    Field2D out(g, value);
    for (std::size_t j = 1; j <= g.ny; ++j) {
        for (std::size_t i = 1; i <= g.nx; ++i) {
            out(i, j) = f(i, j);
        }
    }
    return out;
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
    const Field2D a = random_field(large_grid(), 1);
    const Field2D b = random_field(large_grid(), 2);
    expect_nearly_equal([&] { return pde::dot(a, b); });
}

TEST(Omp, Norm2MatchesSerial) {
    const Field2D a = random_field(large_grid(), 1);
    expect_nearly_equal([&] { return pde::norm2(a); });
}

TEST(Omp, NormL2MatchesSerial) {
    const Field2D a = random_field(large_grid(), 1);
    expect_nearly_equal([&] { return pde::norm_l2(a); });
}

// max does not round, so the order does not matter.
TEST(Omp, NormMaxIsIdentical) {
    const Field2D a = random_field(large_grid(), 1);
    const auto kernel = [&] { return pde::norm_max(a); };
    EXPECT_EQ(with_threads(4, kernel), with_threads(1, kernel));
}

TEST(Omp, AxpyIsIdentical) {
    const Field2D x = random_field(large_grid(), 1);
    const Field2D y = random_field(large_grid(), 2);
    expect_identical_fields([&] {
        Field2D out = y;
        pde::axpy(0.3, x, out);
        return out;
    });
}

TEST(Omp, XpayIsIdentical) {
    const Field2D x = random_field(large_grid(), 1);
    const Field2D y = random_field(large_grid(), 2);
    expect_identical_fields([&] {
        Field2D out = y;
        pde::xpay(x, 0.3, out);
        return out;
    });
}

// Below the cutoff there is only one sum, so even dot gives the same bits. Several seeds, because
// a parallel sum sometimes rounds to the same value by chance.
TEST(Omp, SmallGridUsesOneThread) {
    const Grid g = Grid::make(127, 95);
    ASSERT_LT(g.interior_size(), pde::parallel_min_points);
    for (std::uint64_t seed = 1; seed <= 10; ++seed) {
        const Field2D a = random_field(g, seed);
        const auto kernel = [&] { return pde::dot(a, a); };
        EXPECT_EQ(with_threads(4, kernel), with_threads(1, kernel)) << "seed " << seed;
    }
}

// RF 2 with 4 threads. Sums of small whole numbers are exact, so the order does not matter.
TEST(Omp, KernelsIgnoreBoundary) {
    const Grid g = large_grid();
    const auto points = static_cast<double>(g.interior_size());
    const Field2D a = with_boundary(Field2D(g, 2.0), not_a_number);
    const Field2D b = with_boundary(Field2D(g, 3.0), not_a_number);
    EXPECT_EQ(with_threads(4, [&] { return pde::dot(a, b); }), 6.0 * points);
    EXPECT_EQ(with_threads(4, [&] { return pde::norm2(a); }), std::sqrt(4.0 * points));
    EXPECT_EQ(with_threads(4, [&] { return pde::norm_l2(a); }),
              std::sqrt(g.hx * g.hy * (4.0 * points)));
    // norm_max skips NaN values, so it needs a large boundary to prove the same thing.
    const Field2D c = with_boundary(Field2D(g, 2.0), 100.0);
    EXPECT_EQ(with_threads(4, [&] { return pde::norm_max(c); }), 2.0);
}
