#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/operator.hpp"
#include "pde/parallel.hpp"
#include "pde/solver.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <utility>

using pde::Field2D;
using pde::Grid;
using pde::SolveResult;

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

// Compares the boundary too. For values other than 0, == means the same bits. NaN fails.
bool identical(const Field2D& a, const Field2D& b) {
    return std::ranges::equal(a.data(), b.data());
}

template <class Kernel> void expect_identical_fields(const Kernel& kernel) {
    const Field2D serial = with_threads(1, kernel);
    const Field2D parallel = with_threads(4, kernel);
    EXPECT_TRUE(identical(parallel, serial));
}

// The sum of a few eigenvectors of A. With this b, CG needs only about 80 iterations on the large
// grid.
double eigenvector_sum(double x, double y) {
    constexpr double pi = std::numbers::pi;
    double sum = 0.0;
    for (int k = 1; k <= 3; ++k) {
        sum += std::sin(k * pi * x) * std::sin((4 - k) * pi * y) * k * k;
        sum += std::sin(k * pi * x) * std::sin(k * pi * y);
    }
    return sum;
}

struct Solve {
    SolveResult result;
    Field2D w;
};

using Solver = SolveResult (*)(const Field2D&, Field2D&, const pde::SolverOptions&);

// Solves A w = b from w = 0 with n threads. The limit keeps a broken solver from running for
// minutes; the tests below need far fewer iterations.
Solve solve_with_threads(int n, Solver solver, const Field2D& b, double rtol) {
    return with_threads(n, [&] {
        Field2D w(b.grid());
        SolveResult result = solver(b, w, {.rtol = rtol, .max_iters = 1000});
        return Solve{.result = std::move(result), .w = std::move(w)};
    });
}

} // namespace

// The rows are filled in parallel, and none may be left out.
TEST(Omp, FieldInitValue) {
    const Field2D f = with_threads(4, [] { return Field2D(large_grid(), 2.5); });
    EXPECT_TRUE(std::ranges::all_of(f.data(), [](double value) { return value == 2.5; }));
}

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

// The maximum must win whichever thread finds it and whichever thread finishes last. With random
// values, every thread has nearly the same maximum, and a missing reduction can go unnoticed.
TEST(Omp, NormMaxFindsThePeakInEveryRow) {
    Field2D a(large_grid(), 0.5);
    std::size_t wrong = 0;
    for (std::size_t j = 1; j <= large_ny; j += 5) {
        a(large_nx / 2, j) = 2.0;
        if (with_threads(4, [&] { return pde::norm_max(a); }) != 2.0) {
            ++wrong;
        }
        a(large_nx / 2, j) = 0.5;
    }
    EXPECT_EQ(wrong, 0);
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

// Each output value depends only on u, never on another output value or on a sum.
TEST(Omp, OperatorIsIdentical) {
    const Field2D u = random_field(large_grid(), 1);
    expect_identical_fields([&] {
        Field2D out(u.grid(), not_a_number); // so that a skipped point would show up
        pde::apply_neg_laplacian(u, out);
        return out;
    });
}

// Every update depends only on the previous w. The residual norm is a sum and differs in the last
// digits, but it only decides when to stop. If this test ever fails by one iteration, the two
// norms fell on different sides of rtol.
TEST(Omp, JacobiIsIdentical) {
    // Noise around 0 is mostly high frequencies, which Jacobi removes quickly. A smooth b would
    // need hundreds of thousands of iterations on this grid.
    Field2D b = random_field(large_grid(), 1);
    pde::axpy(-1.0, random_field(large_grid(), 2), b);

    const Solve serial = solve_with_threads(1, pde::jacobi, b, 0.1);
    const Solve parallel = solve_with_threads(4, pde::jacobi, b, 0.1);
    ASSERT_TRUE(serial.result.converged);
    EXPECT_GT(serial.result.iterations, 10U);
    EXPECT_EQ(parallel.result.iterations, serial.result.iterations);
    EXPECT_NEAR(parallel.result.final_rel_residual, serial.result.final_rel_residual, 1e-13);
    EXPECT_TRUE(identical(parallel.w, serial.w));
}

// Unlike in Jacobi, sums go into the solution itself (through alpha and beta), so the fields are
// only nearly equal and the iteration count may differ by one.
TEST(Omp, CgMatchesSerial) {
    const Field2D b = pde::sample(large_grid(), eigenvector_sum);
    const Solve serial = solve_with_threads(1, pde::cg, b, 1e-6);
    const Solve parallel = solve_with_threads(4, pde::cg, b, 1e-6);
    ASSERT_TRUE(serial.result.converged);
    ASSERT_TRUE(parallel.result.converged);
    EXPECT_GT(serial.result.iterations, 50U); // includes a refresh of the residual
    EXPECT_LE(parallel.result.iterations, serial.result.iterations + 1);
    EXPECT_LE(serial.result.iterations, parallel.result.iterations + 1);

    Field2D difference = serial.w;
    pde::axpy(-1.0, parallel.w, difference);
    EXPECT_GT(pde::norm_max(serial.w), 0.1); // so that 1e-10 is a strict limit
    EXPECT_LT(pde::norm_max(difference), 1e-10);
}

// The same algorithm with the threads started only once, so only the order of the sums differs.
TEST(Omp, CgFusedMatchesCg) {
    const Field2D b = pde::sample(large_grid(), eigenvector_sum);
    const Solve expected = solve_with_threads(1, pde::cg, b, 1e-6);
    ASSERT_TRUE(expected.result.converged);
    EXPECT_GT(expected.result.iterations, 50U); // includes a refresh of the residual
    for (const int threads : {1, 4}) {
        const Solve fused = solve_with_threads(threads, pde::cg_fused, b, 1e-6);
        ASSERT_TRUE(fused.result.converged) << threads << " threads";
        EXPECT_LE(fused.result.iterations, expected.result.iterations + 1);
        EXPECT_LE(expected.result.iterations, fused.result.iterations + 1);
        Field2D difference = expected.w;
        pde::axpy(-1.0, fused.w, difference);
        EXPECT_LT(pde::norm_max(difference), 1e-10) << threads << " threads";
    }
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
// The other tests here also pass if everything runs on one thread. Four partial sums are rounded
// differently from one long sum, so among a few fields at least one must give other digits.
TEST(Omp, LargeGridUsesSeveralThreads) {
#ifndef PDE_HAVE_OPENMP
    GTEST_SKIP() << "built without OpenMP";
#endif
    bool differs = false;
    for (std::uint64_t seed = 1; seed <= 10 && !differs; ++seed) {
        const Field2D a = random_field(large_grid(), seed);
        const auto kernel = [&] { return pde::dot(a, a); };
        differs = with_threads(4, kernel) != with_threads(1, kernel);
    }
    EXPECT_TRUE(differs);
}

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
