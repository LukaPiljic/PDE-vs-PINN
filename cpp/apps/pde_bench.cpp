// pde_bench: measures one kernel on an n × n grid and writes bench.json.
//
// Exit codes: 0 success, 1 bad input or other error.

#include "metadata.hpp"

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/lifting.hpp"
#include "pde/operator.hpp"
#include "pde/parallel.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"
#include "pde/summary.hpp"
#include "pde/version.hpp"

#include <CLI/CLI.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// Bytes-moved model: 8 bytes for every double that a kernel reads or writes per interior point.
// It assumes that the neighbours in the stencil come from the cache, so apply reads u only once.
// Like STREAM, it does not count that the CPU usually loads a cache line before writing to it.
constexpr std::size_t apply_doubles = 2; // read u, write out
constexpr std::size_t dot_doubles = 2;   // read a and b
constexpr std::size_t axpy_doubles = 3;  // read x and y, write y; the same for xpay
// One apply, dot(p, A p), dot(r, r) with only one field to read, two axpy and one xpay.
constexpr std::size_t cg_doubles = apply_doubles + dot_doubles + 1 + (3 * axpy_doubles);

constexpr std::size_t cg_iter_count = 100;

// Short kernels are called several times per repetition, so that every repetition takes at least
// this long. That is far above the clock's resolution and the roughly 1 ms in which the threads
// start up. Otherwise a first, slow call would count as long enough.
constexpr double min_repetition_s = 1e-2;

struct Call {
    std::size_t bytes = 0;      // moved, according to the model
    std::size_t iterations = 0; // of CG; 0 for the other kernels
};

using Kernel = std::function<Call()>; // runs the kernel once

std::size_t bytes_moved(const pde::Grid& g, std::size_t doubles_per_point) {
    return doubles_per_point * sizeof(double) * g.interior_size();
}

// For a CG run that refreshed its residual every refresh iterations (0 means never).
std::size_t cg_bytes(const pde::Grid& g, std::size_t iterations, std::size_t refresh) {
    // A refresh replaces one axpy by an apply and an xpay.
    const std::size_t refreshes = refresh == 0 ? 0 : iterations / refresh;
    return (iterations * bytes_moved(g, cg_doubles)) + (refreshes * bytes_moved(g, apply_doubles));
}

// Field2D fills its memory in parallel with the same schedule as the kernels. So each thread is
// the first to touch the rows it works on later, and they end up in the memory next to it.
Kernel make_kernel(std::string_view name, const pde::Grid& g) {
    if (name == "apply") {
        return [g, u = pde::Field2D(g, 1.0), out = pde::Field2D(g)]() mutable {
            pde::apply_neg_laplacian(u, out);
            return Call{.bytes = bytes_moved(g, apply_doubles)};
        };
    }
    if (name == "dot") {
        return [g, a = pde::Field2D(g, 2.0), b = pde::Field2D(g, 3.0)] {
            // Using the result keeps the compiler from removing the call.
            if (pde::dot(a, b) <= 0.0) {
                throw std::runtime_error("dot returned a wrong result");
            }
            return Call{.bytes = bytes_moved(g, dot_doubles)};
        };
    }
    if (name == "axpy") {
        return [g, x = pde::Field2D(g, 1.0), y = pde::Field2D(g, 2.0)]() mutable {
            pde::axpy(0.5, x, y);
            return Call{.bytes = bytes_moved(g, axpy_doubles)};
        };
    }
    // One call of the following kernels solves A w = b from w = 0. The time includes CG's own setup
    // (allocating its fields and the first residual), but the bytes do not.
    if (name == "cg_iter" || name == "cg_fused") {
        // rtol is out of reach, so that the count is the same for every number of threads.
        // Without refreshes, all iterations do the same work.
        const pde::SolverOptions options{.rtol = 1e-300,
                                         .max_iters = cg_iter_count,
                                         .record_history = false,
                                         .residual_refresh = 0};
        const auto solver = name == "cg_iter" ? pde::cg : pde::cg_fused;
        return [g, options, solver, b = pde::lifted_rhs(g, pde::make_problem("poly"))] {
            pde::Field2D w(g);
            const std::size_t n = solver(b, w, options).iterations;
            if (n != cg_iter_count) {
                throw std::runtime_error(std::format(
                    "this kernel needs a larger grid: CG stopped after {} iterations", n));
            }
            return Call{.bytes = cg_bytes(g, n, options.residual_refresh), .iterations = n};
        };
    }
    if (name == "solve") {
        const pde::SolverOptions options{.rtol = 1e-8, .record_history = false};
        return [g, options, b = pde::lifted_rhs(g, pde::make_problem("poly"))] {
            pde::Field2D w(g);
            const pde::SolveResult result = pde::cg(b, w, options);
            if (!result.converged) {
                throw std::runtime_error("CG did not converge");
            }
            const std::size_t n = result.iterations;
            return Call{.bytes = cg_bytes(g, n, options.residual_refresh), .iterations = n};
        };
    }
    throw std::invalid_argument("unknown kernel '" + std::string(name) +
                                "', expected apply, dot, axpy, cg_iter, cg_fused or solve");
}

struct CliOptions {
    std::string kernel;
    std::size_t nx = 0;
    std::size_t reps = 10;
    std::size_t warmup = 2;
    std::filesystem::path out_dir = ".";
};

struct Measurement {
    Call call; // the last one; the bytes and iterations of solve can differ slightly between calls
    std::size_t calls_per_rep = 1;
    std::vector<double> times_s; // per call, one value per repetition
};

Measurement measure(const Kernel& kernel, const CliOptions& options) {
    Measurement m;
    const auto repetition = [&] { // returns its total time in seconds
        const auto start = Clock::now();
        for (std::size_t i = 0; i < m.calls_per_rep; ++i) {
            m.call = kernel();
        }
        return std::chrono::duration<double>(Clock::now() - start).count();
    };

    while (repetition() < min_repetition_s) {
        m.calls_per_rep *= 2;
    }
    for (std::size_t i = 0; i < options.warmup; ++i) {
        repetition();
    }
    for (std::size_t i = 0; i < options.reps; ++i) {
        m.times_s.push_back(repetition() / static_cast<double>(m.calls_per_rep));
    }
    return m;
}

double median(std::vector<double> values) {
    std::ranges::sort(values);
    const std::size_t middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2.0;
}

std::optional<std::string> environment(const char* name) {
    const char* const value = std::getenv(name);
    return value == nullptr ? std::nullopt : std::optional<std::string>(value);
}

void add_options(CLI::App& app, CliOptions& options) {
    const std::size_t max_count = 1'000'000;
    app.add_option("--kernel", options.kernel, "apply, dot, axpy, cg_iter, cg_fused or solve")
        ->required()
        ->check(CLI::IsMember({"apply", "dot", "axpy", "cg_iter", "cg_fused", "solve"}));
    app.add_option("--nx", options.nx, "Interior points in x and y")
        ->required()
        ->check(CLI::Range(std::size_t{1}, max_count));
    app.add_option("--reps", options.reps, "Timed repetitions")
        ->capture_default_str()
        ->check(CLI::Range(std::size_t{1}, max_count));
    app.add_option("--warmup", options.warmup, "Repetitions before that, not timed")
        ->capture_default_str()
        ->check(CLI::Range(std::size_t{0}, max_count));
    app.add_option("--out-dir", options.out_dir, "Directory for bench.json, created if missing")
        ->capture_default_str();
}

void measure_and_write(const CliOptions& options) {
    const pde::Grid grid = pde::Grid::make(options.nx, options.nx);

    // Remove an old result: if this run fails, it must not look like its output.
    const std::filesystem::path path = options.out_dir / "bench.json";
    std::filesystem::create_directories(options.out_dir);
    std::filesystem::remove(path);

    const Kernel kernel = make_kernel(options.kernel, grid); // allocates, so it can fail
    Measurement m = measure(kernel, options);
    const double t_median = median(m.times_s);
    const auto [t_min, t_max] = std::ranges::minmax(m.times_s);
    const pde::BenchSummary summary{
        .git_sha = std::string(pde::git_sha()),
        .compiler = compiler(),
        .build_type = build_type(),
        .timestamp_utc = utc_timestamp(),
        .threads = static_cast<std::size_t>(pde::max_threads()),
        .omp_proc_bind = environment("OMP_PROC_BIND"),
        .omp_places = environment("OMP_PLACES"),
        .kernel = options.kernel,
        .nx = grid.nx,
        .ny = grid.ny,
        .warmup = options.warmup,
        .reps = options.reps,
        .calls_per_rep = m.calls_per_rep,
        .iterations = m.call.iterations,
        .bytes_per_call = m.call.bytes,
        .t_median_s = t_median,
        .t_min_s = t_min,
        .t_max_s = t_max,
        .bandwidth_gb_per_s = 1e-9 * static_cast<double>(m.call.bytes) / t_median,
        .times_s = std::move(m.times_s),
    };
    pde::write_bench_json(path, summary);

    std::cout << std::format(
        "{} {}x{}, {} threads: median {:.4g} s, min {:.4g} s, max {:.4g} s, {:.4g} GB/s\n",
        summary.kernel, summary.nx, summary.ny, summary.threads, t_median, t_min, t_max,
        summary.bandwidth_gb_per_s);
}

} // namespace

int main(int argc, char** argv) {
    try {
        CLI::App app{"Benchmarks for the finite-difference kernels and the CG solver"};
        CliOptions options;
        add_options(app, options);
        try {
            app.parse(argc, argv);
        } catch (const CLI::ParseError& error) {
            // Prints the message (or the --help text). CLI11 has its own error codes; ours is 1.
            return app.exit(error) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
        }
        measure_and_write(options);
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
