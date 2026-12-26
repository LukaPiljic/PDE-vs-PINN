#pragma once

#include <cassert>
#include <cstddef>

#ifdef PDE_HAVE_OPENMP
#include <omp.h>
#endif

namespace pde {

// The only place that calls omp_* functions. Everything else uses these helpers, so it also
// compiles without OpenMP.

// Kernels use threads only on grids with at least this many interior points (about 500 × 500).
// On smaller grids, starting and syncing the threads takes longer than they save.
inline constexpr std::size_t parallel_min_points = 250'000;

// Number of threads the next parallel region may use; always 1 without OpenMP.
[[nodiscard]] inline int max_threads() {
#ifdef PDE_HAVE_OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// n must be at least 1. Overrides OMP_NUM_THREADS; does nothing without OpenMP.
inline void set_threads([[maybe_unused]] int n) {
    assert(n >= 1);
#ifdef PDE_HAVE_OPENMP
    omp_set_num_threads(n);
#endif
}

} // namespace pde
