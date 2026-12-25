#pragma once

#include <cassert>

#ifdef PDE_HAVE_OPENMP
#include <omp.h>
#endif

namespace pde {

// The only place that calls omp_* functions. Everything else uses these helpers, so it also
// compiles without OpenMP.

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
