add_library(pde_core STATIC
        src/version.cpp
        src/grid.cpp
        include/pde/field.hpp
        src/field.cpp
        include/pde/problems.hpp
        src/problems.cpp
        include/pde/operator.hpp
        src/operator.cpp
        include/pde/lifting.hpp
        src/lifting.cpp
        include/pde/kernels.hpp
        src/kernels.cpp
        include/pde/parallel.hpp
        include/pde/solver.hpp
        src/solver.cpp
        src/jacobi.cpp
        src/cg.cpp
        src/cg_fused.cpp
        include/pde/pipeline.hpp
        src/pipeline.cpp
        src/atomic_file.hpp
        src/atomic_file.cpp
        include/pde/npy.hpp
        src/npy.cpp)

# Only the command-line apps write summaries. The Python module leaves this file out, because it
# needs <format> and Streamlit Community Cloud compiles the module with GCC 10, which has none.
if(PDE_BUILD_APPS OR PDE_BUILD_TESTS)
  target_sources(pde_core PRIVATE
          include/pde/summary.hpp
          src/summary.cpp)
endif()

# version.hpp is generated into the build tree (git SHA filled in at configure time).
set(PDE_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
pde_configure_version_header(
  "${CMAKE_CURRENT_SOURCE_DIR}/include/pde/version.hpp.in"
  "${PDE_GENERATED_INCLUDE_DIR}/pde/version.hpp"
)

target_include_directories(pde_core PUBLIC include "${PDE_GENERATED_INCLUDE_DIR}")

target_compile_features(pde_core PUBLIC cxx_std_20)

# The Python module is a shared library, and everything linked into one must be
# position-independent. CMake does that by default only for shared libraries.
if(PDE_BUILD_PYTHON)
  set_target_properties(pde_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# PRIVATE: our warnings/sanitizer flags compile pde_core, but do not become
# compile flags for targets that link pde_core.
target_link_libraries(pde_core PRIVATE pde_options)

# PUBLIC, unlike the warnings: our headers contain OpenMP code, so targets that include them need
# the same flag and definition.
if(PDE_ENABLE_OPENMP)
  target_link_libraries(pde_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(pde_core PUBLIC PDE_HAVE_OPENMP)
endif()

if(PDE_BUILD_APPS)
  add_subdirectory(apps)
endif()

if(PDE_BUILD_TESTS)
  add_subdirectory(tests)
endif()
