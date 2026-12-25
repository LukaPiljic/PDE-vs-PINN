cmake_minimum_required(VERSION 3.28)

project(pde_solver_vs_pinn VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(ProjectOptions)
include(Version)

option(PDE_BUILD_TESTS "Build the unit tests" ON)
option(PDE_BUILD_APPS "Build the command-line apps" ON)
option(PDE_BUILD_PYTHON "Build the Python extension (set by python/pyproject.toml)" OFF)

# Called here and not in cpp/, because the imported target is only visible in this directory and
# below, and every target that links pde_core needs it.
if(PDE_ENABLE_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

include(FetchContent)

if(PDE_BUILD_APPS)
  FetchContent_Declare(
    cli11
    GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
    GIT_TAG        v2.7.2
    GIT_SHALLOW    TRUE
    SYSTEM
  )
  FetchContent_MakeAvailable(cli11) # header-only, so there is nothing to lint
endif()

if(PDE_BUILD_TESTS)
  enable_testing()

  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.18.0
    GIT_SHALLOW    TRUE
    SYSTEM
  )
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  # Lint only our code: GoogleTest's own sources skip clang-tidy.
  block()
    set(CMAKE_CXX_CLANG_TIDY "")
    FetchContent_MakeAvailable(googletest)
  endblock()
endif()

add_subdirectory(cpp)

if(PDE_BUILD_PYTHON)
  add_subdirectory(python/bindings)
endif()
