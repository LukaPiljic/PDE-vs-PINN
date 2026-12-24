add_executable(pde_solve pde_solve.cpp)

target_link_libraries(pde_solve PRIVATE CLI11::CLI11 pde_core pde_options)

# Recorded in summary.json.
target_compile_definitions(pde_solve PRIVATE
  PDE_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
  PDE_BUILD_TYPE="$<CONFIG>"
)
