foreach(app pde_solve pde_bench)
  add_executable(${app} ${app}.cpp)

  target_link_libraries(${app} PRIVATE CLI11::CLI11 pde_core pde_options)

  # Recorded in summary.json and bench.json.
  target_compile_definitions(${app} PRIVATE
    PDE_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
    PDE_BUILD_TYPE="$<CONFIG>"
  )
endforeach()
