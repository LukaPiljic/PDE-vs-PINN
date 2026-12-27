add_executable(
        pde_tests
        test_smoke.cpp
        test_grid.cpp
        test_field.cpp
        test_problem.cpp
        test_operator.cpp
        test_lifting.cpp
        test_kernels.cpp
        test_parallel.cpp
        test_omp.cpp
        test_jacobi.cpp
        test_cg.cpp
        test_cg_fused.cpp
        test_pipeline.cpp
        test_npy.cpp
        test_summary.cpp)

target_link_libraries(pde_tests PRIVATE GTest::gtest_main pde_core pde_options)

include(GoogleTest)
gtest_discover_tests(pde_tests)

# Convergence studies get their own executable and label, so CI can run them as a separate step:
#   ctest --preset <preset> -L convergence
add_executable(pde_convergence_tests test_convergence.cpp)

target_link_libraries(pde_convergence_tests PRIVATE GTest::gtest_main pde_core pde_options)

gtest_discover_tests(pde_convergence_tests PROPERTIES LABELS convergence)

# All tests below run the apps.
if(NOT PDE_BUILD_APPS)
  return()
endif()

# Runs pde_solve and checks the exit code and the files in its output directory:
#   pde_add_cli_test(<name> EXIT_CODE <n> [FILES <file>...] [STALE] [BLOCKED] [THREADS <n>]
#                    [NX <n> NY <n>] ARGS <arg>...)
# FILES in alphabetical order. STALE starts with an old solution.npy and summary.json in the output
# directory. BLOCKED makes writing solution.npy fail. THREADS is the thread count that summary.json
# must contain. NX and NY are the grid size that summary.json and solution.npy must have.
function(pde_add_cli_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "STALE;BLOCKED" "EXIT_CODE;THREADS;NX;NY" "FILES;ARGS")
  list(JOIN arg_FILES " " files)
  list(JOIN arg_ARGS " " args)
  add_test(
    NAME ${name}
    COMMAND "${CMAKE_COMMAND}"
      "-DPDE_SOLVE=$<TARGET_FILE:pde_solve>"
      "-DOUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli/${name}"
      "-DEXIT_CODE=${arg_EXIT_CODE}"
      "-DFILES=${files}"
      "-DARGS=${args}"
      "-DSTALE=${arg_STALE}"
      "-DBLOCKED=${arg_BLOCKED}"
      "-DTHREADS=${arg_THREADS}"
      "-DNX=${arg_NX}"
      "-DNY=${arg_NY}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/run_cli_test.cmake"
  )
endfunction()

pde_add_cli_test(Cli.ValidRun EXIT_CODE 0 FILES solution.npy summary.json ARGS --nx 15)
# RF 1 and 5: a non-square grid, checked without NumPy.
pde_add_cli_test(Cli.NonSquareGrid EXIT_CODE 0 FILES solution.npy summary.json
  NX 7 NY 13 ARGS --nx 7 --ny 13)
pde_add_cli_test(Cli.FailedWriteRemovesOldResults STALE BLOCKED EXIT_CODE 1 FILES solution.npy.tmp
  ARGS --nx 15)
pde_add_cli_test(Cli.NotConverged EXIT_CODE 2 FILES summary.json
  ARGS --nx 15 --problem poly --max-iters 3)
pde_add_cli_test(Cli.NotConvergedRemovesOldSolution STALE EXIT_CODE 2 FILES summary.json
  ARGS --nx 15 --problem poly --max-iters 3)
pde_add_cli_test(Cli.RejectsZeroNx EXIT_CODE 1 ARGS --nx 0)
pde_add_cli_test(Cli.RejectsZeroNy EXIT_CODE 1 ARGS --nx 15 --ny 0)
pde_add_cli_test(Cli.RejectsNegativeNx EXIT_CODE 1 ARGS --nx=-5)
pde_add_cli_test(Cli.RejectsMissingNx EXIT_CODE 1 ARGS --ny 15)
pde_add_cli_test(Cli.RejectsUnknownSolver EXIT_CODE 1 ARGS --nx 15 --solver foo)
pde_add_cli_test(Cli.RejectsUnknownProblem EXIT_CODE 1 ARGS --nx 15 --problem foo)
pde_add_cli_test(Cli.RejectsBadRtol EXIT_CODE 1 ARGS --nx 15 --rtol nan)

# summary.json records the threads the run could use: OMP_NUM_THREADS, or 1 without OpenMP.
pde_add_cli_test(Cli.RecordsThreads EXIT_CODE 0 FILES solution.npy summary.json
  THREADS $<IF:$<BOOL:${PDE_ENABLE_OPENMP}>,3,1> ARGS --nx 15)
set_tests_properties(Cli.RecordsThreads PROPERTIES ENVIRONMENT OMP_NUM_THREADS=3)

# Skipped (exit code 77) when NumPy is missing.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(
    NAME Npy.NumpyCanRead
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_numpy_reads_npy.py"
      "$<TARGET_FILE:pde_solve>" "${CMAKE_CURRENT_BINARY_DIR}/cli/Npy.NumpyCanRead"
  )
  set_tests_properties(Npy.NumpyCanRead PROPERTIES SKIP_RETURN_CODE 77)

  # Very short runs that only check that pde_bench works; real measurements never run in CTest.
  # The number is the bytes-moved model: doubles per interior point (and per CG iteration).
  foreach(model apply:2 dot:2 axpy:3 cg_iter:14 cg_fused:14 solve:14)
    string(REPLACE ":" ";" model "${model}")
    list(GET model 0 kernel)
    add_test(
      NAME Bench.${kernel}
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_bench.py"
        "$<TARGET_FILE:pde_bench>" "${CMAKE_CURRENT_BINARY_DIR}/bench/${kernel}" ${model}
        $<IF:$<BOOL:${PDE_ENABLE_OPENMP}>,3,1>
    )
    set_tests_properties(Bench.${kernel} PROPERTIES LABELS bench-smoke)
  endforeach()
endif()
