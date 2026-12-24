add_executable(
        pde_tests
        test_smoke.cpp
        test_grid.cpp
        test_field.cpp
        test_problem.cpp
        test_operator.cpp
        test_lifting.cpp
        test_kernels.cpp
        test_jacobi.cpp
        test_cg.cpp)

target_link_libraries(pde_tests PRIVATE GTest::gtest_main pde_core pde_options)

include(GoogleTest)
gtest_discover_tests(pde_tests)

# Convergence studies get their own executable and label, so CI can run them as a separate step:
#   ctest --preset <preset> -L convergence
add_executable(pde_convergence_tests test_convergence.cpp)

target_link_libraries(pde_convergence_tests PRIVATE GTest::gtest_main pde_core pde_options)

gtest_discover_tests(pde_convergence_tests PROPERTIES LABELS convergence)
