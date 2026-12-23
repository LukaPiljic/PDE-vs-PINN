add_executable(pde_tests test_smoke.cpp test_grid.cpp)

target_link_libraries(pde_tests PRIVATE GTest::gtest_main pde_core pde_options)

include(GoogleTest)
gtest_discover_tests(pde_tests)
