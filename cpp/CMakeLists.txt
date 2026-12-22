add_library(pde_core STATIC src/version.cpp)

target_include_directories(pde_core PUBLIC include)

target_compile_features(pde_core PUBLIC cxx_std_20)


