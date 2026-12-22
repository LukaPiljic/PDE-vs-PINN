add_library(pde_core STATIC src/version.cpp)

target_include_directories(pde_core PUBLIC include)

target_compile_features(pde_core PUBLIC cxx_std_20)

# PRIVATE: our warnings/sanitizer flags compile pde_core, but do not become
# compile flags for targets that link pde_core.
target_link_libraries(pde_core PRIVATE pde_options)
