# The extension module pdepinn._core. Built by scikit-build-core during `uv sync`, which also
# tells CMake where to find uv's Python and pybind11.
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core core.cpp)
target_link_libraries(_core PRIVATE pde_core pde_options)

install(TARGETS _core LIBRARY DESTINATION pdepinn)
