// The Python module pdepinn._core: the C++ solver, called directly from Python.

#include <pybind11/pybind11.h>

PYBIND11_MODULE(_core, m) {
    m.doc() = "The C++ finite-difference solver";
}
