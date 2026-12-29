// The Python module pdepinn._core: the C++ solver, called directly from Python.

#include "pde/field.hpp"
#include "pde/grid.hpp"
#include "pde/kernels.hpp"
#include "pde/lifting.hpp"
#include "pde/pipeline.hpp"
#include "pde/problems.hpp"
#include "pde/solver.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // std::optional and std::vector

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// Hands the field's memory to NumPy without copying it. The array has shape (ny + 2, nx + 2), so
// node (i, j) is a[j, i]. The capsule owns the field and deletes it together with the array.
py::array_t<double> to_numpy(pde::Field2D field) {
    auto owner = std::make_unique<pde::Field2D>(std::move(field));
    double* const values = owner->data().data();
    const auto rows = static_cast<py::ssize_t>(owner->grid().ny + 2);
    const auto cols = static_cast<py::ssize_t>(owner->grid().nx + 2);
    const py::capsule capsule(owner.get(), [](void* p) { delete static_cast<pde::Field2D*>(p); });
    static_cast<void>(owner.release()); // the capsule owns it from here on
    return py::array_t<double>({rows, cols}, values, capsule);
}

// Python integers can be negative. pybind11 would report that as a TypeError about the whole
// signature, so take them signed and check here. Same upper limit as pde_solve.
std::size_t grid_size(const char* name, std::int64_t n) {
    if (n < 1 || n > 1'000'000) {
        throw std::invalid_argument(std::string(name) + " must be between 1 and 1000000");
    }
    return static_cast<std::size_t>(n);
}

py::dict solve(const std::string& problem_name, std::int64_t nx, std::optional<std::int64_t> ny,
               const std::string& solver_name, double rtol, std::int64_t max_iters,
               bool snapshots) {
    const pde::Problem problem = pde::make_problem(problem_name);
    const pde::SolverKind solver = pde::parse_solver(solver_name);
    const std::size_t cols = grid_size("nx", nx); // first, so that nx = 0 is not reported as ny
    const pde::Grid grid = pde::Grid::make(cols, grid_size("ny", ny.value_or(nx)));
    if (max_iters < 0) {
        throw std::invalid_argument("max_iters must not be negative");
    }
    pde::SolverOptions options{.rtol = rtol, .max_iters = static_cast<std::size_t>(max_iters)};

    // The hook sees w, which is 0 on the boundary. Frames show u = w + u_g. Each one is a copy,
    // because the solver keeps overwriting w.
    std::vector<std::pair<std::size_t, pde::Field2D>> frames;
    const pde::Field2D u_g = pde::boundary_lift(grid, problem);
    if (snapshots) {
        options.on_iteration = [&](std::size_t iter, const pde::Field2D& w) {
            if (std::has_single_bit(iter)) { // 1, 2, 4, 8, ...
                pde::Field2D frame = u_g;
                pde::axpy(1.0, w, frame);
                frames.emplace_back(iter, std::move(frame));
            }
        };
    }

    // Solving can take seconds and touches no Python objects, so let other Python threads run.
    pde::PipelineResult result = [&] {
        const py::gil_scoped_release release;
        return pde::run_pipeline(problem, grid, solver, options);
    }();

    // The hook cannot know which iteration is the last, so that frame is added here.
    const std::size_t iterations = result.solve.iterations;
    if (snapshots && (frames.empty() || frames.back().first != iterations)) {
        frames.emplace_back(iterations, result.u);
    }
    py::list snapshot_list;
    for (auto& [iter, frame] : frames) {
        snapshot_list.append(py::make_tuple(iter, to_numpy(std::move(frame))));
    }

    py::dict out;
    out["u"] = to_numpy(std::move(result.u));
    out["u_exact"] = to_numpy(pde::sample(grid, problem.exact));
    out["iterations"] = iterations;
    out["converged"] = result.solve.converged;
    out["final_rel_residual"] = result.solve.final_rel_residual;
    out["residual_history"] = result.solve.residual_history;
    out["error_l2"] = result.error_l2;
    out["error_max"] = result.error_max;
    out["t_solve_s"] = result.t_solve_s;
    out["snapshots"] = snapshot_list;
    return out;
}

constexpr const char* solve_doc = R"(Solve -Δu = f on the unit square with nx × ny interior points.

problem is "sine", "poly" or "mixed", solver is "cg" or "jacobi", and ny defaults to nx. The solver
stops once the relative residual is at most rtol, or after max_iters iterations.

Returns a dict:
  u, u_exact          float64 arrays of shape (ny + 2, nx + 2), boundary included. u[j, i] is the
                      value at x = i / (nx + 1), y = j / (ny + 1).
  iterations          number of iterations
  converged           False if max_iters was reached first
  final_rel_residual  ‖b − Aw‖₂ / ‖b‖₂ at the end
                      (for cg, the true value can be larger close to round-off)
  residual_history    the relative residual after each iteration
  error_l2, error_max difference between u and u_exact
  t_solve_s           time spent in the solver, in seconds
  snapshots           with snapshots=True, a list of (iteration, u at that iteration) for
                      iterations 1, 2, 4, 8, ... and the last one; otherwise empty

Raises ValueError for bad input. Not converging is not an error.)";

} // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "The C++ finite-difference solver";
    m.def("solve", &solve, solve_doc, py::arg("problem"), py::arg("nx"), py::arg("ny") = py::none(),
          py::arg("solver") = "cg", py::arg("rtol") = 1e-8, py::arg("max_iters") = 200'000,
          py::arg("snapshots") = false);
}
