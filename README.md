# PDE Solver vs PINN

[![C++](https://github.com/LukaPiljic/PDE-vs-PINN/actions/workflows/cpp.yml/badge.svg?branch=main)](https://github.com/LukaPiljic/PDE-vs-PINN/actions/workflows/cpp.yml)

This project solves the 2D Poisson equation in two ways:
1. with a classical finite-difference solver in C++20
2. with a physics-informed neural network (PINN) in PyTorch

The goal is to compare both on accuracy, runtime and data
needs.

> **Status: work in progress.** The C++ solver, which can use several threads, and an app to explore it are
> complete. The PINN comes next.

## The problem

−Δu = f on the unit square, with u = g on the boundary. The solver uses the 5-point stencil on an nx × ny grid of
interior points and never stores the matrix. The linear system is solved with Jacobi or Conjugate Gradient (CG).

Two test problems have a known solution, so the error can be measured exactly:

| Problem | Exact solution u |
|---|---|
| `sine` | sin(πx) sin(πy) |
| `poly` | x(1−x) y(1−y) |

## Results

![Error and iteration count against grid spacing](docs/images/convergence.png)

The error shrinks like h², as expected for this stencil: halving the grid spacing makes it four times smaller. The
number of iterations grows like h⁻² for Jacobi but only like h⁻¹ for CG, which makes a large difference on fine grids
(`poly`, relative tolerance 1e-10):

| Grid | Jacobi iterations | CG iterations |
|---|---|---|
| 15 × 15 | 1,185 | 28 |
| 63 × 63 | 19,057 | 120 |
| 255 × 255 | 304,976 | 488 |

To repeat the measurement (about half a minute; needs [uv](https://docs.astral.sh/uv/) for the plot):

```bash
scripts/sweep_convergence.sh
uv run scripts/plot_convergence.py results/<machine>/<date>/convergence
```

## Solver explorer

A small web app that runs the C++ solver and shows how Jacobi and CG converge:

![Jacobi and CG side by side, from the first iteration until both have converged](docs/images/explorer.gif)

Both solvers start from zero on the same 63 × 63 grid. CG is done after 103 iterations, Jacobi after 15,236. The app
also shows the residual history, solve times, and the error against the exact solution.

You need [uv](https://docs.astral.sh/uv/) and GCC 13+ or Clang 17+. The first `uv sync` compiles the solver and
downloads the Python packages, including the CPU version of PyTorch for the later PINN.

```bash
cd python
uv sync
uv run streamlit run src/pdepinn/app/explorer.py
```

Start it from `python/`, because Streamlit looks for its theme there.

## Quick start

You need CMake 3.28 or newer, Ninja, and GCC 13+ or Clang 17+. Clang also needs its OpenMP runtime (`libomp-18-dev` for
Clang 18 on Ubuntu). To build without OpenMP, use the `serial` preset. The first configure downloads CLI11 and GoogleTest.

```bash
cmake --preset release
cmake --build --preset release
build/release/cpp/apps/pde_solve --nx 63 --problem sine --solver cg --out-dir out/
```

This writes two files to `out/`:

- `solution.npy`: u at all grid points including the boundary. In NumPy, `u[j, i]` is the value at (x_i, y_j).
- `summary.json`: the input, iteration count, errors, timings, compiler and git commit.

| Exit code | Meaning |
|---|---|
| 0 | converged |
| 1 | bad input or another error |
| 2 | not converged: `summary.json` is written, `solution.npy` is not |

`pde_solve --help` lists all options.

## Test

```bash
cmake --workflow --preset dev    # configure, build and test
cmake --workflow --preset asan   # the same with address and undefined-behaviour sanitizers
ctest --preset dev -L convergence
cd python && uv run pytest       # Python tests
```

## Layout

| Path | Contents |
|---|---|
| `cpp/` | C++ solver library, the `pde_solve` and `pde_bench` command-line apps, and tests |
| `scripts/` | Convergence sweep, thread sweep, STREAM and plots |
| `results/` | Summarised results, one directory per machine and date |
| `docs/` | Theory and images |
| `python/` | Solver explorer app and the Python bindings to the C++ solver; the PINN will follow |

## License

[MIT](LICENSE)
