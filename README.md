# PDE Solver vs PINN

[![C++](https://github.com/LukaPiljic/PDE-vs-PINN/actions/workflows/cpp.yml/badge.svg?branch=main)](https://github.com/LukaPiljic/PDE-vs-PINN/actions/workflows/cpp.yml)
[![Python](https://github.com/LukaPiljic/PDE-vs-PINN/actions/workflows/python.yml/badge.svg?branch=main)](https://github.com/LukaPiljic/PDE-vs-PINN/actions/workflows/python.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Try it live](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pde-vs-pinn-qmr2y7xm55cvpnhewtskl4.streamlit.app/)

This project solves the 2D Poisson equation in two ways:
1. with a classical finite-difference solver in C++20
2. with a physics-informed neural network (PINN) in PyTorch

The goal is to compare both on accuracy, runtime and data
needs.

![Relative error against wall-clock time for finite differences and the PINN, on two problems](docs/images/error_vs_time.png)

At the same accuracy, Conjugate Gradient (CG) is about 44,000 times faster than training the best PINN on the problem
`mixed`, and about 3,700 times faster on `sine`. Finer grids also make the finite-difference error smaller at a
predictable rate, while training the PINN for 22,000 instead of 5,500 steps makes its error at most 2.2 times smaller.
The [report](docs/report.md) explains why, and where a PINN is worth it. The
[project page](https://lukapiljic.github.io/PDE-vs-PINN/) shows the race at real speed.

> **Status:** the C++ solver, the PINN, the comparison and the app are complete.

## Contents

- [The problem](#the-problem)
- [Results](#results)
- [The PINN](#the-pinn)
- [The comparison](#the-comparison)
- [Solver explorer](#solver-explorer)
- [Quick start](#quick-start)
- [Test](#test)
- [Layout](#layout)
- [What I learned](#what-i-learned)
- [Contributing](#contributing)
- [License](#license)

## The problem

−Δu = f on the unit square, with u = g on the boundary. The solver uses the 5-point stencil on an nx × ny grid of
interior points and never stores the matrix. The linear system is solved with Jacobi or Conjugate Gradient (CG).

Three test problems have a known solution, so the error can be measured exactly:

| Problem | Exact solution u |
|---|---|
| `sine` | sin(πx) sin(πy) |
| `poly` | x(1−x) y(1−y) |
| `mixed` | x(1−x) y(1−y) + sin(2πx) sin(2πy) / 160 |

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

## The PINN

`pinn-train` trains a network on the equation alone and then compares it with a run of `pde_solve` on the same grid. The
boundary condition is either built into the network (hard) or part of the loss with a weight λ (soft). Error on `sine`
with a 63 × 63 grid, mean ± standard deviation over 3 seeds:

| Boundary condition | L2 error, uniform points | L2 error, Sobol points |
|---|---|---|
| hard | 1.7e-6 ± 5e-7 | **1.3e-6 ± 7e-8** |
| soft, λ = 1 | 8.4e-4 ± 2e-4 | 7.3e-4 ± 1e-4 |
| soft, λ = 10 | 1.6e-4 ± 4e-5 | 1.5e-4 ± 4e-5 |
| soft, λ = 100 | 5.1e-5 ± 2e-6 | 5.0e-5 ± 1e-5 |

![Where the best configuration is wrong, for each of its 3 seeds](docs/images/pinn_error.png)

To train one network with the default settings, which takes several minutes on a laptop CPU, first build `pde_solve` as
in the [quick start](#quick-start). Then:

```bash
build/release/cpp/apps/pde_solve --nx 63 --problem sine --out-dir out/fd
uv run --project python pinn-train --eval-run out/fd --out-dir out/pinn --threads 4
```

`out/pinn/` then contains the errors, times and settings (`summary.json`), the network's values on the grid
(`u_pinn.npy`), the losses during training (`history.csv`) and the weights (`model.pt`). `pinn-train --help` lists all
options. To repeat the whole table (24 runs, about an hour):

```bash
scripts/sweep_pinn.sh
uv run --project python scripts/plot_pinn.py results/<machine>/<date>/pinn
```

## The comparison

The results are in the [report](docs/report.md). [docs/experiments.md](docs/experiments.md) explains what is compared
and how. To run everything, which takes a few hours on a quiet machine:

```bash
make experiments
```

This writes `results.csv`, with one row per run, to `results/<machine>/<date>/m4/`. If you stop it, the same command
continues where it was. `make figures` draws the convergence plot above and the plot of error against time from the
existing results, without running anything. `make data-needs` and `make figures` do the same for two experiments with
the PINN alone: how many interior points it needs, and how well it reconstructs u from noisy observations.

`make app-data` copies the best trained PINNs to `results/<machine>/<date>/m4/app/`, where the
[app](#solver-explorer) finds them. Commit them together with `results.csv`.

## Solver explorer

A small web app in which CG, Jacobi and the PINN race against each other on the same problem. It also shows how both
solvers converge. [Try it live](https://pde-vs-pinn-qmr2y7xm55cvpnhewtskl4.streamlit.app/), or start it on your own computer as described below.

![Jacobi and CG side by side, from the first iteration until both have converged](docs/images/explorer.gif)

Both solvers start from zero on the same 63 × 63 grid. CG is done after 103 iterations, Jacobi after 15,236. The app
also trains a small PINN live, maps the error of each method, and shows the solution as a 3D surface that you can turn.

You need [uv](https://docs.astral.sh/uv/) and GCC 13+ or Clang 17+. The first start compiles the solver and
downloads the Python packages, including the CPU version of PyTorch for the PINN.

```bash
uv run --project python streamlit run python/streamlit_app.py
```

Start it from the root of the repository, because Streamlit looks for its theme there. The
fonts are [Barlow and Barlow Condensed](python/static/), under the SIL Open Font License.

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
cd python && uv run pytest       # Python tests; add -m "not slow" to skip the one that takes minutes
```

## Layout

| Path | Contents |
|---|---|
| `cpp/` | C++ solver library, the `pde_solve` and `pde_bench` command-line apps, and tests |
| `scripts/` | Convergence, thread and PINN sweeps, the comparison, STREAM and plots |
| `experiments/` | The runs of the comparison and of the experiments on data needs |
| `results/` | Summarised results, one directory per machine and date |
| `docs/` | Theory, the design of the comparison, its report, how the app is hosted, images, and the project page |
| `python/` | The PINN, the solver explorer app and the Python bindings to the C++ solver |

## What I learned

TODO upload Goodnotes files

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) explains how to build, test and write commits. To cite this project, see
[CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
