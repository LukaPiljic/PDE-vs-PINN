# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The app compared the training time of the saved PINN with a CG run on another computer and a coarser grid. It now
  shows the measured comparison, the same numbers as in the report, and starts with 127 points per side.
- The time of the PINN was cut off at the right edge of the race.

## [1.0.0] - 2026-12-29

The comparison of both methods (milestone 4). At the same accuracy, CG is about 44,000 times faster than training the
best PINN on `mixed`, and about 3,700 times faster on `sine`.

### Added

- Test problem `mixed`, on which CG has to work and the stencil has an error. `sine` and `poly` each lack one of the
  two. It is available in `pde_solve`, `pinn-train` and the solver explorer.
- `docs/experiments.md`, the rules of the comparison between both methods, and `experiments/m4.toml`, its runs.
- `scripts/run_experiments.py`, which does all these runs and continues after an interruption.
- `pdepinn.report.collect`, which gathers the results of both programs in one CSV.
- `Makefile` with `make experiments` and `make figures`.
- `scripts/plot_error_vs_time.py`, which plots the error of all methods against their time.
- Noisy observations of u as training data: `--n-obs`, `--obs-noise` and `--lam-data` of `pinn-train`. `--n-int 0`
  leaves the equation out.
- `docs/report.md`, the report on the comparison.
- `make data-needs`, which measures how many interior points and observations the PINN needs, and
  `scripts/plot_collocation.py` and `scripts/plot_observations.py`, which plot the results.
- `python/streamlit_app.py` and `packages.txt`, which Streamlit Community Cloud needs to host the app, and
  `docs/deployment.md`, which explains how.
- The app shows the comparison, puts a trained PINN next to CG and Jacobi, and trains a small PINN live.
- A 3D surface of the solution and the error in the app, and a dark theme.
- `make app-data`, which saves the trained PINNs for the app.
- The results of the comparison, a thread sweep and STREAM, with their figures.
- A [project page](https://lukapiljic.github.io/PDE-vs-PINN/), `CONTRIBUTING.md`, `CITATION.cff` and issue forms.
- A GitHub Actions workflow that searches the whole history for secrets.

### Changed

- The app is started from the root of the repository with
  `uv run --project python streamlit run python/streamlit_app.py`. Its theme moved there too.
- The app has a new design: one page without tabs that opens with a finished race between the methods.
- The Python module compiles with GCC 10, the compiler of Streamlit Community Cloud.

## [0.3.0] - 2026-12-27

The PINN (milestone 3).

### Added

- `pinn-train` command. It trains a PINN with Adam and then L-BFGS, and measures its error on the grid of a
  `pde_solve` run.
- Hard and soft boundary conditions, and uniform and Sobol points.
- `pdepinn.io.load_run`, which loads the output of `pde_solve`, and the same error norms as in C++.
- Scripts for a PINN sweep over boundary conditions, samplers and seeds, and for its table and figures.
- Tests for the scripts, and one for the whole chain from `pde_solve` to the CSV of a sweep.

### Changed

- CG stops and reports that it did not converge when round-off keeps the residual above `rtol`. Before, it used all
  iterations. This affects the default `rtol` from about 2000 × 2000 points.
- The `asan` preset fails on undefined behaviour. Before, it only printed a message.

### Security

- `python/.streamlit/secrets.toml` is ignored by git.
- GitHub Actions are pinned to commit hashes, and the workflows do not keep the checkout's credentials.

## [0.2.0] - 2026-12-26

The solver on several threads (milestone 2), and an app to explore it.

### Added

- OpenMP in the vector kernels, the 5-point operator and both solvers. The number of threads comes from
  `OMP_NUM_THREADS`. Grids below 250,000 interior points use one thread, because more would make them slower.
- `serial` CMake preset, which builds without OpenMP.
- `pde_bench` command-line app. It measures single kernels and whole solves and writes `bench.json`.
- `cg_fused`, an experimental CG that starts its threads once per solve. Only `pde_bench` uses it.
- Scripts for a thread sweep, the machine's description, the STREAM benchmark and scaling plots.
- Manually started GitHub Actions workflow for the thread sweep.
- Solver explorer, a Streamlit app that compares Jacobi and CG and shows the solution and its error.
- `pdepinn` Python package. Its extension module `pdepinn._core` calls the C++ solver directly.
- `on_iteration` hook in `SolverOptions`, called after every iteration.
- GitHub Actions workflow for the Python side.

### Changed

- `summary.json` contains the number of threads available to the run. Before, it was always 1.
- `Field2D` fills its memory with the same threads that later work on it.
- The solvers are about 10 times faster, because the compiler can now inline access to `Field2D` values.

## [0.1.0] - 2026-12-24

The serial C++ solver (milestone 1).

### Added

- `Grid` and `Field2D`: a uniform nx × ny grid on the unit square and row-major storage for its values.
- Matrix-free 5-point operator for −Δu, with lifting for non-zero boundary values.
- Jacobi and Conjugate Gradient solvers behind a common `solve()` interface.
- Test problems `sine` and `poly` with known exact solutions, and norms to measure the error.
- `pde_solve` command-line app. It writes the solution as `solution.npy` and the run's metadata as `summary.json`.
- Convergence sweep and plot scripts. They confirm second-order accuracy.
- Unit, convergence and command-line tests, also run with address and undefined-behaviour sanitizers.
- GitHub Actions workflow with GCC 13, Clang 18, sanitizers, clang-tidy and a format check.

[Unreleased]: https://github.com/LukaPiljic/PDE-vs-PINN/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/LukaPiljic/PDE-vs-PINN/compare/v0.3.0...v1.0.0
[0.3.0]: https://github.com/LukaPiljic/PDE-vs-PINN/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/LukaPiljic/PDE-vs-PINN/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/LukaPiljic/PDE-vs-PINN/releases/tag/v0.1.0
