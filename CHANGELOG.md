# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/LukaPiljic/PDE-vs-PINN/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/LukaPiljic/PDE-vs-PINN/releases/tag/v0.1.0
