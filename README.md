# PDE Solver vs PINN

This project solves the 2D Poisson equation in two ways: 
1. with a classical finite-difference solver in C++20
2. with a physics-informed neural network (PINN) in PyTorch

The goal is to compare both on accuracy, runtime and data
needs.

> **Status: work in progress.** Currently building Milestone 1.

## Build

<!-- TODO (M1-PR 1): check these commands once the presets exist -->

Planned requirements: CMake 3.28 or newer, Ninja, and GCC 13+ or Clang 17+.

```bash
cmake --preset dev
cmake --build --preset dev
```

## Test

<!-- TODO (M1-PR 1): check this command once the first test exists -->

```bash
ctest --preset dev
```

## Layout

<!-- TODO (M1-PR 14): update to match the real structure -->

Planned structure:

| Path | Contents |
|---|---|
| `cpp/` | C++ solver, command-line app and tests |
| `python/` | PINN, evaluation and visual app |
| `scripts/` | Benchmark and plotting scripts |
| `results/` | Summarised benchmark results |
| `docs/` | Theory, design decisions and reports |

## License

[MIT](LICENSE):
