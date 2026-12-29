# Contributing

Bug reports, questions and pull requests are welcome. For a larger change, please open an issue first, so that we can
agree on the direction before you spend time on it.

## Build

The [quick start](README.md#quick-start) lists what you need for the C++ part. The Python part needs
[uv](https://docs.astral.sh/uv/), which installs the rest. Then set up the git hooks once per clone. They format C++ and
Python code and stop commits that contain secrets:

```bash
uvx pre-commit install
```

## Test

```bash
cmake --workflow --preset dev                  # C++: configure, build and test
cmake --workflow --preset asan                 # the same with sanitizers
cd python && uv run pytest -m "not slow"       # Python
uvx pre-commit run --all-files                 # formatting
```

- Write the test first, and see it fail for the right reason.
- Test geometry on grids that are not square, such as 7 × 13. Square grids hide swapped axes.
- In NumPy, `u[j, i]` is the value at (x_i, y_j).
- If you change a kernel or a solver, also run the C++ tests with `OMP_NUM_THREADS=1` and `OMP_NUM_THREADS=4`.

## Commits and pull requests

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), for example
`feat(solver): add red-black Gauss-Seidel`.

- Types: `feat`, `fix`, `test`, `refactor`, `perf`, `docs`, `build`, `ci`, `chore`
- Scopes: `core`, `solver`, `io`, `app`, `omp`, `bench`, `scripts`, `pinn`, `report`

Keep a pull request to one topic, and add a line to the *Unreleased* part of [CHANGELOG.md](CHANGELOG.md) if users will
notice the change.

## Measurements

Times only count if they were measured on a quiet machine, with one run at a time. The rules are in
[docs/experiments.md](docs/experiments.md). Commit the CSV files and `env.json` from `results/`, but not `raw/`, which git ignores.
