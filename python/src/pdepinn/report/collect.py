"""Collects the runs of pde_solve and pinn-train into one table with one row per run.

Usage: python -m pdepinn.report.collect <directory> <output.csv>

Reads every summary.json below the directory. Both programs write the keys in SHARED with the same
meaning. The other keys belong to one of them, and their cells are empty for the other one.

Columns that are not in summary.json, as defined in docs/experiments.md:
  run           directory of the run, relative to <directory>
  method        "jacobi", "cg" or "pinn". It replaces the key solver.
  rel_error_l2  error_l2 divided by the same norm of the exact solution
  cost_s        the time that counts: setup, solve and reconstruction for FD, training for the PINN
"""

import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from pdepinn.evaluate import l2_error_h, predict_on_grid
from pdepinn.problems import make_problem

SHARED = ("problem", "nx", "ny", "threads", "error_l2", "error_max", "git_sha", "timestamp_utc")
_COST = {  # the times that add up to cost_s
    "fd": ("t_setup_s", "t_solve_s", "t_reconstruct_s"),
    "pinn": ("t_train_s",),
}


@cache
def _exact_norm(problem: str, nx: int, ny: int) -> float:
    x, y = np.linspace(0, 1, nx + 2), np.linspace(0, 1, ny + 2)
    exact = predict_on_grid(make_problem(problem).exact, x, y)
    return l2_error_h(exact, np.zeros_like(exact), x, y)


def _row(path: Path, directory: Path) -> dict[str, object]:
    summary = json.loads(path.read_text())
    cost = _COST["fd" if "solver" in summary else "pinn"]
    missing = [key for key in (*SHARED, *cost) if key not in summary]
    if missing:
        raise ValueError(f"{path} is not from pde_solve or pinn-train, it has no {missing}")
    error = summary["error_l2"]  # None if the training diverged
    norm = _exact_norm(summary["problem"], summary["nx"], summary["ny"])
    return {
        "run": path.parent.relative_to(directory).as_posix(),
        "method": summary.pop("solver", "pinn"),
        **{key: summary[key] for key in SHARED},
        "rel_error_l2": None if error is None else error / norm,
        "cost_s": sum(summary[key] for key in cost),
        **summary,
    }


def collect(directory: Path) -> pd.DataFrame:
    """Return one row per summary.json below directory, sorted by its path."""
    rows = [_row(path, directory) for path in sorted(directory.glob("**/summary.json"))]
    if not rows:
        raise ValueError(f"no summary.json found below {directory}")
    columns = dict.fromkeys(key for row in rows for key in row)  # a set would lose the order
    # pd.array keeps integers and booleans as such when values are missing. DataFrame(rows) would
    # turn them into floats and objects.
    return pd.DataFrame({key: pd.array([row.get(key) for row in rows]) for key in columns})


def read_results(path: Path) -> pd.DataFrame:
    """Read the CSV with the same values and types that collect returned."""
    return pd.read_csv(
        path,
        dtype={"git_sha": "string"},  # 12e4567 would become a number
        dtype_backend="numpy_nullable",
    )


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python -m pdepinn.report.collect <directory> <output.csv>")
    directory, output = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        results = collect(directory)
    except ValueError as error:
        sys.exit(f"error: {error}")
    results.to_csv(output, index=False)
    print(f"Wrote {len(results)} runs to {output}")


if __name__ == "__main__":
    main()
