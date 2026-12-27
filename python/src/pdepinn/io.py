"""Loads the output of the C++ solver."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FdRun:
    """One run of pde_solve. The arrays include the boundary."""

    u: np.ndarray  # (ny + 2, nx + 2), float64, indexed u[j, i]
    x: np.ndarray  # (nx + 2,), x[i] = i * hx
    y: np.ndarray  # (ny + 2,), y[j] = j * hy
    meta: dict  # summary.json


def load_run(run_dir: Path) -> FdRun:
    """Load solution.npy and summary.json from the --out-dir of pde_solve."""
    summary_path, solution_path = run_dir / "summary.json", run_dir / "solution.npy"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found: is this the --out-dir of pde_solve?")
    if not solution_path.exists():
        raise FileNotFoundError(
            f"{solution_path} not found: pde_solve does not write it if it did not converge"
        )
    meta = json.loads(summary_path.read_text())
    missing = [key for key in ("nx", "ny", "problem") if key not in meta]
    if missing:
        raise ValueError(f"{summary_path} is incomplete, it has no {missing}")
    try:
        u = np.load(solution_path)
    except (EOFError, ValueError) as error:  # an empty or a damaged file
        raise ValueError(f"cannot read {solution_path}: {error}") from error
    nx, ny = meta["nx"], meta["ny"]
    if u.shape != (ny + 2, nx + 2):
        raise ValueError(
            f"{solution_path} has shape {u.shape}, but summary.json says {(ny + 2, nx + 2)}"
        )
    return FdRun(u=u, x=np.linspace(0, 1, nx + 2), y=np.linspace(0, 1, ny + 2), meta=meta)
