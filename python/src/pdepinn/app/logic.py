"""Solves and trains for the app and returns plain data. Imports no UI or plotting library."""

import csv
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pdepinn import _core
from pdepinn.evaluate import l2_error_h, max_error, predict_on_grid
from pdepinn.problems import make_problem
from pdepinn.report.collect import read_results
from pdepinn.train import TrainConfig, train_steps

# Largest n offered per solver. Jacobi at n = 255 would need about 244,000 iterations.
MAX_N = {"jacobi": 127, "cg": 255}
# Largest settings of a live training, so that a small server can do it.
LIVE_CAPS = {"width": 32, "depth": 4, "n_int": 1024, "adam_steps": 2000, "lbfgs_steps": 200}


@dataclass(frozen=True)
class Result:
    """One solution on one grid, whatever method computed it. Arrays are indexed [j, i]."""

    method: str  # "jacobi" | "cg" | "pinn"
    problem: str
    x: np.ndarray  # (nx + 2,)
    y: np.ndarray  # (ny + 2,)
    u: np.ndarray  # (ny + 2, nx + 2)
    error: np.ndarray  # |u - u_exact|, same shape
    error_l2: float
    error_max: float
    time_s: float  # finite differences: solve time; PINN: training time


@dataclass(frozen=True)
class FdResult(Result):
    """A finite-difference solve."""

    iterations: int
    converged: bool
    residual_history: list[float]  # after iteration 1, 2, ...
    frames: list[tuple[int, np.ndarray]]  # (iteration, u), in increasing order


@dataclass(frozen=True)
class PinnResult(Result):
    """A trained network, evaluated on a grid."""

    loss_history: list[tuple[int, float]]  # (training step, loss), starts at step 0
    t_infer_s: float  # one evaluation on the grid
    n_params: int


@dataclass(frozen=True)
class Progress:
    """A training that is still running."""

    step: int
    total: int
    phase: str  # "adam" or "lbfgs"
    result: PinnResult  # what the network can do now


def check_size(n: int, solver: str) -> None:
    """Raise ValueError if the app does not offer this n for this solver."""
    if solver not in MAX_N:
        raise ValueError(f"unknown solver {solver!r}, expected one of {sorted(MAX_N)}")
    if not 1 <= n <= MAX_N[solver]:
        raise ValueError(f"n must be between 1 and {MAX_N[solver]} for {solver}, got {n}")


def run(problem: str, n: int, solver: str, rtol: float) -> FdResult:
    """Solve on an n × n grid."""
    check_size(n, solver)
    raw = _core.solve(problem, n, solver=solver, rtol=rtol, snapshots=True)
    nodes = np.linspace(0, 1, n + 2)
    return FdResult(
        method=solver,
        problem=problem,
        x=nodes,
        y=nodes,
        u=raw["u"],
        error=np.abs(raw["u"] - raw["u_exact"]),
        error_l2=raw["error_l2"],
        error_max=raw["error_max"],
        time_s=raw["t_solve_s"],
        iterations=raw["iterations"],
        converged=raw["converged"],
        residual_history=raw["residual_history"],
        frames=raw["snapshots"],
    )


def compare(problem: str, n: int, rtol: float) -> dict[str, FdResult]:
    """Solve the same system with both solvers. The keys are "jacobi" and "cg"."""
    return {solver: run(problem, n, solver, rtol) for solver in ("jacobi", "cg")}


def frame_at(result: FdResult, iteration: int) -> tuple[int, np.ndarray]:
    """Return the newest frame that is not newer than iteration."""
    return max((f for f in result.frames if f[0] <= iteration), key=lambda f: f[0])


def latest_comparison(results: Path) -> Path | None:
    """Return the newest <machine>/<date>/m4 below results that has a results.csv."""
    found = [path.parent for path in results.glob("*/*/m4/results.csv")]
    return max(found, key=lambda directory: directory.parent.name, default=None)


def load_runs(comparison: Path) -> pd.DataFrame:
    """Return the runs of the comparison, one per row."""
    return read_results(comparison / "results.csv")


def load_saved(comparison: Path) -> dict[str, PinnResult]:
    """Return the trained PINN of every problem that make app-data has saved."""
    runs = [load_pinn(path.parent) for path in sorted(comparison.glob("app/*/summary.json"))]
    return {result.problem: result for result in runs}


def load_pinn(run_dir: Path) -> PinnResult:
    """Load the --out-dir of pinn-train."""
    summary = json.loads((run_dir / "summary.json").read_text())
    u = np.load(run_dir / "u_pinn.npy")
    nx, ny = summary["nx"], summary["ny"]
    if u.shape != (ny + 2, nx + 2):
        raise ValueError(f"u_pinn.npy in {run_dir} has shape {u.shape}, not {(ny + 2, nx + 2)}")
    x, y = np.linspace(0, 1, nx + 2), np.linspace(0, 1, ny + 2)
    with (run_dir / "history.csv").open(newline="") as file:
        loss_history = [(int(row["step"]), float(row["loss"])) for row in csv.DictReader(file)]
    return PinnResult(
        method="pinn",
        problem=summary["problem"],
        x=x,
        y=y,
        u=u,
        error=np.abs(u - predict_on_grid(make_problem(summary["problem"]).exact, x, y)),
        error_l2=summary["error_l2"],
        error_max=summary["error_max"],
        time_s=summary["t_train_s"],
        loss_history=loss_history,
        t_infer_s=summary["t_infer_s"],
        n_params=summary["n_params"],
    )


def check_live(cfg: TrainConfig) -> None:
    """Raise ValueError if the app does not offer a live training with these settings."""
    for name, cap in LIVE_CAPS.items():
        if getattr(cfg, name) > cap:
            raise ValueError(f"{name} must be at most {cap}, got {getattr(cfg, name)}")
    if cfg.n_obs > 0:
        raise ValueError("n_obs must be 0, a live training uses the equation alone")


def train_streaming(cfg: TrainConfig, n: int = 63) -> Iterator[Progress]:
    """Train a small PINN. Evaluate it on an n × n grid every cfg.log_every steps."""
    check_live(cfg)  # here and not in the generator, which would only run at the first update
    return _updates(cfg, n)


def _updates(cfg: TrainConfig, n: int) -> Iterator[Progress]:
    nodes = np.linspace(0, 1, n + 2)
    exact = predict_on_grid(make_problem(cfg.problem).exact, nodes, nodes)
    for model, history in train_steps(cfg):
        start = time.perf_counter()
        u = predict_on_grid(model, nodes, nodes)
        t_infer_s = time.perf_counter() - start
        result = PinnResult(
            method="pinn",
            problem=cfg.problem,
            x=nodes,
            y=nodes,
            u=u,
            error=np.abs(u - exact),
            error_l2=l2_error_h(u, exact, nodes, nodes),
            error_max=max_error(u, exact),
            time_s=history.wall_s[-1],
            loss_history=list(zip(history.step, history.loss, strict=True)),
            t_infer_s=t_infer_s,
            n_params=sum(p.numel() for p in model.parameters()),
        )
        total = cfg.adam_steps + cfg.lbfgs_steps
        yield Progress(history.step[-1], total, history.phase[-1], result)
