"""Runs solves for the app and returns plain data. Imports no UI or plotting library."""

from dataclasses import dataclass

import numpy as np

from pdepinn import _core

# Largest n offered per solver. Jacobi at n = 255 would need about 244,000 iterations.
MAX_N = {"jacobi": 127, "cg": 255}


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
