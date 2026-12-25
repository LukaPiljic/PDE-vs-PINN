"""Runs solves for the app and returns plain data. Imports no UI or plotting library."""

from dataclasses import dataclass

import numpy as np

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


def run(problem: str, n: int, solver: str, rtol: float) -> FdResult:
    """Solve on an n × n grid."""
    raise NotImplementedError


def compare(problem: str, n: int, rtol: float) -> dict[str, FdResult]:
    """Solve the same system with both solvers. The keys are "jacobi" and "cg"."""
    raise NotImplementedError


def frame_at(result: FdResult, iteration: int) -> tuple[int, np.ndarray]:
    """Return the newest frame that is not newer than iteration."""
    raise NotImplementedError
