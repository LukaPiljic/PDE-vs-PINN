"""Evaluates a network and measures errors on the grid of the C++ solver.

The norms are the same as norm_l2 and norm_max in cpp/src/kernels.cpp: they use only the interior
points. Arrays are indexed [j, i] and include the boundary.
"""

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

from pdepinn.io import FdRun
from pdepinn.problems import Problem


def l2_error_h(u: np.ndarray, exact: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Return sqrt(hx hy Σ (u - exact)²)."""
    hx, hy = x[1] - x[0], y[1] - y[0]
    error = (u - exact)[1:-1, 1:-1]
    return float(np.sqrt(hx * hy * np.sum(error**2)))


def max_error(u: np.ndarray, exact: np.ndarray) -> float:
    """Return the largest |u - exact|."""
    return float(np.abs(u - exact)[1:-1, 1:-1].max())


def predict_on_grid(model: Callable[[Tensor], Tensor], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the values of model at all grid points as float64, indexed u[j, i].

    model is a network or any other function from points (N, 2) to values (N, 1).
    """
    # With "xy", the first axis of both arrays belongs to y. This gives the order [j, i].
    points = np.stack(np.meshgrid(x, y, indexing="xy"), axis=-1).reshape(-1, 2)
    xy = torch.from_numpy(points)
    if isinstance(model, nn.Module):
        xy = xy.to(next(model.parameters()))  # the dtype and device of the weights
    with torch.no_grad():
        u = model(xy)
    return u.cpu().double().numpy().reshape(len(y), len(x))


def evaluate(model: Callable[[Tensor], Tensor], run: FdRun, problem: Problem) -> dict[str, float]:
    """Compare model with the exact solution and with the solution of the C++ solver.

    error_l2 and error_max are the errors against the exact solution, as in summary.json. diff_l2
    is the distance to run.u.
    """
    u = predict_on_grid(model, run.x, run.y)
    exact = predict_on_grid(problem.exact, run.x, run.y)
    return {
        "error_l2": l2_error_h(u, exact, run.x, run.y),
        "error_max": max_error(u, exact),
        "diff_l2": l2_error_h(u, run.u, run.x, run.y),
    }
