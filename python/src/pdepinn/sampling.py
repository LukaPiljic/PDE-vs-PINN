"""Random points at which the network is trained, and noisy observations of u.

The points of sample_interior and sample_boundary are float32. Converting them to float64 is exact,
so both precisions can train on the same points.
"""

import math
from typing import Literal, NamedTuple

import numpy as np
import torch
from torch import Tensor

# The distance from 1 to the next smaller float32
EPS = 2.0**-24


class Observations(NamedTuple):
    """Values of u that were measured at a few points."""

    xy: Tensor  # (N, 2)
    u: Tensor  # (N, 1)


def sample_interior(n: int, method: Literal["uniform", "sobol"], seed: int) -> Tensor:
    """Return n points in the open unit square, with shape (n, 2).

    Sobol points cover the square more evenly than uniform ones. They need a power of 2 for n.
    """
    _check_count("n", n)
    if method == "uniform":
        generator = torch.Generator().manual_seed(seed)
        points = torch.rand(n, 2, dtype=torch.float32, generator=generator)
    elif method == "sobol":
        if n.bit_count() != 1:
            above = 2 ** n.bit_length()
            raise ValueError(
                f"Sobol points are only balanced if n is a power of 2, got {n}: "
                f"use {above // 2} or {above}"
            )
        # Scrambling makes the points depend on the seed. Without it, the first one is (0, 0).
        engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
        points = engine.draw(n, dtype=torch.float32)
    else:
        raise ValueError(f"unknown method {method!r}, expected 'uniform' or 'sobol'")
    return _inside(points)


def sample_boundary(n_per_edge: int, seed: int) -> Tensor:
    """Return uniform random points on the edges x = 0, x = 1, y = 0 and y = 1, in this order.

    The shape is (4 * n_per_edge, 2). No point is in a corner.
    """
    _check_count("n_per_edge", n_per_edge)
    generator = torch.Generator().manual_seed(seed)
    t = _inside(torch.rand(4, n_per_edge, dtype=torch.float32, generator=generator))
    zero, one = torch.zeros_like(t[0]), torch.ones_like(t[0])
    edges = [(zero, t[0]), (one, t[1]), (t[2], zero), (t[3], one)]
    return torch.cat([torch.stack(edge, dim=1) for edge in edges])


def sample_observations(
    u: np.ndarray, x: np.ndarray, y: np.ndarray, n: int, noise: float, seed: int
) -> Observations:
    """Observe u at n different interior points of the grid, with Gaussian noise added.

    u is indexed u[j, i] and includes the boundary, as in FdRun. noise is the standard deviation, in
    the unit of u. The result is float64. The same seed gives the same points for every noise, and
    noise that differs only by its scale.
    """
    _check_count("n", n)
    if not 0 <= noise < math.inf:  # the comparison is also false for NaN
        raise ValueError(f"noise must be a number from 0 upwards, got {noise}")
    rows, columns = len(y) - 2, len(x) - 2
    if n > rows * columns:
        raise ValueError(f"cannot observe {n} points, the grid has only {rows * columns}")
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(rows * columns, generator=generator)[:n].numpy()
    j, i = chosen // columns + 1, chosen % columns + 1
    error = noise * torch.randn(n, 1, dtype=torch.float64, generator=generator)
    return Observations(
        torch.from_numpy(np.stack([x[i], y[j]], axis=1)), torch.from_numpy(u[j, i][:, None]) + error
    )


def _check_count(name: str, n: int) -> None:
    if n < 1:
        raise ValueError(f"{name} must be at least 1, got {n}")


def _inside(points: Tensor) -> Tensor:
    """Move coordinates off 0 and 1. Both occur now and then, 1 because of rounding to float32."""
    return points.clamp(EPS, 1 - EPS)
