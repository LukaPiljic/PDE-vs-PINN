"""Measures errors on the grid of the C++ solver.

The norms are the same as norm_l2 and norm_max in cpp/src/kernels.cpp: they use only the interior
points. Arrays are indexed [j, i] and include the boundary.
"""

import numpy as np


def l2_error_h(u: np.ndarray, exact: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Return sqrt(hx hy Σ (u - exact)²)."""
    hx, hy = x[1] - x[0], y[1] - y[0]
    error = (u - exact)[1:-1, 1:-1]
    return float(np.sqrt(hx * hy * np.sum(error**2)))


def max_error(u: np.ndarray, exact: np.ndarray) -> float:
    """Return the largest |u - exact|."""
    return float(np.abs(u - exact)[1:-1, 1:-1].max())
