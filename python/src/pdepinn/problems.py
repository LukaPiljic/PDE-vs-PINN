"""The test problems, the same as in C++ (cpp/src/problems.cpp)."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Problem:
    """-Δu = f on the unit square with a known solution, which also gives the boundary values.

    The functions take points of shape (N, 2) and return values of shape (N, 1).
    """

    name: str
    exact: Callable[[Tensor], Tensor]  # u
    rhs: Callable[[Tensor], Tensor]  # f = -Δu


def _sine_exact(xy: Tensor) -> Tensor:
    x, y = xy[:, :1], xy[:, 1:]
    return torch.sin(math.pi * x) * torch.sin(math.pi * y)


def _sine_rhs(xy: Tensor) -> Tensor:
    return 2 * math.pi**2 * _sine_exact(xy)


def _poly_exact(xy: Tensor) -> Tensor:
    x, y = xy[:, :1], xy[:, 1:]
    return x * (1 - x) * y * (1 - y)


def _poly_rhs(xy: Tensor) -> Tensor:
    x, y = xy[:, :1], xy[:, 1:]
    return 2 * (y * (1 - y) + x * (1 - x))


def _mixed_sine(xy: Tensor) -> Tensor:
    x, y = xy[:, :1], xy[:, 1:]
    return torch.sin(2 * math.pi * x) * torch.sin(2 * math.pi * y)


def _mixed_exact(xy: Tensor) -> Tensor:
    return _poly_exact(xy) + _mixed_sine(xy) / 160


def _mixed_rhs(xy: Tensor) -> Tensor:
    return _poly_rhs(xy) + math.pi**2 / 20 * _mixed_sine(xy)


_PROBLEMS = {
    "sine": Problem("sine", _sine_exact, _sine_rhs),
    "poly": Problem("poly", _poly_exact, _poly_rhs),
    "mixed": Problem("mixed", _mixed_exact, _mixed_rhs),
}


def make_problem(name: str) -> Problem:
    """Return the problem called "sine", "poly" or "mixed"."""
    if name not in _PROBLEMS:
        raise ValueError(f"unknown problem {name!r}, expected one of {sorted(_PROBLEMS)}")
    return _PROBLEMS[name]
