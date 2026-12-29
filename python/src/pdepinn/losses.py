"""The losses that a PINN minimises. Each one is a mean of squared errors."""

from typing import NamedTuple

from torch import Tensor, nn

from pdepinn.autodiff import laplacian
from pdepinn.problems import Problem
from pdepinn.sampling import Observations


class Batch(NamedTuple):
    """The points at which the losses are evaluated, each with shape (N, 2)."""

    interior: Tensor  # may be empty
    boundary: Tensor
    observations: Observations | None = None


def pde_residual(model: nn.Module, xy: Tensor, problem: Problem) -> Tensor:
    """Return -Δu - f at each point, with shape (N, 1). It is 0 where u solves the equation."""
    xy = xy.detach().requires_grad_()  # a new tensor, so that the caller's stays as it is
    return -laplacian(model, xy) - problem.rhs(xy)


def pde_loss(model: nn.Module, xy_int: Tensor, problem: Problem) -> Tensor:
    """Return the mean of residual² over the interior points."""
    return pde_residual(model, xy_int, problem).square().mean()


def bc_loss(model: nn.Module, xy_bc: Tensor, problem: Problem) -> Tensor:
    """Return the mean of (u - g)² over the boundary points, where g is the exact solution."""
    return (model(xy_bc) - problem.exact(xy_bc)).square().mean()


def data_loss(model: nn.Module, xy_obs: Tensor, u_obs: Tensor) -> Tensor:
    """Return the mean of (u - u_obs)² over the observed points."""
    return (model(xy_obs) - u_obs).square().mean()


def total_loss(
    model: nn.Module,
    batch: Batch,
    problem: Problem,
    bc: str,
    lam_bc: float,
    lam_data: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    """Return the loss to minimise, and its parts without their weights for logging.

    The loss is pde + lam_bc · bc + lam_data · data. A part that does not apply is left out and
    logged as 0: "pde" without interior points, "data" without observations, and "bc" if bc is
    "hard", because the network then satisfies the boundary condition by construction.
    """
    if bc not in ("soft", "hard"):
        raise ValueError(f"unknown bc {bc!r}, expected 'soft' or 'hard'")
    terms = []
    parts = {"pde": 0.0, "bc": 0.0, "data": 0.0}

    def add(name: str, weight: float, value: Tensor) -> None:
        terms.append(weight * value)
        parts[name] = value.item()

    if len(batch.interior) > 0:
        add("pde", 1, pde_loss(model, batch.interior, problem))
    if bc == "soft":
        add("bc", lam_bc, bc_loss(model, batch.boundary, problem))
    if batch.observations is not None:
        add("data", lam_data, data_loss(model, *batch.observations))
    if not terms:
        raise ValueError("nothing to train on: no interior points, no observations and a hard bc")
    return sum(terms), parts
