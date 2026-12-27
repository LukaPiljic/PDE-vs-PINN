"""The losses that a PINN minimises. Each one is a mean of squared errors."""

from typing import NamedTuple

from torch import Tensor, nn

from pdepinn.autodiff import laplacian
from pdepinn.problems import Problem


class Batch(NamedTuple):
    """The points at which the losses are evaluated, each with shape (N, 2)."""

    interior: Tensor
    boundary: Tensor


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


def total_loss(
    model: nn.Module, batch: Batch, problem: Problem, bc: str, lam_bc: float
) -> tuple[Tensor, dict[str, float]]:
    """Return the loss to minimise, and its parts "pde" and "bc" (without lam_bc) for logging.

    soft: pde + lam_bc · bc. hard: only pde, because the network satisfies the boundary condition
    by construction. "bc" is then 0.
    """
    if bc not in ("soft", "hard"):
        raise ValueError(f"unknown bc {bc!r}, expected 'soft' or 'hard'")
    pde = pde_loss(model, batch.interior, problem)
    if bc == "hard":
        return pde, {"pde": pde.item(), "bc": 0.0}
    boundary = bc_loss(model, batch.boundary, problem)
    return pde + lam_bc * boundary, {"pde": pde.item(), "bc": boundary.item()}
