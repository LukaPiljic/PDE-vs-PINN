"""The losses, on functions where their values are known."""

import pytest
import torch
from torch import Tensor, nn

from pdepinn.losses import Batch, bc_loss, pde_loss, pde_residual, total_loss
from pdepinn.model import build_model
from pdepinn.problems import Problem, make_problem
from pdepinn.sampling import sample_boundary, sample_interior


class ScaledExact(nn.Module):
    """scale · u + shift, where u is the exact solution."""

    def __init__(self, problem: Problem, scale: float = 1, shift: float = 0) -> None:
        super().__init__()
        self.problem, self.scale, self.shift = problem, scale, shift

    def forward(self, xy: Tensor) -> Tensor:
        return self.scale * self.problem.exact(xy) + self.shift


def make_batch(dtype: torch.dtype = torch.float64) -> Batch:
    interior, boundary = sample_interior(256, "sobol", seed=0), sample_boundary(16, seed=0)
    return Batch(interior.to(dtype), boundary.to(dtype))


@pytest.mark.parametrize("name", ["sine", "poly", "mixed"])
def test_exact_solution_has_zero_loss(name):
    problem, batch = make_problem(name), make_batch()
    model = ScaledExact(problem)
    assert pde_residual(model, batch.interior, problem).shape == (256, 1)
    assert pde_loss(model, batch.interior, problem).item() == pytest.approx(0, abs=1e-10)
    assert bc_loss(model, batch.boundary, problem).item() == 0


# -Δ(u/2) - f = f/2 - f = -f/2. For poly at (0.25, 0.5), f = 2 (0.5 · 0.5 + 0.25 · 0.75) = 0.875,
# so the residual is -0.4375 and the loss 0.4375² = 0.19140625.
def test_wrong_solution_has_positive_loss():
    problem = make_problem("poly")
    model = ScaledExact(problem, scale=0.5)
    xy = torch.tensor([[0.25, 0.5]], dtype=torch.float64)
    assert pde_residual(model, xy, problem).item() == pytest.approx(-0.4375, rel=1e-12)
    assert pde_loss(model, xy, problem).item() == pytest.approx(0.19140625, rel=1e-12)


# u + 2 solves the equation but misses the boundary values by 2, so pde = 0 and bc = 2² = 4.
def test_total_loss_weights_the_boundary():
    problem, batch = make_problem("sine"), make_batch()
    model = ScaledExact(problem, shift=2)
    loss, parts = total_loss(model, batch, problem, bc="soft", lam_bc=10)
    assert loss.item() == pytest.approx(40, rel=1e-12)
    assert parts == pytest.approx({"pde": 0, "bc": 4}, abs=1e-12)

    loss, parts = total_loss(model, batch, problem, bc="hard", lam_bc=10)
    assert loss.item() == pytest.approx(0, abs=1e-12)
    assert parts["bc"] == 0


@pytest.mark.parametrize("bc", ["soft", "hard"])
def test_loss_is_differentiable(bc):
    model = build_model(bc, width=16, depth=2, seed=0)
    loss, _ = total_loss(model, make_batch(torch.float32), make_problem("sine"), bc, lam_bc=100)
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.isfinite().all(), name
        assert parameter.grad.abs().max() > 0, name


# The caller's points may be used again, for example to plot them.
def test_points_are_left_alone():
    problem, batch = make_problem("sine"), make_batch()
    pde_loss(ScaledExact(problem), batch.interior, problem)
    assert not batch.interior.requires_grad


def test_unknown_bc_raises():
    problem = make_problem("sine")
    with pytest.raises(ValueError, match="unknown bc"):
        total_loss(ScaledExact(problem), make_batch(), problem, bc="foo", lam_bc=1)
