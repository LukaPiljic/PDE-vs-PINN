"""The problems must be the same as in C++ (cpp/src/problems.cpp)."""

import math

import pytest
import torch
from torch import Tensor

from pdepinn.autodiff import laplacian
from pdepinn.problems import make_problem


def point(x: float, y: float) -> Tensor:
    return torch.tensor([[x, y]], dtype=torch.float64)


# Checks the right-hand side, which is derived by hand, against automatic differentiation.
@pytest.mark.parametrize("name", ["sine", "poly", "mixed"])
def test_rhs_is_minus_laplacian_of_exact(name):
    problem = make_problem(name)
    generator = torch.Generator().manual_seed(0)
    xy = torch.rand(1000, 2, dtype=torch.float64, generator=generator).requires_grad_()
    rhs = problem.rhs(xy)
    assert problem.exact(xy).shape == rhs.shape == (1000, 1)
    torch.testing.assert_close(rhs, -laplacian(problem.exact, xy), rtol=0, atol=1e-12)


# The same values as in cpp/tests/test_problem.cpp.
def test_matches_cpp_values():
    sine, poly, mixed = (make_problem(name) for name in ("sine", "poly", "mixed"))
    assert (sine.name, poly.name, mixed.name) == ("sine", "poly", "mixed")

    centre = point(0.5, 0.5)
    assert sine.exact(centre).item() == pytest.approx(1, rel=1e-15)
    assert sine.rhs(centre).item() == pytest.approx(2 * math.pi**2, rel=1e-15)
    for y in (0.0, 0.25, 0.5, 1.0):
        assert sine.exact(point(0, y)).item() == pytest.approx(0, abs=1e-15)

    assert poly.exact(centre).item() == pytest.approx(1 / 16, rel=1e-15)
    assert poly.rhs(centre).item() == pytest.approx(1, rel=1e-15)

    quarter = point(0.25, 0.25)
    assert mixed.exact(quarter).item() == pytest.approx(0.04140625, rel=1e-15)
    assert mixed.rhs(quarter).item() == pytest.approx(0.75 + math.pi**2 / 20, rel=1e-15)
    for y in (0.0, 0.25, 0.5, 1.0):
        assert mixed.exact(point(1, y)).item() == pytest.approx(0, abs=1e-15)


@pytest.mark.parametrize("name", ["cosine", ""])
def test_unknown_problem_raises(name):
    with pytest.raises(ValueError, match="unknown problem"):
        make_problem(name)
