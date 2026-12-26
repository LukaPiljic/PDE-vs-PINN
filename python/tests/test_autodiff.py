"""The Laplacian from automatic differentiation, on functions where it is known."""

import math

import pytest
import torch
from torch import Tensor, nn

from pdepinn.autodiff import laplacian

DTYPES = [(torch.float32, 1e-6), (torch.float64, 1e-12)]


def random_points(n: int, dtype: torch.dtype = torch.float64) -> Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.rand(n, 2, dtype=dtype, generator=generator).requires_grad_()


@pytest.mark.parametrize(("dtype", "tolerance"), DTYPES)
def test_laplacian_quadratic_is_constant(dtype, tolerance):
    result = laplacian(lambda xy: (xy**2).sum(dim=1, keepdim=True), random_points(100, dtype))
    assert result.shape == (100, 1)
    assert result.dtype == dtype
    torch.testing.assert_close(result, torch.full_like(result, 4), rtol=0, atol=tolerance)


# The two directions have different second derivatives, 2 and 6. Counting one twice gives 4 or 12.
@pytest.mark.parametrize(("dtype", "tolerance"), DTYPES)
def test_laplacian_anisotropic(dtype, tolerance):
    result = laplacian(lambda xy: xy[:, :1] ** 2 + 3 * xy[:, 1:] ** 2, random_points(100, dtype))
    torch.testing.assert_close(result, torch.full_like(result, 8), rtol=0, atol=tolerance)


# Here the result differs from point to point, so a mix-up between points would show.
def test_laplacian_sine():
    def u(xy: Tensor) -> Tensor:
        return torch.sin(math.pi * xy).prod(dim=1, keepdim=True)

    xy = random_points(100)
    torch.testing.assert_close(laplacian(u, xy), -2 * math.pi**2 * u(xy), rtol=0, atol=1e-12)


def test_laplacian_keeps_graph():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)).double()
    result = laplacian(net, random_points(10))
    assert result.requires_grad
    (result**2).mean().backward()
    # Not the bias of the last layer: it only shifts u, so the Laplacian does not depend on it.
    for parameter in (net[0].weight, net[0].bias, net[2].weight):
        assert parameter.grad is not None
        assert parameter.grad.isfinite().all()
        assert parameter.grad.abs().max() > 0
