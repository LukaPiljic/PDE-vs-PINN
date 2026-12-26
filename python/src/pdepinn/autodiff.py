"""Derivatives of a function with respect to its input points, by automatic differentiation."""

from collections.abc import Callable

import torch
from torch import Tensor


def laplacian(u_fn: Callable[[Tensor], Tensor], xy: Tensor) -> Tensor:
    """Return Δu = ∂²u/∂x² + ∂²u/∂y² at each point, with shape (N, 1).

    xy has shape (N, 2) and must have requires_grad set. u_fn must treat each point on its own,
    so nothing like batch normalisation. The result can be backpropagated into the weights of u_fn.
    """
    u = u_fn(xy)
    # grad() needs a scalar. Because u[k] depends only on xy[k], row k of the gradient of the sum
    # is the gradient of u[k]. create_graph makes the result differentiable again: once for the
    # second derivatives, and once more for the weights.
    (gradient,) = torch.autograd.grad(u.sum(), xy, create_graph=True)
    (grad_u_x,) = torch.autograd.grad(gradient[:, 0].sum(), xy, create_graph=True)
    (grad_u_y,) = torch.autograd.grad(gradient[:, 1].sum(), xy, create_graph=True)
    return grad_u_x[:, :1] + grad_u_y[:, 1:]  # slices, because [:, 0] would have shape (N,)
