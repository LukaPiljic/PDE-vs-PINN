"""The contracts of the point samplers and of the observations."""

import numpy as np
import pytest
import torch
from torch import Tensor

from pdepinn.sampling import sample_boundary, sample_interior, sample_observations


def points_per_cell(xy: Tensor) -> Tensor:
    """Count the points in each cell of a 4 × 4 grid."""
    column, row = (4 * xy).long().T
    return torch.bincount(4 * row + column, minlength=16)


# With seed 18, Sobol produces a 1 (0.99999999 rounded to float32). With seed 146, uniform
# produces a 0. Both would lie on the boundary.
@pytest.mark.parametrize("seed", [0, 18, 146])
@pytest.mark.parametrize("method", ["uniform", "sobol"])
def test_interior_in_open_square(method, seed):
    xy = sample_interior(16384, method, seed)
    assert xy.shape == (16384, 2)
    assert xy.min() > 0
    assert xy.max() < 1


def test_boundary_points_on_edges():
    xy = sample_boundary(100, seed=0)
    assert xy.shape == (400, 2)
    x, y = xy.T
    edges = torch.stack([x == 0, x == 1, y == 0, y == 1])
    assert (edges.sum(dim=0) == 1).all()  # each point is on exactly one edge, so not in a corner
    assert edges.sum(dim=1).tolist() == [100, 100, 100, 100]
    along_edge = xy[(xy > 0) & (xy < 1)]
    assert len(along_edge.unique()) == 400  # the edges do not share their random numbers


@pytest.mark.parametrize(
    "sample",
    [
        lambda seed: sample_interior(256, "uniform", seed),
        lambda seed: sample_interior(256, "sobol", seed),
        lambda seed: sample_boundary(64, seed),
    ],
    ids=["uniform", "sobol", "boundary"],
)
def test_reproducible(sample):
    assert torch.equal(sample(0), sample(0))
    assert not torch.equal(sample(0), sample(1))


# Sobol fills the square evenly. Independent random points clump by chance: getting exactly 64 in
# every cell would be a huge coincidence.
def test_sobol_is_stratified():
    assert points_per_cell(sample_interior(1024, "sobol", seed=0)).tolist() == [64] * 16
    assert points_per_cell(sample_interior(1024, "uniform", seed=0)).tolist() != [64] * 16


def test_bad_input_raises():
    with pytest.raises(ValueError, match="1024 or 2048"):
        sample_interior(1500, "sobol", seed=0)
    with pytest.raises(ValueError, match="method"):
        sample_interior(16, "foo", seed=0)
    with pytest.raises(ValueError, match="at least 1"):
        sample_interior(0, "uniform", seed=0)
    with pytest.raises(ValueError, match="at least 1"):
        sample_boundary(0, seed=0)


# The grid is not square and no two of its values are equal, so swapped indices would show.
X, Y = np.linspace(0, 1, 7), np.linspace(0, 1, 5)
U = X[None, :] + 10 * Y[:, None]


def test_observations_without_noise_are_the_values_of_the_grid():
    xy, u = sample_observations(U, X, Y, n=15, noise=0, seed=0)
    assert (xy.shape, u.shape) == ((15, 2), (15, 1))
    np.testing.assert_allclose(u[:, 0], xy[:, 0] + 10 * xy[:, 1], rtol=1e-14)
    # All 5 × 3 interior points, each of them once.
    assert {tuple(point) for point in xy.tolist()} == {(x, y) for x in X[1:-1] for y in Y[1:-1]}


def test_noise_has_the_given_standard_deviation():
    x = np.linspace(0, 1, 102)
    exact, noisy, other = (
        sample_observations(np.ones((102, 102)), x, x, 10000, noise, seed)
        for noise, seed in ((0, 0), (0.1, 0), (0.1, 1))
    )
    error = noisy.u - exact.u
    assert error.std().item() == pytest.approx(0.1, rel=0.05)  # 7 times its standard error
    assert abs(error.mean().item()) < 0.005
    assert torch.equal(noisy.xy, exact.xy)
    assert not torch.equal(noisy.u, other.u)
    assert not torch.equal(noisy.xy, other.xy)


def test_same_seed_same_observations():
    first, second = (sample_observations(U, X, Y, 5, 0.1, seed=3) for _ in range(2))
    assert torch.equal(first.xy, second.xy)
    assert torch.equal(first.u, second.u)


@pytest.mark.parametrize(
    ("n", "noise", "message"),
    [(16, 0.1, "only 15"), (0, 0.1, "at least 1"), (5, -0.1, "noise"), (5, float("nan"), "noise")],
)
def test_impossible_observations_raise(n, noise, message):
    with pytest.raises(ValueError, match=message):
        sample_observations(U, X, Y, n, noise, seed=0)
