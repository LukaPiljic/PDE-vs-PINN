"""The contracts of the point samplers."""

import pytest
import torch
from torch import Tensor

from pdepinn.sampling import sample_boundary, sample_interior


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
