"""The networks: shapes, reproducible weights and the hard boundary condition."""

import pytest
import torch

from pdepinn.model import MLP, HardBC, build_model


@pytest.mark.parametrize("bc", ["soft", "hard"])
def test_output_shape(bc):
    model = build_model(bc, width=16, depth=2, seed=0)
    assert model(torch.rand(7, 2)).shape == (7, 1)


def test_width_and_depth():
    shapes = [tuple(p.shape) for p in MLP(width=5, depth=3).parameters() if p.ndim == 2]
    assert shapes == [(5, 2), (5, 5), (5, 5), (1, 5)]  # depth counts the hidden layers


def test_same_seed_same_weights():
    first, second, other = (
        build_model("hard", width=16, depth=2, seed=seed).state_dict() for seed in (0, 0, 1)
    )
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert not all(torch.equal(first[key], other[key]) for key in first)


# Otherwise a comparison of soft and hard would also compare two different starting points.
def test_soft_and_hard_start_from_the_same_weights():
    soft = build_model("soft", width=16, depth=2, seed=0)
    hard = build_model("hard", width=16, depth=2, seed=0)
    for a, b in zip(soft.parameters(), hard.parameters(), strict=True):
        assert torch.equal(a, b)


def test_relu_rejected():
    with pytest.raises(ValueError, match="second derivative"):
        MLP(activation="relu")


def test_bad_input_raises():
    with pytest.raises(ValueError, match="activation"):
        MLP(activation="foo")
    with pytest.raises(ValueError, match="depth"):
        MLP(depth=0)
    with pytest.raises(ValueError, match="bc"):
        build_model("foo", width=16, depth=2, seed=0)


# Exactly 0, not approximately: on each edge one of the factors x, 1 - x, y, 1 - y is exactly 0,
# also in float32, and 0 times any finite number is 0.
def test_hard_bc_is_zero_on_the_boundary():
    model = build_model("hard", width=16, depth=2, seed=0)
    t = torch.rand(200, generator=torch.Generator().manual_seed(0))
    zero, one = torch.zeros(200), torch.ones(200)
    for x, y in [(zero, t), (one, t), (t, zero), (t, one)]:
        xy = torch.stack([x, y], dim=1)
        assert (model(xy) == 0).all()
        assert (model.net(xy) != 0).any()  # the network itself is not zero there


def test_hard_bc_inside():
    net = MLP(width=16, depth=2)
    xy = torch.tensor([[0.5, 0.25]])
    torch.testing.assert_close(HardBC(net)(xy), 0.5 * 0.5 * 0.25 * 0.75 * net(xy))
