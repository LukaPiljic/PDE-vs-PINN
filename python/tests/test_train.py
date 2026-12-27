"""The training loop. The runs are tiny, except for the slow test at the end."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from pdepinn.evaluate import l2_error_h
from pdepinn.problems import make_problem
from pdepinn.train import TrainConfig, train

# One thread, because sharing so little work between threads takes longer than doing it.
TINY = TrainConfig(
    problem="poly",
    width=16,
    depth=2,
    n_int=256,
    n_bc_per_edge=16,
    adam_steps=300,
    lbfgs_steps=0,
    threads=1,
)


@pytest.fixture(autouse=True)
def restore_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@pytest.fixture
def deterministic():
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(before)


# Observed with seeds 0 to 3: the loss drops to between 0.17 % and 0.37 %.
def test_loss_drops_tiny():
    _, history = train(TINY)
    assert history.loss[-1] < 0.02 * history.loss[0]


# Observed with seeds 0 to 3: 20 steps reduce the loss to between 1 % and 3 %.
def test_lbfgs_phase_runs():
    _, history = train(replace(TINY, lbfgs_steps=20))
    first = history.phase.index("lbfgs")
    assert history.phase == ["adam"] * first + ["lbfgs"] * (len(history.phase) - first)
    assert history.loss[-1] < 0.2 * history.loss[first - 1]


# The start and the end of each phase are always there, whatever log_every is.
def test_history_steps():
    config = replace(TINY, adam_steps=25, lbfgs_steps=15, log_every=10)
    _, history = train(config)
    assert history.step == [0, 10, 20, 25, 35, 40]
    assert history.phase == ["adam"] * 4 + ["lbfgs"] * 2
    assert history.wall_s == sorted(history.wall_s)
    lengths = {len(column) for column in vars(history).values()}
    assert lengths == {6}


def test_soft_loss_is_the_weighted_sum():
    _, history = train(replace(TINY, bc="soft", lam_bc=10, adam_steps=20))
    assert history.bc[0] > 0
    expected = [pde + 10 * bc for pde, bc in zip(history.pde, history.bc, strict=True)]
    assert history.loss == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("bc", ["soft", "hard"])
def test_same_seed_same_history(bc, deterministic):
    config = replace(TINY, bc=bc, adam_steps=50, lbfgs_steps=10, resample_every=20)
    (_, first), (_, second), (_, other) = (train(replace(config, seed=s)) for s in (0, 0, 1))
    assert (first.loss, first.pde, first.bc) == (second.loss, second.pde, second.bc)
    assert first.loss != other.loss


def test_resampling_changes_the_points():
    config = replace(TINY, adam_steps=20, log_every=10)
    _, fixed = train(config)
    _, resampled = train(replace(config, resample_every=15))
    assert fixed.loss[:2] == resampled.loss[:2]  # steps 0 and 10, before the new points
    assert fixed.loss[2] != resampled.loss[2]


def test_dtype_and_threads():
    model, _ = train(replace(TINY, adam_steps=1, dtype="float64", threads=2))
    assert {p.dtype for p in model.parameters()} == {torch.float64}
    assert torch.get_num_threads() == 2


def test_bad_input_raises():
    with pytest.raises(ValueError, match="dtype"):
        train(replace(TINY, dtype="int32"))
    with pytest.raises(ValueError, match="log_every"):
        train(replace(TINY, log_every=0))


# Takes a few minutes. Only the number of threads differs from the default, because one thread per
# core can be many times slower.
@pytest.mark.slow
def test_default_config_solves_sine():
    model, _ = train(TrainConfig(threads=4))
    x = np.linspace(0, 1, 101)
    points = np.stack(np.meshgrid(x, x), axis=-1).reshape(-1, 2)
    xy = torch.from_numpy(points)
    with torch.no_grad():
        u = model(xy.float()).double().numpy().reshape(101, 101)
    exact = make_problem("sine").exact(xy).numpy().reshape(101, 101)
    relative_error = l2_error_h(u, exact, x, x) / l2_error_h(exact, np.zeros_like(exact), x, x)
    assert relative_error < 1e-2
