"""The training loop. The runs are tiny, except for the slow test at the end."""

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

import pdepinn.train as train_module
from pdepinn.evaluate import l2_error_h
from pdepinn.io import load_run
from pdepinn.problems import make_problem
from pdepinn.train import TrainConfig, train, train_steps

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


FD_RUN = load_run(Path(__file__).parent / "data" / "sine_7x5")
REGRESSION = replace(TINY, problem="sine", bc="soft", lam_bc=0.0, n_int=0, n_obs=20)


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
    lengths = {len(column) for column in vars(history).values() if isinstance(column, list)}
    assert lengths == {6}


# The app draws a chart after every update. That must not count as training.
def test_time_between_updates_does_not_count():
    cfg = replace(TINY, adam_steps=100)
    start = time.perf_counter()
    for update in train_steps(cfg):
        time.sleep(0.05)  # 3 times: at steps 0, 50 and 100
        _, history = update
    assert history.step == [0, 50, 100]
    assert history.wall_s[-1] <= time.perf_counter() - start - 0.15
    assert history.wall_s == sorted(history.wall_s)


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


# Close to round-off, L-BFGS finds no better point and stays where it is.
def test_lbfgs_steps_that_were_really_made():
    _, history = train(replace(TINY, lbfgs_steps=20))
    assert history.lbfgs_steps_done == 20
    stuck = replace(TINY, width=8, depth=1, n_int=64, adam_steps=50, lbfgs_steps=600, log_every=100)
    _, history = train(stuck)
    assert history.loss[-1] == history.loss[-2]
    assert 0 < history.lbfgs_steps_done < 200


# The line search never ends early for NaN, so L-BFGS would need longer than all of Adam.
def test_lbfgs_does_not_run_after_a_divergence(monkeypatch):
    monkeypatch.setattr(torch.optim.LBFGS, "step", lambda *_: pytest.fail("L-BFGS ran"))
    _, history = train(replace(TINY, adam_steps=20, adam_lr=1e18, lbfgs_steps=60))
    assert history.step == [0, 20, 70, 80]
    assert not math.isfinite(history.loss[-1])
    assert history.lbfgs_steps_done == 0


# With the same weights, only the points can change the loss. Otherwise, the seeds of a sweep would
# all share their points.
def test_seed_changes_the_points(monkeypatch):
    build_model = train_module.build_model
    monkeypatch.setattr(train_module, "build_model", lambda *args: build_model(*args[:3], 0))
    first, other = (train(replace(TINY, bc="soft", adam_steps=0, seed=s))[1] for s in (0, 1))
    assert first.pde != other.pde
    assert first.bc != other.bc


def test_sampler_is_used():
    config = replace(TINY, adam_steps=0)
    losses = {name: train(replace(config, sampler=name))[1].loss for name in ("uniform", "sobol")}
    assert losses["uniform"] != losses["sobol"]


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


# Observed with seeds 0 to 3: the data loss drops to between 1.0 % and 2.6 %.
def test_learns_from_observations_alone():
    _, history = train(replace(REGRESSION, lbfgs_steps=20), FD_RUN)
    assert history.data[-1] < 0.1 * history.data[0]
    assert history.loss == pytest.approx([REGRESSION.lam_data * data for data in history.data])
    assert set(history.pde) == {0}
    assert history.bc[-1] > 0  # measured, but with weight 0


# The comparison with and without the equation needs the same observations for both. The first
# entry of the history belongs to the untrained network, which is the same too.
def test_observations_do_not_depend_on_the_equation():
    config = replace(REGRESSION, adam_steps=0, obs_noise=0.1)
    without, with_equation, other_noise, other_seed = (
        train(replace(config, **changes), FD_RUN)[1].data
        for changes in ({}, {"n_int": 64}, {"obs_noise": 0.2}, {"seed": 1})
    )
    assert without == with_equation
    assert without != other_noise
    assert without != other_seed


def test_resampling_keeps_the_observations():
    config = replace(REGRESSION, n_int=64, adam_steps=20, adam_lr=1e-12, resample_every=5)
    _, history = train(config, FD_RUN)
    assert history.pde[-1] != pytest.approx(history.pde[0], rel=1e-4)
    assert history.data[-1] == pytest.approx(history.data[0], rel=1e-4)


def test_observations_need_a_grid():
    with pytest.raises(ValueError, match="FD run"):
        train(REGRESSION)


def test_nothing_to_learn_from_raises():
    with pytest.raises(ValueError, match="n_int and n_obs"):
        train(replace(TINY, n_int=0))


def test_bad_input_raises():
    with pytest.raises(ValueError, match="dtype"):
        train(replace(TINY, dtype="int32"))
    with pytest.raises(ValueError, match="log_every"):
        train(replace(TINY, log_every=0))
    with pytest.raises(ValueError, match="device"):
        train(replace(TINY, device="nonsense"))


# range() accepts a negative number of steps and does nothing, and a negative weight rewards errors
# on the boundary. Without a check, such a run ends normally with a useless result.
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("adam_steps", -1),
        ("lbfgs_steps", -1),
        ("resample_every", -1),
        ("lam_bc", -1.0),
        ("lam_bc", math.nan),
        ("lam_bc", math.inf),
        ("n_int", -1),
        ("n_obs", -1),
        ("obs_noise", -0.1),
        ("lam_data", math.nan),
    ],
)
def test_negative_or_infinite_settings_raise(name, value):
    with pytest.raises(ValueError, match=name):
        train(replace(TINY, **{"adam_steps": 1, name: value}))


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
