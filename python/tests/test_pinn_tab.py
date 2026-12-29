"""The logic behind the PINN tab: saved trainings and small live ones."""

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pdepinn.app import figures, logic
from pdepinn.cli import main
from pdepinn.evaluate import l2_error_h, max_error
from pdepinn.train import TrainConfig

FD_RUN = Path(__file__).parent / "data" / "sine_7x5"
TINY = TrainConfig(
    width=8, depth=2, n_int=64, n_bc_per_edge=8, adam_steps=100, lbfgs_steps=20, log_every=25,
    threads=1,
)  # fmt: skip


@pytest.fixture(autouse=True)
def restore_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def pinn_run(tmp_path_factory) -> Path:
    """The --out-dir of a tiny pinn-train on a 7 × 5 grid."""
    out_dir = tmp_path_factory.mktemp("runs") / "sine"
    flags = "--width 8 --depth 2 --n-int 64 --n-bc-per-edge 8 --adam-steps 100 --lbfgs-steps 20"
    paths = ["--eval-run", str(FD_RUN), "--out-dir", str(out_dir)]
    assert main([*paths, *flags.split(), "--threads", "1"]) == 0
    return out_dir


def test_pinn_result_shares_core_fields():
    pinn = list(logic.train_streaming(TINY, n=15))[-1].result
    fd = logic.run("sine", 15, "cg", 1e-10)
    assert pinn.u.shape == pinn.error.shape == fd.u.shape
    np.testing.assert_array_equal(pinn.x, fd.x)
    np.testing.assert_array_equal(pinn.y, fd.y)
    for result in (pinn, fd):
        np.testing.assert_array_equal(figures.heatmap(result).data[0].z, result.u)
        np.testing.assert_array_equal(figures.error_maps([result])[0].data[0].z, result.error)


# RF 5: the grid of the fixture is not square.
def test_load_pinn(pinn_run):
    result = logic.load_pinn(pinn_run)
    summary = json.loads((pinn_run / "summary.json").read_text())
    assert (result.method, result.problem) == ("pinn", "sine")
    assert result.u.shape == result.error.shape == (7, 9)
    exact = np.sin(np.pi * result.x)[None, :] * np.sin(np.pi * result.y)[:, None]
    np.testing.assert_allclose(result.error, np.abs(result.u - exact), atol=1e-14)
    assert result.error_l2 == summary["error_l2"]
    assert result.error_l2 == pytest.approx(l2_error_h(result.u, exact, result.x, result.y))
    assert result.error_max == pytest.approx(max_error(result.u, exact))
    assert (result.time_s, result.t_infer_s) == (summary["t_train_s"], summary["t_infer_s"])
    assert result.n_params == summary["n_params"]
    steps = [step for step, _ in result.loss_history]
    assert (steps[0], steps[-1]) == (0, 120)
    assert result.loss_history[-1][1] < result.loss_history[0][1]


def test_load_pinn_rejects_another_grid(pinn_run, tmp_path):
    shutil.copytree(pinn_run, tmp_path / "run")
    np.save(tmp_path / "run" / "u_pinn.npy", np.zeros((9, 7)))
    with pytest.raises(ValueError, match="shape"):
        logic.load_pinn(tmp_path / "run")


def make_results(directory: Path, rows: int) -> None:
    directory.mkdir(parents=True)
    runs = [{"run": f"fd/{i}", "method": "cg", "git_sha": "12e4567"} for i in range(rows)]
    pd.DataFrame(runs).to_csv(directory / "results.csv", index=False)


def test_load_precomputed_runs(pinn_run, tmp_path):
    make_results(tmp_path / "m4", rows=3)
    assert len(logic.load_runs(tmp_path / "m4")) == 3
    assert logic.load_saved(tmp_path / "m4") == {}  # app/ comes from make app-data
    shutil.copytree(pinn_run, tmp_path / "m4" / "app" / "sine")
    saved = logic.load_saved(tmp_path / "m4")
    assert list(saved) == ["sine"]
    assert saved["sine"].problem == "sine"


# The date decides, not the name of the machine. A directory without results.csv is not finished.
def test_latest_comparison(tmp_path):
    assert logic.latest_comparison(tmp_path) is None
    make_results(tmp_path / "z-laptop" / "2026-01-02" / "m4", rows=1)
    make_results(tmp_path / "a-laptop" / "2026-01-03" / "m4", rows=1)
    make_results(tmp_path / "a-laptop" / "2026-01-04" / "collocation", rows=1)
    (tmp_path / "a-laptop" / "2026-01-05" / "m4").mkdir(parents=True)
    assert logic.latest_comparison(tmp_path) == tmp_path / "a-laptop" / "2026-01-03" / "m4"


@pytest.mark.parametrize("name", logic.LIVE_CAPS)
def test_live_training_caps(name):
    cap = logic.LIVE_CAPS[name]
    logic.check_live(replace(TINY, **{name: cap}))
    # Raised by the call itself, not by the first update.
    with pytest.raises(ValueError, match=name):
        logic.train_streaming(replace(TINY, **{name: 2 * cap}))


def test_live_training_needs_no_observations():
    with pytest.raises(ValueError, match="n_obs"):
        logic.train_streaming(replace(TINY, n_obs=10))


def test_live_training_streams():
    updates = list(logic.train_streaming(TINY, n=7))
    assert [(u.step, u.phase) for u in updates] == [
        (0, "adam"), (25, "adam"), (50, "adam"), (75, "adam"), (100, "adam"), (120, "lbfgs"),
    ]  # fmt: skip
    assert {u.total for u in updates} == {120}
    losses = [u.result.loss_history[-1][1] for u in updates]
    assert losses == sorted(losses, reverse=True)
    # Every update keeps its own state, although all of them come from one network.
    assert [len(u.result.loss_history) for u in updates] == [1, 2, 3, 4, 5, 6]
    assert updates[-1].result.error_l2 < updates[0].result.error_l2
    assert not np.array_equal(updates[0].result.u, updates[-1].result.u)
    assert math.isfinite(updates[-1].result.t_infer_s)
    assert updates[-1].result.n_params == 105
