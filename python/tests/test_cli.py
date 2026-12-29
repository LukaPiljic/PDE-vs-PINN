"""The pinn-train command."""

import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from pdepinn import cli
from pdepinn.cli import main, parse_args
from pdepinn.evaluate import l2_error_h, max_error, predict_on_grid
from pdepinn.io import load_run
from pdepinn.model import build_model
from pdepinn.train import TrainConfig

FD_RUN = Path(__file__).parent / "data" / "sine_7x5"
REQUIRED = ["--eval-run", "fd", "--out-dir", "out"]
NO_TRAINING = ["--adam-steps", "0", "--lbfgs-steps", "0"]  # fails fast if a check is missing

# The keys that mean the same as in the summary.json of pde_solve
SHARED_KEYS = {
    "git_sha",
    "timestamp_utc",
    "problem",
    "nx",
    "ny",
    "threads",
    "error_l2",
    "error_max",
}
TINY = "--width 8 --depth 2 --n-int 64 --adam-steps 20 --lbfgs-steps 5 --log-every 10 --threads 1"


@pytest.fixture
def restore_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


def test_defaults_are_those_of_train_config():
    assert parse_args(REQUIRED) == (TrainConfig(), Path("fd"), Path("out"))


def test_every_field_has_a_flag():
    config = TrainConfig(
        problem="poly",
        bc="soft",
        lam_bc=2.5,
        width=7,
        depth=3,
        sampler="uniform",
        n_int=100,
        n_bc_per_edge=11,
        n_obs=17,
        obs_noise=0.1,
        lam_data=3.5,
        resample_every=5,
        adam_steps=12,
        adam_lr=0.01,
        lbfgs_steps=13,
        seed=14,
        dtype="float64",
        device="cuda",
        threads=2,
        log_every=15,
    )
    defaults = asdict(TrainConfig())
    assert all(value != defaults[name] for name, value in asdict(config).items())
    flags = [f"--{name.replace('_', '-')}={value}" for name, value in asdict(config).items()]
    assert parse_args(REQUIRED + flags)[0] == config


# Bad input must not start a training run that takes minutes, or touch any files.
def test_run_of_another_problem_is_rejected(tmp_path, capsys):
    out_dir = tmp_path / "out"
    argv = ["--problem", "poly", "--eval-run", str(FD_RUN), "--out-dir", str(out_dir)]
    assert main(argv + NO_TRAINING) == 1
    assert "sine" in capsys.readouterr().err
    assert not out_dir.exists()


# Both write a summary.json, so this would destroy the result of the C++ solver.
def test_out_dir_must_not_be_the_eval_run(tmp_path, capsys):
    fd_run = tmp_path / "fd"
    shutil.copytree(FD_RUN, fd_run)
    argv = ["--eval-run", str(fd_run), "--out-dir", str(tmp_path / "x" / ".." / "fd")]
    assert main(argv + NO_TRAINING) == 1
    assert "--out-dir" in capsys.readouterr().err
    assert json.loads((fd_run / "summary.json").read_text())["solver"] == "cg"


def test_end_to_end(tmp_path, restore_threads):
    out_dir = tmp_path / "new" / "run"
    assert main(["--eval-run", str(FD_RUN), "--out-dir", str(out_dir), *TINY.split()]) == 0
    files = {path.name for path in out_dir.iterdir()}
    assert files == {"summary.json", "u_pinn.npy", "history.csv", "model.pt"}

    fd = load_run(FD_RUN)
    u = np.load(out_dir / "u_pinn.npy")
    assert u.shape == fd.u.shape
    assert u.dtype == np.float64

    summary = json.loads((out_dir / "summary.json").read_text())
    assert SHARED_KEYS <= summary.keys() & fd.meta.keys()
    assert (summary["problem"], summary["nx"], summary["ny"]) == ("sine", 7, 5)
    assert summary["threads"] == 1
    assert asdict(TrainConfig()).keys() <= summary.keys()
    assert summary["n_params"] == (2 * 8 + 8) + (8 * 8 + 8) + (8 + 1)
    assert summary["t_infer_s"] > 0

    # The same norms as in C++, which leave out the boundary.
    exact = np.sin(np.pi * fd.x) * np.sin(np.pi * fd.y)[:, None]
    assert summary["error_l2"] == pytest.approx(l2_error_h(u, exact, fd.x, fd.y))
    assert summary["error_max"] == pytest.approx(max_error(u, exact))
    assert summary["diff_l2"] == pytest.approx(l2_error_h(u, fd.u, fd.x, fd.y))
    assert summary["lbfgs_steps_done"] == 5

    with (out_dir / "history.csv").open(newline="") as file:
        history = list(csv.DictReader(file))
    assert [row["step"] for row in history] == ["0", "10", "20", "25"]
    assert summary["t_train_s"] == float(history[-1]["wall_s"]) > 0

    # summary.json and model.pt are enough to get the same network back.
    model = build_model(*(summary[key] for key in ("bc", "width", "depth", "seed")))
    model.load_state_dict(torch.load(out_dir / "model.pt"))
    np.testing.assert_allclose(predict_on_grid(model, fd.x, fd.y), u, rtol=1e-5)


def test_observations_reach_the_summary_and_the_history(tmp_path, restore_threads):
    argv = ["--eval-run", str(FD_RUN), "--out-dir", str(tmp_path), *TINY.split()]
    assert main([*argv, "--n-obs", "9", "--obs-noise", "0.1", "--lam-data", "2"]) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["n_obs"], summary["obs_noise"], summary["lam_data"]) == (9, 0.1, 2)
    with (tmp_path / "history.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            loss, pde, data = (float(row[key]) for key in ("loss", "pde", "data"))
            assert loss == pytest.approx(pde + 2 * data, rel=1e-5)
            assert data > 0


# Training takes minutes, and the checkout can move on in the meantime.
def test_git_sha_is_that_of_the_start(tmp_path, monkeypatch, restore_threads):
    train = cli.train
    monkeypatch.setattr(cli, "_git_sha", lambda: "before")

    def train_and_commit(cfg, run):
        monkeypatch.setattr(cli, "_git_sha", lambda: "after")
        return train(cfg, run)

    monkeypatch.setattr(cli, "train", train_and_commit)
    assert main(["--eval-run", str(FD_RUN), "--out-dir", str(tmp_path), *TINY.split()]) == 0
    assert json.loads((tmp_path / "summary.json").read_text())["git_sha"] == "before"


# JSON has no NaN. A learning rate this large makes the loss overflow. L-BFGS runs in three parts.
@pytest.mark.parametrize("learning_rate", ["1e10", "1e18", "1e30"])
def test_diverged_run_writes_valid_json(learning_rate, tmp_path, restore_threads):
    argv = ["--eval-run", str(FD_RUN), "--out-dir", str(tmp_path), *TINY.split()]
    assert main([*argv, "--adam-lr", learning_rate, "--lbfgs-steps", "30"]) == 0

    def reject(constant):
        raise AssertionError(f"{constant} is not valid JSON")

    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=reject)
    assert summary["error_l2"] is None or summary["error_l2"] > 1


# The CPU build of PyTorch raises an AssertionError here, a CUDA build without a GPU a RuntimeError.
@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_missing_gpu_is_reported(tmp_path, capsys):
    argv = ["--eval-run", str(FD_RUN), "--out-dir", str(tmp_path), *NO_TRAINING]
    assert main([*argv, "--device", "cuda"]) == 1
    assert "cannot use device 'cuda'" in capsys.readouterr().err


# A failed run must not leave the files of an earlier one behind, as they would look like its own.
def test_failed_run_leaves_no_old_results(tmp_path, restore_threads):
    argv = ["--eval-run", str(FD_RUN), "--out-dir", str(tmp_path), *TINY.split()]
    assert main(argv) == 0
    assert main([*argv, "--n-int", "100"]) == 1  # not a power of 2
    assert list(tmp_path.iterdir()) == []
