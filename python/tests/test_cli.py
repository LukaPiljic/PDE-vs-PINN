"""The pinn-train command."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from pdepinn.cli import main, parse_args
from pdepinn.train import TrainConfig

FD_RUN = Path(__file__).parent / "data" / "sine_7x5"
REQUIRED = ["--eval-run", "fd", "--out-dir", "out"]
NO_TRAINING = ["--adam-steps", "0", "--lbfgs-steps", "0"]  # fails fast if a check is missing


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
