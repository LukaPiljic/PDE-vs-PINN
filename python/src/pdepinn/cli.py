"""pinn-train: trains a PINN and compares it with a run of pde_solve on the same grid.

It writes four files into --out-dir:
  summary.json  errors, times and all settings. Keys that pde_solve also writes mean the same.
  u_pinn.npy    the network at all grid points, float64, indexed u[j, i], like solution.npy
  history.csv   the losses during training, one row per entry of train.History
  model.pt      the weights (state_dict). build_model with the settings makes the network for them.

The times in summary.json are wall-clock times in seconds:
  t_train_s  one call of train(): it draws the points, builds the network, runs both optimisers
             and logs the losses. The same as the last wall_s in history.csv.
  t_infer_s  one evaluation of the trained network at all (nx + 2)(ny + 2) grid points, from the
             coordinates to the float64 array. The median of 5 calls, after one that is not timed
             because the first call is slower.
Neither contains starting Python, loading the run of pde_solve, computing errors or writing files.
A PINN needs both to solve one problem. t_infer_s alone is the cost of another grid afterwards.

Exit codes: 0 success, 1 bad input or other error, 2 unknown or malformed flag.
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pdepinn.evaluate import evaluate, predict_on_grid
from pdepinn.io import FdRun, load_run
from pdepinn.problems import make_problem
from pdepinn.train import History, TrainConfig, train

_OUTPUTS = ("summary.json", "u_pinn.npy", "history.csv", "model.pt")
_INFER_REPS = 5

# Every field of TrainConfig needs an entry here.
_HELP = {
    "problem": "test problem, must be the one of --eval-run",
    "bc": "boundary condition as part of the loss (soft) or built into the network (hard)",
    "lam_bc": "weight of the boundary loss, only used with --bc soft",
    "width": "neurons per hidden layer",
    "depth": "number of hidden layers",
    "sampler": "how the interior points are drawn",
    "n_int": "number of interior points, a power of 2 for sobol, 0 = do not use the equation",
    "n_bc_per_edge": "number of boundary points on each edge",
    "n_obs": "number of observations: values of the exact solution at grid points of --eval-run",
    "obs_noise": "standard deviation of the noise in the observations, in the unit of u",
    "lam_data": "weight of the loss at the observations, only used with --n-obs",
    "resample_every": "Adam steps between new points, 0 = always the same points",
    "adam_steps": "number of Adam steps",
    "adam_lr": "learning rate of Adam",
    "lbfgs_steps": "number of L-BFGS steps after Adam",
    "seed": "seed of the weights, the points and the noise",
    "dtype": "precision of the network",
    "device": "PyTorch device, such as cpu or cuda",
    "threads": "number of CPU threads",
    "log_every": "steps between two entries of the loss history",
}
_CHOICES = {
    "problem": ("sine", "poly", "mixed"),
    "bc": ("soft", "hard"),
    "sampler": ("uniform", "sobol"),
    "dtype": ("float32", "float64"),
}


def parse_args(argv: Sequence[str] | None = None) -> tuple[TrainConfig, Path, Path]:
    """Return the training settings, --eval-run and --out-dir. The default argv is sys.argv."""
    parser = argparse.ArgumentParser(
        prog="pinn-train",
        description="Train a PINN for -Δu = f on the unit square and compare it with pde_solve.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--eval-run",
        type=Path,
        required=True,
        metavar="DIR",
        help="--out-dir of the pde_solve run whose grid and solution to compare with",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        metavar="DIR",
        help="output directory, created if missing",
    )
    for field in fields(TrainConfig):
        default = "PyTorch decides" if field.default is None else field.default
        parser.add_argument(
            f"--{field.name.replace('_', '-')}",
            type=int if field.default is None else type(field.default),  # None is only for threads
            default=field.default,
            choices=_CHOICES.get(field.name),
            help=f"{_HELP[field.name]} (default: {default})",
        )
    values = vars(parser.parse_args(argv))
    eval_run, out_dir = values.pop("eval_run"), values.pop("out_dir")
    return TrainConfig(**values), eval_run, out_dir


def _load_eval_run(eval_run: Path, out_dir: Path, problem: str) -> FdRun:
    if out_dir.resolve() == eval_run.resolve():
        raise ValueError("--out-dir must not be --eval-run, whose summary.json it would replace")
    run = load_run(eval_run)
    if run.meta["problem"] != problem:
        raise ValueError(
            f"{eval_run} solves the problem {run.meta['problem']!r}, but --problem is {problem!r}"
        )
    return run


def _git_sha() -> str:
    """Return the last commit of the checkout with this file, or "unknown" outside git."""
    command = ["git", "rev-parse", "--short", "HEAD"]
    try:
        result = subprocess.run(
            command, cwd=Path(__file__).parent, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def _time_inference(model: nn.Module, run: FdRun) -> float:
    predict_on_grid(model, run.x, run.y)
    times = []
    for _ in range(_INFER_REPS):
        start = time.perf_counter()
        predict_on_grid(model, run.x, run.y)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _write_history(path: Path, history: History) -> None:
    columns = {name: values for name, values in vars(history).items() if isinstance(values, list)}
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def _write_summary(path: Path, summary: dict) -> None:
    """Write one flat JSON object. NaN and infinity become null, because JSON has neither."""
    values = {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in summary.items()
    }
    path.write_text(json.dumps(values, indent=2) + "\n")


def _train_and_write(cfg: TrainConfig, eval_run: Path, out_dir: Path) -> None:
    run = _load_eval_run(eval_run, out_dir, cfg.problem)
    # Remove the results of an earlier run: if this one fails, they must not look like its output.
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in _OUTPUTS:
        (out_dir / name).unlink(missing_ok=True)

    git_sha = _git_sha()  # before training, because the checkout can move on in the meantime
    model, history = train(cfg, run)
    summary = {
        "git_sha": git_sha,
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **asdict(cfg),
        "threads": torch.get_num_threads(),  # the real number, also if cfg.threads is None
        "nx": run.meta["nx"],
        "ny": run.meta["ny"],
        "lbfgs_steps_done": history.lbfgs_steps_done,  # can be less than lbfgs_steps
        "n_params": sum(p.numel() for p in model.parameters()),
        **evaluate(model, run, make_problem(cfg.problem)),
        "t_train_s": history.wall_s[-1],
        "t_infer_s": _time_inference(model, run),
    }
    np.save(out_dir / "u_pinn.npy", predict_on_grid(model, run.x, run.y))
    _write_history(out_dir / "history.csv", history)
    torch.save(model.state_dict(), out_dir / "model.pt")
    _write_summary(out_dir / "summary.json", summary)  # last: once it exists, all files do

    print(
        f"{cfg.problem} {summary['nx']}x{summary['ny']} pinn: "
        f"error_l2 = {summary['error_l2']:.3e}, trained in {summary['t_train_s']:.3g} s"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code."""
    cfg, eval_run, out_dir = parse_args(argv)
    try:
        _train_and_write(cfg, eval_run, out_dir)
    except (OSError, RuntimeError, ValueError) as error:  # PyTorch raises RuntimeError
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
