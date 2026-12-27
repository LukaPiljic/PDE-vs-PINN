"""pinn-train: trains a PINN and compares it with a run of pde_solve on the same grid.

Exit codes: 0 success, 1 bad input or other error, 2 unknown or malformed flag.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

from pdepinn.evaluate import evaluate
from pdepinn.io import FdRun, load_run
from pdepinn.problems import make_problem
from pdepinn.train import TrainConfig, train

# Every field of TrainConfig needs an entry here.
_HELP = {
    "problem": "test problem, must be the one of --eval-run",
    "bc": "boundary condition as part of the loss (soft) or built into the network (hard)",
    "lam_bc": "weight of the boundary loss, only used with --bc soft",
    "width": "neurons per hidden layer",
    "depth": "number of hidden layers",
    "sampler": "how the interior points are drawn",
    "n_int": "number of interior points, a power of 2 for sobol",
    "n_bc_per_edge": "number of boundary points on each edge",
    "resample_every": "Adam steps between new points, 0 = always the same points",
    "adam_steps": "number of Adam steps",
    "adam_lr": "learning rate of Adam",
    "lbfgs_steps": "number of L-BFGS steps after Adam",
    "seed": "seed of the weights and the points",
    "dtype": "precision of the network",
    "device": "PyTorch device, such as cpu or cuda",
    "threads": "number of CPU threads",
    "log_every": "steps between two entries of the loss history",
}
_CHOICES = {
    "problem": ("sine", "poly"),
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


def _train_and_evaluate(cfg: TrainConfig, eval_run: Path, out_dir: Path) -> None:
    run = _load_eval_run(eval_run, out_dir, cfg.problem)
    model, history = train(cfg)
    errors = evaluate(model, run, make_problem(cfg.problem))
    print(
        f"{cfg.problem} {run.meta['nx']}x{run.meta['ny']} pinn: "
        f"error_l2 = {errors['error_l2']:.3e}, trained in {history.wall_s[-1]:.3g} s"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its exit code."""
    cfg, eval_run, out_dir = parse_args(argv)
    try:
        _train_and_evaluate(cfg, eval_run, out_dir)
    except (OSError, RuntimeError, ValueError) as error:  # PyTorch raises RuntimeError
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
