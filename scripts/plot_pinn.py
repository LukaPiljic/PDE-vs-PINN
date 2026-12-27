"""Evaluate the results of scripts/sweep_pinn.sh: print a table of the errors and draw figures.

Usage: uv run --project python scripts/plot_pinn.py results/<machine>/<date>/pinn [--out-dir DIR]

pinn_loss.png        the two parts of the loss during training, for every configuration
pinn_error.png       where the best configuration is wrong, one map per seed
pinn_error_soft.png  the same for the best soft one, which is also wrong on the boundary

The best configuration is the one with the smallest mean error_l2. The errors in the table are
those of summary.json, so they use interior points only. The maps include the boundary.

Needs raw/, so run it on the machine that ran the sweep.
"""

import argparse
import csv
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np

from pdepinn.evaluate import predict_on_grid
from pdepinn.io import load_run
from pdepinn.problems import make_problem
from pdepinn.report.plots import INK, MUTED, error_map, loss_curves, style
from pdepinn.train import History

# Soft gets darker with its weight.
COLORS = {
    "hard": "#008a17",
    "soft, λ = 1": "#9a88e4",
    "soft, λ = 10": "#6a4ce2",
    "soft, λ = 100": "#3b288f",
}
SAMPLERS = {"uniform": "uniform", "sobol": "Sobol"}  # name in the text

Run = dict[str, str]  # a row of pinn.csv


def bc_label(run: Run) -> str:
    return "hard" if run["bc"] == "hard" else f"soft, λ = {float(run['lam_bc']):g}"


def run_dir(directory: Path, run: Run) -> Path:
    weight = "" if run["bc"] == "hard" else f"{float(run['lam_bc']):g}"
    return directory / "raw" / "runs" / f"{run['bc']}{weight}_{run['sampler']}_{run['seed']}"


def load_history(path: Path) -> History:
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    kinds = {"step": int, "phase": str}
    return History(
        **{
            f.name: [kinds.get(f.name, float)(row[f.name]) for row in rows]
            for f in fields(History)
            if f.name in rows[0]  # lbfgs_steps_done is not a column, but in summary.json
        }
    )


def print_table(configs: dict[tuple[str, str], list[Run]], best: tuple[str, str]) -> None:
    """Print the mean ± the sample standard deviation over the seeds, as Markdown."""
    print("| Boundary condition | Sampler | L2 error | Max error |\n|---|---|---|---|")
    for config, runs in configs.items():
        cells = []
        for column in ("error_l2", "error_max"):
            if all(run[column] for run in runs):
                errors = [float(run[column]) for run in runs]
                cells.append(f"{mean(errors):.2e} ± {stdev(errors):.1e}")
            else:  # no error if the training of a seed diverged
                cells.append("diverged")
        if config == best:
            cells = [f"**{cell}**" for cell in cells]
        print(f"| {config[0]} | {SAMPLERS[config[1]]} | {cells[0]} | {cells[1]} |")


def plot_losses(directory: Path, configs: dict[tuple[str, str], list[Run]], out: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey="row",
                                layout="constrained")  # fmt: skip
    for column, (sampler, name) in enumerate(SAMPLERS.items()):
        histories = {
            label: [load_history(run_dir(directory, run) / "history.csv") for run in runs]
            for (label, used), runs in configs.items()
            if used == sampler
        }
        loss_curves(axes[0, column], histories, COLORS, "pde")
        style(axes[0, column], f"Equation, {name} points", "", "mean residual²")
        # The loss of hard is 0 here, which a logarithmic axis cannot show.
        soft = {label: runs for label, runs in histories.items() if label != "hard"}
        loss_curves(axes[1, column], soft, COLORS, "bc")
        style(axes[1, column], f"Boundary, {name} points", "step", "mean (u − g)², without λ")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False,
                  labelcolor=INK)  # fmt: skip
    figure.suptitle("Both parts of the loss: median and range of 3 seeds, L-BFGS after the dotted "
                    "line", x=0.01, ha="left", color=INK, fontsize=13)  # fmt: skip
    figure.savefig(out, dpi=200)
    print(f"Wrote {out}")


def plot_errors(directory: Path, config: tuple[str, str], runs: list[Run], out: Path) -> None:
    fd = load_run(directory / "raw" / "fd")
    exact = predict_on_grid(make_problem(fd.meta["problem"]).exact, fd.x, fd.y)
    errors = [np.abs(np.load(run_dir(directory, run) / "u_pinn.npy") - exact) for run in runs]
    vmax = max(error.max() for error in errors)

    figure, axes = plt.subplots(1, len(runs), figsize=(12, 4), layout="constrained")
    for ax, run, error in zip(axes, runs, errors, strict=True):
        image = error_map(ax, error, vmax)
        style(ax, f"Seed {run['seed']}", "x", "y")
        j, i = np.unravel_index(error.argmax(), error.shape)
        ax.plot(fd.x[i], fd.y[j], "o", color="white", markeredgecolor=INK, markersize=7,
                clip_on=False, zorder=3)  # fmt: skip
        print(f"seed {run['seed']}: largest error {error.max():.2e} "
              f"at x = {fd.x[i]:.3f}, y = {fd.y[j]:.3f}")  # fmt: skip
    bar = figure.colorbar(image, ax=axes, shrink=0.85)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)
    title = f"|u − u_exact| for {config[0]} with {SAMPLERS[config[1]]} points"
    figure.suptitle(f"{title}, the largest error is marked",
                    x=0.01, ha="left", color=INK, fontsize=13)  # fmt: skip
    figure.savefig(out, dpi=200)
    print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a PINN sweep")
    parser.add_argument("directory", type=Path, help="directory with pinn.csv and raw/")
    parser.add_argument("--out-dir", type=Path, help="for the figures, default: directory")
    args = parser.parse_args()
    out_dir = args.out_dir or args.directory

    configs: dict[tuple[str, str], list[Run]] = defaultdict(list)
    with (args.directory / "pinn.csv").open(newline="") as file:
        for run in csv.DictReader(file):
            configs[bc_label(run), run["sampler"]].append(run)
    # An empty error_l2 means that training diverged. Such a configuration is never the best.
    ranking = sorted(
        configs, key=lambda config: mean(float(r["error_l2"] or "inf") for r in configs[config])
    )
    best = ranking[0]
    best_soft = next(config for config in ranking if config[0] != "hard")

    print_table(configs, best)
    fd = load_run(args.directory / "raw" / "fd").meta
    print(f"\nFor comparison, pde_solve on this grid: L2 error {fd['error_l2']:.2e}, "
          f"max error {fd['error_max']:.2e}\n")  # fmt: skip
    plot_losses(args.directory, configs, out_dir / "pinn_loss.png")
    plot_errors(args.directory, best, configs[best], out_dir / "pinn_error.png")
    plot_errors(args.directory, best_soft, configs[best_soft], out_dir / "pinn_error_soft.png")


if __name__ == "__main__":
    main()
