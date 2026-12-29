"""Plot how well u is reconstructed from noisy observations, with and without the equation.

Usage: uv run --project python scripts/plot_observations.py results/<machine>/<date>/observations
           [--out observations.png]

Needs results.csv from scripts/run_experiments.py --config experiments/observations.toml, which
explains the experiment. Also prints the errors as a Markdown table.
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import pandas as pd

from pdepinn.report.collect import read_results
from pdepinn.report.comparison import summarise
from pdepinn.report.plots import INK, MUTED, PINN_COLOR, error_line, style


def lines(configs: pd.DataFrame) -> dict[tuple[bool, int], pd.DataFrame]:
    """Return the configurations per (uses the equation, training steps), sorted by the noise."""
    steps = configs["adam_steps"] + configs["lbfgs_steps"]
    return {
        (bool(equation), int(n)): line.sort_values("obs_noise")
        for (equation, n), line in configs.groupby([configs["n_int"] > 0, steps])
    }


def label(equation: bool, steps: int) -> str:
    return f"{'observations + equation' if equation else 'observations only'}, {steps:,} steps"


def print_table(chosen: dict[tuple[bool, int], pd.DataFrame], noises: list[float]) -> None:
    print("Relative L2 error, median (min to max) over the seeds:\n")
    print("| Noise | " + " | ".join(label(*key) for key in chosen) + " |")
    print("|---" * (1 + len(chosen)) + "|")
    for noise in noises:
        cells = []
        for line in chosen.values():
            row = line.set_index("obs_noise").loc[noise]
            cells.append(f"{row['error']:.1e} ({row['error_min']:.1e} to {row['error_max']:.1e})")
        print(f"| {noise:g} | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the error against the noise")
    parser.add_argument("directory", type=Path, help="directory with results.csv")
    parser.add_argument("--out", type=Path, help="default: observations.png in that directory")
    args = parser.parse_args()
    out = args.out or args.directory / "observations.png"

    configs = summarise(read_results(args.directory / "results.csv"))
    configs = configs[configs["method"] == "pinn"]
    chosen = lines(configs)
    noises = sorted(configs["obs_noise"].unique())
    longest = max(steps for _, steps in chosen)

    figure, ax = plt.subplots(figsize=(7.2, 5), layout="constrained")
    for number, ((equation, steps), line) in enumerate(chosen.items()):
        # Evenly spaced, because a log axis has no 0. Moved apart, so that the bars do not overlap.
        shift = 0.06 * (number - (len(chosen) - 1) / 2)
        x = [noises.index(noise) + shift for noise in line["obs_noise"]]
        color = PINN_COLOR if equation else MUTED
        error_line(ax, x, line, color, label(equation, steps), dashed=steps < longest)
    ax.set_xticks(range(len(noises)), [f"{noise:g}" for noise in noises])
    problem, n_obs = configs[["problem", "n_obs"]].iloc[0]
    style(ax, f"Problem {problem}, u observed at {n_obs} points, boundary values unknown",
          "standard deviation of the noise", "relative L2 error")  # fmt: skip
    figure.legend(loc="outside upper left", ncols=2, frameon=False, labelcolor=INK)
    caption = (
        f"Median of {configs['runs'].max()} seeds, which also choose the points and the noise. "
        "Bars: from the best to the worst. The errors are against the exact solution without noise."
    )
    figure.supxlabel(textwrap.fill(caption, 110), x=0.01, ha="left", color=MUTED, fontsize=8.5)
    figure.savefig(out, dpi=200)

    print_table(chosen, noises)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
