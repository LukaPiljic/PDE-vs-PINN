"""Plot the error of the PINN against its number of interior points, for both samplers.

Usage: uv run --project python scripts/plot_collocation.py results/<machine>/<date>/collocation
           [--out collocation.png]

Needs results.csv from scripts/run_experiments.py --config experiments/collocation.toml. Draws one
panel per problem. Also prints the errors as a Markdown table.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import pandas as pd

from pdepinn.report.collect import read_results
from pdepinn.report.comparison import summarise
from pdepinn.report.plots import INK, MUTED, PINN_COLOR, error_line, style

SAMPLERS = {"sobol": ("Sobol points", PINN_COLOR), "uniform": ("uniform points", MUTED)}


def print_table(problem: str, configs: pd.DataFrame) -> None:
    print(f"\nRelative L2 error for {problem}, median (min to max) over the seeds:\n")
    print("| Points | " + " | ".join(name for name, _ in SAMPLERS.values()) + " |")
    print("|---" * (1 + len(SAMPLERS)) + "|")
    for n_int, rows in configs.groupby("n_int"):
        rows = rows.set_index("sampler")
        cells = [
            f"{rows['error'][s]:.1e} ({rows['error_min'][s]:.1e} to {rows['error_max'][s]:.1e})"
            for s in SAMPLERS
        ]
        print(f"| {n_int} | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the error against the number of points")
    parser.add_argument("directory", type=Path, help="directory with results.csv")
    parser.add_argument("--out", type=Path, help="default: collocation.png in that directory")
    args = parser.parse_args()
    out = args.out or args.directory / "collocation.png"

    configs = summarise(read_results(args.directory / "results.csv"))
    configs = configs[configs["method"] == "pinn"]
    problems = sorted(configs["problem"].unique())
    figure, axes = plt.subplots(1, len(problems), figsize=(4.8 * len(problems), 4.4), sharey=True,
                                squeeze=False, layout="constrained")  # fmt: skip
    for ax, problem in zip(axes[0], problems, strict=True):
        chosen = configs[configs["problem"] == problem]
        for shift, (sampler, (label, color)) in zip((0.97, 1.03), SAMPLERS.items(), strict=True):
            line = chosen[chosen["sampler"] == sampler].sort_values("n_int")
            # Moved apart a little, so that the bars do not cover each other.
            x = line["n_int"].to_numpy(float) * shift
            error_line(ax, x, line, color, label, dashed=sampler == "uniform")
        ticks = sorted(chosen["n_int"].unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks[::2], [f"{n:,}" for n in ticks[::2]])
        ax.minorticks_off()
        style(ax, f"Problem {problem}", "interior points", "")
        print_table(problem, chosen)
    axes[0, 0].set_ylabel("relative L2 error", color=MUTED)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper left", ncols=2, frameon=False, labelcolor=INK)
    figure.supxlabel(f"Median of {configs['runs'].max()} seeds. Bars: from the best to the worst.",
                     x=0.01, ha="left", color=MUTED, fontsize=8.5)  # fmt: skip
    figure.savefig(out, dpi=200)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
