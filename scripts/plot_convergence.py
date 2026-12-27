# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.10", "numpy>=2.0"]
# ///
"""Plot the results of scripts/sweep_convergence.sh and print the fitted slopes.

Usage: uv run scripts/plot_convergence.py results/<machine>/<date>/convergence [--out plot.png]

Left:  error against h, from sine. poly is solved exactly, so its error is only round-off.
Right: iterations against h, from poly. On sine, CG needs only 1 iteration, or a few on fine grids
       because of round-off, so there is no slope to fit.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_series(
    rows: list[dict[str, str]], problem: str, solver: str, column: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return h and the given column for all converged runs on square grids."""
    points = []
    for row in rows:
        if (row["problem"], row["solver"]) != (problem, solver) or row["nx"] != row["ny"]:
            continue
        if row["converged"] != "True":
            print(f"skipping {problem}/{solver} n={row['nx']}: not converged")
            continue
        points.append((1 / (int(row["nx"]) + 1), float(row[column])))
    if len(points) < 2:
        raise SystemExit(f"error: need at least 2 converged runs of {problem}/{solver}")
    h, values = np.array(sorted(points)).T
    return h, values


def plot_fit(ax: plt.Axes, h: np.ndarray, values: np.ndarray, name: str, color: str) -> None:
    """Draw the measurements as dots and the least-squares fit C h^p as a line."""
    slope, intercept = np.polyfit(np.log(h), np.log(values), 1)
    print(f"{name}: slope {slope:.3f}")
    ax.plot(h, np.exp(intercept) * h**slope, color=color, linewidth=2, zorder=2)
    ax.plot(h, values, "o", color=color, markersize=8, markeredgecolor="white",
            markeredgewidth=1.5, zorder=3)  # fmt: skip
    ax.plot([], [], "o-", color=color, linewidth=2, label=rf"{name} $\propto h^{{{slope:.2f}}}$")


def style(ax: plt.Axes, title: str, ylabel: str, h: np.ndarray) -> None:
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(h, [f"1/{round(1 / step)}" for step in h])
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel("grid spacing h", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(which="both", colors=MUTED, length=0)
    ax.grid(which="major", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.legend(frameon=False, labelcolor=INK)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a convergence sweep")
    parser.add_argument("directory", type=Path, help="directory with convergence.csv")
    parser.add_argument("--out", type=Path, help="default: convergence.png in that directory")
    args = parser.parse_args()
    out = args.out or args.directory / "convergence.png"

    with (args.directory / "convergence.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))

    figure, (error_ax, iteration_ax) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")

    h, values = load_series(rows, "sine", "cg", "error_max")
    plot_fit(error_ax, h, values, "max error", BLUE)
    h, values = load_series(rows, "sine", "cg", "error_l2")
    plot_fit(error_ax, h, values, "L2 error", ORANGE)
    style(error_ax, "Error against the exact solution (sine)", "error", h)

    h, values = load_series(rows, "poly", "jacobi", "iterations")
    plot_fit(iteration_ax, h, values, "Jacobi", BLUE)
    h, values = load_series(rows, "poly", "cg", "iterations")
    plot_fit(iteration_ax, h, values, "CG", ORANGE)
    style(iteration_ax, "Iterations to converge (poly)", "iterations", h)

    figure.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
