"""Plot the relative error against the wall-clock time for finite differences (FD) and the PINN.

Usage: uv run --project python scripts/plot_error_vs_time.py results/<machine>/<date>/m4
           [--out error_vs_time.png]

Needs results.csv from scripts/run_experiments.py. Draws one panel per problem: a line per FD method
that connects its grid sizes, and a dot per PINN configuration with a bar over its seeds, darker for
more training steps. A dashed line leads from the most accurate PINN to the smallest FD grid that is
at least as accurate. The text below the panels states the rules of docs/experiments.md.

Also prints that comparison in numbers, and all configurations as Markdown tables.
"""

import argparse
import itertools
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from pdepinn.app.figures import COLORS, NAMES
from pdepinn.app.figures import PINN_SHADES as SHADES
from pdepinn.report.collect import read_results
from pdepinn.report.comparison import best_pinn, matching_fd, summarise
from pdepinn.report.plots import GRID, INK, MUTED, style

# Few to many training steps. Not the green of plot_pinn.py: with red-green colour blindness, it
# looks like the orange of CG.
PINN_SHADES = LinearSegmentedColormap.from_list("pinn", SHADES)
# In this order. The first one is the fairer comparison, see docs/experiments.md.
TITLES = {
    "mixed": "Problem mixed",
    "sine": "Problem sine, where CG needs only a few iterations",
}


def threads_text(threads: int) -> str:
    return f"{threads} thread{'s' if threads > 1 else ''}"


def fd_name(method: str, threads: int) -> str:
    return NAMES[method] + (" + OpenMP" if threads > 1 else "")


def draw_fd(ax: plt.Axes, configs: pd.DataFrame) -> None:
    fd = configs[configs["method"] != "pinn"]
    # Jacobi first, and one thread before several
    for (method, threads), line in sorted(
        fd.groupby(["method", "threads"]), key=lambda item: (item[0][0] == "cg", item[0][1])
    ):
        line = line.sort_values("nx")
        parallel = threads > 1
        ax.plot(
            line["cost_s"],
            line["error"],
            "o--" if parallel else "o-",
            color=COLORS[method],
            linewidth=2,
            markersize=8,
            markerfacecolor="white" if parallel else COLORS[method],
            markeredgecolor=COLORS[method] if parallel else "white",
            markeredgewidth=1.5,
            label=f"{fd_name(method, threads)}, {threads_text(threads)}",
        )
        if (method, threads) == ("cg", 1):
            for end, offset in ((line.iloc[0], (-6, 9)), (line.iloc[-1], (9, -3))):
                ax.annotate(f"n = {end['nx']}", (end["cost_s"], end["error"]), offset,
                            textcoords="offset points", color=MUTED, fontsize=9)  # fmt: skip


def total_steps(configs: pd.DataFrame) -> pd.Series:
    return configs["adam_steps"] + configs["lbfgs_steps"]


def pinn_colors(configs: pd.DataFrame) -> dict[int, tuple[float, ...]]:
    """Return a shade for every number of steps, so that all panels use the same ones."""
    steps = sorted(total_steps(configs).dropna().unique())
    positions = np.linspace(0, 1, len(steps)) if len(steps) > 1 else [0.5]
    return {n: PINN_SHADES(position) for n, position in zip(steps, positions, strict=True)}


def draw_pinn(ax: plt.Axes, pinn: pd.DataFrame, steps: int, color: tuple[float, ...]) -> None:
    """Draw the PINN configurations with this many steps."""
    # A diverged training has an infinite error. 1 is the error of the answer u = 0.
    error, low, high = (pinn[key].clip(upper=1) for key in ("error", "error_min", "error_max"))
    ax.errorbar(
        pinn["cost_s"],
        error,
        yerr=[error - low, high - error],
        fmt="D",
        color=color,
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1,
        elinewidth=1.5,
        label=f"PINN, {threads_text(pinn['threads'].iloc[0])}, {steps:,} steps",
    )


def draw_match(ax: plt.Axes, pinn: pd.Series, fd: pd.Series | None) -> None:
    """Show which FD run is as accurate as the best PINN."""
    # The lower left corner is free, because every method needs time to become accurate.
    corner = {"xytext": (0.03, 0.05), "textcoords": "axes fraction", "color": INK, "fontsize": 10}
    if fd is None:
        text = "No FD run is as accurate\nas the best PINN."
        ax.annotate(text, (0, 0), xycoords="axes fraction", **corner)
        return
    # From the PINN to the left at the same error, then down to the FD run.
    ax.plot([pinn["cost_s"], fd["cost_s"], fd["cost_s"]], [pinn["error"]] * 2 + [fd["error"]], "--",
            color=MUTED, linewidth=1.5, zorder=1)  # fmt: skip
    ax.plot(fd["cost_s"], fd["error"], "o", markersize=15, markerfacecolor="none",
            markeredgecolor=INK, markeredgewidth=1.5)  # fmt: skip
    text = (
        f"{fd_name(fd['method'], fd['threads'])}, n = {fd['nx']}:\nat least as accurate as the\n"
        f"best PINN, {speedup(pinn, fd)} times faster"
    )
    line = {"arrowstyle": "-", "color": INK, "linewidth": 1, "shrinkB": 9, "relpos": (0.4, 1)}
    ax.annotate(text, (fd["cost_s"], fd["error"]), arrowprops=line, **corner)


def speedup(pinn: pd.Series, fd: pd.Series) -> str:
    """Return the ratio of the times with 2 digits, because they are not more accurate than that."""
    return f"{float(f'{pinn["cost_s"] / fd["cost_s"]:.2g}'):,.0f}"


def rules(configs: pd.DataFrame, diverged: int) -> str:
    """Return the caption. A figure is often seen without the page that explains it."""
    is_pinn = configs["method"] == "pinn"
    repeats, seeds = (configs[mask]["runs"].max() for mask in (~is_pinn, is_pinn))
    text = (
        "Error: relative L2 error against the exact solution. Time: setup, solve and "
        f"reconstruction for FD (median of {repeats} runs), training for the PINN (median of "
        f"{seeds} seeds), on the same CPU. Bars: from the best to the worst seed. Steps: Adam and "
        "L-BFGS together. Not included: "
        "the search for good PINN settings, and evaluating the trained PINN."
    )
    if diverged:
        text += f" {diverged} trainings diverged. They are drawn at an error of 1."
    return text


def report(problem: str, pinn: pd.Series, fd: pd.Series | None) -> str:
    text = (
        f"{problem}: the most accurate PINN (width {pinn['width']}, {pinn['n_int']} points, "
        f"{pinn['adam_steps']} + {pinn['lbfgs_steps']} steps) reaches {pinn['error']:.1e} after "
        f"{pinn['cost_s']:.3g} s. Evaluating it on the grid takes "
        f"{1000 * pinn['t_infer_s']:.2g} ms. "
    )
    if fd is None:
        return text + "No FD run is as accurate."
    return text + (
        f"{fd_name(fd['method'], fd['threads'])} with n = {fd['nx']} reaches "
        f"{fd['error']:.1e} after {fd['cost_s']:.2g} s, {speedup(pinn, fd)} times faster."
    )


def print_table(problem: str, configs: pd.DataFrame) -> None:
    print(f"\n| {problem} | Relative L2 error: median (min to max) | Time in s |\n|---|---|---|")
    for _, row in configs.sort_values(["method", "threads", "nx", "cost_s"]).iterrows():
        if row["method"] == "pinn":
            name = (
                f"PINN, width {row['width']}, {row['n_int']} points, "
                f"{row['adam_steps']} + {row['lbfgs_steps']} steps"
            )
            error = f"{row['error']:.1e} ({row['error_min']:.1e} to {row['error_max']:.1e})"
        else:
            name = f"{fd_name(row['method'], row['threads'])}, n = {row['nx']}"
            error = f"{row['error']:.1e}"
        print(f"| {name} | {error} | {row['cost_s']:.2g} |")
    print()


def draw_legend(figure: plt.Figure) -> None:
    """Draw a legend with FD in the first row and the PINN in the second."""
    entries = {}
    for ax in figure.axes:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles, strict=True))
    fd = [label for label in entries if not label.startswith("PINN")]
    pinn = [label for label in entries if label.startswith("PINN")]
    columns = list(itertools.zip_longest(fd, pinn, fillvalue=""))
    labels = [label for column in columns for label in column]  # Matplotlib fills columns first
    handles = [entries.get(label, Line2D([], [], linestyle="none")) for label in labels]
    figure.legend(handles, labels, loc="outside upper left", ncols=len(columns), frameon=False,
                  labelcolor=INK)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot error against time for FD and the PINN")
    parser.add_argument("directory", type=Path, help="directory with results.csv")
    parser.add_argument("--out", type=Path, help="default: error_vs_time.png in that directory")
    args = parser.parse_args()
    out = args.out or args.directory / "error_vs_time.png"

    results = read_results(args.directory / "results.csv")
    for run in results[results["converged"].eq(False).fillna(False)]["run"]:
        print(f"skipping {run}: not converged")

    found = set(results["problem"])
    problems = [name for name in TITLES if name in found] + sorted(found - TITLES.keys())
    configs = summarise(results)
    colors = pinn_colors(configs)
    figure, axes = plt.subplots(1, len(problems), figsize=(5.8 * len(problems), 5.6), sharex=True,
                                sharey=True, squeeze=False, layout="constrained")  # fmt: skip
    for ax, problem in zip(axes[0], problems, strict=True):
        chosen = configs[configs["problem"] == problem]
        pinn = best_pinn(chosen)
        fd = matching_fd(chosen, pinn["error"])
        draw_fd(ax, chosen)
        for steps, group in chosen.groupby(total_steps(chosen)):
            draw_pinn(ax, group, steps, colors[steps])
        draw_match(ax, pinn, fd)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.margins(y=0.08)  # for the labels at both ends of CG
        ax.grid(which="major", color=GRID, linewidth=0.8)
        style(ax, TITLES.get(problem, f"Problem {problem}"), "wall-clock time in seconds", "")
        print(report(problem, pinn, fd))
        print_table(problem, chosen)
    axes[0, 0].set_ylabel("relative L2 error", color=MUTED)

    draw_legend(figure)
    diverged = int(results["rel_error_l2"].isna().sum())
    caption = textwrap.fill(rules(configs, diverged), 88 * len(problems))
    figure.supxlabel(caption, x=0.01, ha="left", color=MUTED, fontsize=8.5)
    figure.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
