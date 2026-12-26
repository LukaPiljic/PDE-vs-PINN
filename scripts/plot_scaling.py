# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.10"]
# ///
"""Plot a thread sweep: speedup, parallel efficiency and memory bandwidth against threads.

Usage: uv run scripts/plot_scaling.py results/<machine>/<date>/omp [more directories]
           [--kernel cg_iter] [--best] [--out scaling.png]

Needs omp.csv from scripts/sweep_threads.sh. The bandwidth panel also shows STREAM Triad if there
is a stream.csv from scripts/run_stream.sh in the first directory.

With a second directory, e.g. omp-spread, the plot compares two ways of pinning the threads. Both
need the same grid sizes. The second one has dashed lines and hollow markers.

The times are medians. If other programs were running during the sweep, use --best: it takes the
fastest repetition, which they disturb least.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt

COLORS = ["#257de0", "#f47230"]  # one per grid size
MARKERS = ["o", "s"]  # the same, for readers who cannot tell the colours apart
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
KERNEL_NAMES = {"cg_iter": "100 CG iterations", "cg_fused": "100 fused CG iterations"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_sweep(directory: Path, kernel: str, column: str) -> dict[int, dict[int, dict[str, float]]]:
    """Return n -> threads -> speedup, efficiency and bandwidth of one kernel."""
    sweep: dict[int, dict[int, dict[str, float]]] = {}
    for row in read_csv(directory / "omp.csv"):
        if row["kernel"] == kernel:
            time = float(row[column])
            bandwidth = 1e-9 * int(row["bytes_per_call"]) / time
            runs = sweep.setdefault(int(row["nx"]), {})
            runs[int(row["threads"])] = {"time": time, "bandwidth": bandwidth}
    if not sweep:
        raise SystemExit(f"error: no runs of {kernel} in {directory / 'omp.csv'}")
    for n, runs in sweep.items():
        if 1 not in runs:
            raise SystemExit(f"error: no run with 1 thread for n = {n}, so there is no speedup")
        for threads, run in runs.items():
            run["speedup"] = runs[1]["time"] / run["time"]
            run["efficiency"] = 100 * run["speedup"] / threads
        sweep[n] = dict(sorted(runs.items()))
    return dict(sorted(sweep.items()))


def load_triad(directory: Path) -> dict[int, float]:
    """Return threads -> GB/s, or nothing if STREAM did not run."""
    path = directory / "stream.csv"
    if not path.exists():
        print(f"no {path}, so the plot has no STREAM line")
        return {}
    return {
        int(row["threads"]): float(row["bandwidth_gb_per_s"])
        for row in read_csv(path)
        if row["function"] == "triad"
    }


def plot_series(
    axes: list[plt.Axes], runs: dict, label: str, color: str, marker: str, second: bool
) -> None:
    for ax, quantity in zip(axes, ("speedup", "efficiency", "bandwidth"), strict=True):
        values = [run[quantity] for run in runs.values()]
        ax.plot(
            list(runs),
            values,
            color=color,
            linewidth=2,
            linestyle="--" if second else "-",
            marker=marker,
            markersize=8,
            markerfacecolor="white" if second else color,
            markeredgecolor=color if second else "white",
            markeredgewidth=1.5,
            label=label,
            zorder=3,
        )


def style(ax: plt.Axes, title: str, ylabel: str, threads: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads, [str(t) for t in threads])
    ax.minorticks_off()
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel("threads", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(which="both", colors=MUTED, length=0)
    ax.grid(which="major", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot a thread sweep")
    parser.add_argument("directory", type=Path, nargs="+", help="one or two, each with omp.csv")
    parser.add_argument("--kernel", default="cg_iter", help="default: cg_iter")
    parser.add_argument("--best", action="store_true", help="fastest repetition, not the median")
    parser.add_argument("--out", type=Path, help="default: scaling.png in the first directory")
    args = parser.parse_args()
    if len(args.directory) > 2:
        parser.error("at most two directories")
    out = args.out or args.directory[0] / "scaling.png"
    column = "t_min_s" if args.best else "t_median_s"

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    speedup_ax, efficiency_ax, bandwidth_ax = axes
    all_threads: set[int] = set()
    sweeps = [load_sweep(directory, args.kernel, column) for directory in args.directory]
    sizes = list(sweeps[0])
    if len(sizes) > len(COLORS):
        raise SystemExit("error: more than two grid sizes")
    if any(list(sweep) != sizes for sweep in sweeps):
        raise SystemExit("error: the directories have different grid sizes")
    for directory, sweep in zip(args.directory, sweeps, strict=True):
        for (n, runs), color, marker in zip(sweep.items(), COLORS, MARKERS, strict=False):
            label = f"{n} × {n}"
            if len(args.directory) > 1:
                label += f", {directory.name}"
            plot_series(list(axes), runs, label, color, marker, second=sweep is not sweeps[0])
            all_threads |= runs.keys()
            print(f"{label}: " + ", ".join(f"{t}T {r['speedup']:.2f}x" for t, r in runs.items()))
    threads = sorted(all_threads)

    # One legend for all panels, before the reference lines, which each panel names itself.
    handles, labels = speedup_ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False,
                  labelcolor=INK, handlelength=3.5)  # fmt: skip

    reference = {"color": MUTED, "linewidth": 1.5, "linestyle": ":", "zorder": 2}
    ideal = speedup_ax.plot(threads, threads, label="ideal", **reference)
    speedup_ax.legend(handles=ideal, frameon=False, labelcolor=INK)
    speedup_ax.set_yscale("log", base=2)  # makes the ideal a straight line
    speedup_ax.set_yticks(threads, [str(t) for t in threads])
    efficiency_ax.axhline(100, **reference)
    triad = {t: rate for t, rate in load_triad(args.directory[0]).items() if t in all_threads}
    if triad:
        stream = bandwidth_ax.plot(
            list(triad), list(triad.values()), label="STREAM Triad", **reference
        )
        bandwidth_ax.legend(handles=stream, frameon=False, labelcolor=INK)

    style(speedup_ax, "Speedup", "time with 1 thread / time", threads)
    style(efficiency_ax, "Parallel efficiency", "speedup / threads in %", threads)
    style(bandwidth_ax, "Memory bandwidth", "GB/s", threads)
    efficiency_ax.set_ylim(bottom=0)
    bandwidth_ax.set_ylim(bottom=0)
    times = "fastest repetition" if args.best else "median"
    figure.suptitle(f"Strong scaling of {KERNEL_NAMES.get(args.kernel, args.kernel)} ({times})",
                    x=0.01, ha="left", color=INK, fontsize=13)  # fmt: skip

    figure.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
