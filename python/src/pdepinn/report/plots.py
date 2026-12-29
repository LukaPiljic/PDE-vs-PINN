"""Draws loss curves, error maps and sweeps with Matplotlib, all in the style of docs/images.

Each function draws into the axes it gets, so that a caller can combine them into one figure.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.image import AxesImage

from pdepinn.app.figures import COLORS, ERROR_SCALE
from pdepinn.train import History

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Not the green of plot_pinn.py: with red-green colour blindness, it looks like the orange of CG.
PINN_COLOR = COLORS["pinn"]
ERROR_CMAP = LinearSegmentedColormap.from_list("error", ERROR_SCALE)


def style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Set the texts and give the axes the common look."""
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(which="both", colors=MUTED, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)


def loss_curves(
    ax: Axes,
    runs: Mapping[str, Sequence[History]],
    colors: Mapping[str, str],
    column: str = "loss",
) -> None:
    """Draw one line per configuration: the median over its runs, with a band from min to max.

    runs and colors have the same keys, which become the labels. column is "loss", "pde", "bc" or
    "data".
    A dotted line shows where Adam ends and L-BFGS starts.
    """
    adam_ends = set()
    for label, histories in runs.items():
        steps = histories[0].step
        if any(history.step != steps for history in histories):
            raise ValueError(f"the runs of {label!r} were logged at different steps")
        values = np.array([getattr(history, column) for history in histories])
        ax.fill_between(
            steps, values.min(axis=0), values.max(axis=0), color=colors[label], alpha=0.15, lw=0
        )
        ax.plot(steps, np.median(values, axis=0), color=colors[label], linewidth=2, label=label)
        if "lbfgs" in histories[0].phase:
            adam_ends.add(steps[histories[0].phase.index("lbfgs") - 1])
    for step in adam_ends:
        ax.axvline(step, color=MUTED, linewidth=1, linestyle=":")
    ax.set_yscale("log")
    ax.grid(which="major", color=GRID, linewidth=0.8)


def error_line(
    ax: Axes, x: Sequence[float], configs: pd.DataFrame, color: str, label: str, dashed: bool
) -> None:
    """Draw the median errors against x, with bars from the best to the worst seed.

    configs has the columns of pdepinn.report.comparison.summarise. An infinite error, from a
    diverged training, is drawn at 1 or at the largest finite error if that is larger.
    """
    columns = ["error", "error_min", "error_max"]
    values = configs[columns].to_numpy(float, copy=True)
    values[np.isinf(values)] = max(1.0, values[np.isfinite(values)].max(initial=-math.inf))
    error, low, high = values.T
    ax.errorbar(
        x,
        error,
        yerr=[error - low, high - error],
        fmt="o--" if dashed else "o-",
        color=color,
        linewidth=2,
        elinewidth=1.5,
        markersize=8,
        markerfacecolor="white" if dashed else color,
        markeredgecolor=color if dashed else "white",
        markeredgewidth=1.5,
        label=label,
    )
    ax.set_yscale("log")
    ax.grid(which="major", axis="y", color=GRID, linewidth=0.8)


def error_map(ax: Axes, error: np.ndarray, vmax: float | None = None) -> AxesImage:
    """Draw |u - u_exact|, indexed error[j, i] with the boundary, and return it for a colour bar.

    The colours go from 0 to vmax, by default the largest error.
    """
    image = ax.imshow(
        error,
        origin="lower",  # row 0 is y = 0, but imshow puts it at the top by default
        extent=(0, 1, 0, 1),
        cmap=ERROR_CMAP,
        vmin=0,
        vmax=error.max() if vmax is None else vmax,
    )
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    return image
