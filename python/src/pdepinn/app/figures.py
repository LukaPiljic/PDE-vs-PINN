"""Turns results into Plotly figures. Knows nothing about Streamlit."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pdepinn.app.logic import FdResult, Result, frame_at

NAMES = {"jacobi": "Jacobi", "cg": "CG", "pinn": "PINN"}
# One colour per method, the same in every chart (and in docs/images/convergence.png).
COLORS = {"jacobi": "#257de0", "cg": "#f47230", "pinn": "#a8326f"}
PINN_SHADES = ["#dd88c0", COLORS["pinn"], "#5c0d3a"]  # few to many training steps

# Light to dark in a single hue, so darker always means larger. Neither hue belongs to a method.
SOLUTION_SCALE = ["#eaf6f4", "#a5d9d2", "#55b3a9", "#1c847a", "#0a4f49"]
ERROR_SCALE = ["#f1eefc", "#c8bdf2", "#9a88e4", "#6a4ce2", "#3b288f"]

MAX_POINTS = 2000  # per line; the browser does not need all 61,000 Jacobi iterations


def _map(
    result: Result, z: np.ndarray, title: str, scale: list[str], zmin: float, zmax: float
) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            x=result.x,
            y=result.y,
            z=z,  # z[j, i], and Plotly also takes rows as y
            zmin=zmin,
            zmax=zmax,
            colorscale=scale,
            colorbar={"thickness": 12, "exponentformat": "e", "outlinewidth": 0},
            hovertemplate="x = %{x:.3f}<br>y = %{y:.3f}<br>%{z:.4e}<extra></extra>",
        )
    )
    figure.update_layout(title=title, margin={"l": 0, "r": 0, "t": 48, "b": 0}, height=420)
    figure.update_xaxes(range=[0, 1], title="x", constrain="domain", showgrid=False)
    figure.update_yaxes(
        range=[0, 1], title="y", scaleanchor="x", constrain="domain", showgrid=False
    )
    return figure


def heatmap(result: Result) -> go.Figure:
    """The solution u."""
    return _map(result, result.u, "Solution u", SOLUTION_SCALE, 0, float(result.u.max()))


def error_map(result: Result) -> go.Figure:
    """The error |u - u_exact|. It has its own colour range: next to u it would look like 0."""
    title = "Error |u − u_exact|"
    return _map(result, result.error, title, ERROR_SCALE, 0, float(result.error.max()))


def frame_maps(results: Sequence[FdResult], iteration: int) -> list[go.Figure]:
    """u after the given iteration, one map per result, all with the same colour range.

    The range comes from the final solutions, so it also stays the same between iterations.
    """
    zmax = max(float(result.u.max()) for result in results)
    maps = []
    for result in results:
        shown, u = frame_at(result, iteration)
        done = result.converged and shown == result.iterations
        state = f"converged at {shown:,}" if done else f"iteration {shown:,}"
        maps.append(_map(result, u, f"{NAMES[result.method]}: {state}", SOLUTION_SCALE, 0, zmax))
    return maps


def residual_plot(results: Sequence[FdResult]) -> go.Figure:
    """Relative residual against iteration, one line per result."""
    figure = go.Figure()
    for result in results:
        # Every solve starts from w = 0, where the relative residual is 1.
        residuals = np.array([1.0, *result.residual_history])
        count = min(len(residuals), MAX_POINTS)
        kept = np.linspace(0, len(residuals) - 1, count).round().astype(int)
        name = NAMES[result.method]
        figure.add_scatter(
            x=kept,
            y=residuals[kept],
            name=name,
            mode="lines",
            line={"color": COLORS[result.method], "width": 2},
            hovertemplate=f"{name}, iteration %{{x:,}}<br>residual %{{y:.2e}}<extra></extra>",
        )
        figure.add_annotation(
            x=int(kept[-1]),
            y=float(np.log10(residuals[-1])),  # annotations use the exponent on a log axis
            text=f"{name}: {result.iterations:,} iterations",
            showarrow=False,
            xanchor="left",
            xshift=6,
            yshift=10,
        )
    figure.update_layout(
        title="Relative residual ‖b − Aw‖ / ‖b‖",
        showlegend=False,  # the lines are labelled at their ends
        # Room for the label of the longest line. In pixels, because the text does not shrink.
        margin={"l": 0, "r": 140, "t": 48, "b": 0},
        height=380,
    )
    longest = max(result.iterations for result in results)
    figure.update_xaxes(title="iteration", range=[0, longest], tickformat=",")
    figure.update_yaxes(type="log", exponentformat="power", dtick=2)
    return figure


def pair_maps(results: Sequence[Result], field: str) -> list[go.Figure]:
    """The solution ("u") or the error ("error") of each result, all with the same colour range."""
    text, scale = {
        "u": ("solution u", SOLUTION_SCALE),
        "error": ("error |u − u_exact|", ERROR_SCALE),
    }[field]
    zmax = max(float(getattr(result, field).max()) for result in results)
    return [
        _map(result, getattr(result, field), f"{NAMES[result.method]}: {text}", scale, 0, zmax)
        for result in results
    ]


def loss_plot(history: Sequence[tuple[int, float]], total: int) -> go.Figure:
    """Loss against training step. The axis always reaches to total, also during the training."""
    steps, losses = zip(*history, strict=True)
    figure = go.Figure(
        go.Scatter(
            x=steps,
            y=losses,
            mode="lines",
            line={"color": COLORS["pinn"], "width": 2},
            hovertemplate="step %{x:,}<br>loss %{y:.2e}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Training loss", margin={"l": 0, "r": 0, "t": 48, "b": 0}, height=420
    )
    figure.update_xaxes(title="training step", range=[0, total], tickformat=",")
    figure.update_yaxes(type="log", exponentformat="power")
    return figure


def error_vs_time(configs: pd.DataFrame) -> go.Figure:
    """Relative error against wall-clock time, like docs/images/error_vs_time.png.

    configs are the rows of pdepinn.report.comparison.summarise for one problem.
    """
    figure = go.Figure()
    fd, pinn = configs[configs["method"] != "pinn"], configs[configs["method"] == "pinn"]
    # Jacobi first, and one thread before several
    for (method, threads), line in sorted(
        fd.groupby(["method", "threads"]), key=lambda item: (item[0][0] == "cg", item[0][1])
    ):
        line = line.sort_values("nx")
        parallel = threads > 1
        name = f"{NAMES[method]}{' + OpenMP' if parallel else ''}"
        figure.add_scatter(
            x=line["cost_s"].tolist(),
            y=line["error"].tolist(),
            name=f"{name}, {threads} thread{'s' if parallel else ''}",
            mode="lines+markers",
            line={"color": COLORS[method], "width": 2, "dash": "dash" if parallel else "solid"},
            marker={
                "size": 9,
                "color": "white" if parallel else COLORS[method],
                "line": {"color": COLORS[method] if parallel else "white", "width": 1.5},
            },
            customdata=line["nx"].tolist(),
            hovertemplate=f"{name}, n = %{{customdata}}<br>%{{x:.2g}} s<br>error %{{y:.1e}}"
            "<extra></extra>",
        )
    groups = list(pinn.groupby(pinn["adam_steps"] + pinn["lbfgs_steps"]))
    for i, (steps, group) in enumerate(groups):
        # From the first to the last shade, also if there are more or fewer than three groups.
        shade = PINN_SHADES[round(i * (len(PINN_SHADES) - 1) / max(len(groups) - 1, 1))]
        # A diverged training has an infinite error. 1 is the error of the answer u = 0.
        error, low, high = (
            group[key].astype(float).clip(upper=1) for key in ("error", "error_min", "error_max")
        )
        figure.add_scatter(
            x=group["cost_s"].tolist(),
            y=error.tolist(),
            error_y={
                "array": (high - error).tolist(),
                "arrayminus": (error - low).tolist(),
                "thickness": 1.5,
                "width": 0,
            },
            name=f"PINN, {int(steps):,} steps",
            mode="markers",
            marker={
                "symbol": "diamond",
                "size": 11,
                "color": shade,
                "line": {"color": "white", "width": 1},
            },
            customdata=group[["width", "n_int"]].astype(int).to_numpy().tolist(),
            hovertemplate="PINN, width %{customdata[0]}, %{customdata[1]:,} points"
            "<br>%{x:.3g} s<br>error %{y:.1e}<extra></extra>",
        )
    figure.update_layout(
        title="Error against time",
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
        height=480,
        legend={"orientation": "h", "y": -0.18},
    )
    figure.update_xaxes(
        type="log", title="wall-clock time in seconds", exponentformat="power", dtick=1
    )
    figure.update_yaxes(type="log", title="relative L2 error", exponentformat="power", dtick=1)
    return figure
