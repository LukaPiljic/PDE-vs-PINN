"""Turns results into Plotly figures. Knows nothing about Streamlit."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pdepinn.app.logic import FdResult, Result, frame_at

NAMES = {"cg": "CG", "jacobi": "Jacobi", "pinn": "PINN"}
# One colour per method, the same in every chart (and in docs/images/convergence.png).
COLORS = {"jacobi": "#257de0", "cg": "#f47230", "pinn": "#a8326f"}
PINN_SHADES = ["#dd88c0", COLORS["pinn"], "#5c0d3a"]  # few to many training steps

# Light to dark in a single hue, so darker always means larger. Neither hue belongs to a method.
SOLUTION_SCALE = ["#eaf6f4", "#a5d9d2", "#55b3a9", "#1c847a", "#0a4f49"]
ERROR_SCALE = ["#f1eefc", "#c8bdf2", "#9a88e4", "#6a4ce2", "#3b288f"]


@dataclass(frozen=True)
class Palette:
    """The colours of the charts on one background.

    Text is not included. The app hears about a new theme only at the next click, and text with a
    fixed colour could not be read until then.
    """

    background: str
    methods: Mapping[str, str]
    pinn_shades: Sequence[str]
    solution: Sequence[str]
    error: Sequence[str]


LIGHT = Palette("#ffffff", COLORS, PINN_SHADES, SOLUTION_SCALE, ERROR_SCALE)
# On the dark background a small value is dark, so that it recedes here too.
DARK = Palette(
    "#0b1730",
    {"jacobi": "#3f8ae8", "cg": "#e0703a", "pinn": "#d0579a"},
    ["#a84a80", "#d0579a", "#f6b5d8"],
    ["#0f2b3a", "#125a5c", "#1c847a", "#55b3a9", "#c9efe9"],
    ["#1b1f4d", "#3b288f", "#6a4ce2", "#9a88e4", "#e3dcfb"],
)

# The 3D surface glows on dark blue, whatever the background of the page is.
SURFACE_BACKGROUND = "#0f2140"
SURFACE_SCALES = {
    "u": ["#17386b", "#1f5f97", "#2f93b8", "#7fd6df", "#f1fff4"],
    "error": ["#2a2470", "#4b3bb0", "#8470e0", "#c2b6f7", "#f7f3ff"],
}

DISPLAY_FONT = "BarlowCondensed, sans-serif"
MAX_POINTS = 2000  # per line; the browser does not need all 61,000 Jacobi iterations
RACE_START, RACE_END = 1e-5, 1e3  # seconds


def format_time(seconds: float) -> str:
    """Two digits, in ms below 0.1 s."""
    if seconds >= 9.95:
        return f"{seconds:.0f} s"
    return f"{seconds:.2g} s" if seconds >= 0.0995 else f"{seconds * 1000:.2g} ms"


def race_plot(
    times: Mapping[str, float], waiting: Mapping[str, str], palette: Palette = LIGHT
) -> go.Figure:
    """One bar per method that ends at its time in seconds, on a logarithmic axis.

    waiting has a text for each method without a time.
    """
    figure = go.Figure()
    for y, method in enumerate(reversed(NAMES)):  # the first name is at the top
        if method not in times:
            figure.add_annotation(
                x=np.log10(RACE_START), y=y, text=waiting[method], showarrow=False, xanchor="left"
            )
            continue
        color, label = palette.methods[method], format_time(times[method])
        # A tiny grid is solved before the axis starts. Its bar is then as short as possible.
        end = min(max(times[method], 1.5 * RACE_START), RACE_END)
        figure.add_scatter(
            x=[RACE_START, end],
            y=[y, y],
            mode="lines",
            line={"color": color, "width": 26},
            hoverinfo="skip",
        )
        figure.add_scatter(
            x=[end],
            y=[y],
            name=NAMES[method],
            mode="markers",
            marker={"size": 40, "color": color, "line": {"color": palette.background, "width": 4}},
            cliponaxis=False,
            hovertemplate=f"{NAMES[method]}: {label}<extra></extra>",
        )
        figure.add_annotation(
            x=np.log10(end),  # annotations use the exponent on a log axis
            y=y,
            text=f"<b>{label}</b>",
            showarrow=False,
            xanchor="left",
            xshift=28,
            font={"family": DISPLAY_FONT, "size": 26},
        )
    # On the right, room for the label of a bar that ends at the end of the axis.
    figure.update_layout(height=320, showlegend=False, margin={"l": 0, "r": 120, "t": 8, "b": 0})
    figure.update_xaxes(
        type="log",
        range=[np.log10(RACE_START), np.log10(RACE_END)],
        tickvals=[1e-5, 1e-3, 1e-1, 1e1],
        ticktext=["0.01 ms", "1 ms", "0.1 s", "10 s"],
        showgrid=True,
        title="time, each line is 100 times longer",
    )
    figure.update_yaxes(
        range=[-0.6, len(NAMES) - 0.4],
        tickvals=list(range(len(NAMES))),
        ticktext=[NAMES[method] for method in reversed(NAMES)],
        tickfont={"family": DISPLAY_FONT, "size": 22},
        showgrid=False,
        zeroline=False,
    )
    return figure


def _map(result: Result, z: np.ndarray, title: str, scale: Sequence[str], zmax: float) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            x=result.x,
            y=result.y,
            z=z,  # z[j, i], and Plotly also takes rows as y
            zmin=0,
            zmax=zmax,
            colorscale=scale,
            showscale=False,  # the maps in a row share one colour range, shown once by the page
            hovertemplate="x = %{x:.3f}<br>y = %{y:.3f}<br>%{z:.4e}<extra></extra>",
        )
    )
    figure.update_layout(title=title, margin={"l": 0, "r": 0, "t": 40, "b": 0}, height=360)
    figure.update_xaxes(range=[0, 1], constrain="domain", visible=False)
    figure.update_yaxes(range=[0, 1], scaleanchor="x", constrain="domain", visible=False)
    return figure


def heatmap(result: Result, palette: Palette = LIGHT) -> go.Figure:
    """The solution u."""
    return _map(result, result.u, "Solution u", palette.solution, float(result.u.max()))


def error_maps(results: Sequence[Result], palette: Palette = LIGHT) -> list[go.Figure]:
    """|u - u_exact| of each result, all with the same colour range."""
    zmax = max(float(result.error.max()) for result in results)
    return [
        _map(
            result,
            result.error,
            f"{NAMES[result.method]}, at most {result.error_max:.1e}",
            palette.error,
            zmax,
        )
        for result in results
    ]


def surface(result: Result, field: str, phone: bool = False) -> go.Figure:
    """The solution ("u") or the error ("error") as a surface that can be turned.

    Plotly fits the surface to the height of the chart. On a phone it has to be further away, or its
    sides are cut off.
    """
    z = getattr(result, field)
    top = float(z.max()) or 1.0
    distance = 1.8 if phone else 1.12
    figure = go.Figure(
        go.Surface(
            x=result.x,
            y=result.y,
            z=z,  # z[j, i], like in the maps
            cmin=0,
            cmax=top,
            colorscale=SURFACE_SCALES[field],
            showscale=False,
            contours_z={
                "show": True,
                "start": top / 10,
                "end": top,
                "size": top / 10,
                "color": "rgba(255, 255, 255, 0.35)",
                "width": 1,
            },
            lighting={"ambient": 0.7, "diffuse": 0.35, "specular": 0.05},
            hovertemplate="x = %{x:.3f}<br>y = %{y:.3f}<br>%{z:.4e}<extra></extra>",
        )
    )
    axis = {
        "showbackground": False,
        "gridcolor": "#2c4877",
        "zeroline": False,
        "color": "#a9bfdd",
        "nticks": 5,
    }
    figure.update_layout(
        height=380 if phone else 560,
        font_family="Barlow, sans-serif",
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor=SURFACE_BACKGROUND,
        uirevision="keep",  # another method or field does not turn the surface back
        scene={
            "xaxis": {**axis, "title": "x"},
            "yaxis": {**axis, "title": "y"},
            "zaxis": {**axis, "title": "", "exponentformat": "e", "range": [0, 1.02 * top]},
            "aspectmode": "manual",
            "aspectratio": {"x": 1.5, "y": 1.5, "z": 0.7},
            "camera": {
                "eye": {"x": 1.35 * distance, "y": -1.5 * distance, "z": 0.75 * distance},
                "center": {"x": 0, "y": 0, "z": -0.2},
            },
        },
    )
    return figure


def frame_maps(
    results: Sequence[FdResult], iteration: int, palette: Palette = LIGHT
) -> list[go.Figure]:
    """u after the given iteration, one map per result, all with the same colour range.

    The range comes from the final solutions, so it also stays the same between iterations.
    """
    zmax = max(float(result.u.max()) for result in results)
    maps = []
    for result in results:
        shown, u = frame_at(result, iteration)
        done = result.converged and shown == result.iterations
        state = f"converged at {shown:,}" if done else f"iteration {shown:,}"
        maps.append(_map(result, u, f"{NAMES[result.method]}: {state}", palette.solution, zmax))
    return maps


def residual_plot(results: Sequence[FdResult], palette: Palette = LIGHT) -> go.Figure:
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
            line={"color": palette.methods[result.method], "width": 2},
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


def loss_plot(
    history: Sequence[tuple[int, float]], total: int, palette: Palette = LIGHT
) -> go.Figure:
    """Loss against training step. The axis always reaches to total, also during the training."""
    steps, losses = zip(*history, strict=True)
    figure = go.Figure(
        go.Scatter(
            x=steps,
            y=losses,
            mode="lines",
            line={"color": palette.methods["pinn"], "width": 2},
            hovertemplate="step %{x:,}<br>loss %{y:.2e}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Training loss", margin={"l": 0, "r": 0, "t": 40, "b": 0}, height=360
    )
    figure.update_xaxes(title="training step", range=[0, total], tickformat=",")
    figure.update_yaxes(type="log", exponentformat="power")
    return figure


def error_vs_time(configs: pd.DataFrame, palette: Palette = LIGHT) -> go.Figure:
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
            line={
                "color": palette.methods[method],
                "width": 2,
                "dash": "dash" if parallel else "solid",
            },
            marker={
                "size": 9,
                "color": palette.background if parallel else palette.methods[method],
                "line": {
                    "color": palette.methods[method] if parallel else palette.background,
                    "width": 1.5,
                },
            },
            customdata=line["nx"].tolist(),
            hovertemplate=f"{name}, n = %{{customdata}}<br>%{{x:.2g}} s<br>error %{{y:.1e}}"
            "<extra></extra>",
        )
    groups = list(pinn.groupby(pinn["adam_steps"] + pinn["lbfgs_steps"]))
    for i, (steps, group) in enumerate(groups):
        # From the first to the last shade, also if there are more or fewer than three groups.
        shade = palette.pinn_shades[
            round(i * (len(palette.pinn_shades) - 1) / max(len(groups) - 1, 1))
        ]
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
                "line": {"color": palette.background, "width": 1},
            },
            customdata=group[["width", "n_int"]].astype(int).to_numpy().tolist(),
            hovertemplate="PINN, width %{customdata[0]}, %{customdata[1]:,} points"
            "<br>%{x:.3g} s<br>error %{y:.1e}<extra></extra>",
        )
    figure.update_layout(
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        height=480,
        legend={"orientation": "h", "y": -0.18},
    )
    figure.update_xaxes(
        type="log", title="wall-clock time in seconds", exponentformat="power", dtick=1
    )
    figure.update_yaxes(type="log", title="relative L2 error", exponentformat="power", dtick=1)
    return figure
