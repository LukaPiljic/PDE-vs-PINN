"""Turns results into Plotly figures. Knows nothing about Streamlit."""

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from pdepinn.app.logic import FdResult, Result, frame_at

NAMES = {"jacobi": "Jacobi", "cg": "CG", "pinn": "PINN"}
# One colour per method, the same in every chart (and in docs/images/convergence.png).
COLORS = {"jacobi": "#257de0", "cg": "#f47230"}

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
