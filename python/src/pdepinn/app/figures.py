"""Turns results into Plotly figures. Knows nothing about Streamlit."""

from collections.abc import Sequence

import plotly.graph_objects as go

from pdepinn.app.logic import FdResult, Result


def heatmap(result: Result) -> go.Figure:
    """The solution u."""
    return go.Figure()


def error_map(result: Result) -> go.Figure:
    """The error |u - u_exact|."""
    return go.Figure()


def frame_maps(results: Sequence[FdResult], iteration: int) -> list[go.Figure]:
    """u after the given iteration, one map per result, all with the same colour range."""
    return [go.Figure() for _ in results]


def residual_plot(results: Sequence[FdResult]) -> go.Figure:
    """Relative residual against iteration, one line per result."""
    return go.Figure()
