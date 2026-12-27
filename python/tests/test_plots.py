"""The figures for the write-up."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure

from pdepinn.report.plots import error_line, error_map, loss_curves
from pdepinn.train import History


def make_history(scale, phases=("adam", "adam", "lbfgs")):
    loss = [scale * value for value in (100.0, 10.0, 1.0)]
    return History(step=[0, 50, 100], loss=loss, pde=loss, bc=[0.0] * 3, phase=list(phases))


# RF 5. The grid is not square and no two nodes are equal, so a flipped or transposed map would
# show another value under the cursor.
def test_error_map_orientation():
    x, y = np.linspace(0, 1, 5), np.linspace(0, 1, 4)
    error = x[None, :] + 10 * y[:, None]
    figure = Figure()
    ax = figure.subplots()
    image = error_map(ax, error)
    assert tuple(image.get_extent()) == (0, 1, 0, 1)
    figure.canvas.draw()
    for (px, py), node in {(0.99, 0.01): (0, 4), (0.01, 0.99): (3, 0)}.items():
        event = MouseEvent("motion_notify_event", figure.canvas, *ax.transData.transform((px, py)))
        assert image.get_cursor_data(event) == error[node]
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    assert (left, right, bottom, top) == (0, 1, 0, 1)  # y = 0 is at the bottom


# An error map starts at 0. With vmax, several maps can share one colour range.
def test_error_map_colour_range():
    error = np.array([[1.0, 2.0], [3.0, 4.0]])
    ax = Figure().subplots()
    assert error_map(ax, error).get_clim() == (0, 4)
    assert error_map(ax, error, vmax=10).get_clim() == (0, 10)


def test_loss_curves_show_the_median_and_the_spread():
    ax = Figure().subplots()
    runs = {"hard": [make_history(scale) for scale in (1, 5, 2)], "soft": [make_history(3)]}
    loss_curves(ax, runs, {"hard": "#112233", "soft": "#445566"})
    assert ax.get_yscale() == "log"
    hard, soft = ax.get_lines()[:2]
    assert [line.get_label() for line in (hard, soft)] == ["hard", "soft"]
    assert [line.get_color() for line in (hard, soft)] == ["#112233", "#445566"]
    np.testing.assert_array_equal(hard.get_xdata(), [0, 50, 100])
    np.testing.assert_array_equal(hard.get_ydata(), [200, 20, 2])
    band = ax.collections[0].get_datalim(ax.transData)
    assert (band.y0, band.y1) == (1, 500)


def test_loss_curves_mark_the_start_of_lbfgs():
    ax = Figure().subplots()
    loss_curves(ax, {"hard": [make_history(1)]}, {"hard": "#112233"})
    (marker,) = ax.get_lines()[1:]
    assert list(marker.get_xdata()) == [50, 50]  # the last Adam step


def test_loss_curves_of_one_part():
    ax = Figure().subplots()
    history = make_history(1)
    history.bc = [3.0, 2.0, 1.0]
    loss_curves(ax, {"soft": [history]}, {"soft": "#112233"}, column="bc")
    np.testing.assert_array_equal(ax.get_lines()[0].get_ydata(), [3, 2, 1])


# The median of curves that were logged at different steps would mean nothing.
def test_loss_curves_need_the_same_steps():
    other = make_history(1)
    other.step = [0, 10, 20]
    with pytest.raises(ValueError, match="steps"):
        loss_curves(Figure().subplots(), {"hard": [make_history(1), other]}, {"hard": "#112233"})


def test_error_line_shows_the_median_and_the_range():
    ax = Figure().subplots()
    configs = pd.DataFrame(
        {"error": [2e-3, np.inf], "error_min": [1e-3, 1e-2], "error_max": [5e-3, np.inf]}
    )
    error_line(ax, [10, 20], configs, "#112233", "hard", dashed=False)
    assert ax.get_yscale() == "log"
    np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), [2e-3, 1])  # 1 stands for infinity
    bars = [segment[:, 1] for segment in ax.collections[0].get_segments()]
    np.testing.assert_allclose(bars, [[1e-3, 5e-3], [1e-2, 1]])
