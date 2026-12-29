import numpy as np
import pandas as pd
import pytest

from pdepinn.app import figures, logic


def make_result(method="cg", scale=1.0, iterations=3, frames=None):
    """A result on a 3 × 2 grid with u = scale * (x + 10y), so no two nodes are equal."""
    x, y = np.linspace(0, 1, 5), np.linspace(0, 1, 4)
    u = scale * (x[None, :] + 10 * y[:, None])
    return logic.FdResult(
        method=method,
        problem="poly",
        x=x,
        y=y,
        u=u,
        error=u / 1000,
        error_l2=1e-3,
        error_max=1e-2,
        time_s=0.1,
        iterations=iterations,
        converged=True,
        residual_history=list(np.geomspace(0.5, 1e-8, iterations)),
        frames=frames or [(iterations, u)],
    )


# RF 5. The grid is not square, so a transposed map has the wrong shape.
@pytest.mark.parametrize("field", ["u", "error"])
def test_heatmap_orientation(field):
    result = make_result()
    figure = figures.heatmap(result) if field == "u" else figures.error_maps([result])[0]
    (trace,) = figure.data
    np.testing.assert_array_equal(trace.z, getattr(result, field))
    np.testing.assert_array_equal(trace.x, result.x)
    np.testing.assert_array_equal(trace.y, result.y)
    assert not trace.transpose
    assert tuple(figure.layout.xaxis.range) == (0, 1)
    assert tuple(figure.layout.yaxis.range) == (0, 1)  # (1, 0) would put y = 0 at the top
    assert figure.layout.yaxis.autorange is None


def test_residual_plot():
    jacobi, cg = make_result("jacobi", iterations=60_953), make_result("cg", iterations=207)
    figure = figures.residual_plot([jacobi, cg])
    assert figure.layout.yaxis.type == "log"
    assert [trace.name for trace in figure.data] == ["Jacobi", "CG"]
    assert figure.data[0].line.color != figure.data[1].line.color
    for trace, result in zip(figure.data, [jacobi, cg], strict=True):
        assert len(trace.x) == len(trace.y) <= 2000
        # Starts at w = 0, where the relative residual is 1, and keeps the last iteration.
        assert (trace.x[0], trace.y[0]) == (0, 1)
        assert (trace.x[-1], trace.y[-1]) == (result.iterations, result.residual_history[-1])


# Each point must still belong to its own iteration after thinning.
def test_residual_plot_keeps_iteration_numbers():
    result = make_result(iterations=5000)
    (trace,) = figures.residual_plot([result]).data
    for iteration, residual in zip(trace.x[1:], trace.y[1:], strict=True):
        assert residual == result.residual_history[iteration - 1]


def test_shared_colour_range():
    left = make_result("jacobi", scale=1.0)
    right = make_result("cg", scale=2.0)
    maps = figures.frame_maps([left, right], 3)
    ranges = {(figure.data[0].zmin, figure.data[0].zmax) for figure in maps}
    assert ranges == {(0, right.u.max())}


def test_frame_maps_show_the_chosen_iteration():
    first, last = np.zeros((4, 5)), np.ones((4, 5))
    result = make_result(iterations=2, frames=[(1, first), (2, last)])
    (early,) = figures.frame_maps([result], 1)
    (late,) = figures.frame_maps([result], 64)
    np.testing.assert_array_equal(early.data[0].z, first)
    np.testing.assert_array_equal(late.data[0].z, last)
    assert "iteration 1" in early.layout.title.text
    assert "converged at 2" in late.layout.title.text


def test_error_maps_share_their_colours():
    left, right = make_result("pinn", scale=1.0), make_result("cg", scale=2.0)
    maps = figures.error_maps([left, right])
    assert [figure.layout.title.text.split(",")[0] for figure in maps] == ["PINN", "CG"]
    assert {(f.data[0].zmin, f.data[0].zmax) for f in maps} == {(0, right.error.max())}
    np.testing.assert_array_equal(maps[0].data[0].z, left.error)


@pytest.mark.parametrize("field", ["u", "error"])
def test_surface_orientation(field):
    result = make_result()
    (trace,) = figures.surface(result, field).data
    np.testing.assert_array_equal(trace.z, getattr(result, field))
    np.testing.assert_array_equal(trace.x, result.x)
    np.testing.assert_array_equal(trace.y, result.y)


# Plotly cuts off text that leaves the figure. The labels are at most about 90 pixels wide.
@pytest.mark.parametrize("seconds", [398, 5000])
def test_race_plot_leaves_room_for_the_longest_time(seconds):
    figure = figures.race_plot({"cg": 0.0015, "jacobi": 0.064, "pinn": seconds}, {})
    label = max(figure.layout.annotations, key=lambda annotation: annotation.x)
    assert label.x <= figure.layout.xaxis.range[1]
    assert figure.layout.margin.r >= label.xshift + 90


def test_race_plot():
    figure = figures.race_plot({"cg": 0.0015, "jacobi": 0.064}, {"pinn": "not trained yet"})
    assert figure.layout.xaxis.type == "log"
    ends = {trace.name: (trace.x[0], trace.y[0]) for trace in figure.data if trace.name}
    assert ends == {"CG": (0.0015, 2), "Jacobi": (0.064, 1)}
    assert dict(zip(figure.layout.yaxis.ticktext, figure.layout.yaxis.tickvals, strict=True)) == {
        "PINN": 0,
        "Jacobi": 1,
        "CG": 2,
    }
    texts = {note.y: note.text for note in figure.layout.annotations}
    assert texts == {2: "<b>1.5 ms</b>", 1: "<b>64 ms</b>", 0: "not trained yet"}


# The bar would end left of the axis, but the label still shows the real time.
def test_race_plot_with_a_tiny_time():
    waiting = {"jacobi": "", "pinn": ""}
    figure = figures.race_plot({"cg": 2e-7}, waiting)
    (end,) = (trace.x[0] for trace in figure.data if trace.name)
    assert end > figures.RACE_START
    assert "<b>0.0002 ms</b>" in [note.text for note in figure.layout.annotations]


# The app is not told at once when the theme changes. Text with its own colour would then vanish.
def test_race_text_has_no_colour_of_its_own():
    figure = figures.race_plot(dict.fromkeys(figures.NAMES, 0.01), {}, figures.DARK)
    fonts = [note.font for note in figure.layout.annotations] + [figure.layout.yaxis.tickfont]
    assert len(fonts) == 4
    assert all(font.color is None for font in fonts)


def test_palettes_colour_the_same_methods():
    assert figures.LIGHT.methods.keys() == figures.DARK.methods.keys() == figures.NAMES.keys()


# Two digits of 99.7 ms would be "1e+02 ms".
@pytest.mark.parametrize(
    "seconds, expected",
    [
        (0.0123, "12 ms"),
        (0.0994, "99 ms"),
        (0.0995, "0.1 s"),
        (1.53, "1.5 s"),
        (9.94, "9.9 s"),
        (9.96, "10 s"),
        (138.2, "138 s"),
    ],
)
def test_format_time(seconds, expected):
    assert figures.format_time(seconds) == expected


def test_loss_plot():
    figure = figures.loss_plot([(0, 1.0), (50, 0.1)], total=100)
    (trace,) = figure.data
    assert (list(trace.x), list(trace.y)) == ([0, 50], [1.0, 0.1])
    assert figure.layout.yaxis.type == "log"
    assert tuple(figure.layout.xaxis.range) == (0, 100)  # does not jump during the training


def configurations() -> pd.DataFrame:
    """The columns of pdepinn.report.comparison.summarise that the plot uses."""
    fd = {"method": "cg", "threads": 1, "error_min": 1e-3, "error_max": 1e-3}
    pinn = {"method": "pinn", "threads": 4, "nx": 63, "width": 20, "n_int": 64, "lbfgs_steps": 500}
    return pd.DataFrame(
        [
            {**fd, "nx": 31, "cost_s": 0.2, "error": 1e-3},
            {**fd, "nx": 15, "cost_s": 0.1, "error": 1e-2},
            {**fd, "nx": 31, "cost_s": 0.1, "error": 1e-3, "threads": 4},
            {**fd, "nx": 15, "cost_s": 0.9, "error": 1e-2, "method": "jacobi"},
            {**pinn, "adam_steps": 5000, "cost_s": 9.0, "error": 3e-4, "error_min": 1e-4,
             "error_max": 9e-4},
            {**pinn, "adam_steps": 1000, "cost_s": 2.0, "error": np.inf, "error_min": 1e-2,
             "error_max": np.inf},
        ]
    )  # fmt: skip


def test_error_vs_time():
    figure = figures.error_vs_time(configurations())
    assert figure.layout.xaxis.type == figure.layout.yaxis.type == "log"
    traces = {trace.name: trace for trace in figure.data}
    assert list(traces) == [
        "Jacobi, 1 thread", "CG, 1 thread", "CG + OpenMP, 4 threads",
        "PINN, 1,500 steps", "PINN, 5,500 steps",
    ]  # fmt: skip
    cg = traces["CG, 1 thread"]
    assert (list(cg.x), list(cg.y)) == ([0.1, 0.2], [1e-2, 1e-3])  # ordered by grid size
    best = traces["PINN, 5,500 steps"]
    np.testing.assert_allclose(best.error_y.array, [6e-4])
    np.testing.assert_allclose(best.error_y.arrayminus, [2e-4])
    # A diverged training is drawn at 1, the error of the answer u = 0.
    assert list(traces["PINN, 1,500 steps"].y) == [1]
