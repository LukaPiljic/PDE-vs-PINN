"""The error norms must be the same as in C++, or the two methods cannot be compared.

A network must also be evaluated at the points of the C++ grid, in the same order [j, i].
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from pdepinn.evaluate import evaluate, l2_error_h, max_error, predict_on_grid
from pdepinn.io import FdRun, load_run
from pdepinn.model import build_model
from pdepinn.problems import make_problem

DATA = Path(__file__).parent / "data"


def exact_solution(run: FdRun) -> np.ndarray:
    x, y = np.meshgrid(run.x, run.y)
    if run.meta["problem"] == "poly":
        return x * (1 - x) * y * (1 - y)
    return np.sin(np.pi * x) * np.sin(np.pi * y)


# For poly both sides are only round-off. sine has a real error of about 1e-2.
@pytest.mark.parametrize("name", ["poly_3x2", "sine_7x5"])
def test_error_l2_matches_summary(name):
    run = load_run(DATA / name)
    error = l2_error_h(run.u, exact_solution(run), run.x, run.y)
    assert error == pytest.approx(run.meta["error_l2"], rel=0, abs=1e-12)


@pytest.mark.parametrize("name", ["poly_3x2", "sine_7x5"])
def test_error_max_matches_summary(name):
    run = load_run(DATA / name)
    error = max_error(run.u, exact_solution(run))
    assert error == pytest.approx(run.meta["error_max"], rel=0, abs=1e-12)


# RF 2. Like norm_l2 and norm_max in C++, the norms use interior points only.
def test_boundary_does_not_count():
    x, y = np.linspace(0, 1, 5), np.linspace(0, 1, 4)
    u = np.full((4, 5), np.nan)
    u[1:-1, 1:-1] = [[1, 0, 0], [0, 0, -2]]
    exact = np.zeros((4, 5))
    assert l2_error_h(u, exact, x, y) == pytest.approx(np.sqrt((1 + 4) / (4 * 3)), rel=1e-14)
    assert max_error(u, exact) == 2.0


# RF 5. x + 10y is not symmetric and the grid is not square, so swapped axes cannot go unnoticed.
def test_predict_shape_and_orientation():
    run = load_run(DATA / "poly_3x2")
    pred = predict_on_grid(lambda xy: xy[:, :1] + 10 * xy[:, 1:], run.x, run.y)
    assert pred.shape == run.u.shape == (4, 5)
    assert pred.dtype == np.float64
    for j, y in enumerate(run.y):
        for i, x in enumerate(run.x):
            assert pred[j, i] == x + 10 * y


# Networks are float32 by default, but the grid is float64.
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bc", ["soft", "hard"])
def test_predict_with_a_network(bc, dtype):
    run = load_run(DATA / "poly_3x2")
    model = build_model(bc, width=16, depth=2, seed=0).to(dtype)
    pred = predict_on_grid(model, run.x, run.y)
    assert pred.dtype == np.float64
    point = torch.tensor([[run.x[3], run.y[1]]], dtype=dtype)
    assert pred[1, 3] == pytest.approx(model(point).item(), rel=1e-5)


@pytest.mark.parametrize("name", ["poly_3x2", "sine_7x5"])
def test_exact_model_has_zero_error(name):
    run = load_run(DATA / name)
    problem = make_problem(run.meta["problem"])
    errors = evaluate(problem.exact, run, problem)
    assert errors["error_l2"] == 0
    assert errors["error_max"] == 0


def test_evaluate_uses_l2_error_h():
    run = load_run(DATA / "sine_7x5")
    problem = make_problem("sine")
    errors = evaluate(problem.exact, run, problem)
    assert errors["error_l2"] == 0
    assert errors["diff_l2"] == pytest.approx(run.meta["error_l2"], rel=0, abs=1e-12)

    # Off by 0.5 everywhere: only the 7 · 5 interior points count, each with weight hx hy.
    errors = evaluate(lambda xy: problem.exact(xy) + 0.5, run, problem)
    assert errors["error_l2"] == pytest.approx(0.5 * np.sqrt(7 * 5 / (8 * 6)), rel=1e-12)
    assert errors["error_max"] == pytest.approx(0.5, rel=1e-12)
