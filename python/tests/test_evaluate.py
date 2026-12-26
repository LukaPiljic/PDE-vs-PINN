"""The error norms must be the same as in C++, or the two methods cannot be compared."""

from pathlib import Path

import numpy as np
import pytest

from pdepinn.evaluate import l2_error_h, max_error
from pdepinn.io import FdRun, load_run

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
