"""What Python code may rely on when it calls the C++ solver."""

import json
from pathlib import Path

import numpy as np
import pytest

from pdepinn import _core

DATA = Path(__file__).parent / "data"


def is_power_of_two(k: int) -> bool:
    return k > 0 and k & (k - 1) == 0


# RF 5. The grid is not square, so swapped axes change the shape or the values.
def test_shape_and_orientation():
    result = _core.solve("poly", 3, 2)
    u = result["u"]
    assert u.shape == (4, 5)
    assert u.dtype == np.float64
    for j in range(4):
        for i in range(5):
            x, y = i / 4, j / 3
            assert u[j, i] == pytest.approx(x * (1 - x) * y * (1 - y), abs=1e-12)


def test_ny_defaults_to_nx():
    assert _core.solve("poly", 3)["u"].shape == (5, 5)


def test_exact_solution_and_errors():
    result = _core.solve("sine", 7, 5)
    x, y = np.linspace(0, 1, 9), np.linspace(0, 1, 7)
    exact = np.sin(np.pi * x)[None, :] * np.sin(np.pi * y)[:, None]
    np.testing.assert_allclose(result["u_exact"], exact, atol=1e-14)
    error = np.abs(result["u"] - exact)[1:-1, 1:-1]
    assert result["error_max"] == pytest.approx(error.max(), rel=1e-12)
    assert result["error_l2"] == pytest.approx(np.sqrt((error**2).sum() / (8 * 6)), rel=1e-12)


# error_l2 is only round-off for poly, so it can differ slightly between compilers. sine has a
# real discretisation error.
@pytest.mark.parametrize("run", ["poly_3x2", "sine_7x5"])
def test_matches_cli(run):
    summary = json.loads((DATA / run / "summary.json").read_text())
    result = _core.solve(
        summary["problem"],
        summary["nx"],
        summary["ny"],
        solver=summary["solver"],
        rtol=summary["rtol"],
    )
    assert result["iterations"] == summary["iterations"]
    assert result["converged"] == summary["converged"]
    assert result["error_l2"] == pytest.approx(summary["error_l2"], abs=1e-15)
    np.testing.assert_allclose(result["u"], np.load(DATA / run / "solution.npy"), atol=1e-15)


def test_residual_history():
    result = _core.solve("poly", 7, 13)
    history = result["residual_history"]
    assert isinstance(history, list)
    assert len(history) == result["iterations"]
    assert history[-1] == result["final_rel_residual"]
    assert result["final_rel_residual"] <= 1e-8
    assert result["t_solve_s"] > 0


def test_not_converged():
    result = _core.solve("poly", 15, solver="jacobi", max_iters=3)
    assert result["converged"] is False
    assert result["iterations"] == 3


@pytest.mark.parametrize(
    "arguments",
    [
        {"nx": 0},
        {"nx": -5},
        {"nx": 3, "ny": 0},
        {"nx": 3, "solver": "foo"},
        {"nx": 3, "problem": "foo"},
        {"nx": 3, "rtol": 0.0},
        {"nx": 3, "max_iters": -1},
    ],
)
def test_bad_input_raises(arguments):
    with pytest.raises(ValueError):
        _core.solve(**{"problem": "poly", **arguments})


# ny defaults to nx, so both are wrong here.
def test_bad_nx_is_reported_as_nx():
    with pytest.raises(ValueError, match="nx must"):
        _core.solve("poly", 0)


# With 8 iterations the last frame is already a power of two; with 11 it has to be added.
@pytest.mark.parametrize("max_iters, expected", [(8, [1, 2, 4, 8]), (11, [1, 2, 4, 8, 11])])
def test_snapshots(max_iters, expected):
    result = _core.solve("poly", 15, 7, solver="jacobi", max_iters=max_iters, snapshots=True)
    assert result["iterations"] == max_iters
    assert [iteration for iteration, _ in result["snapshots"]] == expected
    for _, frame in result["snapshots"]:
        assert frame.shape == result["u"].shape
    np.testing.assert_array_equal(result["snapshots"][-1][1], result["u"])
    # The solver reuses its buffers, so frames that are not copies would all look the same.
    assert not np.array_equal(result["snapshots"][0][1], result["snapshots"][1][1])


# The solver works with w = u - u_g, but frames show u. For poly, both are the same. For sine, u_g
# is about 1e-16 at x = 1 and y = 1, because sin(π) is not exactly 0 in floating point.
def test_snapshots_contain_the_boundary_values():
    result = _core.solve("sine", 15, 7, solver="jacobi", max_iters=8, snapshots=True)
    boundary = result["u_exact"][-1]
    assert boundary.any()
    for _, frame in result["snapshots"]:
        np.testing.assert_array_equal(frame[-1], boundary)


def test_snapshots_of_a_converged_run():
    result = _core.solve("poly", 15, solver="jacobi", snapshots=True)
    assert result["converged"] is True
    *powers, last = [iteration for iteration, _ in result["snapshots"]]
    assert all(is_power_of_two(k) for k in powers)
    assert powers[-1] < last == result["iterations"] <= 2 * powers[-1]


def test_snapshots_off_by_default():
    assert _core.solve("poly", 7)["snapshots"] == []
