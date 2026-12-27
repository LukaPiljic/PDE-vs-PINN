import subprocess
import sys

import numpy as np
import pytest

from pdepinn import _core
from pdepinn.app import logic


def test_run_returns_plain_data():
    result = logic.run("sine", 15, "cg", 1e-8)
    raw = _core.solve("sine", 15, solver="cg", rtol=1e-8)
    assert (result.method, result.problem) == ("cg", "sine")
    assert result.u.shape == result.error.shape == (17, 17)
    np.testing.assert_array_equal(result.x, np.linspace(0, 1, 17))
    np.testing.assert_array_equal(result.y, np.linspace(0, 1, 17))
    # Two separate solves: with several threads they can differ by round-off.
    assert result.error_l2 == pytest.approx(raw["error_l2"], rel=1e-10)
    assert result.error_max == pytest.approx(raw["error_max"], rel=1e-10)
    assert result.iterations == raw["iterations"]
    assert result.converged == raw["converged"]
    assert result.residual_history == pytest.approx(raw["residual_history"], abs=1e-12)
    assert result.time_s > 0


# On sine the discrete solution is too large everywhere. Jacobi, stopped early, is still too small.
@pytest.mark.parametrize(
    "problem, solver, rtol, sign", [("sine", "cg", 1e-8, 1), ("poly", "jacobi", 1e-2, -1)]
)
def test_error_is_abs_difference(problem, solver, rtol, sign):
    result = logic.run(problem, 15, solver, rtol)
    difference = result.u - _core.solve(problem, 15)["u_exact"]
    assert (sign * difference).max() > 1e-4  # a real error, not just round-off
    np.testing.assert_array_equal(result.error, np.abs(difference))


def test_compare_has_both_solvers():
    results = logic.compare("poly", 31, 1e-8)
    assert set(results) == {"jacobi", "cg"}
    for method, result in results.items():
        assert result.method == method
        assert result.converged
    assert results["jacobi"].iterations >= 10 * results["cg"].iterations


def test_rtol_is_used():
    loose, tight = (logic.run("poly", 15, "jacobi", rtol) for rtol in (1e-4, 1e-10))
    assert loose.iterations < tight.iterations
    assert tight.residual_history[-1] <= 1e-10


def test_frames_end_with_the_solution():
    result = logic.run("poly", 15, "jacobi", 1e-8)
    assert [iteration for iteration, _ in result.frames][:4] == [1, 2, 4, 8]
    last_iteration, last_frame = result.frames[-1]
    assert last_iteration == result.iterations
    np.testing.assert_array_equal(last_frame, result.u)


# Checks the rule itself, so that the largest solves do not have to run.
def test_caps():
    for n, solver in [(127, "jacobi"), (255, "cg"), (1, "cg")]:
        logic.check_size(n, solver)
    for n, solver in [(128, "jacobi"), (256, "cg"), (0, "cg"), (15, "foo")]:
        with pytest.raises(ValueError):
            logic.check_size(n, solver)


def test_caps_are_enforced():
    with pytest.raises(ValueError):
        logic.run("poly", 128, "jacobi", 1e-8)
    with pytest.raises(ValueError):
        logic.compare("poly", 128, 1e-8)


# Between two stored iterations the older frame counts, and a solver that has finished keeps
# showing its last one.
def test_frame_at():
    result = logic.run("poly", 15, "cg", 1e-8)
    stored = [iteration for iteration, _ in result.frames]
    assert stored[:4] == [1, 2, 4, 8]
    assert logic.frame_at(result, 1)[0] == 1
    assert logic.frame_at(result, 3)[0] == 2
    assert logic.frame_at(result, 4)[0] == 4
    iteration, frame = logic.frame_at(result, 10**6)
    assert iteration == result.iterations
    np.testing.assert_array_equal(frame, result.u)


# A React frontend could then replace the app and keep this module.
def test_logic_has_no_ui_imports():
    code = (
        "import sys, pdepinn.app.logic; "
        "sys.exit(any(name in sys.modules for name in ('streamlit', 'plotly')))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
