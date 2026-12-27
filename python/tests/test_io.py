"""Loading the output of pde_solve."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from pdepinn.io import load_run

DATA = Path(__file__).parent / "data"


# RF 5. The grid is not square, so swapped axes change the shape or the values.
def test_shape_is_rows_y_cols_x():
    run = load_run(DATA / "poly_3x2")
    assert run.u.shape == (4, 5)
    assert run.u.dtype == np.float64


def test_values_match_exact_at_grid_points():
    run = load_run(DATA / "poly_3x2")
    for j in range(4):
        for i in range(5):
            x, y = i / 4, j / 3
            assert run.u[j, i] == pytest.approx(x * (1 - x) * y * (1 - y), abs=1e-12)


def test_coordinates():
    run = load_run(DATA / "poly_3x2")
    assert run.x.shape == (5,)
    assert run.y.shape == (4,)
    assert run.x[0] == run.y[0] == 0.0
    assert run.x[-1] == run.y[-1] == 1.0
    assert run.x[1] == 0.25
    assert run.y[1] == pytest.approx(1 / 3, abs=1e-15)


def test_meta_is_the_summary():
    meta = load_run(DATA / "sine_7x5").meta
    assert (meta["problem"], meta["nx"], meta["ny"]) == ("sine", 7, 5)


# RF 4. A run that did not converge has a summary.json but no solution.npy.
def test_missing_solution_raises(tmp_path):
    shutil.copy(DATA / "poly_3x2" / "summary.json", tmp_path)
    with pytest.raises(FileNotFoundError, match="solution.npy not found"):
        load_run(tmp_path)


def test_missing_run_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="summary.json not found"):
        load_run(tmp_path / "typo")


def test_solution_of_another_grid_raises(tmp_path):
    shutil.copy(DATA / "poly_3x2" / "summary.json", tmp_path)
    shutil.copy(DATA / "sine_7x5" / "solution.npy", tmp_path)
    with pytest.raises(ValueError, match="shape"):
        load_run(tmp_path)


# Both can happen when a run was copied to a full disk.
def test_damaged_run_raises_value_error(tmp_path):
    shutil.copytree(DATA / "poly_3x2", tmp_path / "npy")
    (tmp_path / "npy" / "solution.npy").write_bytes(b"")
    with pytest.raises(ValueError, match="solution.npy"):
        load_run(tmp_path / "npy")

    shutil.copytree(DATA / "poly_3x2", tmp_path / "json")
    (tmp_path / "json" / "summary.json").write_text('{"nx": 3}')
    with pytest.raises(ValueError, match="summary.json.*'ny'.*'problem'"):
        load_run(tmp_path / "json")
