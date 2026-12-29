import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from pdepinn.report.collect import SHARED, collect, read_results

DATA = Path(__file__).parent / "data"


@pytest.fixture
def runs(tmp_path) -> Path:
    """One run of pde_solve and one of pinn-train, both on the same grid."""
    for name in ("sine_7x5", "pinn_sine_7x5"):
        shutil.copytree(DATA / name, tmp_path / "runs" / name)
    return tmp_path / "runs"


def edit(path: Path, **changes: object) -> None:
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))


def test_one_row_per_run_of_both_kinds(runs):
    table = collect(runs)
    assert list(table["run"]) == ["pinn_sine_7x5", "sine_7x5"]
    assert list(table["method"]) == ["pinn", "cg"]
    assert not table[["cost_s", "rel_error_l2", *SHARED]].isna().any(axis=None)
    for _, row in table.iterrows():
        summary = json.loads((runs / row["run"] / "summary.json").read_text())
        summary.pop("solver", None)
        assert {key: row[key] for key in summary} == summary
    # Keys of only one program are empty for the other one.
    assert list(table["width"].isna()) == [False, True]
    assert list(table["iterations"].isna()) == [True, False]


def test_error_and_cost_follow_the_experiment_design(runs):
    pinn, fd = (row for _, row in collect(runs).iterrows())
    # The norm of sine is 1/2 on every grid.
    assert fd["rel_error_l2"] == pytest.approx(2 * fd["error_l2"], rel=1e-14)
    assert pinn["rel_error_l2"] == pytest.approx(2 * pinn["error_l2"], rel=1e-14)
    assert fd["cost_s"] == pytest.approx(1.163e-05 + 2.4e-06 + 1.96e-07)
    assert pinn["cost_s"] == pinn["t_train_s"]


# Missing values must not turn integers into floats, or booleans into objects.
def test_dtypes_survive_missing_values_and_the_csv(runs):
    # Without its quotes in the CSV, this commit looks like the number 12 · 10⁴⁵.
    for path in runs.glob("*/summary.json"):
        edit(path, git_sha="12e0045")
    table = collect(runs)
    assert {table[key].dtype for key in ("nx", "threads", "iterations", "width", "seed")} == {
        pd.Int64Dtype()
    }
    assert {table[key].dtype for key in ("error_l2", "cost_s", "rtol", "lam_bc", "t_train_s")} == {
        pd.Float64Dtype()
    }
    assert table["converged"].dtype == pd.BooleanDtype()
    assert all(pd.api.types.is_string_dtype(table[key]) for key in ("method", "git_sha", "bc"))

    table.to_csv(runs / "results.csv", index=False)
    pd.testing.assert_frame_equal(
        read_results(runs / "results.csv"), table, check_exact=True, check_column_type=False
    )


# pinn-train writes null for the errors of a diverged run.
def test_diverged_run_has_no_error_but_a_cost(runs):
    edit(runs / "pinn_sine_7x5" / "summary.json", error_l2=None, error_max=None, diff_l2=None)
    pinn = collect(runs).iloc[0]
    assert pd.isna(pinn["error_l2"]) and pd.isna(pinn["rel_error_l2"])
    assert pinn["cost_s"] > 0


def run_main(*args: object) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "pdepinn.report.collect", *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True)


def test_main_writes_the_csv(runs, tmp_path):
    result = run_main(runs, tmp_path / "results.csv")
    assert result.returncode == 0, result.stderr
    assert len(read_results(tmp_path / "results.csv")) == 2


@pytest.mark.parametrize(
    "content, message", [(None, "no summary.json"), ('{"problem": "sine"}', "it has no")]
)
def test_main_rejects_other_directories(tmp_path, content, message):
    if content is not None:
        (tmp_path / "summary.json").write_text(content)
    result = run_main(tmp_path, tmp_path / "results.csv")
    assert result.returncode == 1
    assert message in result.stderr
    assert not (tmp_path / "results.csv").exists()
