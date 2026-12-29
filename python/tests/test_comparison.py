"""The numbers behind the plot of error against time, on tables where they are known."""

import math
from dataclasses import asdict

import pandas as pd
import pytest

from pdepinn.report.comparison import best_pinn, matching_fd, median_run, summarise
from pdepinn.train import TrainConfig


def fd_run(nx, cost, error, method="cg", threads=1, converged=True):
    return {
        "method": method, "problem": "sine", "nx": nx, "ny": nx, "threads": threads,
        "rtol": 1e-10, "max_iters": 100, "converged": converged,
        "cost_s": cost, "rel_error_l2": error,
    }  # fmt: skip


def pinn_run(width, seed, cost, error):
    settings = asdict(TrainConfig(width=width, seed=seed, threads=4))
    result = {"method": "pinn", "nx": 63, "ny": 63, "t_infer_s": cost / 1000}
    return {**settings, **result, "cost_s": cost, "rel_error_l2": error}


def table(*rows: dict) -> pd.DataFrame:
    """Return a table with the columns and types of pdepinn.report.collect."""
    columns = {**fd_run(1, 1.0, 1.0), **pinn_run(1, 0, 1.0, 1.0)}
    return pd.DataFrame({key: pd.array([row.get(key) for row in rows]) for key in columns})


def test_summary_has_the_medians_and_the_range():
    configs = summarise(
        table(
            *(fd_run(15, cost, 1e-3) for cost in (1.0, 9.0, 2.0)),  # 9: a disturbed run
            fd_run(15, 0.5, 1e-3, threads=4),
            pinn_run(20, 0, 10.0, 3e-5),
            pinn_run(20, 1, 30.0, 1e-5),
            pinn_run(20, 2, 20.0, 9e-5),
            pinn_run(50, 0, 40.0, 2e-5),
        )
    )
    assert len(configs) == 4  # more threads or another width is another configuration
    fd = configs[(configs["method"] == "cg") & (configs["threads"] == 1)].iloc[0]
    assert (fd["cost_s"], fd["error"], fd["runs"]) == (2.0, 1e-3, 3)
    pinn = configs[configs["width"].eq(20).fillna(False)].iloc[0]
    assert (pinn["cost_s"], pinn["t_infer_s"], pinn["error"]) == (20.0, 0.02, 3e-5)
    assert (pinn["error_min"], pinn["error_max"], pinn["runs"]) == (1e-5, 9e-5, 3)


# Leaving out a diverged seed would make its configuration look better than it is.
def test_diverged_seeds_count_as_infinitely_wrong():
    errors = {20: (1e-6, 1e-6, None), 50: (1e-6, None, None), 80: (2e-6, 2e-6, 2e-6)}
    rows = [pinn_run(w, s, 1.0, e) for w, seeds in errors.items() for s, e in enumerate(seeds)]
    configs = summarise(table(*rows)).set_index("width")
    assert list(configs["error"]) == [1e-6, math.inf, 2e-6]
    assert list(configs["error_max"]) == [math.inf, math.inf, 2e-6]


def test_fd_runs_that_did_not_converge_are_left_out():
    configs = summarise(table(fd_run(15, 1.0, 1e-3), fd_run(31, 1.0, 1e-9, converged=False)))
    assert list(configs["nx"]) == [15]


def test_match_is_the_smallest_grid_and_then_the_fastest():
    configs = summarise(
        table(
            fd_run(15, 0.1, 1e-3),
            fd_run(31, 5.0, 1e-4, method="jacobi"),
            fd_run(31, 0.3, 1e-4),
            fd_run(63, 0.2, 1e-5),  # faster than both, but on a larger grid
            pinn_run(20, 0, 10.0, 3e-4),
            pinn_run(50, 0, 99.0, 1e-4),
        )
    )
    pinn = best_pinn(configs)
    assert pinn["width"] == 50
    match = matching_fd(configs, pinn["error"])  # exactly as accurate is enough
    assert (match["method"], match["nx"], match["cost_s"]) == ("cg", 31, 0.3)
    assert matching_fd(configs, 9e-6) is None


@pytest.mark.parametrize("diverged", [False, True])
def test_best_pinn_with_a_diverged_configuration(diverged):
    rows = [pinn_run(20, 0, 1.0, 1e-3), pinn_run(50, 0, 1.0, None if diverged else 1e-4)]
    assert best_pinn(summarise(table(*rows)))["width"] == (20 if diverged else 50)


# The app shows one training. The best seed would look better than the reported median.
def test_median_run_is_from_the_best_configuration():
    rows = [
        *(pinn_run(20, seed, 1.0, error) for seed, error in enumerate((3e-5, 1e-5, 9e-5))),
        *(pinn_run(50, seed, 1.0, error) for seed, error in enumerate((3e-5, 4e-5, 5e-5))),
        fd_run(15, 1.0, 3e-5),
    ]
    results = table(*rows)
    results["run"] = [f"run-{i}" for i in range(len(rows))]
    assert median_run(results)["run"] == "run-0"
