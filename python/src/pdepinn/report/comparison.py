"""Reduces results.csv to what the comparison of both methods needs.

The rules are those of docs/experiments.md: medians over the repeats and seeds, the range over the
seeds, and the smallest FD grid that is at least as accurate as the best PINN.
"""

import math
from dataclasses import fields

import pandas as pd

from pdepinn.train import TrainConfig

# Runs that differ only in their repeat or seed belong to the same configuration.
_SETTINGS = ["method", "nx", "ny", "rtol", "max_iters"]
_SETTINGS += [field.name for field in fields(TrainConfig) if field.name != "seed"]


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Return one row per configuration, without FD runs that did not converge.

    The new columns are cost_s, t_infer_s and error, all medians, error_min, error_max and runs. The
    error of a diverged training counts as infinite, so it cannot improve the median by being left
    out.
    """
    results = results[results["converged"].fillna(True)]
    results = results.assign(error=results["rel_error_l2"].fillna(math.inf))
    settings = [name for name in _SETTINGS if name in results]  # older results have fewer
    return (
        results.groupby(settings, dropna=False)  # FD has no width, the PINN has no rtol, ...
        .agg(
            cost_s=("cost_s", "median"),
            t_infer_s=("t_infer_s", "median"),
            error=("error", "median"),
            error_min=("error", "min"),
            error_max=("error", "max"),
            runs=("error", "size"),
        )
        .reset_index()
    )


def best_pinn(configs: pd.DataFrame) -> pd.Series:
    """Return the PINN configuration with the smallest median error. All must share one problem."""
    pinn = configs[configs["method"] == "pinn"]
    return pinn.loc[pinn["error"].idxmin()]


def median_run(results: pd.DataFrame) -> pd.Series:
    """Return the run with the median error of the best PINN configuration.

    results has one row per run and must be about one problem.
    """
    best = best_pinn(summarise(results))
    pinn = results[results["method"] == "pinn"]
    for name in _SETTINGS:
        if name in pinn and pd.notna(best[name]):
            pinn = pinn[pinn[name] == best[name]]
    return pinn.loc[(pinn["rel_error_l2"] - best["error"]).abs().idxmin()]


def matching_fd(configs: pd.DataFrame, error: float) -> pd.Series | None:
    """Return the smallest FD grid with at most this error, or None if there is none.

    If several methods or numbers of threads reach it on that grid, return the fastest one.
    """
    fd = configs[(configs["method"] != "pinn") & (configs["error"] <= error)]
    return None if fd.empty else fd.sort_values(["nx", "cost_s"]).iloc[0]
