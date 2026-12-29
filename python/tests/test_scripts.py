"""The helpers in scripts/, run as their own processes like in the sweeps."""

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from pdepinn.cli import main
from pdepinn.report.collect import collect

ROOT = Path(__file__).parents[2]
DATA = Path(__file__).parent / "data"
FD_RUN = DATA / "sine_7x5"
TINY = (
    "--width 8 --depth 2 --n-int 64 --n-bc-per-edge 8 --adam-steps 4 --lbfgs-steps 2 "
    "--log-every 2 --threads 1"
)


def run_script(name: str, *args: object) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, ROOT / "scripts" / name, *args]
    return subprocess.run(command, capture_output=True, text=True)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def pinn_sweep(tmp_path_factory):
    """The directory that scripts/sweep_pinn.sh leaves behind, but with tiny runs."""
    directory = tmp_path_factory.mktemp("pinn")
    fd = directory / "raw" / "fd"
    shutil.copytree(FD_RUN, fd)
    before = torch.get_num_threads()
    for seed in ("1", "0"):  # not in order, so that sorting is visible
        for sampler in ("uniform", "sobol"):
            for name, bc in {"hard": ["hard"], "soft10": ["soft", "--lam-bc", "10"]}.items():
                out_dir = directory / "raw" / "runs" / f"{name}_{sampler}_{seed}"
                argv = ["--eval-run", str(fd), "--out-dir", str(out_dir), *TINY.split()]
                assert main([*argv, "--sampler", sampler, "--seed", seed, "--bc", *bc]) == 0
    torch.set_num_threads(before)
    result = run_script("collect_summaries.py", directory / "raw" / "runs", directory / "pinn.csv")
    assert result.returncode == 0, result.stderr
    return directory


def test_collect_keeps_every_run_and_value(pinn_sweep):
    rows = read_csv(pinn_sweep / "pinn.csv")
    keys = [(row["bc"], row["sampler"], row["seed"]) for row in rows]
    assert keys == sorted(keys)
    assert len(set(keys)) == 8
    for row in rows:
        name = "hard" if row["bc"] == "hard" else "soft10"
        run_dir = pinn_sweep / "raw" / "runs" / f"{name}_{row['sampler']}_{row['seed']}"
        summary = json.loads((run_dir / "summary.json").read_text())
        assert row == {key: str(value) for key, value in summary.items()}


# A diverged run has null for its errors, and pde_bench writes a list of single times.
def test_collect_null_and_lists(tmp_path):
    for threads in (2, 1):
        run_dir = tmp_path / "raw" / str(threads)
        run_dir.mkdir(parents=True)
        bench = {"kernel": "dot", "nx": 9, "threads": threads, "x": None, "times_s": [1.0, 2.0]}
        (run_dir / "bench.json").write_text(json.dumps(bench))
    out = tmp_path / "omp.csv"
    assert run_script("collect_summaries.py", tmp_path / "raw", out, "bench.json").returncode == 0
    assert out.read_text() == "kernel,nx,threads,x\ndot,9,1,\ndot,9,2,\n"


def test_collect_without_runs_fails(tmp_path):
    result = run_script("collect_summaries.py", tmp_path, tmp_path / "out.csv")
    assert result.returncode == 1
    assert "no summary.json" in result.stderr
    assert not (tmp_path / "out.csv").exists()


def test_plot_pinn(pinn_sweep, tmp_path):
    result = run_script("plot_pinn.py", pinn_sweep, "--out-dir", tmp_path)
    assert result.returncode == 0, result.stderr
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {"pinn_loss.png", "pinn_error.png", "pinn_error_soft.png"}
    rows = read_csv(pinn_sweep / "pinn.csv")
    errors = [float(r["error_l2"]) for r in rows if (r["bc"], r["sampler"]) == ("hard", "sobol")]
    assert f"hard | Sobol | {sum(errors) / 2:.2e} ±" in result.stdout.replace("*", "")


# pinn-train writes null for the errors of a diverged run, so its cells are empty.
def test_plot_pinn_with_a_diverged_run(pinn_sweep, tmp_path):
    shutil.copytree(pinn_sweep, tmp_path / "pinn")
    rows = read_csv(tmp_path / "pinn" / "pinn.csv")
    rows[0] |= {"error_l2": "", "error_max": "", "diff_l2": ""}  # hard, sobol, seed 0
    write_csv(tmp_path / "pinn" / "pinn.csv", rows)
    result = run_script("plot_pinn.py", tmp_path / "pinn")
    assert result.returncode == 0, result.stderr
    assert "| hard | Sobol | diverged | diverged |" in result.stdout


# The result of milestone 1: the error falls like h², Jacobi needs O(h⁻²) and CG O(h⁻¹) iterations.
@pytest.mark.parametrize(
    "path", sorted(ROOT.glob("results/*/*/convergence/convergence.csv")), ids=lambda p: p.parts[-3]
)
def test_published_convergence_slopes(path, tmp_path):
    result = run_script("plot_convergence.py", path.parent, "--out", tmp_path / "plot.png")
    assert result.returncode == 0, result.stderr
    slopes = {name: float(slope) for name, slope in re.findall(r"(.+): slope (.+)", result.stdout)}
    assert slopes == pytest.approx(
        {"max error": 2, "L2 error": 2, "Jacobi": -2, "CG": -1}, abs=0.05
    )
    assert (tmp_path / "plot.png").stat().st_size > 0


# Twice as fast with 2 threads for the small grid, no gain for the large one.
def test_plot_scaling(tmp_path):
    runs = [(500, 1, 4.0), (500, 2, 2.0), (2000, 1, 9.0), (2000, 2, 9.0)]
    rows = [
        {"kernel": "cg_iter", "nx": n, "threads": threads, "bytes_per_call": 8 * n * n,
         "t_median_s": time, "t_min_s": time / 2}
        for n, threads, time in runs
    ]  # fmt: skip
    write_csv(tmp_path / "omp.csv", rows)
    result = run_script("plot_scaling.py", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "500 × 500: 1T 1.00x, 2T 2.00x\n2000 × 2000: 1T 1.00x, 2T 1.00x" in result.stdout
    assert (tmp_path / "scaling.png").stat().st_size > 0

    write_csv(tmp_path / "omp.csv", rows[1:])
    result = run_script("plot_scaling.py", tmp_path)
    assert result.returncode == 1
    assert "no run with 1 thread for n = 500" in result.stderr


# Invented numbers. CG with n = 31 is as accurate as the best PINN on sine, no FD run is on mixed.
def test_plot_error_vs_time(tmp_path):
    fd = json.loads((FD_RUN / "summary.json").read_text())
    pinn = json.loads((DATA / "pinn_sine_7x5" / "summary.json").read_text())
    times = {"t_setup_s": 0.0, "t_reconstruct_s": 0.0}
    for problem, best in (("sine", 1e-4), ("mixed", 1e-9)):
        summaries = [
            *(fd | times | {"nx": n, "ny": n, "error_l2": error, "t_solve_s": time}
              for n, error, time in ((15, 1e-3, 0.1), (31, 1e-5, 0.5))),
            fd | {"solver": "jacobi", "converged": False},
            pinn | {"error_l2": best, "t_train_s": 60.0, "t_infer_s": 0.002},
            pinn | {"adam_steps": 7, "error_l2": 1e-2, "t_train_s": 6.0},
            pinn | {"seed": 1, "width": 9, "error_l2": None},  # diverged
        ]  # fmt: skip
        for number, summary in enumerate(summaries):
            run_dir = tmp_path / "raw" / f"{problem}_{number}"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(json.dumps(summary | {"problem": problem}))
    collect(tmp_path / "raw").to_csv(tmp_path / "results.csv", index=False)

    result = run_script("plot_error_vs_time.py", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "skipping sine_2: not converged" in result.stdout
    assert "Evaluating it on the grid takes 2 ms." in result.stdout
    assert "CG with n = 31 reaches 2.0e-05 after 0.5 s, 120 times faster." in result.stdout
    assert "No FD run is as accurate." in result.stdout
    assert "| CG, n = 31 | 2.0e-05 | 0.5 |" in result.stdout
    assert "| 2.0e-04 (2.0e-04 to 2.0e-04) | 60 |" in result.stdout
    assert (tmp_path / "error_vs_time.png").stat().st_size > 0


def write_pinn_results(directory: Path, runs: list[dict]) -> None:
    """Write results.csv for trainings with these differences from the one in data."""
    base = json.loads((DATA / "pinn_sine_7x5" / "summary.json").read_text())
    fd = json.loads((FD_RUN / "summary.json").read_text())
    for number, summary in enumerate([fd, *(base | run for run in runs)]):
        run_dir = directory / "raw" / str(number)
        run_dir.mkdir(parents=True)
        (run_dir / "summary.json").write_text(json.dumps(summary))
    collect(directory / "raw").to_csv(directory / "results.csv", index=False)


# Invented numbers. For sine, the relative error is 2 error_l2.
def test_plot_collocation(tmp_path):
    runs = [
        {"sampler": sampler, "n_int": n, "seed": seed, "error_l2": scale * (seed + 1) / n}
        for sampler, scale in (("sobol", 0.032), ("uniform", 0.32))
        for n in (64, 128)
        for seed in (0, 1, 2)
    ]
    write_pinn_results(tmp_path, runs)
    result = run_script("plot_collocation.py", tmp_path)
    assert result.returncode == 0, result.stderr
    row = "| 64 | 2.0e-03 (1.0e-03 to 3.0e-03) | 2.0e-02 (1.0e-02 to 3.0e-02) |"
    assert row in result.stdout
    assert (tmp_path / "collocation.png").stat().st_size > 0


def test_plot_observations(tmp_path):
    runs = [
        {"n_obs": 50, "lam_data": 100.0, "n_int": n_int, "obs_noise": noise, "adam_steps": steps,
         "lbfgs_steps": 0, "error_l2": 0.05 if n_int else 0.25}
        for n_int in (0, 64)
        for noise in (0.0, 0.1)
        for steps in (10, 20)
    ]  # fmt: skip
    write_pinn_results(tmp_path, runs)
    result = run_script("plot_observations.py", tmp_path)
    assert result.returncode == 0, result.stderr
    assert "| Noise | observations only, 10 steps | observations only, 20 steps |" in result.stdout
    only, equation = "5.0e-01 (5.0e-01 to 5.0e-01)", "1.0e-01 (1.0e-01 to 1.0e-01)"
    assert f"| 0.1 | {only} | {only} | {equation} | {equation} |" in result.stdout
    assert (tmp_path / "observations.png").stat().st_size > 0


def test_capture_env_writes_json_without_the_host_name(tmp_path):
    out = tmp_path / "new" / "env.json"
    subprocess.run([ROOT / "scripts" / "capture_env.sh", out], check=True, capture_output=True)
    env = json.loads(out.read_text())
    assert {"git_sha", "lscpu", "compiler", "cpu_governor", "openmp_variables"} <= env.keys()
    assert int(env["nproc"]) >= 1
    assert env["uname"].startswith("Linux ")
    assert os.uname().nodename not in env["uname"]


# The whole chain, from the C++ program to the CSV. CI sets PDE_SOLVE, so it is never skipped there.
def test_from_pde_solve_to_csv(tmp_path):
    default = ROOT / "build" / "release" / "cpp" / "apps" / "pde_solve"
    pde_solve = Path(os.environ.get("PDE_SOLVE", default))
    if "PDE_SOLVE" not in os.environ and not pde_solve.exists():
        pytest.skip("pde_solve is not built: cmake --workflow --preset release")

    # rtol is far below the discretisation error, and the grid is not square (RF 1 and 5).
    fd = tmp_path / "fd"
    command = [pde_solve, "--nx", "15", "--ny", "7", "--problem", "sine", "--out-dir", fd]
    subprocess.run(command, check=True, capture_output=True)
    before = torch.get_num_threads()
    argv = ["--eval-run", str(fd), "--out-dir", str(tmp_path / "runs" / "pinn")]
    settings = "--width 16 --depth 2 --n-int 256 --adam-steps 300 --lbfgs-steps 50 --threads 1"
    assert main(argv + settings.split()) == 0
    torch.set_num_threads(before)

    out = tmp_path / "pinn.csv"
    assert run_script("collect_summaries.py", tmp_path / "runs", out).returncode == 0
    (pinn,) = read_csv(out)
    fd_error = json.loads((fd / "summary.json").read_text())["error_l2"]
    assert (pinn["nx"], pinn["ny"]) == ("15", "7")
    # The discrete solution of sine is c · u, so its error is (c - 1) / 2 in this norm.
    lam = sum(4 * n**2 * math.sin(math.pi / (2 * n)) ** 2 for n in (16, 8))
    assert fd_error == pytest.approx((2 * math.pi**2 / lam - 1) / 2, rel=1e-6)
    # The network is much closer to the exact solution than the C++ solver on this coarse grid, so
    # its distance to the C++ solution is about the error of the latter.
    assert float(pinn["error_l2"]) < 0.2 * fd_error
    assert float(pinn["diff_l2"]) == pytest.approx(fd_error, rel=0.2)


def test_export_app_runs(tmp_path):
    raw = tmp_path / "m4" / "raw"
    shutil.copytree(FD_RUN, raw / "fd" / "cg")
    before = torch.get_num_threads()
    for seed in range(3):
        out_dir = raw / "pinn" / str(seed)
        argv = ["--eval-run", str(FD_RUN), "--out-dir", str(out_dir), *TINY.split()]
        assert main([*argv, "--seed", str(seed)]) == 0
    torch.set_num_threads(before)
    results = collect(raw)
    results.to_csv(tmp_path / "m4" / "results.csv", index=False)

    result = run_script("export_app_runs.py", tmp_path / "m4")
    assert result.returncode == 0, result.stderr
    exported = tmp_path / "m4" / "app" / "sine"
    assert {path.name for path in exported.iterdir()} == {
        "summary.json", "u_pinn.npy", "history.csv",
    }  # fmt: skip
    errors = results[results["method"] == "pinn"]["error_l2"]
    assert json.loads((exported / "summary.json").read_text())["error_l2"] == errors.median()


# raw/ is not in git, so a fresh clone cannot export anything.
def test_export_app_runs_without_raw_fails(tmp_path):
    (tmp_path / "results.csv").write_text("run,method,problem,rel_error_l2,converged,cost_s\n")
    result = run_script("export_app_runs.py", tmp_path)
    assert result.returncode == 1
    assert "raw" in result.stderr
