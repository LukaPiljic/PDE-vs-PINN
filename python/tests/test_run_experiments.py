"""scripts/run_experiments.py, with the real programs but tiny runs."""

import importlib.util
import json
import os
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from pdepinn.cli import parse_args
from pdepinn.report.collect import read_results

ROOT = Path(__file__).parents[2]
CONFIG = """
problems = ["sine", "mixed"]
[env]
OMP_PROC_BIND = "false"
[fd]
repeats = 2
rtol = 1e-10
max_iters = 100
[[fd.matrix]]
solver = ["cg", "jacobi"]
nx = [7]
threads = [1]
[pinn]
threads = 1
depth = 2
log_every = 2
[pinn.eval_run]
solver = "cg"
nx = 7
threads = 1
[pinn.matrix]
seed = [0]
width = [4]
n_int = [16]
[[pinn.steps]]
adam_steps = 2
lbfgs_steps = 1
"""


@pytest.fixture(scope="module")
def script():
    path = ROOT / "scripts" / "run_experiments.py"
    spec = importlib.util.spec_from_file_location("run_experiments", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The published configurations: the counts are those in their first comment, and pinn-train accepts
# every run.
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("m4", {(kind, p): n for kind, n in (("fd", 70), ("pinn", 36)) for p in ("sine", "mixed")}),
        (
            "collocation",
            {(kind, p): n for kind, n in (("fd", 1), ("pinn", 54)) for p in ("sine", "mixed")},
        ),
        ("observations", {("fd", "sine"): 1, ("pinn", "sine"): 100}),
    ],
)
def test_plan_of_the_configurations(script, name, expected):
    config = tomllib.loads((ROOT / "experiments" / f"{name}.toml").read_text())
    runs = script.plan(config, Path("raw"), Path("pde_solve"))
    assert len({run.out_dir for run in runs}) == len(runs)
    kinds = Counter((run.out_dir.parent.name, run.settings["problem"]) for run in runs)
    assert kinds == expected
    # Every seed is complete before the next one starts.
    seeds = [run.settings["seed"] for run in runs if run.out_dir.parent.name == "pinn"]
    assert seeds == sorted(seeds)
    for run in runs:
        if run.out_dir.parent.name == "pinn":
            cfg, eval_run, out_dir = parse_args(run.command[3:])  # after python -m pdepinn.cli
            settings = {key: value for key, value in run.settings.items() if key != "nx"}
            assert vars(cfg) == vars(cfg) | settings
            assert (eval_run.parent.name, out_dir) == ("fd", run.out_dir)


def test_eval_run_must_be_an_fd_run(script):
    config = tomllib.loads(CONFIG)
    config["pinn"]["eval_run"]["nx"] = 8
    with pytest.raises(SystemExit, match="not one of the FD runs"):
        script.plan(config, Path("raw"), Path("pde_solve"))


# CI sets PDE_SOLVE, so this is never skipped there.
def test_runs_everything_once_and_resumes(script, tmp_path, monkeypatch, capfd):
    default = ROOT / "build" / "release" / "cpp" / "apps" / "pde_solve"
    pde_solve = Path(os.environ.get("PDE_SOLVE", default))
    if "PDE_SOLVE" not in os.environ and not pde_solve.exists():
        pytest.skip("pde_solve is not built: cmake --workflow --preset release")
    monkeypatch.setattr(script, "build", lambda: pde_solve)
    config, out = tmp_path / "tiny.toml", tmp_path / "m4"
    config.write_text(CONFIG)

    def run() -> str:
        """Run the script and return what it did."""
        script.main(["--config", str(config), "--out-dir", str(out)])
        return capfd.readouterr().out

    assert "10 runs, 0 of them already done" in run()
    assert "OMP_PROC_BIND=false" in json.loads((out / "env.json").read_text())["openmp_variables"]
    results = read_results(out / "results.csv")
    assert Counter(results["method"]) == {"cg": 4, "jacobi": 4, "pinn": 2}
    # 100 iterations are too few for Jacobi. That is a result and does not stop the script.
    assert list(results["converged"][results["method"] == "jacobi"]) == [False] * 4

    assert "10 runs, 10 of them already done" in run()

    # An interrupted run has no summary.json, and a changed setting makes old runs useless.
    interrupted = out / "raw" / "fd" / "sine_solver-cg_nx-7_threads-1_repeat-2"
    (interrupted / "summary.json").unlink()
    output = run()
    assert "9 of them already done" in output
    assert "[1/1] sine_solver-cg_nx-7_threads-1_repeat-2" in output
    config.write_text(CONFIG.replace("max_iters = 100", "max_iters = 101"))
    assert "10 runs, 2 of them already done" in run()
    assert len(read_results(out / "results.csv")) == 10


def test_a_failing_run_stops_the_script(script, tmp_path):
    with pytest.raises(SystemExit, match="exit code 1"):
        script.call(["false"], {})
