"""Run all runs of pde_solve and pinn-train that a file in experiments/ lists.

Usage: uv run --project python scripts/run_experiments.py [--config FILE] [--out-dir DIR]

The default file is m4.toml, the comparison of finite differences (FD) and the PINN.

Builds pde_solve with the release preset, starts pde_solve or pinn-train once for every run, and
collects all results. It computes nothing itself. The runs take hours, and other programs make the
times too large, so use a quiet machine.

Output goes to results/<machine>/<date>/<name of the file, such as m4>/:
  results.csv  one row per run, see pdepinn.report.collect (commit this)
  env.json     the machine, see capture_env.sh (commit this)
  raw/         one directory per run (ignored by git)

<machine> is the host name; set PDE_MACHINE to use another name.

If it is stopped, the same command continues: it skips every run that has already finished with the
same settings. On another day, --out-dir must name the old directory. It does not notice that the
code has changed, and results.csv keeps runs that are no longer in the configuration. Delete raw/
to start over.
"""

import argparse
import itertools
import json
import os
import socket
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parents[1]


@dataclass(frozen=True)
class Run:
    out_dir: Path
    command: list[str]
    settings: dict[str, object]  # what summary.json must contain
    env: dict[str, str] = field(default_factory=dict)
    ok: tuple[int, ...] = (0,)  # exit codes of a finished run


def combinations(matrix: dict[str, list]) -> list[dict[str, object]]:
    """Return every combination of the values. The first key changes slowest."""
    return [
        dict(zip(matrix, values, strict=True)) for values in itertools.product(*matrix.values())
    ]


def flags(settings: dict[str, object]) -> list[str]:
    return [
        text
        for key, value in settings.items()
        for text in (f"--{key.replace('_', '-')}", str(value))
    ]


def run_name(problem: str, settings: dict[str, object]) -> str:
    return "_".join([problem, *(f"{key}-{value}" for key, value in settings.items())])


def plan(config: dict, raw: Path, pde_solve: Path) -> list[Run]:
    """Return all runs in the order in which to start them."""
    problems = config["problems"]
    runs = []

    # Every FD configuration once, then all of them again. A disturbance then hits different
    # configurations and not all repeats of one, and the median ignores it.
    fixed = {key: value for key, value in config["fd"].items() if key not in ("repeats", "matrix")}
    for repeat in range(1, config["fd"]["repeats"] + 1):
        for matrix, problem in itertools.product(config["fd"]["matrix"], problems):
            for chosen in combinations(matrix):
                settings = {"problem": problem, **fixed, **chosen}
                options = {key: value for key, value in settings.items() if key != "threads"}
                out_dir = raw / "fd" / run_name(problem, {**chosen, "repeat": repeat})
                runs.append(
                    Run(
                        out_dir=out_dir,
                        command=[str(pde_solve), *flags(options), "--out-dir", str(out_dir)],
                        settings=settings,
                        env={"OMP_NUM_THREADS": str(chosen["threads"])},
                        ok=(0, 2),  # 2 means "not converged", which is a result too
                    )
                )

    pinn = config["pinn"]
    fd_dirs = {run.out_dir for run in runs}
    fixed = {k: v for k, v in pinn.items() if k not in ("eval_run", "matrix", "steps")}
    for chosen, problem, steps in itertools.product(
        combinations(pinn["matrix"]), problems, pinn["steps"]
    ):
        eval_run = raw / "fd" / run_name(problem, {**pinn["eval_run"], "repeat": 1})
        if eval_run not in fd_dirs:
            sys.exit(f"error: pinn.eval_run is not one of the FD runs: {eval_run.name}")
        settings = {"problem": problem, **fixed, **chosen, **steps}
        out_dir = raw / "pinn" / run_name(problem, {**chosen, **steps})
        command = [sys.executable, "-m", "pdepinn.cli", *flags(settings)]
        runs.append(
            Run(
                out_dir=out_dir,
                command=[*command, "--eval-run", str(eval_run), "--out-dir", str(out_dir)],
                settings={**settings, "nx": pinn["eval_run"]["nx"]},
            )
        )
    return runs


def is_done(run: Run) -> bool:
    """Tell whether run has finished before. Both programs write summary.json last."""
    try:
        summary = json.loads((run.out_dir / "summary.json").read_text())
    except (FileNotFoundError, ValueError):  # not started, or stopped while writing
        return False
    return all(summary.get(key) == value for key, value in run.settings.items())


def call(command: Sequence[object], env: dict[str, str], ok: tuple[int, ...] = (0,)) -> None:
    status = subprocess.run([str(part) for part in command], env={**os.environ, **env}).returncode
    if status not in ok:
        sys.exit(f"error: exit code {status} from {' '.join(map(str, command))}")


def build() -> Path:
    """Build pde_solve and return its path. Configuring again also refreshes its git_sha."""
    call(["cmake", "-S", ROOT, "--preset", "release"], {})
    build_dir = ROOT / "build" / "release"
    call(["cmake", "--build", build_dir, "--target", "pde_solve"], {})
    return build_dir / "cpp" / "apps" / "pde_solve"


def warn_about_conditions() -> None:
    # git_sha in the results is the last commit, so it cannot describe uncommitted code.
    if subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD"]).returncode != 0:
        print("warning: uncommitted changes, git_sha will not match the code", file=sys.stderr)
    load = os.getloadavg()[0]
    if load >= 1:
        print(
            f"warning: other programs are running (load average {load:.1f}), expect noisy times",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> None:
    machine = os.environ.get("PDE_MACHINE") or socket.gethostname().split(".")[0]
    today = ROOT / "results" / machine / date.today().isoformat()
    parser = argparse.ArgumentParser(description="Run all runs that a configuration lists")
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "m4.toml")
    parser.add_argument("--out-dir", type=Path, help=f"default: {today}/<name of the config>")
    args = parser.parse_args(argv)
    out = args.out_dir or today / args.config.stem
    config = tomllib.loads(args.config.read_text())

    warn_about_conditions()
    # Before the build, so that env.json shows the load from other programs only.
    if not (out / "env.json").exists():
        call([ROOT / "scripts" / "capture_env.sh", out / "env.json"], config["env"])

    runs = plan(config, out / "raw", build())
    todo = [run for run in runs if not is_done(run)]
    print(f"{len(runs)} runs, {len(runs) - len(todo)} of them already done. Output: {out}")
    for number, run in enumerate(todo, start=1):
        print(f"[{number}/{len(todo)}] {run.out_dir.name}", flush=True)
        call(run.command, {**config["env"], **run.env}, run.ok)

    call([sys.executable, "-m", "pdepinn.report.collect", out / "raw", out / "results.csv"], {})


if __name__ == "__main__":
    main()
