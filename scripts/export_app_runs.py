"""Save the trained PINNs that the app shows.

Usage: uv run --project python scripts/export_app_runs.py results/<machine>/<date>/m4

For every problem, takes the most accurate PINN configuration and copies its seed with the median
error from raw/, which is not in git, to app/<problem>/. Commit that directory: the hosted app only
has the files in git. Run scripts/run_experiments.py first, on the same machine.
"""

import argparse
import shutil
import sys
from pathlib import Path

from pdepinn.report.collect import read_results
from pdepinn.report.comparison import median_run

FILES = ("summary.json", "u_pinn.npy", "history.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Save the trained PINNs that the app shows")
    parser.add_argument("directory", type=Path, help="directory with results.csv and raw/")
    directory = parser.parse_args().directory
    if not (directory / "raw").is_dir():
        sys.exit(f"error: no raw/ in {directory}, it only exists where the experiments ran")

    for problem, results in read_results(directory / "results.csv").groupby("problem"):
        run = median_run(results)
        out = directory / "app" / str(problem)
        out.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            shutil.copyfile(directory / "raw" / run["run"] / name, out / name)
        print(f"{problem}: {run['run']}, relative error {run['rel_error_l2']:.1e}")


if __name__ == "__main__":
    main()
