#!/usr/bin/env python3
"""Collect all JSON results of one kind below a directory into one CSV, one row per run.

Usage: collect_summaries.py <directory> <output.csv> [summary.json | bench.json]

The default is summary.json, written by pde_solve and pinn-train. All runs must come from the same
program. bench.json comes from pde_bench. Its list of single times is left out of the CSV.
"""

import csv
import json
import sys
from pathlib import Path

SORT_KEYS = {  # keys that a program does not write are skipped
    "summary.json": ("problem", "solver", "bc", "lam_bc", "sampler", "seed", "nx", "ny"),
    "bench.json": ("nx", "kernel", "threads"),
}


def main() -> None:
    directory, output = Path(sys.argv[1]), Path(sys.argv[2])
    name = sys.argv[3] if len(sys.argv) > 3 else "summary.json"
    rows = [json.loads(path.read_text()) for path in directory.glob(f"**/{name}")]
    if not rows:
        sys.exit(f"error: no {name} found below {directory}")
    rows.sort(key=lambda row: [row[key] for key in SORT_KEYS[name] if key in row])
    columns = [key for key, value in rows[0].items() if not isinstance(value, list)]
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {output}")


if __name__ == "__main__":
    main()
