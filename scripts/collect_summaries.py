#!/usr/bin/env python3
"""Collect every summary.json below a directory into one CSV, one row per run.

Usage: collect_summaries.py <directory> <output.csv>
"""

import csv
import json
import sys
from pathlib import Path


def main() -> None:
    directory, output = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(path.read_text()) for path in directory.glob("**/summary.json")]
    if not rows:
        sys.exit(f"error: no summary.json found below {directory}")
    rows.sort(key=lambda row: (row["problem"], row["solver"], row["nx"], row["ny"]))
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {output}")


if __name__ == "__main__":
    main()
