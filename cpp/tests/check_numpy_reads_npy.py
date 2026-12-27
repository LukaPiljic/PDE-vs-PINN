"""CTest helper: solve on 7x13 with pde_solve and check that NumPy reads the result (RF 5).

Usage: check_numpy_reads_npy.py <pde_solve> <out-dir>
Exits with 77, which CTest reports as "skipped", when NumPy is not installed.
"""

import json
import subprocess
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("NumPy not found, skipping")
    sys.exit(77)

pde_solve, out_dir = sys.argv[1], Path(sys.argv[2])
arguments = ["--nx", "7", "--ny", "13", "--problem", "poly", "--rtol", "1e-12"]
subprocess.run([pde_solve, *arguments, "--out-dir", out_dir], check=True)

u = np.load(out_dir / "solution.npy")
assert u.shape == (15, 9), u.shape
assert u.dtype == np.float64, u.dtype

# u[j, i] is the value at (x_i, y_j); poly is x(1-x) y(1-y), and the stencil is exact for it.
x = np.arange(9) / 8
y = np.arange(15) / 14
expected = (y * (1 - y))[:, None] * (x * (1 - x))[None, :]
np.testing.assert_allclose(u, expected, rtol=0, atol=1e-10)

# summary.json must contain the errors of this solution. sine has a real discretisation error.
arguments = ["--nx", "7", "--ny", "13", "--problem", "sine"]
subprocess.run([pde_solve, *arguments, "--out-dir", out_dir], check=True)
u = np.load(out_dir / "solution.npy")
summary = json.loads((out_dir / "summary.json").read_text())
error = (u - np.sin(np.pi * y)[:, None] * np.sin(np.pi * x)[None, :])[1:-1, 1:-1]
np.testing.assert_allclose(summary["error_l2"], np.sqrt(np.sum(error**2) / 8 / 14), rtol=1e-10)
np.testing.assert_allclose(summary["error_max"], np.abs(error).max(), rtol=1e-10)
assert summary["iterations"] < summary["max_iters"] == 200_000, summary
