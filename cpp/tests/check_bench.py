"""CTest helper: run pde_bench briefly and check its exit code and bench.json.

Usage: check_bench.py <pde_bench> <out-dir> <kernel> <doubles> <threads>

<doubles> is the number of doubles moved per interior point, for cg_iter, cg_fused and solve per CG
iteration. <threads> is the number that bench.json must contain if OMP_NUM_THREADS is 3.
"""

import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

pde_bench, out_dir, kernel = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
doubles, threads = int(sys.argv[4]), int(sys.argv[5])
n, reps = 31, 2

shutil.rmtree(out_dir, ignore_errors=True)
environment = os.environ | {"OMP_PROC_BIND": "close", "OMP_NUM_THREADS": "3"}
environment.pop("OMP_PLACES", None)
command = [pde_bench, "--kernel", kernel, "--nx", str(n), "--reps", str(reps), "--out-dir", out_dir]
subprocess.run(command, check=True, env=environment)

bench = json.loads((out_dir / "bench.json").read_text())
assert (bench["kernel"], bench["nx"], bench["ny"]) == (kernel, n, n), bench
assert (bench["omp_proc_bind"], bench["omp_places"]) == ("close", None), bench
assert bench["threads"] == threads, bench

times = bench["times_s"]
assert len(times) == reps and min(times) > 0, times
assert bench["t_min_s"] == min(times), bench
assert bench["t_max_s"] == max(times), bench
assert bench["t_median_s"] == statistics.median(times), bench

iterations = bench["iterations"]
expected_bytes = 8 * doubles * n * n
if kernel in ("cg_iter", "cg_fused", "solve"):
    assert iterations > 0 if kernel == "solve" else iterations == 100, iterations
    expected_bytes *= iterations
if kernel == "solve":  # an extra apply (2 doubles) at every refresh of the residual
    expected_bytes += iterations // 50 * 8 * 2 * n * n
assert bench["bytes_per_call"] == expected_bytes, (bench["bytes_per_call"], expected_bytes)
bandwidth = 1e-9 * expected_bytes / bench["t_median_s"]
assert abs(bench["bandwidth_gb_per_s"] / bandwidth - 1) < 1e-12, bench

# Bad input: exit code 1, a message and no output directory.
bad_dir = out_dir / "bad"
for arguments in (["--kernel", kernel, "--reps", "0"], ["--kernel", "foo"]):
    command = [pde_bench, "--nx", str(n), *arguments, "--out-dir", bad_dir]
    bad = subprocess.run(command, capture_output=True, text=True)
    assert bad.returncode == 1 and bad.stderr and not bad_dir.exists(), bad


# Out of memory: the old bench.json must not survive. The limit makes the allocation fail even where
# the system would promise 8 TB. AddressSanitizer cannot run with it, but refuses such sizes itself.
def limit_memory():
    if b"__asan_init" not in Path(pde_bench).read_bytes():
        resource.setrlimit(resource.RLIMIT_AS, (2**32, 2**32))


command = [pde_bench, "--kernel", kernel, "--nx", "1000000", "--out-dir", out_dir]
failed = subprocess.run(command, capture_output=True, text=True, preexec_fn=limit_memory)
assert failed.returncode == 1 and failed.stderr, failed
assert not (out_dir / "bench.json").exists(), "the old bench.json is still there"
