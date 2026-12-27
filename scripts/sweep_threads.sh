#!/usr/bin/env bash
# Thread sweep: runs pde_bench for all sizes × kernels × thread counts and collects one CSV.
#
#   scripts/sweep_threads.sh <n-cache-resident> <n-memory-bound>
#
# CG works on 5 fields of (n + 2)² doubles, which is 40 (n + 2)² bytes. Choose the sizes so that
# this fits into the L3 cache for the first, and is at least 10 times the L3 cache for the second
# (see lscpu). Below 500 × 500 points, the kernels use only one thread.
#
# Close other programs first. If one of them takes a core from a pinned thread, all other threads
# wait for that one, and a short kernel can look 20 times slower. A t_max_s far above t_min_s is a
# sign of this.
#
# Output goes to results/<machine>/<date>/omp/:
#   omp.csv    one row per run (commit this)
#   env.json   the machine, see capture_env.sh (commit this)
#   raw/       one directory per run (ignored by git)
#
# Settings, as environment variables:
#   KERNELS  default: "apply dot axpy cg_iter cg_fused". "solve" is left out because it does the
#            same work as cg_iter, but takes very long at the large size.
#   REPS     timed repetitions, default 10
#   THREADS, OMP_PROC_BIND, OMP_PLACES, PDE_MACHINE: see sweep_common.sh

set -euo pipefail
if (($# != 2)); then
    echo "usage: $0 <n-cache-resident> <n-memory-bound>" >&2
    exit 1
fi
sizes=("$1" "$2")
cd "$(dirname "${BASH_SOURCE[0]}")/.."

source scripts/sweep_common.sh

read -ra kernels <<<"${KERNELS:-apply dot axpy cg_iter cg_fused}"

bench="build/release/cpp/apps/pde_bench"

# git_sha in the results is the last commit, so it cannot describe uncommitted code.
if ! git diff --quiet HEAD; then
    echo "warning: there are uncommitted changes, git_sha will not match the code" >&2
fi

warn_if_busy

rm -rf "${out}/raw" "${out}/omp.csv" # only this script writes there

# Before the build, so that env.json shows the load from other programs only.
scripts/capture_env.sh "${out}/raw/env.json"

# Configuring again also refreshes git_sha.
cmake --preset release
cmake --build --preset release --target pde_bench

echo "Threads: ${threads[*]}. Pinning: ${OMP_PROC_BIND}, ${OMP_PLACES}."
for n in "${sizes[@]}"; do
    for kernel in "${kernels[@]}"; do
        for t in "${threads[@]}"; do
            OMP_NUM_THREADS="${t}" "${bench}" --kernel "${kernel}" --nx "${n}" \
                --reps "${REPS:-10}" --out-dir "${out}/raw/${kernel}_${n}_${t}"
        done
    done
done

python3 scripts/collect_summaries.py "${out}/raw" "${out}/omp.csv" bench.json
mv "${out}/raw/env.json" "${out}/env.json" # last, so that a failed sweep keeps the old pair
echo "Next: scripts/run_stream.sh, then uv run scripts/plot_scaling.py ${out}"
