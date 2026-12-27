#!/usr/bin/env bash
# PINN sweep: trains on sine with every boundary condition × sampler × seed and collects one CSV.
#
#   scripts/sweep_pinn.sh
#
# Boundary conditions: hard, and soft with a weight of 1, 10 and 100. Samplers: uniform and sobol.
# With 3 seeds that is 24 runs. Everything else has the default of pinn-train. The errors are
# measured on the 63 × 63 grid of a pde_solve run.
#
# Output goes to results/<machine>/<date>/pinn/:
#   pinn.csv    one row per run (commit this)
#   sweep.txt   JOBS and THREADS, because the times depend on them (commit this)
#   raw/fd/     the pde_solve run (ignored by git, like all of raw/)
#   raw/runs/   one directory per training run
#
# <machine> is the host name; set PDE_MACHINE to use another name. More environment variables:
#   THREADS     threads per run. Default: 4
#   JOBS        runs at the same time. Default: 1. More finish sooner, but they slow each other
#               down, so t_train_s and t_infer_s are then too large. The errors stay valid.
#
# Takes about an hour with the defaults, and about half an hour with JOBS=4 THREADS=2 on 16 cores.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

out="results/${PDE_MACHINE:-$(hostname -s)}/$(date +%F)/pinn"

# git_sha in the summaries is the last commit, so it cannot describe uncommitted code.
if ! git diff --quiet HEAD; then
    echo "warning: there are uncommitted changes, git_sha will not match the code" >&2
fi

# Configuring again also refreshes git_sha.
cmake --preset release
cmake --build --preset release --target pde_solve

# Only this script writes there. The old CSV would not match the new runs if this sweep fails.
rm -rf "${out}/raw" "${out}/pinn.csv"
build/release/cpp/apps/pde_solve --nx 63 --problem sine --out-dir "${out}/raw/fd"

# Prints the arguments of one run per line. The seed changes last, so that a sweep that was
# stopped early still has complete comparisons.
runs() {
    local seed sampler bc
    for seed in 0 1 2; do
        for sampler in uniform sobol; do
            for bc in "hard" "soft --lam-bc 1" "soft --lam-bc 10" "soft --lam-bc 100"; do
                # xargs splits at spaces, but not inside quotes. PDE_MACHINE may contain spaces.
                echo "--out-dir \"${out}/raw/runs/${bc// --lam-bc /}_${sampler}_${seed}\"" \
                    "--bc ${bc} --sampler ${sampler} --seed ${seed}"
            done
        done
    done
}
runs | xargs -P "${JOBS:-1}" -L 1 uv run --project python pinn-train \
    --eval-run "${out}/raw/fd" --threads "${THREADS:-4}"

python3 scripts/collect_summaries.py "${out}/raw/runs" "${out}/pinn.csv"
echo "JOBS=${JOBS:-1} THREADS=${THREADS:-4}" >"${out}/sweep.txt"
echo "Next: uv run --project python scripts/plot_pinn.py ${out}"
