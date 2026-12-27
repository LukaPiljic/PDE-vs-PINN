#!/usr/bin/env bash
# Convergence sweep: runs pde_solve for all n × solver × problem and collects one CSV.
#
#   scripts/sweep_convergence.sh
#
# Output goes to results/<machine>/<date>/convergence/:
#   convergence.csv   one row per run (commit this)
#   raw/              one directory per run (ignored by git)
#
# <machine> is the host name; set PDE_MACHINE to use another name.
# Takes about half a minute. Nearly all of it is Jacobi at n = 255.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

machine="${PDE_MACHINE:-$(hostname -s)}"
out="results/${machine}/$(date +%F)/convergence"
solve="build/release/cpp/apps/pde_solve"

# git_sha in the summaries is the last commit, so it cannot describe uncommitted code.
if ! git diff --quiet HEAD; then
    echo "warning: there are uncommitted changes, git_sha will not match the code" >&2
fi

# Configuring again also refreshes git_sha.
cmake --preset release
cmake --build --preset release --target pde_solve

rm -rf "${out}/raw" "${out}/convergence.csv" # only this script writes there
for problem in sine poly; do
    for solver in cg jacobi; do
        for n in 15 31 63 127 255; do
            # Jacobi needs about 305,000 iterations at n = 255, more than the default limit.
            # Exit code 2 means "not converged": keep that run, the CSV records it.
            status=0
            "${solve}" --nx "${n}" --problem "${problem}" --solver "${solver}" \
                --max-iters 400000 --out-dir "${out}/raw/${problem}_${solver}_${n}" || status=$?
            if ((status != 0 && status != 2)); then
                exit "${status}"
            fi
        done
    done
done

python3 scripts/collect_summaries.py "${out}/raw" "${out}/convergence.csv"
echo "Next: uv run scripts/plot_convergence.py ${out}"
