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
#   THREADS        thread counts. Default: 1, 2, 4, ... up to all physical cores, and the number of
#                  the fastest cores, because on some CPUs not all cores are equal.
#   KERNELS        default: "apply dot axpy cg_iter". "solve" is left out because it does the same
#                  work as cg_iter, but takes very long at the large size.
#   REPS           timed repetitions, default 10
#   OMP_PROC_BIND  default: close (threads next to each other). With another value, the output
#                  goes to omp-<value>/.
#   OMP_PLACES     default: cores (one thread per physical core)
#   PDE_MACHINE    default: the host name

set -euo pipefail
if (($# != 2)); then
    echo "usage: $0 <n-cache-resident> <n-memory-bound>" >&2
    exit 1
fi
sizes=("$1" "$2")
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
read -ra kernels <<<"${KERNELS:-apply dot axpy cg_iter}"

# Prints the default thread counts. lscpu lists logical CPUs; hyper-threads share a core number,
# so each pair of core and socket counts once.
default_threads() {
    local cores fastest n
    cores="$(LC_ALL=C lscpu -p=CORE,SOCKET,MAXMHZ | grep -v '^#' | sort -u)"
    fastest="$(cut -d, -f3 <<<"${cores}" | sort -g | tail -1)"
    {
        for ((n = 1; n < $(wc -l <<<"${cores}"); n *= 2)); do
            echo "${n}"
        done
        cut -d, -f3 <<<"${cores}" | grep -cxF -- "${fastest}"
        wc -l <<<"${cores}"
    } | sort -nu
}
read -ra threads <<<"${THREADS:-$(default_threads | xargs)}"

out="results/${PDE_MACHINE:-$(hostname -s)}/$(date +%F)/omp"
if [[ "${OMP_PROC_BIND}" != close ]]; then
    out+="-${OMP_PROC_BIND}"
fi
bench="build/release/cpp/apps/pde_bench"

# git_sha in the results is the last commit, so it cannot describe uncommitted code.
if ! git diff --quiet HEAD; then
    echo "warning: there are uncommitted changes, git_sha will not match the code" >&2
fi

load="$(cut -d ' ' -f 1 /proc/loadavg)"
if ((${load%.*} >= 1)); then
    echo "warning: other programs are running (load average ${load}), expect noisy results" >&2
fi

# Before the build, so that env.json shows the load from other programs only.
scripts/capture_env.sh "${out}/env.json"

# Configuring again also refreshes git_sha.
cmake --preset release
cmake --build --preset release --target pde_bench

rm -rf "${out}/raw" # only this script writes there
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
