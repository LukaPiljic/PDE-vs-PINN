#!/usr/bin/env bash
# Measures the memory bandwidth with McCalpin's STREAM benchmark, for the same thread counts and
# pinning as sweep_threads.sh.
#
#   scripts/run_stream.sh
#
# Output goes to results/<machine>/<date>/omp/, next to omp.csv:
#   stream.csv   one row per thread count and STREAM function (commit this)
#   env.json     the machine, unless sweep_threads.sh has already written it
#
# STREAM counts bytes like pde_bench: Triad, a = b + s c, moves 3 doubles per element. Two things
# to know when comparing them:
#   - The CPU also loads a before writing to it, so Triad really moves 4 doubles. axpy has already
#     read y and dot writes nothing, so both can reach more GB/s than Triad.
#   - STREAM reports the best of its runs, pde_bench the median.
#
# stream.c is downloaded to build/stream/. Its licence allows this use. Published numbers must
# follow the run rules, https://www.cs.virginia.edu/stream/ref.html, which this script does.
#
# Settings, as environment variables:
#   ARRAY_SIZE  elements per array. Default: 4 times the L2 and L3 caches of all cores.
#   THREADS, OMP_PROC_BIND, OMP_PLACES, PDE_MACHINE: see sweep_common.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/sweep_common.sh

url="https://www.cs.virginia.edu/stream/FTP/Code/stream.c"
sha256="a52bae5e175bea3f7832112af9c085adab47117f7d2ce219165379849231692b" # version 5.10
source_file="build/stream/stream.c"
stream="build/stream/stream"

is_expected() { sha256sum --check --status <<<"${sha256}  $1" 2>/dev/null; }

mkdir -p build/stream
if ! is_expected "${source_file}"; then
    curl --fail --silent --show-error --location --output "${source_file}.tmp" "${url}"
    if ! is_expected "${source_file}.tmp"; then
        rm "${source_file}.tmp"
        echo "error: ${url} has changed, its checksum is not the expected one" >&2
        exit 1
    fi
    mv "${source_file}.tmp" "${source_file}"
fi

# STREAM wants every array to be at least 4 times the size of the cache. L2 counts too, because
# on some CPUs all L2 caches together are larger than L3. 10 million is STREAM's own default, for
# machines where lscpu does not know the caches.
default_array_size() {
    LC_ALL=C lscpu -B -C=LEVEL,ALL-SIZE | awk '
        $1 >= 2 { bytes += $2 }
        END {
            n = int(4 * bytes / 8) + 1
            if (n < 10000000) n = 10000000
            printf "%d\n", n
        }'
}
array_size="${ARRAY_SIZE:-$(default_array_size)}"

flags=(-O3 -fopenmp "-DSTREAM_ARRAY_SIZE=${array_size}")
if ((3 * 8 * array_size >= 2 ** 31)); then
    flags+=(-mcmodel=medium) # on x86, static arrays above 2 GB need this
fi
"${CC:-cc}" "${flags[@]}" -o "${stream}" "${source_file}"

warn_if_busy
mkdir -p "${out}"
if [[ ! -e "${out}/env.json" ]]; then
    scripts/capture_env.sh "${out}/env.json"
fi

echo "Threads: ${threads[*]}. Pinning: ${OMP_PROC_BIND}, ${OMP_PLACES}. Array size: ${array_size}."
csv="${out}/stream.csv"
echo "threads,omp_proc_bind,omp_places,array_size,function,bandwidth_gb_per_s,t_avg_s,t_min_s,t_max_s" \
    >"${csv}.tmp"
for t in "${threads[@]}"; do
    output="$(OMP_NUM_THREADS="${t}" "${stream}")"
    if ! grep -q "^Solution Validates" <<<"${output}"; then
        echo "${output}" >&2
        echo "error: STREAM computed a wrong result with ${t} threads" >&2
        exit 1
    fi
    # The table rows look like "Triad:   12345.6   0.012   0.011   0.013", with the rate in MB/s.
    # The quotes are for commas, as in OMP_PLACES="{0},{1}".
    awk -v prefix="${t},\"${OMP_PROC_BIND}\",\"${OMP_PLACES}\",${array_size}" '
        $1 ~ /^(Copy|Scale|Add|Triad):$/ {
            printf "%s,%s,%.4f,%s,%s,%s\n", prefix, tolower(substr($1, 1, length($1) - 1)),
                $2 / 1000, $3, $4, $5
        }' <<<"${output}" >>"${csv}.tmp"
    awk -v t="${t}" '$1 == "Triad:" { printf "Triad, %d threads: %.1f GB/s\n", t, $2 / 1000 }' \
        <<<"${output}"
done
mv "${csv}.tmp" "${csv}"
echo "Wrote ${csv}"
