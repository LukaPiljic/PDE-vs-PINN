# Shared by sweep_threads.sh and run_stream.sh, so that both measure under the same conditions.
# Source it from the top directory of the repository. It reads these environment variables:
#
#   THREADS        thread counts. Default: 1, 2, 4, ... up to all physical cores, and the number of
#                  the fastest cores, because on some CPUs not all cores are equal.
#   OMP_PROC_BIND  default: close (threads next to each other). With another value, the output
#                  goes to omp-<value>/.
#   OMP_PLACES     default: cores (one thread per physical core)
#   PDE_MACHINE    default: the host name
#
# and sets, besides OMP_PROC_BIND and OMP_PLACES:
#
#   threads        array of thread counts
#   out            output directory, results/<machine>/<date>/omp
#
# shellcheck shell=bash disable=SC2034

export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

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

warn_if_busy() {
    local load
    load="$(cut -d ' ' -f 1 /proc/loadavg)"
    if ((${load%.*} >= 1)); then
        echo "warning: other programs are running (load average ${load}), expect noisy results" >&2
    fi
}
