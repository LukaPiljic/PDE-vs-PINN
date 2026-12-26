#!/usr/bin/env bash
# Records the machine and the software, so that a reader can judge and repeat a measurement.
#
#   scripts/capture_env.sh <output.json>
#
# The host name is left out: the results directory already has a name for the machine.

set -euo pipefail
if (($# != 1)); then
    echo "usage: $0 <output.json>" >&2
    exit 1
fi
mkdir -p "$(dirname "$1")"
output="$(realpath "$1")"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export LC_ALL=C # the same English output everywhere

cpufreq=/sys/devices/system/cpu/cpu0/cpufreq

# Pairs of key and command. A command that fails, e.g. for a missing file, gives null.
fields=()
record() {
    local key="$1"
    shift
    fields+=("${key}" "$("$@" 2>/dev/null || true)")
}

record timestamp_utc date -u +%Y-%m-%dT%H:%M:%SZ
record git_sha git rev-parse --short HEAD
record uncommitted_changes git status --short
record uname uname -srvm
record nproc nproc
record lscpu lscpu
# One line per CPU. Shows which CPUs share a cache, and whether all cores are equally fast.
record cpus lscpu -e=CPU,CORE,SOCKET,NODE,CACHE,MAXMHZ
record memory grep -E '^(MemTotal|MemAvailable):' /proc/meminfo
# With the intel_pstate driver, the governor "powersave" still allows full speed. There, the
# preference says more.
# Processes that want to run, on average over 1, 5 and 15 minutes. Close to 0 on an idle machine.
record load_average cut -d ' ' -f 1-3 /proc/loadavg
record cpu_governor cat "${cpufreq}/scaling_governor"
record cpu_energy_preference cat "${cpufreq}/energy_performance_preference"
record compiler "${CXX:-c++}" --version
record cmake cmake --version
record openmp_variables bash -c "env | grep -E '^G?OMP_' | sort"

# Python takes care of the JSON escaping. Several lines become a list.
python3 - "${output}" "${fields[@]}" <<'PYTHON'
import json
import sys

output, *fields = sys.argv[1:]


def value(text):
    lines = text.splitlines()
    return lines if len(lines) > 1 else text or None


env = {key: value(text) for key, text in zip(fields[::2], fields[1::2], strict=True)}
with open(output, "w") as file:
    json.dump(env, file, indent=2, ensure_ascii=False)
    file.write("\n")
PYTHON
echo "Wrote ${output}"
