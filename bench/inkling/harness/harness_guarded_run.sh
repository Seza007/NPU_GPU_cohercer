#!/usr/bin/env bash
# Memory guard for the Inkling harness.
#
#   harness_guarded_run.sh MIN_GIB -- CMD [ARGS...]
#
# Reads MemAvailable and execs CMD only when it is at least MIN_GIB GiB.
# The runner always starts this script INSIDE `flock -w 7200 /tmp/inkling-model.lock`,
# so the reading is taken while the model lock is held (not before waiting for it).
#
# COOPERATIVE GUARD.  This is a one-time check, not a reservation.  The model
# flock only serialises harness participants; any other process (desktop, IDE,
# browser, another llama run) can allocate memory between this read and the
# first allocation of CMD.  The guard therefore reduces the chance of starting
# into known pressure but does not guarantee the memory is still free.  Mid-run
# pressure is measured by mem_collect.py (min MemAvailable during each repeat).
# Hard assurance would need a reservation or a recheck inside the launcher.
#
# Exit codes: 77 = guard skip (harness SKIP convention, reason on stderr),
#             2  = usage error, otherwise the exit code of CMD.
# HARNESS_MEMINFO overrides /proc/meminfo (used by the self-tests only).
set -euo pipefail

if [ "$#" -lt 3 ] || [ "$2" != "--" ]; then
  echo "usage: harness_guarded_run.sh MIN_GIB -- CMD [ARGS...]" >&2
  exit 2
fi
min_gib=$1
shift 2

meminfo=${HARNESS_MEMINFO:-/proc/meminfo}
if ! avail_kb=$(awk '/^MemAvailable:/ {print $2; exit}' "$meminfo"); then
  echo "GUARD SKIP: cannot read MemAvailable from $meminfo" >&2
  exit 77
fi
if [ -z "$avail_kb" ]; then
  echo "GUARD SKIP: no MemAvailable line in $meminfo" >&2
  exit 77
fi

avail_gib=$(awk -v kb="$avail_kb" 'BEGIN { printf "%.2f", kb / 1048576.0 }')
if ! awk -v kb="$avail_kb" -v min="$min_gib" 'BEGIN { exit !(kb / 1048576.0 >= min) }'; then
  echo "GUARD SKIP: MemAvailable ${avail_gib} GiB < ${min_gib} GiB (checked after lock)" >&2
  exit 77
fi

echo "guard: MemAvailable ${avail_gib} GiB >= ${min_gib} GiB (checked after lock)" >&2
exec "$@"
