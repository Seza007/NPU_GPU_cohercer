#!/usr/bin/env bash
# Run a command in its own session while hwmon temperatures are monitored.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 3 || "$2" != -- ]]; then
  echo "Usage: $0 <logdir> -- <command...>" >&2
  exit 2
fi
logdir=$1
shift 2
exec python3 "$SCRIPT_DIR/thermal_watch.py" --logdir "$logdir" -- "$@"
