#!/usr/bin/env bash
# Entry point for the Inkling C2 test-matrix harness.
#
#   ./run_matrix.sh --list
#   ./run_matrix.sh --dry-run
#   ./run_matrix.sh --only W1
#   ./run_matrix.sh --only W0,W7,W8 --strict-skips
#
# Nothing outside bench/inkling/harness/ is written.  The runner only reads the
# existing builds and, for model checks, takes /tmp/inkling-model.lock.
set -euo pipefail

HERE=$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1
exec python3 "$HERE/matrix_runner.py" "$@"
