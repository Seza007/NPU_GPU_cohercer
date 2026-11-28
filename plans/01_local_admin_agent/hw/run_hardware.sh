#!/usr/bin/env bash
# Runs the available local Phase 0-6 checks with thermal_guard.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"
exec python3 "$SCRIPT_DIR/run_hardware.py" "$@"
