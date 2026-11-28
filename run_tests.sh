#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)

echo "=== [1/3] Plan 1: Local Admin Agent (v1.0.0) ==="
bash "$ROOT/plans/01_local_admin_agent/run_tests.sh"

echo ""
echo "=== [2/3] Plan 2: Hybrid GUI + Advisory Council ==="
bash "$ROOT/plans/02_hybrid_gui_council/run_tests.sh"

echo ""
echo "=== [3/3] Plan 3: ggml-xdna ==="
if [[ -d "$ROOT/ggml-xdna/build" ]] && [[ -f "$ROOT/ggml-xdna/build/CTestTestfile.cmake" ]]; then
  ctest --test-dir "$ROOT/ggml-xdna/build" --output-on-failure
else
  echo "ggml-xdna/build not yet configured; skipping CTest."
fi

if [[ -d "$ROOT/ggml-xdna/tests/py" ]]; then
  python3 -m unittest discover -s "$ROOT/ggml-xdna/tests/py" -t "$ROOT/ggml-xdna"
fi
