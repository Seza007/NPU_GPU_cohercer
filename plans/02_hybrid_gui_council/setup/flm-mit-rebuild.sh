#!/usr/bin/env bash
# Phase 3 Gate G6B: Local MIT source rebuild & provenance manifest gate for FastFlowLM
# (ROCm/FastFlowLM/flm-dev-kit/FLM_Xclbin & FLM_DLL).
#
# Safe by default: runs in --dry-run mode unless --apply or --emit-manifest is given.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

MODE="dry-run"
YES=0
COMMIT_SHA=""
SRC_DIR="${HOME:-/tmp}/.cache/admin-agent/FastFlowLM"
OUT_MANIFEST="${HOME:-/tmp}/.local/share/admin-agent/flm_provenance.json"
BINARY_PATH=""
XRT_VERSION="2.21.75"
MLIR_AIE_VERSION="matched-xrt-2.21.75"
FLM_VERSION="v1.0.14-mit-local"
CLICK_AGREEMENT=""
TOOL_REGRESSIONS=""
PARITY_SCREENSHOTS=""
EGRESS_ZERO=0

usage() {
  cat <<'EOF'
Usage: bash setup/flm-mit-rebuild.sh [OPTIONS]

Phase 3 Gate G6B: Rebuild FLM_DLL + flm-dev-kit/FLM_Xclbin locally from a pinned
MIT ROCm/FastFlowLM commit and verify provenance via common/flm_provenance.py.

Options:
  --commit <40-hex-sha>       Pinned 40-char git commit SHA in ROCm/FastFlowLM
  --src-dir <path>            Local source checkout directory
  --out-manifest <path>       Output provenance JSON manifest path
  --emit-manifest <path>      Offline mode: hash --binary, write manifest JSON,
                              and validate via common/flm_provenance.py
  --binary <path>             Local flm binary path (required for --emit-manifest)
  --xrt-version <ver>         Locked XRT version (default: 2.21.75)
  --mlir-aie-version <ver>    Locked mlir-aie version (default: matched-xrt-2.21.75)
  --flm-version <ver>         Recorded flm_version string (default: v1.0.14-mit-local)
  --click-agreement <float>   Gate G3 click agreement in [0.0, 1.0] (e.g. 0.98)
  --tool-regressions <int>    Gate G3 toolcall regression count (e.g. 0)
  --parity-screenshots <int>  Optional parity screenshot count (e.g. 50)
  --egress-zero               Record verified B2 zero-egress proof (IPAccounting=0 + EPERM)
  --dry-run                   Print pinned rebuild & provenance plan without changes (default)
  --apply                     Execute clone/checkout/build/hash/provenance (requires confirmation or --yes)
  --yes                       Skip interactive confirmation prompt when --apply is passed
  -h, --help                  Show this help message
EOF
}

require_arg() {
  if (($# < 2)) || [[ -z "${2:-}" ]]; then
    printf 'error: %s requires a non-empty value\n' "$1" >&2
    exit 2
  fi
}

validate_commit_sha() {
  local sha="$1"
  if [[ ! "$sha" =~ ^[0-9a-fA-F]{40}$ ]]; then
    printf 'error: --commit must be a 40-char hex git SHA (got %q)\n' "$sha" >&2
    exit 2
  fi
}

while (($#)); do
  case "$1" in
    --commit)
      require_arg "$@"
      COMMIT_SHA="$2"
      validate_commit_sha "$COMMIT_SHA"
      shift
      ;;
    --src-dir)
      require_arg "$@"
      SRC_DIR="$2"
      shift
      ;;
    --out-manifest)
      require_arg "$@"
      OUT_MANIFEST="$2"
      shift
      ;;
    --emit-manifest)
      require_arg "$@"
      MODE="emit-manifest"
      OUT_MANIFEST="$2"
      shift
      ;;
    --binary)
      require_arg "$@"
      BINARY_PATH="$2"
      shift
      ;;
    --xrt-version)
      require_arg "$@"
      XRT_VERSION="$2"
      shift
      ;;
    --mlir-aie-version)
      require_arg "$@"
      MLIR_AIE_VERSION="$2"
      shift
      ;;
    --flm-version)
      require_arg "$@"
      FLM_VERSION="$2"
      shift
      ;;
    --click-agreement)
      require_arg "$@"
      CLICK_AGREEMENT="$2"
      shift
      ;;
    --tool-regressions)
      require_arg "$@"
      TOOL_REGRESSIONS="$2"
      shift
      ;;
    --parity-screenshots)
      require_arg "$@"
      PARITY_SCREENSHOTS="$2"
      shift
      ;;
    --egress-zero)
      EGRESS_ZERO=1
      ;;
    --dry-run)
      MODE="dry-run"
      ;;
    --apply)
      MODE="apply"
      ;;
    --yes)
      YES=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ -z "$XRT_VERSION" || -z "$MLIR_AIE_VERSION" ]]; then
  printf 'error: both --xrt-version and --mlir-aie-version must be non-empty (V60 lock)\n' >&2
  exit 2
fi

if [[ -z "$BINARY_PATH" ]]; then
  DEFAULT_BINARY_PATH="${SRC_DIR}/build/flm"
else
  DEFAULT_BINARY_PATH="$BINARY_PATH"
fi

print_v60_lock() {
  printf 'V60 version-lock requirement (ROCm/FastFlowLM/flm-dev-kit/FLM_Xclbin):\n'
  printf '  xrt-version      = %s\n' "$XRT_VERSION"
  printf '  mlir-aie-version = %s\n' "$MLIR_AIE_VERSION"
  printf '  warning          = "Nothing checks that they belong together. A mismatch gives wrong output or a hang."\n'
}

emit_and_validate_manifest() {
  local manifest_path="$1"
  local bin_path="$2"
  if [[ -z "$COMMIT_SHA" ]]; then
    printf 'error: --commit <40-hex-sha> is required to emit a Gate G6B provenance manifest\n' >&2
    exit 2
  fi
  if [[ -z "$bin_path" || ! -f "$bin_path" ]]; then
    printf 'error: --binary <path> must point to an existing file (got %q)\n' "$bin_path" >&2
    exit 2
  fi

  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python3 - \
    "$manifest_path" \
    "$bin_path" \
    "$COMMIT_SHA" \
    "$FLM_VERSION" \
    "$XRT_VERSION" \
    "$MLIR_AIE_VERSION" \
    "$EGRESS_ZERO" \
    "$CLICK_AGREEMENT" \
    "$TOOL_REGRESSIONS" \
    "$PARITY_SCREENSHOTS" <<'PY'
import sys
from pathlib import Path
from common.flm_provenance import FlmProvenanceRecord, save_provenance, sha256_file

(
    manifest_path,
    bin_path,
    commit_sha,
    flm_version,
    xrt_ver,
    mlir_ver,
    egress_zero_raw,
    click_raw,
    tool_raw,
    shots_raw,
) = sys.argv[1:11]

egress_zero = egress_zero_raw == "1"

click_val = None
if click_raw:
    try:
        click_val = float(click_raw)
    except ValueError as exc:
        raise SystemExit(f"error: invalid --click-agreement {click_raw!r}: {exc}")

tool_val = None
if tool_raw:
    try:
        tool_val = int(tool_raw)
    except ValueError as exc:
        raise SystemExit(f"error: invalid --tool-regressions {tool_raw!r}: {exc}")

shots_val = None
if shots_raw:
    try:
        shots_val = int(shots_raw)
    except ValueError as exc:
        raise SystemExit(f"error: invalid --parity-screenshots {shots_raw!r}: {exc}")

digest = sha256_file(Path(bin_path))
rec = FlmProvenanceRecord(
    source_repo="ROCm/FastFlowLM/flm-dev-kit",
    source_commit_sha=commit_sha.lower(),
    license="MIT",
    flm_version=flm_version,
    binary_sha256=digest,
    egress_zero_verified=egress_zero,
    ip_outgoing_bytes=0 if egress_zero else None,
    egress_negative_connect_eperm=egress_zero,
    click_agreement=click_val,
    tool_regressions=tool_val,
    parity_screenshots=shots_val,
    notes=(
        f"Gate G6B local MIT rebuild; V60 version lock: "
        f"XRT={xrt_ver}, mlir-aie={mlir_ver}; target=flm-dev-kit/FLM_Xclbin"
    ),
)
saved = save_provenance(rec, Path(manifest_path))
print(f"Emitted FLM provenance manifest: {saved} (binary_sha256={digest})")
PY

  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" python3 \
    "${REPO_ROOT}/common/flm_provenance.py" \
    --manifest "$manifest_path" \
    --binary "$bin_path"
}

if [[ "$MODE" == "emit-manifest" ]]; then
  print_v60_lock
  emit_and_validate_manifest "$OUT_MANIFEST" "$BINARY_PATH"
  exit $?
fi

if [[ "$MODE" == "dry-run" ]]; then
  commit_display="${COMMIT_SHA:-<PINNED_40_HEX_SHA_REQUIRED>}"
  printf 'dry-run: Gate G6B FLM MIT local source rebuild plan (no disk or network changes)\n'
  if [[ -z "$COMMIT_SHA" ]]; then
    printf 'note: pass --commit <40-hex-sha> before --apply or --emit-manifest\n'
  fi
  print_v60_lock
  printf 'Planned pinned steps:\n'
  printf '  [1/7] Clone without checkout:\n'
  printf '        git clone --no-checkout https://github.com/ROCm/FastFlowLM.git %q\n' "$SRC_DIR"
  printf '  [2/7] Checkout pinned commit:\n'
  printf '        git -C %q checkout --detach %q\n' "$SRC_DIR" "$commit_display"
  printf '  [3/7] Verify MIT dev-kit tree & V60 XRT/mlir-aie lock:\n'
  printf '        test -d %q && test -d %q\n' "${SRC_DIR}/flm-dev-kit/FLM_Xclbin" "${SRC_DIR}/flm-dev-kit/FLM_DLL"
  printf '        verify XRT==%q and mlir-aie==%q (abort on V60 mismatch)\n' "$XRT_VERSION" "$MLIR_AIE_VERSION"
  printf '  [4/7] Build FLM_DLL + flm-dev-kit/FLM_Xclbin (Qwen3-VL-4B / Inkling BF16 ViT xclbins):\n'
  printf '        cmake -S %q -B %q -DCMAKE_BUILD_TYPE=Release -DXRT_VERSION=%q -DMLIR_AIE_VERSION=%q\n' \
    "${SRC_DIR}/flm-dev-kit" "${SRC_DIR}/build" "$XRT_VERSION" "$MLIR_AIE_VERSION"
  printf '        cmake --build %q --parallel\n' "${SRC_DIR}/build"
  printf '  [5/7] Hash locally rebuilt binary and .xclbin artifacts:\n'
  printf '        sha256sum %q %q/*.xclbin\n' "$DEFAULT_BINARY_PATH" "${SRC_DIR}/build"
  printf '  [6/7] Run Gate G3 (50-screenshot parity) and Gate B2 (zero-egress sandbox):\n'
  printf '        python3 -m parity.run_parity --golden parity/golden_q8_50.json\n'
  printf '        bash %q/setup/verify-egress.sh\n' "$REPO_ROOT"
  printf '  [7/7] Emit & validate Gate G6B provenance manifest:\n'
  printf '        bash %q/setup/flm-mit-rebuild.sh --emit-manifest %q --commit %q --binary %q --xrt-version %q --mlir-aie-version %q --click-agreement %q --tool-regressions %q --egress-zero\n' \
    "$REPO_ROOT" "$OUT_MANIFEST" "$commit_display" "$DEFAULT_BINARY_PATH" \
    "$XRT_VERSION" "$MLIR_AIE_VERSION" "${CLICK_AGREEMENT:-0.98}" "${TOOL_REGRESSIONS:-0}"
  printf '        python3 %q/common/flm_provenance.py --manifest %q --binary %q\n' \
    "$REPO_ROOT" "$OUT_MANIFEST" "$DEFAULT_BINARY_PATH"
  exit 0
fi

# --apply mode (explicit opt-in)
if [[ -z "$COMMIT_SHA" ]]; then
  printf 'error: --commit <40-hex-sha> is mandatory in --apply mode\n' >&2
  exit 2
fi

for tool in git cmake sha256sum python3; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'error: required build tool not found in PATH: %s\n' "$tool" >&2
    exit 1
  fi
done

print_v60_lock

# Enforce XRT version lock check on live system before building kernels.
if command -v xrt-smi >/dev/null 2>&1; then
  xrt_detected="$(xrt-smi --version 2>&1 || true)"
  if [[ "$xrt_detected" != *"$XRT_VERSION"* ]]; then
    printf 'error: V60 XRT version lock mismatch (expected %q, got: %s)\n' \
      "$XRT_VERSION" "$xrt_detected" >&2
    exit 1
  fi
else
  printf 'error: xrt-smi not found; cannot verify locked XRT version %q\n' "$XRT_VERSION" >&2
  exit 1
fi

if (( YES == 0 )); then
  if [[ ! -t 0 ]]; then
    printf 'flm-mit-rebuild.sh --apply needs an interactive terminal (or --yes)\n' >&2
    exit 1
  fi
  reply=""
  read -r -p "Clone and build ROCm/FastFlowLM@${COMMIT_SHA} into ${SRC_DIR}? [y/N] " reply || reply=""
  case "$reply" in
    y|Y|yes|YES) ;;
    *)
      printf 'skipped; no change made\n'
      exit 0
      ;;
  esac
fi

mkdir -p "$(dirname -- "$SRC_DIR")"
if [[ ! -d "${SRC_DIR}/.git" ]]; then
  git clone --no-checkout https://github.com/ROCm/FastFlowLM.git "$SRC_DIR"
fi
git -C "$SRC_DIR" fetch --depth 1 origin "$COMMIT_SHA"
git -C "$SRC_DIR" checkout --detach "$COMMIT_SHA"

if [[ ! -d "${SRC_DIR}/flm-dev-kit/FLM_Xclbin" || ! -d "${SRC_DIR}/flm-dev-kit/FLM_DLL" ]]; then
  printf 'error: flm-dev-kit/{FLM_Xclbin,FLM_DLL} missing at commit %s\n' "$COMMIT_SHA" >&2
  exit 1
fi

cmake -S "${SRC_DIR}/flm-dev-kit" -B "${SRC_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DXRT_VERSION="$XRT_VERSION" \
  -DMLIR_AIE_VERSION="$MLIR_AIE_VERSION"
cmake --build "${SRC_DIR}/build" --parallel

emit_and_validate_manifest "$OUT_MANIFEST" "$DEFAULT_BINARY_PATH"
