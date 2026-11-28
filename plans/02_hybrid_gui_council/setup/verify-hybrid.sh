#!/usr/bin/env bash
# Phase 0 Gate G0 read-only hybrid verification script.
# Invokes python3 setup/checks.py subcommands (vulkaninfo-gpu, gtt, disk, inference-slice)
# plus checks /dev/accel/accel0, llama-server, and flm presence.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

DRY_RUN=0
VULKANINFO_FILE=""
DRM_ROOT="/sys/class/drm"
MIN_GTT_GIB="${MIN_GTT_GIB:-18.0}"
DISK_PATH="/"
DISK_MODE="${DISK_MODE:-sequential}"
DISK_FREE_BYTES=""
SLICE_FILE=""
ACCEL_DEV="/dev/accel/accel0"
LLAMA_SERVER_BIN=""
FLM_BIN=""

usage() {
  cat <<'EOF'
Usage: bash setup/verify-hybrid.sh [OPTIONS]

Read-only Phase 0 Gate G0 check for the hybrid NPU-GPU setup.

Options:
  --dry-run                  Gracefully WARN instead of FAIL when optional hardware
                             devices/tools are absent; uses repo slice unit if live
                             agent-inference.slice is not installed
  --vulkaninfo FILE          Use captured vulkaninfo output file
  --drm-root DIR             Override sysfs DRM root (default: /sys/class/drm)
  --min-gtt-gib GIB          Minimum GTT total in GiB (default: 18.0)
  --disk-path PATH           Filesystem path for disk check (default: /)
  --disk-mode MODE           sequential | concurrent (default: sequential)
  --disk-free-bytes BYTES    Override free bytes for fixture testing
  --slice-file FILE          Use captured slice unit / systemctl show file
  --accel-dev PATH           Override NPU accel device path (default: /dev/accel/accel0)
  --llama-server-bin PATH    Override llama-server binary path
  --flm-bin PATH             Override flm binary path
  -h, --help                 Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --vulkaninfo) VULKANINFO_FILE="${2:-}"; shift ;;
    --drm-root) DRM_ROOT="${2:-}"; shift ;;
    --min-gtt-gib) MIN_GTT_GIB="${2:-}"; shift ;;
    --disk-path) DISK_PATH="${2:-}"; shift ;;
    --disk-mode) DISK_MODE="${2:-}"; shift ;;
    --disk-free-bytes) DISK_FREE_BYTES="${2:-}"; shift ;;
    --slice-file) SLICE_FILE="${2:-}"; shift ;;
    --accel-dev) ACCEL_DEV="${2:-}"; shift ;;
    --llama-server-bin) LLAMA_SERVER_BIN="${2:-}"; shift ;;
    --flm-bin) FLM_BIN="${2:-}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

status=0
warns=0
section() { printf '\n== %s ==\n' "$1"; }
pass() { printf 'PASS %s: %s\n' "$1" "$2"; }
warn() { printf 'WARN %s: %s\n' "$1" "$2"; warns=$((warns + 1)); }
fail() { printf 'FAIL %s: %s\n' "$1" "$2"; status=1; }

section "Vulkan GPU0 (llvmpipe rejected)"
if [[ -n "$VULKANINFO_FILE" ]]; then
  if ! python3 "$ROOT_DIR/setup/checks.py" vulkaninfo-gpu "$VULKANINFO_FILE"; then
    status=1
  fi
elif command -v vulkaninfo >/dev/null 2>&1; then
  vulkaninfo > "$TMP_DIR/vulkaninfo.txt" 2>/dev/null || true
  if ! python3 "$ROOT_DIR/setup/checks.py" vulkaninfo-gpu "$TMP_DIR/vulkaninfo.txt"; then
    status=1
  fi
else
  if (( DRY_RUN )); then
    warn vulkan_gpu0 "vulkaninfo not installed (skipped in --dry-run)"
  else
    fail vulkan_gpu0 "vulkaninfo not found (install vulkan-tools)"
  fi
fi

section "Sysfs GTT capacity"
gtt_cmd=(python3 "$ROOT_DIR/setup/checks.py" gtt --drm-root "$DRM_ROOT" --min-total-gib "$MIN_GTT_GIB")
if [[ ! -d "$DRM_ROOT" ]] && (( DRY_RUN )); then
  warn sysfs_gtt "drm root $DRM_ROOT absent (skipped in --dry-run)"
else
  if ! "${gtt_cmd[@]}"; then
    if (( DRY_RUN )) && [[ "$DRM_ROOT" == "/sys/class/drm" ]]; then
      warn sysfs_gtt "sysfs GTT below ${MIN_GTT_GIB} GiB (pending kernel cmdline in --dry-run)"
    else
      status=1
    fi
  fi
fi

section "Disk free capacity ($DISK_MODE)"
disk_cmd=(python3 "$ROOT_DIR/setup/checks.py" disk --path "$DISK_PATH" --mode "$DISK_MODE")
if [[ -n "$DISK_FREE_BYTES" ]]; then
  disk_cmd+=(--free-bytes "$DISK_FREE_BYTES")
fi
if ! "${disk_cmd[@]}"; then
  if (( DRY_RUN )) && [[ -z "$DISK_FREE_BYTES" ]]; then
    warn disk_free "disk free below threshold (reported as WARN in --dry-run)"
  else
    status=1
  fi
fi

section "Inference slice (agent-inference.slice)"
if [[ -n "$SLICE_FILE" ]]; then
  if ! python3 "$ROOT_DIR/setup/checks.py" inference-slice "$SLICE_FILE"; then
    status=1
  fi
elif command -v systemctl >/dev/null 2>&1 && systemctl cat agent-inference.slice >/dev/null 2>&1; then
  systemctl show agent-inference.slice -p MemoryAccounting -p MemoryHigh -p MemoryMax > "$TMP_DIR/inference_slice.txt" 2>/dev/null || true
  if ! python3 "$ROOT_DIR/setup/checks.py" inference-slice "$TMP_DIR/inference_slice.txt"; then
    status=1
  fi
elif (( DRY_RUN )) && [[ -f "$SCRIPT_DIR/agent-inference.slice" ]]; then
  if ! python3 "$ROOT_DIR/setup/checks.py" inference-slice "$SCRIPT_DIR/agent-inference.slice"; then
    status=1
  fi
else
  if (( DRY_RUN )); then
    warn inference_slice "agent-inference.slice not installed yet"
  else
    fail inference_slice "agent-inference.slice not loaded (run setup/install-hybrid-slices.sh --apply)"
  fi
fi

section "NPU & runtime tools"
if [[ -e "$ACCEL_DEV" || -e "/dev/accel0" ]]; then
  pass dev_accel "present ($ACCEL_DEV)"
else
  if (( DRY_RUN )); then
    warn dev_accel "$ACCEL_DEV not present (skipped in --dry-run)"
  else
    fail dev_accel "$ACCEL_DEV not found (check amdxdna driver / BIOS IOMMU)"
  fi
fi

resolved_llama=""
if [[ -n "$LLAMA_SERVER_BIN" ]]; then
  if [[ -x "$LLAMA_SERVER_BIN" ]]; then
    resolved_llama="$LLAMA_SERVER_BIN"
  fi
elif command -v llama-server >/dev/null 2>&1; then
  resolved_llama="$(command -v llama-server)"
elif [[ -x "${HOME}/llama.cpp/build/bin/llama-server" ]]; then
  resolved_llama="${HOME}/llama.cpp/build/bin/llama-server"
fi

if [[ -n "$resolved_llama" ]]; then
  pass llama_server "found ($resolved_llama)"
else
  warn llama_server "llama-server not found (expected after Phase 1 mainline build)"
fi

resolved_flm=""
if [[ -n "$FLM_BIN" ]]; then
  if [[ -x "$FLM_BIN" ]]; then
    resolved_flm="$FLM_BIN"
  fi
elif command -v flm >/dev/null 2>&1; then
  resolved_flm="$(command -v flm)"
fi

if [[ -n "$resolved_flm" ]]; then
  pass flm_bin "found ($resolved_flm)"
  if (( ! DRY_RUN )); then
    if "$resolved_flm" validate >/dev/null 2>&1; then
      pass flm_validate "flm validate passed"
    else
      warn flm_validate "flm validate returned non-zero"
    fi
  fi
else
  if (( DRY_RUN )); then
    warn flm_bin "flm not found (skipped in --dry-run)"
  else
    fail flm_bin "flm not found"
  fi
fi

printf '\n'
if (( status == 0 )); then
  printf 'PHASE 0 HYBRID: PASS (warnings=%d)\n' "$warns"
else
  printf 'PHASE 0 HYBRID: FAIL (warnings=%d)\n' "$warns"
fi
exit "$status"
