#!/usr/bin/env bash
# Phase 0 exit test. Read-only: it captures command output into a temp dir and
# parses it with setup/checks.py. It changes no system state.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

status=0
section() { printf '\n== %s ==\n' "$1"; }

section "Vulkan heap"
if command -v vulkaninfo >/dev/null 2>&1; then
  # Full vulkaninfo (not --summary) is required: memoryHeaps only appears there.
  vulkaninfo > "$TMP_DIR/vulkaninfo.txt" 2>/dev/null || true
  if ! python3 -m setup.checks vulkaninfo "$TMP_DIR/vulkaninfo.txt" \
      --min-gib "${VULKAN_MIN_GIB:-19}"; then
    status=1
  fi
else
  printf 'FAIL vulkan_heap: vulkaninfo not found (install vulkan-tools)\n'
  : > "$TMP_DIR/vulkaninfo.txt"
  status=1
fi

section "ttm kernel command line"
if ! cat /proc/cmdline > "$TMP_DIR/cmdline"; then
  printf 'FAIL cmdline: cannot read /proc/cmdline\n'
  status=1
  : > "$TMP_DIR/cmdline"
fi
if ! python3 -m setup.checks cmdline "$TMP_DIR/cmdline" \
    --vulkan-file "$TMP_DIR/vulkaninfo.txt" \
    --min-gib "${VULKAN_MIN_GIB:-19}"; then
  status=1
fi

section "zram and disk swap"
if swapon --show --bytes > "$TMP_DIR/swapon.txt" 2>/dev/null; then
  if ! python3 -m setup.checks swapon "$TMP_DIR/swapon.txt"; then
    status=1
  fi
else
  printf 'FAIL swap: cannot read swap state with swapon\n'
  status=1
fi

section "user slice cap"
uid="$(id -u)"
slice="user-${uid}.slice"
if systemctl show "$slice" -p MemoryMax -p MemoryHigh > "$TMP_DIR/slice.txt" 2>/dev/null; then
  if ! python3 -m setup.checks slice "$TMP_DIR/slice.txt"; then
    status=1
  fi
else
  printf 'FAIL slice_memory_max: systemctl show failed for %s\n' "$slice"
  status=1
fi

section "NPU / FLM"
if command -v flm >/dev/null 2>&1; then
  if flm validate; then
    printf 'PASS flm_validate: flm validate passed\n'
  else
    printf 'FAIL flm_validate: flm validate failed\n'
    status=1
  fi
else
  printf 'FAIL flm_validate: flm not found (install Lemonade / FastFlowLM)\n'
  status=1
fi

printf '\n'
if (( status == 0 )); then
  printf 'PHASE 0: PASS\n'
else
  printf 'PHASE 0: FAIL\n'
fi
exit "$status"
