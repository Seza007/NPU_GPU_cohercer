#!/usr/bin/env bash
# Phase 0 hybrid slice installer: installs /etc/systemd/system/agent-inference.slice
# and reloads systemd. Dry-run by default; requires --apply to mutate system state.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SLICE_SRC="${SCRIPT_DIR}/agent-inference.slice"
SLICE_DST="/etc/systemd/system/agent-inference.slice"
MODE="dry-run"
YES=0

usage() {
  cat <<'EOF'
Usage: bash setup/install-hybrid-slices.sh [--apply] [--yes] [--dry-run]

Dry-run by default: prints exact install commands for
/etc/systemd/system/agent-inference.slice and systemctl daemon-reload without
changing system state.

Options:
  --dry-run   Print commands and exit 0 without making changes (default)
  --apply     Install unit and reload systemd (prompts unless --yes is given)
  --yes       Skip interactive confirmation prompt when --apply is passed
  -h, --help  Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --apply) MODE="apply" ;;
    --dry-run) MODE="dry-run" ;;
    --yes) YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

if [[ ! -f "$SLICE_SRC" ]]; then
  printf 'missing slice unit source: %s\n' "$SLICE_SRC" >&2
  exit 1
fi

SUDO=()
if [[ "${EUID}" -ne 0 ]]; then
  SUDO=(sudo)
fi

install_cmd=(install -D -m 0644 "$SLICE_SRC" "$SLICE_DST")
reload_cmd=(systemctl daemon-reload)
show_cmd=(systemctl show agent-inference.slice -p MemoryAccounting -p MemoryHigh -p MemoryMax)

if [[ "$MODE" == "dry-run" ]]; then
  printf 'dry-run: would run:\n'
  printf '  %s' "${SUDO:+sudo }"
  printf '%q ' "${install_cmd[@]}"
  printf '\n'
  printf '  %s' "${SUDO:+sudo }"
  printf '%q ' "${reload_cmd[@]}"
  printf '\n'
  printf '  '
  printf '%q ' "${show_cmd[@]}"
  printf '\n'
  printf 'apply with: bash %s --apply\n' "$0"
  exit 0
fi

if [[ "${EUID}" -ne 0 ]] && ! command -v sudo >/dev/null 2>&1; then
  printf 'sudo not found; run as root with --apply\n' >&2
  exit 1
fi

if (( YES == 0 )); then
  if [[ ! -t 0 ]]; then
    printf 'install-hybrid-slices.sh --apply needs an interactive terminal (or --yes)\n' >&2
    exit 1
  fi
  reply=""
  read -r -p "Install $SLICE_DST and reload systemd? [y/N] " reply || reply=""
  case "$reply" in
    y|Y|yes|YES) ;;
    *)
      printf 'skipped; no change made\n'
      exit 0
      ;;
  esac
fi

if ((${#SUDO[@]})); then
  "${SUDO[@]}" "${install_cmd[@]}"
  "${SUDO[@]}" "${reload_cmd[@]}"
else
  "${install_cmd[@]}"
  "${reload_cmd[@]}"
fi

"${show_cmd[@]}" || true
