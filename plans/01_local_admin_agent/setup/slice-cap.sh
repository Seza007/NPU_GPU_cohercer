#!/usr/bin/env bash
# Phase 0: cap the desktop user slice at 4.5 GiB high / 5 GiB hard.
# Dry-run by default; --apply uses systemctl set-property (root or sudo).
set -euo pipefail

MODE=dry-run

usage() {
  cat <<'EOF'
Usage: bash setup/slice-cap.sh [--apply]

Dry-run prints the set-property command. --apply runs it (as root, or via sudo
when not root) and then shows the resulting MemoryHigh/MemoryMax values.

The UID is resolved with id -u; override it with ADMIN_AGENT_UID=N.
EOF
}

while (($#)); do
  case "$1" in
    --apply) MODE=apply ;;
    --dry-run) MODE=dry-run ;;
    -h|--help) usage; exit 0 ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

uid="${ADMIN_AGENT_UID:-$(id -u)}"
if [[ ! "$uid" =~ ^[0-9]+$ ]]; then
  printf 'invalid UID: %s\n' "$uid" >&2
  exit 1
fi

slice="user-${uid}.slice"
cmd=(systemctl set-property "$slice" "MemoryHigh=4.5G" "MemoryMax=5G")

if [[ "$MODE" == dry-run ]]; then
  printf 'dry-run: would run\n  '
  printf '%q ' "${cmd[@]}"
  printf '\n'
  printf 'apply with: sudo bash %s --apply\n' "$0"
  exit 0
fi

if [[ ! -t 0 ]]; then
  printf 'apply needs an interactive terminal to confirm the change\n' >&2
  exit 1
fi
reply=""
read -r -p "Apply this user slice cap? [y/N] " reply || reply=""
case "$reply" in
  y|Y|yes|YES) ;;
  *) printf 'skipped; no change made\n'; exit 0 ;;
esac

if [[ "${EUID}" -eq 0 ]]; then
  "${cmd[@]}"
else
  sudo "${cmd[@]}"
fi

systemctl show "$slice" -p MemoryHigh -p MemoryMax
