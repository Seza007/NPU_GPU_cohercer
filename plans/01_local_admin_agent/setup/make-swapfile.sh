#!/usr/bin/env bash
# Phase 0: create and enable an 8 GiB disk swapfile at priority 10.
# Dry-run by default; --apply requires root and confirms every change.
set -euo pipefail

SIZE_GIB=8
SIZE_BYTES=$((SIZE_GIB * 1024 * 1024 * 1024))
SWAPFILE=/swapfile
PRIORITY=10
MODE=dry-run

usage() {
  cat <<'EOF'
Usage: sudo bash setup/make-swapfile.sh [--apply]

Creates and enables an 8 GiB /swapfile at priority 10 and adds one canonical
/etc/fstab entry. Without --apply it only prints the commands. Existing files
are never overwritten; a smaller file is an error.
EOF
}

while (($#)); do
  case "$1" in
    --apply) MODE=apply ;;
    --dry-run) MODE=dry-run ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ "$MODE" == apply && "${EUID}" -ne 0 ]]; then
  printf 'apply requires root; run: sudo bash %s --apply\n' "$0" >&2
  exit 1
fi
if [[ "$MODE" == apply && ! -t 0 ]]; then
  printf 'apply needs an interactive terminal to confirm every step\n' >&2
  exit 1
fi

confirm() {
  local reply=""
  read -r -p "    run this step? [y/N] " reply || reply=""
  case "$reply" in
    y|Y|yes|YES) ;;
    *) printf '    stopped; no later steps were run\n' >&2; exit 1 ;;
  esac
}

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$MODE" == apply ]]; then
    confirm
    "$@"
  fi
}

update_fstab() {
  local line="$1" exact_count other_count backup tmp
  exact_count="$(awk -v line="$line" '$0 == line {n++} END {print n+0}' /etc/fstab)"
  other_count="$(awk -v file="$SWAPFILE" '$1 == file && $3 == "swap" {n++} END {print n+0}' /etc/fstab)"
  if [[ "$exact_count" == 1 && "$other_count" == 1 ]]; then
    printf 'fstab: exactly one matching entry is already present\n'
    return 0
  fi
  printf '+ back up /etc/fstab and deduplicate %s swap entries\n' "$SWAPFILE"
  [[ "$MODE" == apply ]] || return 0
  confirm
  backup="/etc/fstab.admin-agent.bak.$(date +%Y%m%d%H%M%S)"
  [[ ! -e "$backup" ]] || backup+=".$$"
  cp -a -- /etc/fstab "$backup"
  tmp="$(mktemp /etc/.fstab.admin-agent.XXXXXX)"
  if ! awk -v file="$SWAPFILE" -v line="$line" \
      '$1 == file && $3 == "swap" {if (!seen++) print line; next} {print} END {if (!seen) print line}' \
      /etc/fstab > "$tmp"; then
    rm -f -- "$tmp"
    return 1
  fi
  chmod --reference=/etc/fstab "$tmp"
  mv -f -- "$tmp" /etc/fstab
  printf 'fstab backup: %s\n' "$backup"
}

# Current state (read-only in both modes).
active_prio=""
if command -v swapon >/dev/null 2>&1; then
  active_prio="$(swapon --show=NAME,PRIO --noheadings 2>/dev/null \
    | awk -v file="$SWAPFILE" '$1 == file {print $2; exit}')" || active_prio=""
fi

file_size=0
has_signature=false
if [[ -e "$SWAPFILE" ]]; then
  file_size="$(stat -c %s -- "$SWAPFILE")" || file_size=0
  if (( file_size < SIZE_BYTES )); then
    printf 'refusing: %s is %s bytes, expected at least %s; remove it manually if stale\n' \
      "$SWAPFILE" "$file_size" "$SIZE_BYTES" >&2
    exit 1
  fi
  if swaplabel "$SWAPFILE" >/dev/null 2>&1; then has_signature=true; fi
fi

parent="$(dirname -- "$SWAPFILE")"
fstype="$(stat -f -c %T -- "$parent")"
strategy_args=("$fstype")
if command -v btrfs >/dev/null 2>&1 && btrfs filesystem mkswapfile --help >/dev/null 2>&1; then
  strategy_args+=(--btrfs-mkswapfile)
fi
command -v chattr >/dev/null 2>&1 && strategy_args+=(--chattr)
strategy="$(python3 -m setup.swapfile "${strategy_args[@]}")"

created=false
if [[ ! -e "$SWAPFILE" ]]; then
  case "$strategy" in
    btrfs-mkswapfile)
      # btrfs-progs creates the required NOCOW, fully allocated swapfile.
      run btrfs filesystem mkswapfile --size "${SIZE_GIB}G" "$SWAPFILE"
      has_signature=true
      ;;
    btrfs-nocow-fallocate)
      # NOCOW must be set on an empty file before allocating its extents.
      run touch "$SWAPFILE"
      run chattr +C "$SWAPFILE"
      run fallocate -l "${SIZE_GIB}G" "$SWAPFILE"
      ;;
    fallocate) run fallocate -l "${SIZE_GIB}G" "$SWAPFILE" ;;
  esac
  created=true
elif [[ "$fstype" == btrfs && "$has_signature" != true ]]; then
  printf 'refusing: existing btrfs file has no swap signature; recreate it with btrfs filesystem mkswapfile after manual review\n' >&2
  exit 1
elif [[ "$fstype" == btrfs ]]; then
  printf '+ btrfs inspect-internal map-swapfile %q (verify existing file suitability)\n' "$SWAPFILE"
  if [[ "$MODE" == apply ]]; then
    if ! command -v btrfs >/dev/null 2>&1 || ! btrfs inspect-internal map-swapfile "$SWAPFILE" >/dev/null; then
      printf 'refusing: existing btrfs file is not verifiably suitable as a swapfile\n' >&2
      exit 1
    fi
  fi
fi

if [[ "$created" == true || -e "$SWAPFILE" ]]; then run chmod 600 "$SWAPFILE"; fi
if [[ "$has_signature" != true ]]; then run mkswap "$SWAPFILE"; fi

if [[ -z "$active_prio" ]]; then
  run swapon --priority "$PRIORITY" "$SWAPFILE"
elif [[ "$active_prio" != "$PRIORITY" ]]; then
  run swapoff "$SWAPFILE"
  run swapon --priority "$PRIORITY" "$SWAPFILE"
else
  printf '%s is already active at priority %s\n' "$SWAPFILE" "$active_prio"
fi

fstab_line="$SWAPFILE none swap defaults,prio=$PRIORITY 0 0"
update_fstab "$fstab_line"
run systemctl daemon-reload

printf '\n'
if [[ "$MODE" == apply ]]; then
  printf 'applied. Current swap:\n'
  swapon --show
else
  printf 'dry run: nothing changed. Re-run with: sudo bash %s --apply\n' "$0"
fi
