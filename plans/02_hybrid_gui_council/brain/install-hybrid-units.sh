#!/usr/bin/env bash
# Phase 0: render, validate, and optionally install hybrid systemd units.
# Dry-run by default; --apply writes unit files to --dest (default /etc/systemd/system).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HYBRID_PY="$REPO_ROOT/brain/hybrid_units.py"

MODE="dry-run"
DEST="/etc/systemd/system"
UNIT_SEL="all"
CONFIG_PATH=""
CTX_OVERRIDE=""
UBATCH_OVERRIDE=""
QUANT_OVERRIDE=""
CPU_MOE_OFFLOAD=0

usage() {
  cat <<'EOF'
Usage: bash brain/install-hybrid-units.sh [OPTIONS]

Render and validate Phase 0 hybrid systemd units via brain/hybrid_units.py.
Defaults to --dry-run (prints rendered units and writes nothing).

Options:
  --dry-run            Render and validate without writing files (default)
  --apply              Write validated unit files into --dest
  --dest DIR           Target directory for --apply (default: /etc/systemd/system)
  --unit NAME          Which unit(s): all | llama | flm | flm-embed (default: all)
  --config PATH        Optional path to hybrid_config.toml
  --quant NAME         Optional quant override for llama unit
  --ctx N              Optional --ctx-size override for llama unit
  --ubatch N           Optional -ub override for llama unit
  --cpu-moe-offload    Enable Playbook F3 -ot exps=CPU for llama unit
  -h, --help           Show this help message
EOF
}

while (($#)); do
  case "$1" in
    --dry-run) MODE="dry-run" ;;
    --apply) MODE="apply" ;;
    --dest)
      shift
      [[ $# -gt 0 ]] || { printf 'missing value for --dest\n' >&2; exit 2; }
      DEST="$1"
      ;;
    --unit)
      shift
      [[ $# -gt 0 ]] || { printf 'missing value for --unit\n' >&2; exit 2; }
      UNIT_SEL="$1"
      ;;
    --config)
      shift
      [[ $# -gt 0 ]] || { printf 'missing value for --config\n' >&2; exit 2; }
      CONFIG_PATH="$1"
      ;;
    --quant)
      shift
      [[ $# -gt 0 ]] || { printf 'missing value for --quant\n' >&2; exit 2; }
      QUANT_OVERRIDE="$1"
      ;;
    --ctx)
      shift
      [[ $# -gt 0 ]] || { printf 'missing value for --ctx\n' >&2; exit 2; }
      CTX_OVERRIDE="$1"
      ;;
    --ubatch)
      shift
      [[ $# -gt 0 ]] || { printf 'missing value for --ubatch\n' >&2; exit 2; }
      UBATCH_OVERRIDE="$1"
      ;;
    --cpu-moe-offload) CPU_MOE_OFFLOAD=1 ;;
    -h|--help) usage; exit 0 ;;
    *)
      printf 'unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

case "$UNIT_SEL" in
  all) UNITS=("llama" "flm" "flm-embed") ;;
  llama|flm|flm-embed) UNITS=("$UNIT_SEL") ;;
  *)
    printf 'invalid --unit value: %s (expected all|llama|flm|flm-embed)\n' "$UNIT_SEL" >&2
    exit 2
    ;;
esac

unit_filename() {
  case "$1" in
    llama) printf 'llama-server-hybrid.service' ;;
    flm) printf 'flm-serve.service' ;;
    flm-embed) printf 'flm-embed.service' ;;
  esac
}

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

for unit in "${UNITS[@]}"; do
  cmd=(python3 "$HYBRID_PY" --unit "$unit" --validate)
  if [[ -n "$CONFIG_PATH" ]]; then
    cmd+=(--config "$CONFIG_PATH")
  fi
  if [[ "$unit" == "llama" ]]; then
    [[ -n "$QUANT_OVERRIDE" ]] && cmd+=(--quant "$QUANT_OVERRIDE")
    [[ -n "$CTX_OVERRIDE" ]] && cmd+=(--ctx "$CTX_OVERRIDE")
    [[ -n "$UBATCH_OVERRIDE" ]] && cmd+=(--ubatch "$UBATCH_OVERRIDE")
    [[ "$CPU_MOE_OFFLOAD" -eq 1 ]] && cmd+=(--cpu-moe-offload)
  fi

  fname="$(unit_filename "$unit")"
  "${cmd[@]}" > "$TMP_DIR/$fname"
done

for unit in "${UNITS[@]}"; do
  fname="$(unit_filename "$unit")"
  target="$DEST/$fname"
  if [[ "$MODE" == "dry-run" ]]; then
    printf '=== dry-run: would install %s (validated OK) ===\n' "$target"
    cat "$TMP_DIR/$fname"
  else
    install -D -m 0644 "$TMP_DIR/$fname" "$target"
    printf 'Installed %s\n' "$target"
  fi
done

if [[ "$MODE" == "apply" ]]; then
  printf 'Units written to %s. Reload/enable units manually with systemctl.\n' "$DEST"
fi
