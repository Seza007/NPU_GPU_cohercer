#!/usr/bin/env bash
set -euo pipefail
mode="${1:---dry-run}"
if [[ "$mode" == "-h" || "$mode" == "--help" ]]; then
    printf 'Usage: %s [--dry-run|--apply]\n  --dry-run  print the rendered llama-server user unit (default)\n  --apply    install it to ~/.config/systemd/user/\n' "$0"
    exit 0
fi
dest="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/llama-server.service"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
python3 -m brain.render_unit > "$tmp"
if [[ "$mode" == "--dry-run" ]]; then
    cat "$tmp"
elif [[ "$mode" == "--apply" ]]; then
    install -D -m 0644 "$tmp" "$dest"
    printf 'Wrote %s (reload/start it yourself).\n' "$dest"
else
    printf 'Usage: %s [--dry-run|--apply]\n' "$0" >&2
    exit 2
fi
