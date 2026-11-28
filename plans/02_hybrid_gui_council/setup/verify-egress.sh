#!/usr/bin/env bash
# Phase 0 observed zero-egress firewall verifier for flm-serve.service / flm-embed.service.
# Verifies IPAddressDeny=any, IPAddressAllow=localhost, IPAccounting=yes,
# IPEgressBytes/IPOutgoingBytes == 0, and negative outbound connect() -> EPERM/EACCES.
#
# Safe by default: runs in --dry-run mode unless --check-unit <path> or --live is given.
set -euo pipefail

MODE="dry-run"
CHECK_UNIT_PATH=""
UNITS=("flm-serve.service" "flm-embed.service")
TEST_TARGET_IP="1.1.1.1"
TEST_TARGET_PORT="443"

usage() {
  cat <<'EOF'
Usage: bash setup/verify-egress.sh [OPTIONS]

Verifies zero-egress sandboxing for FLM systemd units.

Options:
  --check-unit PATH   Statically verify a systemd unit file or captured
                      `systemctl show` output without root or network
  --unit NAME         Unit name for live/dry-run check (repeatable;
                      default: flm-serve.service, flm-embed.service)
  --dry-run           Print exact live verification commands without executing (default)
  --live              Run live systemctl show + systemd-run negative connect() test
  -h, --help          Show this help message
EOF
}

custom_units=()
while (($#)); do
  case "$1" in
    --check-unit)
      MODE="check-unit"
      CHECK_UNIT_PATH="${2:-}"
      shift
      ;;
    --unit)
      custom_units+=("${2:-}")
      shift
      ;;
    --dry-run)
      MODE="dry-run"
      ;;
    --live|--apply)
      MODE="live"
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

if ((${#custom_units[@]})); then
  UNITS=("${custom_units[@]}")
fi

check_unit_content() {
  local source_path="$1"
  if [[ ! -f "$source_path" ]]; then
    printf 'FAIL egress_unit: file not found: %s\n' "$source_path"
    return 1
  fi

  python3 - "$source_path" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8", errors="replace")

props: dict[str, list[str]] = {}
for raw in text.splitlines():
    line = raw.strip()
    if not line or line.startswith(("#", ";", "[")):
        continue
    key, sep, val = line.partition("=")
    if not sep:
        continue
    props.setdefault(key.strip(), []).append(val.strip())

ok = True

def report(passed: bool, name: str, detail: str) -> None:
    global ok
    if not passed:
        ok = False
    print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}")

deny_vals = [v.lower() for v in props.get("IPAddressDeny", [])]
deny_ok = any("any" in v.split() or v == "any" for v in deny_vals)
report(deny_ok, "ip_address_deny", f"IPAddressDeny={props.get('IPAddressDeny', ['unset'])}")

allow_vals = [v.lower() for v in props.get("IPAddressAllow", [])]
allow_tokens = {tok for v in allow_vals for tok in v.split()}
allow_ok = bool(allow_tokens) and allow_tokens <= {"localhost", "127.0.0.1", "127.0.0.1/8", "::1", "::1/128"}
report(allow_ok, "ip_address_allow", f"IPAddressAllow={props.get('IPAddressAllow', ['unset'])}")

acct_vals = [v.lower() for v in props.get("IPAccounting", [])]
acct_ok = any(v in {"yes", "true", "1", "on"} for v in acct_vals)
report(acct_ok, "ip_accounting", f"IPAccounting={props.get('IPAccounting', ['unset'])}")

egress_key = None
for candidate in ("IPEgressBytes", "IPOutgoingBytes"):
    if candidate in props:
        egress_key = candidate
        break

if egress_key is not None:
    raw_egress = props[egress_key][-1]
    egress_ok = raw_egress == "0"
    report(egress_ok, "ip_egress_bytes", f"{egress_key}={raw_egress} (expected 0)")

print(f"EGRESS CHECK: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
}

if [[ "$MODE" == "check-unit" ]]; then
  if [[ -z "$CHECK_UNIT_PATH" ]]; then
    printf '--check-unit requires a file path\n' >&2
    exit 2
  fi
  check_unit_content "$CHECK_UNIT_PATH"
  exit $?
fi

neg_probe_py="import errno, socket, sys
try:
    socket.create_connection(('${TEST_TARGET_IP}', ${TEST_TARGET_PORT}), timeout=2)
except PermissionError as exc:
    print(f'PASS egress_probe: outbound connect blocked ({exc})')
    sys.exit(0)
except OSError as exc:
    if exc.errno in (errno.EPERM, errno.EACCES):
        print(f'PASS egress_probe: outbound connect blocked ({exc})')
        sys.exit(0)
    print(f'FAIL egress_probe: unexpected OSError (expected EPERM/EACCES): {exc}')
    sys.exit(1)
print('FAIL egress_probe: outbound connect unexpectedly succeeded')
sys.exit(1)"

if [[ "$MODE" == "dry-run" ]]; then
  printf 'dry-run: zero-egress verification plan (no root/network calls made)\n'
  for unit in "${UNITS[@]}"; do
    printf '  systemctl show %q -p IPAddressDeny -p IPAddressAllow -p IPAccounting -p IPEgressBytes -p IPIngressBytes\n' "$unit"
  done
  printf '  systemd-run --system --wait -p IPAddressDeny=any -p IPAddressAllow=localhost -- python3 -c <negative_connect_probe(%s:%s)>\n' "$TEST_TARGET_IP" "$TEST_TARGET_PORT"
  printf 'static unit check: bash %s --check-unit <unit-or-show-file>\n' "$0"
  printf 'live check:        sudo bash %s --live\n' "$0"
  exit 0
fi

# Live verification mode (--live)
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

overall=0
for unit in "${UNITS[@]}"; do
  printf '\n== Unit %s ==\n' "$unit"
  if systemctl show "$unit" \
      -p IPAddressDeny -p IPAddressAllow -p IPAccounting \
      -p IPEgressBytes -p IPIngressBytes > "$TMP_DIR/${unit}.show" 2>/dev/null; then
    if ! check_unit_content "$TMP_DIR/${unit}.show"; then
      overall=1
    fi
  else
    printf 'FAIL unit_show: systemctl show failed for %s\n' "$unit"
    overall=1
  fi
done

printf '\n== Negative outbound connect() probe ==\n'
if command -v systemd-run >/dev/null 2>&1; then
  if ! systemd-run --system --wait --quiet \
      -p IPAddressDeny=any -p IPAddressAllow=localhost \
      -- python3 -c "$neg_probe_py"; then
    overall=1
  fi
else
  printf 'FAIL egress_probe: systemd-run not found\n'
  overall=1
fi

printf '\nEGRESS VERIFY: %s\n' "$( (( overall == 0 )) && echo PASS || echo FAIL )"
exit "$overall"
