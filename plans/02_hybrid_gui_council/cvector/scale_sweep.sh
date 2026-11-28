#!/usr/bin/env bash
# Dry-run by default. --execute starts a server with each vector scale, runs
# eval/run_eval.py using its --mode/--out CLI, then stops that server.
set -euo pipefail
PYTHON="${PYTHON:-python3}"
DRY_RUN=1
MODEL=BRAIN.gguf
VECTOR=cvec.gguf
SERVER=llama-server
EVAL=eval/run_eval.py
PORT=
CONTROL_VECTOR_FORMAT=auto
HELP_TEXT_FILE=
DENYLIST=
QUERIES=
SCALES=(0.25 0.5 0.75 1.0)
LAYER_START=
LAYER_END=
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(dirname -- "$SCRIPT_DIR")
OUT_DIR="$REPO_ROOT/eval/results"
while (($#)); do
  case "$1" in
    -h|--help)
      echo "Usage: $0 [--dry-run|--execute] [--model GGUF] [--vector GGUF] [--server BIN] [--eval PATH]"
      echo "          [--port N] [--control-vector-format auto|two-arg|colon] [--help-text FILE]"
      echo "          [--denylist FILE] [--queries FILE] [--scales a,b,c] [--layer-range START END]"
      echo "          [--out-dir DIR]"
      echo "Dry-run (default) prints the server and eval commands for each scale; --execute runs them."
      echo "Defaults: --scales 0.25,0.5,0.75,1.0"
      echo "          --port derived from the brain base_url in the config"
      echo "          --control-vector-format auto (read from --server --help)"
      echo "          --out-dir $OUT_DIR"
      exit 0 ;;
    --execute) DRY_RUN=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --model) (($# >= 2)) || { echo '--model needs a value' >&2; exit 2; }; MODEL=$2; shift 2 ;;
    --vector) (($# >= 2)) || { echo '--vector needs a value' >&2; exit 2; }; VECTOR=$2; shift 2 ;;
    --server) (($# >= 2)) || { echo '--server needs a value' >&2; exit 2; }; SERVER=$2; shift 2 ;;
    --eval) (($# >= 2)) || { echo '--eval needs a value' >&2; exit 2; }; EVAL=$2; shift 2 ;;
    --port) (($# >= 2)) || { echo '--port needs a value' >&2; exit 2; }; PORT=$2; shift 2 ;;
    --control-vector-format) (($# >= 2)) || { echo '--control-vector-format needs a value' >&2; exit 2; }; CONTROL_VECTOR_FORMAT=$2; shift 2 ;;
    --help-text) (($# >= 2)) || { echo '--help-text needs a file' >&2; exit 2; }; HELP_TEXT_FILE=$2; shift 2 ;;
    --denylist) (($# >= 2)) || { echo '--denylist needs a file' >&2; exit 2; }; DENYLIST=$2; shift 2 ;;
    --queries) (($# >= 2)) || { echo '--queries needs a file' >&2; exit 2; }; QUERIES=$2; shift 2 ;;
    --scales) (($# >= 2)) || { echo '--scales needs a value' >&2; exit 2; }; IFS=, read -r -a SCALES <<< "$2"; shift 2 ;;
    --out-dir) (($# >= 2)) || { echo '--out-dir needs a directory' >&2; exit 2; }; OUT_DIR=$2; shift 2 ;;
    --layer-range)
      (($# >= 3)) || { echo '--layer-range needs START and END' >&2; exit 2; }
      LAYER_START=$2; LAYER_END=$3; shift 3 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$CONTROL_VECTOR_FORMAT" =~ ^(auto|two-arg|colon)$ ]] || {
  echo '--control-vector-format must be auto, two-arg, or colon' >&2; exit 2;
}
CONFIG_BRAIN_URL=$("$PYTHON" - <<'PY'
from common.config import load
print(load()["brain"]["base_url"])
PY
)
if [[ -z "$PORT" ]]; then
  PORT=$("$PYTHON" - "$CONFIG_BRAIN_URL" <<'PY'
import sys
from urllib.parse import urlsplit
u = urlsplit(sys.argv[1])
print(u.port or (443 if u.scheme == "https" else 80))
PY
)
fi
[[ "$PORT" =~ ^[0-9]+$ ]] || { echo 'port must be an integer' >&2; exit 2; }
port_is_free() {
  "$PYTHON" - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind(("127.0.0.1", port))
except OSError:
    raise SystemExit(1)
finally:
    probe.close()
PY
}
if ((DRY_RUN == 0)) && ! port_is_free; then
  echo "port $PORT already in use; stop the brain service or pass --port" >&2
  exit 2
fi
BRAIN_URL=$("$PYTHON" - "$CONFIG_BRAIN_URL" "$PORT" <<'PY'
import sys
from urllib.parse import urlsplit, urlunsplit
u = urlsplit(sys.argv[1])
host = u.hostname or "127.0.0.1"
if ":" in host:
    host = f"[{host}]"
scheme = u.scheme or "http"
port = int(sys.argv[2])
default = 443 if scheme == "https" else 80
netloc = host if port == default else f"{host}:{port}"
print(urlunsplit((scheme, netloc, u.path, u.query, u.fragment)))
PY
)
if [[ -n "$LAYER_START" || -n "$LAYER_END" ]]; then
  [[ "$LAYER_START" =~ ^[0-9]+$ && "$LAYER_END" =~ ^[0-9]+$ ]] || {
    echo 'layer range must contain two nonnegative integers' >&2; exit 2;
  }
  (( LAYER_START <= LAYER_END )) || { echo 'layer range start must be <= end' >&2; exit 2; }
fi
for scale in "${SCALES[@]}"; do
  [[ "$scale" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "invalid scale: $scale" >&2; exit 2; }
done

print_cmd() { printf '%q ' "$@"; printf '\n'; }
detect_control_vector_format() {
  if [[ "$CONTROL_VECTOR_FORMAT" != auto ]]; then
    printf '%s\n' "$CONTROL_VECTOR_FORMAT"
    return
  fi
  local help_text
  if [[ -n "$HELP_TEXT_FILE" ]]; then
    help_text=$(<"$HELP_TEXT_FILE")
  elif command -v "$SERVER" >/dev/null 2>&1; then
    help_text=$("$SERVER" --help 2>&1 || true)
  elif ((DRY_RUN)); then
    # Keep dry-run useful on a machine without llama.cpp installed.
    printf 'two-arg\n'
    return
  else
    echo "cannot inspect $SERVER --help; set --control-vector-format" >&2
    return 2
  fi
  if grep -Eiq -- '--control-vector-scaled.*([[:alnum:]_.-]+:SCALE|FILE:SCALE|FNAME:SCALE)' <<<"$help_text"; then
    printf 'colon\n'
  elif grep -Eiq -- '--control-vector-scaled.*(FILE|FNAME|PATH)[[:space:]]+\[?SCALE\]?' <<<"$help_text"; then
    printf 'two-arg\n'
  else
    echo 'could not infer --control-vector-scaled syntax; set --control-vector-format to two-arg or colon' >&2
    return 2
  fi
}
wait_ready() {
  "$PYTHON" - "$PORT" "$server_pid" "$log" <<'PY'
import http.client
import os
import sys
import time

port = int(sys.argv[1])
pid = int(sys.argv[2])
log = sys.argv[3]


def server_exited() -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    try:
        handle = open(f"/proc/{pid}/stat", encoding="utf-8")
    except FileNotFoundError:
        return os.path.isdir("/proc")
    except OSError:
        return True
    try:
        with handle:
            state = handle.read().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state in {"Z", "X"}


def fail(reason: str) -> SystemExit:
    return SystemExit(f"llama-server (pid {pid}) {reason}; its log: {log}")


deadline = time.monotonic() + 120
while time.monotonic() < deadline:
    if server_exited():
        raise fail("exited before becoming healthy")
    try:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request("GET", "/health")
        response = connection.getresponse()
        response.read()
        connection.close()
        if response.status == 200:
            time.sleep(0.2)
            if server_exited():
                raise fail("exited while becoming healthy")
            raise SystemExit(0)
    except OSError:
        pass
    time.sleep(1)
raise SystemExit("llama-server did not become healthy within 120 seconds")
PY
}

FORMAT=$(detect_control_vector_format)
for scale in "${SCALES[@]}"; do
  if [[ "$FORMAT" == colon ]]; then
    server_args=("$SERVER" -m "$MODEL" --control-vector-scaled "${VECTOR}:${scale}")
  else
    server_args=("$SERVER" -m "$MODEL" --control-vector-scaled "$VECTOR" "$scale")
  fi
  if [[ -n "$LAYER_START" ]]; then
    server_args+=(--control-vector-layer-range "$LAYER_START" "$LAYER_END")
  fi
  server_args+=(--port "$PORT")
  report="$OUT_DIR/cvector-scale-${scale}.json"
  eval_args=("$PYTHON" "$EVAL" --mode real --brain-url "$BRAIN_URL" --out "$report")
  [[ -z "$DENYLIST" ]] || eval_args+=(--denylist "$DENYLIST")
  [[ -z "$QUERIES" ]] || eval_args+=(--queries "$QUERIES")
  if ((DRY_RUN)); then
    print_cmd "${server_args[@]}"
    print_cmd "${eval_args[@]}"
  else
    log="$(mktemp "${TMPDIR:-/tmp}/cvector-server.XXXXXX.log")"
    "${server_args[@]}" >"$log" 2>&1 &
    server_pid=$!
    cleanup() {
      kill "$server_pid" 2>/dev/null || true
      wait "$server_pid" 2>/dev/null || true
      rm -f -- "$log"
    }
    trap cleanup EXIT INT TERM
    if ! wait_ready; then
      cat "$log" >&2
      exit 1
    fi
    "${eval_args[@]}"
    cleanup
    trap - EXIT INT TERM
  fi
done
