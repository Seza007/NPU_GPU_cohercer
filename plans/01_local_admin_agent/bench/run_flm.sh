#!/usr/bin/env bash
# run_flm.sh - run `flm run <model> <prompt-file>` and record the rates FLM prints.
#
#   bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/long_prompt.txt \
#       --test prefill-8k-npu --row prefill-npu --model-name Qwen3.5-4B
#
# FLM prints prefill/decode tok/s in verbose mode; bench/parse.py understands the
# common shapes of that output (labelled tok/s lines, llama.cpp-style perf lines,
# and TTFT + token counts). Output is teed to a temp log, then written to
# bench/results/<test>-<timestamp>.json together with the peak temperature and the
# power-cap label. It changes no system state.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd -- "$PROJECT_ROOT"
PYTHON="${PYTHON:-python3}"

model=""
prompt_file=""
prompt_tokens=""
test_name="flm"
row=""
model_name=""
engine="npu"
power_cap="uncapped"
out_dir="bench/results"
sample="1"
interval="1"
dry_run="0"
extra=()

die() {
  printf 'error: %s\n' "$*" >&2
  exit 2
}

usage() {
  cat <<'EOF'
Usage: bash bench/run_flm.sh --model MODEL --prompt-file FILE [options] [-- flm args]

      --model ID         FLM model id, e.g. qwen3.5:4b or lfm2.5:1.2b (required)
      --prompt-file F    long prompt file (required)
      --prompt-tokens N  prompt token count; default: estimated from the file
  -t, --test NAME        result file prefix (default: flm)
      --row ID           plan benchmark-log row: baseline-npu, prefill-npu or mod
      --model-name N     label stored in the result (default: the model id)
      --engine NAME      engine label (default: npu)
      --power-cap W      power cap used for this run: an integer or "uncapped"
                         (default: uncapped; this script never sets it)
  -o, --out-dir DIR      result directory (default: bench/results)
      --dry-run          print commands without running FLM or sensors
      --no-sensors       skip temperature sampling
      --interval SEC     temperature sample interval (default: 1)
  -h, --help             this text

Everything after `--` is forwarded to `flm run` (e.g. -- --verbose).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || die "missing value for $1"
      model="$2"; shift 2 ;;
    --prompt-file)
      [[ $# -ge 2 ]] || die "missing value for $1"
      prompt_file="$2"; shift 2 ;;
    --prompt-tokens)
      [[ $# -ge 2 ]] || die "missing value for $1"
      prompt_tokens="$2"; shift 2 ;;
    -t|--test)
      [[ $# -ge 2 ]] || die "missing value for $1"
      test_name="$2"; shift 2 ;;
    --row)
      [[ $# -ge 2 ]] || die "missing value for $1"
      row="$2"; shift 2 ;;
    --model-name)
      [[ $# -ge 2 ]] || die "missing value for $1"
      model_name="$2"; shift 2 ;;
    --engine)
      [[ $# -ge 2 ]] || die "missing value for $1"
      engine="$2"; shift 2 ;;
    --power-cap)
      [[ $# -ge 2 ]] || die "missing value for $1"
      power_cap="$2"; shift 2 ;;
    -o|--out-dir)
      [[ $# -ge 2 ]] || die "missing value for $1"
      out_dir="$2"; shift 2 ;;
    --no-sensors)
      sample="0"; shift ;;
    --dry-run)
      dry_run="1"; shift ;;
    --interval)
      [[ $# -ge 2 ]] || die "missing value for $1"
      interval="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift
      if [[ $# -gt 0 ]]; then
        extra+=("$@")
      fi
      break ;;
    *)
      die "unknown option: $1 (see --help; forward flm flags after --)" ;;
  esac
done

[[ -n "$model" ]] || die "--model is required"
[[ -n "$prompt_file" ]] || die "--prompt-file is required"
[[ -f "$prompt_file" ]] || die "prompt file not found: $prompt_file"
[[ "$interval" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--interval must be a number"
if [[ -n "$prompt_tokens" && ! "$prompt_tokens" =~ ^[0-9]+$ ]]; then
  die "--prompt-tokens must be a positive integer"
fi
[[ -n "$model_name" ]] || model_name="$model"
if [[ -z "$prompt_tokens" ]]; then
  prompt_tokens="$("$PYTHON" -m bench.parse estimate-tokens "$prompt_file")"
fi

flm_args=(run "$model" "$prompt_file")
if [[ ${#extra[@]} -gt 0 ]]; then flm_args+=("${extra[@]}"); fi
if [[ "$dry_run" == "1" ]]; then
  printf 'dry-run; results: %s/<test>-<timestamp>.json\n' "$out_dir"
  printf 'would run: flm'; printf ' %q' "${flm_args[@]}"; printf '\n'
  if [[ "$sample" == "1" ]]; then
    printf 'would sample: %q -m bench.parse sample-sensors --interval %q\n' "$PYTHON" "$interval"
  fi
  printf 'prompt tokens: %s\n' "$prompt_tokens"
  exit 0
fi

command -v flm >/dev/null 2>&1 || die "flm not found in PATH"
if [[ "$sample" == "1" ]]; then
  command -v sensors >/dev/null 2>&1 || die "sensors not found; install lm_sensors or pass --no-sensors"
fi

mkdir -p -- "$out_dir"
ts="$(date -u +%Y%m%d-%H%M%S)"
out="$out_dir/${test_name}-${ts}.json"
raw_log="$(mktemp)"
raw_temps="$(mktemp)"
sampler_pid=""

sample_now() {
  if [[ "$sample" == "1" ]]; then
    "$PYTHON" -m bench.parse sample-sensors --count 1 >>"$raw_temps"
  fi
}

stop_sampler() {
  if [[ -n "$sampler_pid" ]]; then
    sample_now || true
    if kill -0 "$sampler_pid" 2>/dev/null; then
      kill "$sampler_pid" 2>/dev/null || true
      wait "$sampler_pid" 2>/dev/null || true
    fi
    sampler_pid=""
  fi
}

cleanup() {
  stop_sampler
  rm -f -- "$raw_log" "$raw_temps"
}
trap cleanup EXIT

printf 'power-cap label: %s (apply the cap yourself; this script does not)\n' "$power_cap" >&2

if [[ "$sample" == "1" ]]; then
  sample_now
  "$PYTHON" -m bench.parse sample-sensors --interval "$interval" >>"$raw_temps" &
  sampler_pid=$!
fi

cmd="flm ${flm_args[*]}"
printf 'running: %s\n' "$cmd" >&2
printf 'prompt: %s (~%s tokens estimated)\n' "$prompt_file" "$prompt_tokens" >&2
set +e
flm "${flm_args[@]}" 2>&1 | tee -- "$raw_log"
flm_status="${PIPESTATUS[0]}"
set -e
if [[ "$flm_status" -ne 0 ]]; then
  printf 'warning: flm exited %d; parsing whatever it printed\n' "$flm_status" >&2
fi
if [[ ! -s "$raw_log" ]]; then
  die "flm produced no output; nothing to parse"
fi

stop_sampler

write_args=(write-result
  --kind flm
  --log-path "$raw_log"
  --test "$test_name"
  --model "$model_name"
  --engine "$engine"
  --power-cap "$power_cap"
  --prompt-tokens "$prompt_tokens"
  --command "$cmd"
  --out "$out")
if [[ -n "$row" ]]; then
  write_args+=(--row "$row")
fi
if [[ "$sample" == "1" ]]; then
  write_args+=(--temps-path "$raw_temps")
fi

"$PYTHON" -m bench.parse "${write_args[@]}"
