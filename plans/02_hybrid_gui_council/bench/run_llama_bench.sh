#!/usr/bin/env bash
# run_llama_bench.sh - wrap llama-bench (Vulkan) and record peak temperature.
#
#   bash bench/run_llama_bench.sh -m models/qwen3.5-4b.gguf --ngl 99 \
#       --test prefill-8k-vulkan --row prefill-vulkan --model-name Qwen3.5-4B
#
# Writes bench/results/<test>-<timestamp>.json containing the llama-bench JSON, the
# peak temperature sampled with `sensors -j` once per second, and the power-cap
# label. It changes no system state: apply any power cap yourself beforehand.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd -- "$PROJECT_ROOT"
PYTHON="${PYTHON:-python3}"

model=""
ngl=""
prompt_tokens="8192"
gen_tokens="128"
test_name="llama-bench"
row=""
model_name=""
engine="vulkan"
power_cap="uncapped"
out_dir="bench/results"
sample="1"
interval="1"
dry_run="0"
verify_backend="0"
extra=()

die() {
  printf 'error: %s\n' "$*" >&2
  exit 2
}

usage() {
  cat <<'EOF'
Usage: bash bench/run_llama_bench.sh -m MODEL [options] [-- llama-bench args]

  -m, --model PATH          GGUF model file (required)
      --ngl N               layers to offload (-ngl N); omit for CPU-only
  -p, --prompt N            prompt tokens for llama-bench (-p, default 8192; 0 = decode only)
  -n, --gen N               generated tokens for llama-bench (-n, default 128)
  -t, --test NAME           result file prefix (default: llama-bench)
      --row ID              plan benchmark-log row: baseline-vulkan, prefill-vulkan,
                            capped-vulkan or brain
      --model-name N        label stored in the result (default: the GGUF file name)
      --engine NAME         engine backend: vulkan, rocm, or cpu (default: vulkan)
      --power-cap W         power cap used for this run: an integer or "uncapped"
                            (default: uncapped; this script never sets it)
  -o, --out-dir DIR         result directory (default: bench/results)
      --dry-run             print commands without running benchmarks or sensors
      --verify-backend      require backend proof in stderr or JSON
      --require-backend-proof
                            alias for --verify-backend
      --no-sensors          skip temperature sampling
      --interval SEC        temperature sample interval (default: 1)
  -h, --help                this text

Everything after `--` is forwarded to llama-bench.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--model)
      [[ $# -ge 2 ]] || die "missing value for $1"
      model="$2"; shift 2 ;;
    --ngl)
      [[ $# -ge 2 ]] || die "missing value for $1"
      ngl="$2"; shift 2 ;;
    -p|--prompt)
      [[ $# -ge 2 ]] || die "missing value for $1"
      prompt_tokens="$2"; shift 2 ;;
    -n|--gen)
      [[ $# -ge 2 ]] || die "missing value for $1"
      gen_tokens="$2"; shift 2 ;;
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
    --verify-backend|--require-backend-proof)
      verify_backend="1"; shift ;;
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
      die "unknown option: $1 (see --help; forward llama-bench flags after --)" ;;
  esac
done

[[ -n "$model" ]] || die "-m MODEL is required"
[[ -f "$model" ]] || die "model file not found: $model"
[[ "$prompt_tokens" =~ ^[0-9]+$ ]] || die "-p must be a non-negative integer"
[[ "$gen_tokens" =~ ^[0-9]+$ ]] || die "-n must be a non-negative integer"
[[ "$interval" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--interval must be a number"
[[ "$engine" == vulkan || "$engine" == rocm || "$engine" == cpu ]] || die "unsupported engine: $engine (use vulkan, rocm, or cpu)"
[[ -n "$model_name" ]] || model_name="$(basename -- "$model")"

bench_args=(-m "$model" -p "$prompt_tokens" -n "$gen_tokens" -o json)
if [[ -n "$ngl" ]]; then
  bench_args+=(-ngl "$ngl")
elif [[ "$engine" == cpu ]]; then
  has_extra_ngl="0"
  for arg in "${extra[@]+"${extra[@]}"}"; do
    if [[ "$arg" == "-ngl" || "$arg" == "--ngl" ]]; then
      has_extra_ngl="1"
      break
    fi
  done
  if [[ "$has_extra_ngl" == "0" ]]; then
    bench_args+=(-ngl 0)
  fi
fi

bin_var="LLAMA_BENCH_${engine^^}_BIN"
bin="${!bin_var:-${LLAMA_BENCH_BIN:-llama-bench}}"

cmd_arr=("$bin" "${bench_args[@]}")
if [[ ${#extra[@]} -gt 0 ]]; then
  cmd_arr+=("${extra[@]}")
fi
cmd_str="${cmd_arr[*]}"

run_env=()
case "$engine" in
  vulkan) run_env+=(GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-0}") ;;
  rocm) run_env+=(HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.5.2}") ;;
esac

if [[ "$dry_run" == "1" ]]; then
  printf 'dry-run; results: %s/<test>-<timestamp>.json\n' "$out_dir"
  printf 'would run:'; printf ' %q' "${cmd_arr[@]}"; printf '\n'
  printf 'engine=%s binary=%s env=' "$engine" "$bin"
  if [[ ${#run_env[@]} -gt 0 ]]; then
    printf ' %q' "${run_env[@]}"
  fi
  printf '\n'
  if [[ "$sample" == "1" ]]; then
    printf 'would sample: %q -m bench.parse sample-sensors --interval %q\n' "$PYTHON" "$interval"
  fi
  exit 0
fi

[[ -x "$bin" ]] || command -v "$bin" >/dev/null 2>&1 || die "$bin not found or not executable"
if [[ "$sample" == "1" ]]; then
  command -v sensors >/dev/null 2>&1 || die "sensors not found; install lm_sensors or pass --no-sensors"
fi

mkdir -p -- "$out_dir"
ts="$(date -u +%Y%m%d-%H%M%S)"
out="$out_dir/${test_name}-${ts}.json"
raw_bench="$(mktemp)"
stderr_log="$out.stderr.log"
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
  rm -f -- "$raw_bench" "$raw_temps"
}
trap cleanup EXIT

printf 'power-cap label: %s (apply the cap yourself; this script does not)\n' "$power_cap" >&2

if [[ "$sample" == "1" ]]; then
  sample_now
  "$PYTHON" -m bench.parse sample-sensors --interval "$interval" >>"$raw_temps" &
  sampler_pid=$!
fi

printf 'running: %s\n' "$cmd_str" >&2
if [[ ${#run_env[@]} -gt 0 ]]; then
  env "${run_env[@]}" "${cmd_arr[@]}" >"$raw_bench" 2>"$stderr_log" || die "benchmark failed; stderr: $stderr_log"
else
  "${cmd_arr[@]}" >"$raw_bench" 2>"$stderr_log" || die "benchmark failed; stderr: $stderr_log"
fi

has_backend_json="0"
if grep -Eiq '"backends?"[[:space:]]*:' "$raw_bench"; then
  has_backend_json="1"
fi
has_stderr="0"
if [[ -s "$stderr_log" ]]; then
  has_stderr="1"
fi

if [[ "$engine" == vulkan || "$engine" == rocm ]]; then
  if [[ "$has_stderr" == "1" ]] && grep -Eiq 'using CPU backend|falling back to CPU|fallback to CPU|no Vulkan devices|0 Vulkan devices|no HIP devices|0 HIP devices|no ROCm devices|failed to initialize (Vulkan|ROCm|HIP)' "$stderr_log"; then
    die "$engine CPU fallback or device failure detected in stderr; see $stderr_log"
  fi
  if [[ "$verify_backend" == "1" || "$has_stderr" == "1" || "$has_backend_json" == "1" ]]; then
    if [[ "$engine" == vulkan ]]; then
      if ! grep -Eiq 'vulkan' "$stderr_log" && ! grep -Eiq '"backends?"[[:space:]]*:[[:space:]]*"[^"]*vulkan[^"]*"' "$raw_bench"; then
        die "Vulkan backend not verified; see $stderr_log"
      fi
    elif [[ "$engine" == rocm ]]; then
      if ! grep -Eiq 'hip|rocm' "$stderr_log" && ! grep -Eiq '"backends?"[[:space:]]*:[[:space:]]*"[^"]*(hip|rocm)[^"]*"' "$raw_bench"; then
        die "ROCm backend not verified; see $stderr_log"
      fi
    fi
  fi
fi

stop_sampler

write_args=(write-result
  --kind llama-bench
  --bench-path "$raw_bench"
  --test "$test_name"
  --model "$model_name"
  --engine "$engine"
  --power-cap "$power_cap"
  --command "$cmd_str"
  --out "$out")
if [[ -n "$row" ]]; then
  write_args+=(--row "$row")
fi
if [[ "$sample" == "1" ]]; then
  write_args+=(--temps-path "$raw_temps")
fi

"$PYTHON" -m bench.parse "${write_args[@]}"
