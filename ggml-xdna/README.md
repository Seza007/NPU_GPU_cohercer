# `ggml-xdna` — Dynamic AMD XDNA 2 (`AIE2P`) Backend for `llama.cpp`

Zero-fork ABI v2 dynamic backend (`libggml-xdna.so`) targeting AMD Ryzen AI 300 ("Krackan 1" / Strix) XDNA 2 NPUs via `amdxdna` (`/dev/accel/accel0`) and XRT `2.21+`.

> [!TIP]
> For end-to-end model serving, context sizing, and host diagnostics, use the top-level [`../cohercer`](../cohercer) CLI (`./cohercer doctor`, `./cohercer install`, `./cohercer ctx-budget`, `./cohercer serve`, `./cohercer chat`).

## Cohercer CLI Presets & Dual ABI (`build` / `build-v3`)

Supported model modes (`./cohercer serve --preset <mode>`), one line each:

- `27b` — Qwen 3.8 27B dense: profile `qwen38-27b`, `~/llama.cpp` (API v2), `ggml-xdna/build/libggml-xdna.so`, dense serve check + guarded scope (warns on gate miss unless `--guard-strict`).
- `9b` — Qwen 3.5 9B dense **fast path**: profile `qwen35-9b`, `~/llama.cpp` (API v2), `-ngl 99` with plain Vulkan (`xdna=false`, no `GGML_BACKEND_PATH`/`GGML_XDNA_*`), dense serve check + guarded scope (warns on gate miss unless `--guard-strict`). The 9B GGUF resolves here by default; a dry run warns when a dense preset's `ngl` is below `block_count + 1` even though the model fits in GTT.
- `9b-npu` — Qwen 3.5 9B dense **hybrid demo**: same model, profile, and tree as `9b`, but `-ngl 16` with the XDNA NPU loaded (`xdna=true`); dense serve check + guarded scope. Measured `pp512` 88.56 t/s vs 222.07 t/s for the stock Vulkan default, so `9b` is the serving choice and this preset is for NPU work.
- `inkling` — Inkling 2 Mini MoE: profile `auto`, `~/llama.cpp-inkling` (API v3), `ggml-xdna/build-v3/libggml-xdna.so` (`GGML_XDNA_CLAIM_MUL_MAT_ID=0`), `-lm mmap -lzm on -nr -fit off` (the Qwen4 load-mode block, so experts stay file-backed instead of filling GTT), `requires_mmap` Rule 6 guard, MoE `--n-cpu-moe` preflight, refuses no-fit or failed §7.1 scope without `--force`.
- `qwen4-35b` — Qwen4 35B-A3B MoE: `xdna=false` (stock Vulkan on `~/llama.cpp-qwen4`, API v3, falling back to `~/llama.cpp-inkling` with a notice when that tree has no built `llama-server`), `-lm mmap -lzm on -nr -fit off`, MoE `--n-cpu-moe` preflight, refuses no-fit or failed §7.1 scope without `--force`.

Memory checks are per mode: the dense Qwen modes (`27b`, `9b`, `9b-npu`) run the dense serve check (refuse without `--force`) and warn on §7.1 guard misses unless `--guard-strict`; MoE presets (`inkling`, `qwen4-35b`) run the Q1/Q2 MoE preflight + §7.1 scope gate and enforce Rule 6 (mmap/lazy/XDNA guards, unless `--force`). An unknown `--model` GGUF falls back to its header (`expert_count` > 0 means MoE).

- **Launch guard (`launch_guard`)**: wraps `serve` in a `systemd-run --user --scope` (`MemoryHigh`, `MemoryMax`, `MemorySwapMax=2G`, `OOMPolicy=kill`) with `oom_score_adj=1000` (falling back to the `oom_score_adj` wrapper with a notice if `systemd-run --user` is unavailable). Supports `--guard-calibrate` (Q6 calibration scope), `--guard-swap BYTES`, and `--guard-strict`.
- **Inkling-2-Mini preset (`--preset inkling`)**: auto-selects `~/llama.cpp-inkling/build/bin` (API v3) and `ggml-xdna/build-v3/libggml-xdna.so` (`GGML_XDNA_CLAIM_MUL_MAT_ID=0`, `-lm mmap -lzm on -nr -fit off`), finds `~/models/Inkling-2-Mini-*.gguf` and attaches `--mmproj` when `mmproj-Inkling-2-Mini-*.gguf` is present, defaults to `-ngl 99`, `--n-cpu-moe`, `-c 32768`, `-ub 512`, `-b 2048`, `-fa on`, and `inkling-2-mini` (`LLAMA_CPP_DIR` and `GGML_BACKEND_PATH` still override). It also derives physical-core CPU pinning at runtime from sysfs/affinity (emitting `-t 8 -C 0xff --cpu-strict 1` on this 8C/16T host, falling back to `llama.cpp` defaults if topology is unreadable or ambiguous). Auto thread count and auto affinity are applied only together as a pair: if you pass `--threads` or any `--cpu-*` affinity flag, the auto pair is dropped, and a user `--cpu-mask`/`--cpu-range` without `--threads` sizes `-t` to the mask/range popcount so `llama-server` does not oversubscribe. In the tuning sweep (`bench/inkling/TUNING.md`), physical-core pinning showed no measurable regression and topology-correct placement, while any throughput gain over baseline is unproven/marginal and within run-to-run variation (`tg128`: `10.55 ± 0.03` and `10.38 ± 0.04` t/s across two runs of `-t 8 -C 0xff --cpu-strict 1` vs `10.30 ± 0.02` t/s baseline; `pp512`: `41.77 ± 0.32` and `42.33 ± 0.25` vs `41.34 ± 0.28` t/s), and NPU dispatches (`npu_t1_dispatches`) were zero with `-ngl 99` / `--n-cpu-moe 0`.
- **Preflight & Context Budget (`./cohercer ctx-budget`)**: reads GGUF tensor headers plus `inkling2_loop.*`, per-layer head arrays, `--n-cpu-moe`, and `-ot` overrides to size GTT/UMA accurately.
- **MoE preflight (`./cohercer preflight`)**: header-only estimate of per-buffer-type bytes for each `--n-cpu-moe` N. A stock Vulkan build keeps NVFP4+`.scale` experts in the CPU buffer; the build is detected from its source tree (or `--assume-vulkan-nvfp4-scale`). It models `serve` with ggml-xdna loaded; pass `--no-xdna` for plain llama.cpp runs. `serve` warns and launches when the estimate does not fit; `--strict-preflight` refuses.
- **OpenCode & Chat**: `./cohercer harness opencode --write` registers `cohercer/inkling-2-mini` alongside existing models (backing up `~/.config/opencode/opencode.jsonc` first); `./cohercer chat --no-think` sends `chat_template_kwargs: {"reasoning_effort": 0}` for Inkling.

## Build & Test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests/py -t .
```

## Hardware Truth Probe (`M0` / `K0`)

```bash
./build/xdna-probe --quick
./build/xdna-probe --quick --json
```

## Usage with Unmodified `llama.cpp`

Export `GGML_BACKEND_PATH` pointing to `libggml-xdna.so`:

```bash
export GGML_BACKEND_PATH="$PWD/build/libggml-xdna.so"

# 1. List devices (default IGPU registration — inert unless selected)
llama-cli --list-devices

# 2. Mode 2a (Primary): Overflow host layers placed in XDNA_Host (0 GTT cost),
#    prefill (M >= 32) dispatched to XDNA0, decode (M = 1) in-place on Zen 5 CPU.
#    IMPORTANT: Unmodified llama-cli / llama-server require `-dev Vulkan0` so
#    llama.cpp triggers `ggml_backend_load_all()` and loads libggml-xdna.so!
GGML_XDNA_MODE=accel GGML_XDNA_PROFILE=qwen38-27b GGML_XDNA_FAST_MATH=1 \
  llama-server -m model.gguf -dev Vulkan0 -ngl 36 -c 16384 -fa on -ctk q8_0 -ctv q8_0

# 3. Mode 3 / Mode 1: Explicit device selection with Host-Assisted Execution (HAX)
llama-cli -m draft.gguf --device XDNA0 -p "Hello"
llama-speculative -m main.gguf -md draft.gguf -devd XDNA0

# 4. Run stock llama.cpp backend operator conformance tests
test-backend-ops test -b XDNA0 -o MUL_MAT
test-backend-ops test -b XDNA0 -o MUL_MAT_ID
```

## Compiling AIE2P `.xclbin` Artifacts & Model Profiles (MLIR-AIE / IRON + Peano)

```bash
# 1. Read-only preflight check (writes nothing to $HOME)
./scripts/setup_ironenv.sh --check

# 2. Install isolated IRON + Peano toolchain into ~/.local/share/ggml-xdna/ironenv (requires explicit consent)
./scripts/setup_ironenv.sh --install --yes

# 3. Compile base Peano microkernels + IRON npu2 dataflow graphs into ~/.cache/ggml-xdna/kernels/
./kernels/compile_kernels.sh

# 4. Compile model-targeted T1 bundles into ~/.cache/ggml-xdna/profiles/<profile>/
python3 ./scripts/build_model_profile.py --profile qwen38-27b --write-manifest
# Or inspect and compile exact shapes directly from any local GGUF header:
python3 ./scripts/build_model_profile.py --gguf /path/to/model.gguf --write-manifest
```

Built-in profiles: `qwen38-27b`, `qwen35-9b`, `qwen25-1.5b`, `inkling2-mini`.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GGML_XDNA_DISABLE` | `0` | Return backend score `0` (completely disable plugin) |
| `GGML_XDNA_MODE` | `igpu` | `igpu` (default, inert unless `--device XDNA0`) or `accel` (Mode 2a host-layer prefill) |
| `GGML_XDNA_PROFILE` | `auto` | T1 bundle profile: `auto`, `qwen38-27b`, `qwen35-9b`, `qwen25-1.5b`, `inkling2-mini`, or `off` |
| `GGML_XDNA_PROFILE_DIR` | unset | Extra T1 bundle directory searched before `<cache>/profiles/<profile>/` |
| `GGML_XDNA_FAST_MATH` | `1` (named profile) / `0` (`auto`) | `1` enables fast-math `q4k`/`bf16`/`f16` T1 bundles (`_fm`) |
| `GGML_XDNA_STATS` | `0` | `1` logs NPU T1 dispatch, TFLOPS, fallback, and fault summary to `stderr` on exit |
| `GGML_XDNA_STATS_OUT` | unset | File path to write atomic `ggml-xdna-stats-v1` JSON telemetry on backend free / exit |
| `GGML_XDNA_ALLOW_T2` | `0` | `1` permits legacy host-generated T2 instruction stream fallback |
| `GGML_XDNA_MIN_BATCH` | `32` | Minimum token batch `M` routed to NPU (`M < 32` runs on CPU via HAX) |
| `GGML_XDNA_NPU_DECODE` | `0` | Opt-in `M < 32` NPU dispatch (`1` = power-saving background/draft decode) |
| `GGML_XDNA_MAX_MEM_MB` | `50% RAM` | Soft memory budget reported for `XDNA_Host` (`AMDXDNA_BO_SHARE`) |
| `GGML_XDNA_XCLBIN_DIR` | `~/.cache/ggml-xdna/kernels` | Directory searched for compiled `xgemm_<dtype>.xclbin` artifacts |
| `GGML_XDNA_CACHE_DIR` | `~/.cache/ggml-xdna` | Disk cache directory for compiled profiles and BD instruction sequences |
| `GGML_XDNA_LOG_LEVEL` | `2` | `0=none`, `1=error`, `2=warn`, `3=info`, `4=debug` |
