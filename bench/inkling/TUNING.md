# Inkling 2 Mini Tuning Sweep

Machine: 22 GiB RAM (`MemTotal: 23862436 kB` = 22.76 GiB), AMD Radeon 860M Graphics (RADV KRACKAN1, GTT ~11.37 GiB free), 8 cores / 16 threads (big cores: CPUs 0,2,4,6 @ 5.09 GHz with SMT 8,10,12,14; little cores: CPUs 1,3,5,7 @ 3.51 GHz with SMT 9,11,13,15).
Model: `/home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf` (15.46 GiB).
Safety: every model run executed inside `flock /tmp/inkling-model.lock` via `bench/inkling/harness/harness_guarded_run.sh 17 --` (`MemAvailable >= 17 GiB`) with hard timeouts.

## Baseline Dry-Run (`cohercer serve --preset inkling --dry-run`)
Saved in `bench/inkling/logs/sweep/dry_run_baseline.txt`:
- Binary: `/home/eternal_whisker/llama.cpp-inkling/build/bin/llama-server`
- Env:
  - `GGML_BACKEND_PATH=/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/build-v3/libggml-xdna.so`
  - `GGML_XDNA_MODE=accel`
  - `GGML_XDNA_PROFILE=auto`
  - `GGML_XDNA_FAST_MATH=1`
  - `GGML_XDNA_STATS=1`
  - `GGML_XDNA_STATS_OUT=/home/eternal_whisker/.local/state/cohercer/stats.json`
  - `GGML_XDNA_LOG_LEVEL=2`
- Args: `-m /home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf -dev Vulkan0 -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -np 1`

Note on `bench/inkling/harness/matrix.json`: W0 rows (`W0-baseline-mem`) use `-ncmoe 7` without `-fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048`, so they do not match the `inkling` preset baseline; all sweep arms are run directly with `llama-bench`.

## Sweep Results (`llama-bench -p 512 -n 128 -r 3 -o md`)

### Arm 1: Baseline (XDNA loaded, `GGML_XDNA_MODE=accel`)
- **Command**:
  ```bash
  GGML_BACKEND_PATH=/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/build-v3/libggml-xdna.so \
  GGML_XDNA_MODE=accel GGML_XDNA_PROFILE=auto GGML_XDNA_FAST_MATH=1 \
  GGML_XDNA_STATS=1 GGML_XDNA_STATS_OUT=bench/inkling/logs/sweep/arm1_stats.json GGML_XDNA_LOG_LEVEL=2 \
  /home/eternal_whisker/llama.cpp-inkling/build/bin/llama-bench \
  -m /home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -dev Vulkan0 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -p 512 -n 128 -r 3 -o md -v
  ```
- **Throughput**: `pp512`: `41.34 ± 0.28` t/s | `tg128`: `10.30 ± 0.02` t/s (`backend`: `Vulkan,XDNA`)
- **Memory**: `peak_rss = 10.874 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 2.443 GiB`
- **NPU Dispatch Counters** (`bench/inkling/logs/sweep/arm1_stats.json`):
  `npu_t1_dispatches: 0`, `npu_t1_slices: 0`, `npu_t1_flops: 0`, `npu_t1_us: 0`, `npu_t1_kernel_us: 0`, `cpu_fallbacks_no_bundle: 0`, `cpu_fallbacks_other: 0`, `hw_faults: 0`
- **Log**: `bench/inkling/logs/sweep/arm1_baseline.log`

### Arm 2: XDNA Off (`GGML_BACKEND_PATH` and `GGML_XDNA_*` unset)
- **Command**:
  ```bash
  env -u GGML_BACKEND_PATH -u GGML_XDNA_MODE -u GGML_XDNA_PROFILE -u GGML_XDNA_FAST_MATH -u GGML_XDNA_STATS -u GGML_XDNA_STATS_OUT -u GGML_XDNA_LOG_LEVEL \
  /home/eternal_whisker/llama.cpp-inkling/build/bin/llama-bench \
  -m /home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -dev Vulkan0 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -p 512 -n 128 -r 3 -o md -v
  ```
- **Verification**: `backend` column shows `Vulkan` (no `XDNA`), and no `load_backend` / XDNA library load appears in the log.
- **Throughput**: `pp512`: `41.92 ± 0.11` t/s | `tg128`: `10.24 ± 0.03` t/s (`backend`: `Vulkan`)
- **Memory**: `peak_rss = 10.871 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 2.703 GiB`
- **Log**: `bench/inkling/logs/sweep/arm2_xdna_off.log`

### Arm 3: Threads & CPU Affinity (one change at a time from baseline)
- **3a — 8 physical cores** (`-t 8 -C 0xff --cpu-strict 1`):
  - `pp512`: `41.77 ± 0.32` t/s | `tg128`: `10.55 ± 0.03` t/s
  - `peak_rss = 10.875 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 2.502 GiB`
  - Log: `bench/inkling/logs/sweep/arm3a_8phys.log`
- **3b — 4 big cores** (`-t 4 -C 0x55 --cpu-strict 1`, CPUs 0,2,4,6):
  - `pp512`: `28.38 ± 0.17` t/s | `tg128`: `9.78 ± 0.07` t/s
  - `peak_rss = 10.874 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 1.993 GiB`
  - Log: `bench/inkling/logs/sweep/arm3b_4big.log`
- **3c — 12 threads** (`-t 12`):
  - `pp512`: `41.76 ± 0.40` t/s | `tg128`: `9.92 ± 0.13` t/s
  - `peak_rss = 10.874 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 2.525 GiB`
  - Log: `bench/inkling/logs/sweep/arm3c_t12.log`
- **3d — 16 threads** (`-t 16`):
  - `pp512`: `41.88 ± 0.34` t/s | `tg128`: `8.44 ± 0.07` t/s
  - `peak_rss = 10.875 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 2.495 GiB`
  - Log: `bench/inkling/logs/sweep/arm3d_t16.log`
- **Arm 3 Verdict**: `8 physical cores (-t 8 -C 0xff --cpu-strict 1)` gives `pp512` `41.77 ± 0.32` t/s (+0.43 vs baseline `41.34 ± 0.28`, inside the ±0.28–0.32 `pp512` repeat spread) and `tg128` `10.55 ± 0.03` t/s (+0.25 vs baseline `10.30 ± 0.02`), while a second 3-repeat run of the exact same configuration (`best_combo.log`) gave `tg128` `10.38 ± 0.04` t/s (0.17 t/s run-to-run drift, larger than either stated ±0.03/0.04 spread). Any pinning gain is therefore unproven/marginal and within run-to-run variation; `12` threads (`9.92 ± 0.13`), `16` threads (`8.44 ± 0.07`), and `4` big cores (`9.78 ± 0.07`, `pp512` `28.38 ± 0.17`) are clearly slower.

### Arm 4: Micro-batch Size (`-ub 1024` vs baseline `-ub 512`)
- **Command**:
  ```bash
  GGML_BACKEND_PATH=/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/build-v3/libggml-xdna.so \
  GGML_XDNA_MODE=accel GGML_XDNA_PROFILE=auto GGML_XDNA_FAST_MATH=1 \
  GGML_XDNA_STATS=1 GGML_XDNA_STATS_OUT=bench/inkling/logs/sweep/arm4_stats.json GGML_XDNA_LOG_LEVEL=2 \
  /home/eternal_whisker/llama.cpp-inkling/build/bin/llama-bench \
  -m /home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -dev Vulkan0 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ub 1024 -b 2048 -p 512 -n 128 -r 3 -o md
  ```
- **Throughput**: `pp512`: `42.34 ± 0.16` t/s | `tg128`: `10.14 ± 0.04` t/s
- **Memory**: `peak_rss = 10.875 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 2.787 GiB`
- **Verdict**: `pp512` improves (+1.00 t/s), but `tg128` regresses (-0.16 t/s vs baseline `10.30 ± 0.02`). Keep `-ub 512` for generation speed (GTT is not tight at 5.656 GiB / 11.37 GiB free, so `-ub 256` not needed).
- **Log**: `bench/inkling/logs/sweep/arm4_ub1024.log`

### Arm 5: `llama.cpp-vkscale` (`build-v1c`)
- **Status**: **SKIPPED**
- **Reason**: `python3 ggml-xdna/scripts/cohercer.py preflight --preset inkling --assume-vulkan-nvfp4-scale` reports `NO N FITS the estimate. Closest is N=24: GTT short 3.51 GiB` (minimum GTT need `14.87 GiB` vs `11.37 GiB` free GTT). Additionally, `/home/eternal_whisker/llama.cpp-vkscale/build-v1c/bin/llama-bench` does not exist.

### Best Combination Confirmation (3 repeats)
- **Settings**: Baseline + `-t 8 -C 0xff --cpu-strict 1` (XDNA `accel`, `-ub 512`, `-b 2048`, `-fa on`, `-ctk q8_0 -ctv q8_0`)
- **Throughput**: `pp512`: `42.33 ± 0.25` t/s (+0.99 vs baseline `41.34 ± 0.28`; note Arm 2 XDNA-off without pinning was `41.92 ± 0.11`, so `pp512` differences of ~0.4–1.0 t/s are not isolated to pinning) | `tg128`: `10.38 ± 0.04` t/s (+0.08 vs baseline `10.30 ± 0.02`, vs `10.55 ± 0.03` in Arm 3a for the same config)
- **Memory**: `peak_rss = 10.875 GiB`, `peak_gtt = 5.656 GiB`, `min_mem_avail = 2.809 GiB`
- **Log**: `bench/inkling/logs/sweep/best_combo.log`

### End-to-End `llama-server` (`-c 32768`, pinned settings; no e2e baseline)
- **Command**:
  ```bash
  GGML_BACKEND_PATH=/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/build-v3/libggml-xdna.so \
  GGML_XDNA_MODE=accel GGML_XDNA_PROFILE=auto GGML_XDNA_FAST_MATH=1 \
  GGML_XDNA_STATS=1 GGML_XDNA_STATS_OUT=bench/inkling/logs/sweep/e2e_stats.json GGML_XDNA_LOG_LEVEL=2 \
  /home/eternal_whisker/llama.cpp-inkling/build/bin/llama-server \
  -m /home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf \
  -dev Vulkan0 -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -np 1 \
  -t 8 -C 0xff --cpu-strict 1 --host 127.0.0.1 --port 8080 --jinja --webui --alias inkling-2-mini --reasoning-format deepseek
  ```
- **Request**: Fixed prompt (`prompt_n = 758` tokens, `n_predict = 128`, `temperature = 0.0`, `seed = 42`) to `http://127.0.0.1:8080/completion`.
- **Timings** (`bench/inkling/logs/sweep/e2e_completion.json`):
  - `prompt_n`: `758`, `prompt_ms`: `17443.10 ms`, `prompt_per_second`: `43.46 t/s` (`23.01 ms/tok`)
  - `predicted_n`: `128`, `predicted_ms`: `12713.10 ms`, `predicted_per_second`: `9.99 t/s` (`100.10 ms/tok`)
- **Note**: No unpinned `llama-server` e2e baseline was run, so this confirms `-c 32768` stability and memory footprint rather than a server-mode speedup over unpinned defaults.
- **Memory**: `peak_rss = 10.969 GiB`, `peak_gtt = 5.569 GiB`, `min_mem_avail = 2.797 GiB`
- **Cleanup**: Server stopped cleanly via `SIGTERM`; `pgrep -af llama-server` confirmed no `llama-server` process remained (only `earlyoom` regex).
- **Logs**: `bench/inkling/logs/sweep/e2e_server.log`, `bench/inkling/logs/sweep/e2e_completion.json`

## Summary Table

| Arm | Key Change | `pp512` (t/s) | `tg128` (t/s) | Peak RSS (GiB) | Peak GTT (GiB) | Min MemAvail (GiB) |
|---|---|---:|---:|---:|---:|---:|
| Arm 1 (baseline) | XDNA `accel`, `-t 8` default, `-ub 512` | 41.34 ± 0.28 | 10.30 ± 0.02 | 10.874 | 5.656 | 2.443 |
| Arm 2 | XDNA off (`GGML_BACKEND_PATH` & `GGML_XDNA_*` unset) | 41.92 ± 0.11 | 10.24 ± 0.03 | 10.871 | 5.656 | 2.703 |
| Arm 3a | `-t 8 -C 0xff --cpu-strict 1` (8 physical cores) | 41.77 ± 0.32 | **10.55 ± 0.03** | 10.875 | 5.656 | 2.502 |
| Arm 3b | `-t 4 -C 0x55 --cpu-strict 1` (4 big cores) | 28.38 ± 0.17 | 9.78 ± 0.07 | 10.874 | 5.656 | 1.993 |
| Arm 3c | `-t 12` | 41.76 ± 0.40 | 9.92 ± 0.13 | 10.874 | 5.656 | 2.525 |
| Arm 3d | `-t 16` | 41.88 ± 0.34 | 8.44 ± 0.07 | 10.875 | 5.656 | 2.495 |
| Arm 4 | `-ub 1024` | **42.34 ± 0.16** | 10.14 ± 0.04 | 10.875 | 5.656 | 2.787 |
| Arm 5 | `llama.cpp-vkscale` (`build-v1c`) | SKIPPED | SKIPPED | — | — | — |
| Best combo | `-t 8 -C 0xff --cpu-strict 1` (3 repeats) | **42.33 ± 0.25** | **10.38 ± 0.04** | 10.875 | 5.656 | 2.809 |

## Recommended `inkling`-mode Settings for `cohercer.py`

1. **Pin to the 8 physical cores** (`-t 8 -C 0xff --cpu-strict 1`): provides topology-correct placement with no measurable regression (`tg128` `10.38 ± 0.04` and `10.55 ± 0.03` vs `10.30 ± 0.02` t/s baseline; `pp512` `41.77 ± 0.32` and `42.33 ± 0.25` vs `41.34 ± 0.28` t/s). Any throughput gain is unproven/marginal and within run-to-run variation (0.17 t/s between the two identical `-t 8 -C 0xff --cpu-strict 1` runs, and `pp512` spread is ±0.25–0.32 t/s with Arm 2 XDNA-off at `41.92 ± 0.11`).
2. **Keep `-ub 512` (and `-b 2048`)**: `-ub 1024` improves `pp512` (+1.00 t/s) but regresses `tg128` (-0.16 t/s), and GTT usage is only `5.57–5.66 GiB` (well below `11.37 GiB` free), so `-ub 256` is unnecessary.
3. **Keep `-dev Vulkan0 -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -np 1`**: `-c 32768` fits cleanly end-to-end (`peak_rss = 10.97 GiB`, `peak_gtt = 5.57 GiB`, `min_mem_avail = 2.80 GiB`) with zero GPU resets.
4. **Keep XDNA `accel` env** (`GGML_XDNA_MODE=accel`, etc.): Arm 2 (`10.24 ± 0.03`) vs Arm 1 (`10.30 ± 0.02`) is within spread and `npu_t1_dispatches` was `0` in Arm 1 with `-ngl 99` (no `--n-cpu-moe` passed on the `llama-bench` command), so keeping `accel` is for consistency with `--no-xdna` opt-out rather than a measured speedup here.

## Applied defaults

- **Cohercer version**: `1.0.3` (`ggml-xdna/scripts/cohercer.py`)
- **Preset defaults (`--preset inkling`)**:
  - Runtime topology-safe physical-core pinning via `derive_physical_core_affinity()` (reads `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` intersected with `os.sched_getaffinity(0)`, picking one lowest-numbered allowed CPU per physical core, falling back to `llama.cpp` defaults if unreadable or ambiguous).
  - On this 8C/16T host (`allowed = 0..15`), `./cohercer serve --preset inkling --dry-run --json` emits `-t 8 -C 0xff --cpu-strict 1` alongside `-dev Vulkan0 -ngl 99 -c 32768 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -np 1` and `GGML_XDNA_MODE=accel` (`ggml-xdna/build-v3/libggml-xdna.so`).
  - Auto thread count and auto affinity are applied only together as the measured pair: overriding `--threads` or any `--cpu-*` flag drops the auto pair, and a user `--cpu-mask`/`--cpu-range` without `--threads` sizes `-t` to the mask/range popcount. Qwen modes (`27b`, `9b`) remain byte-identical (text and `--json`).
- **Live daemon verification (no saved log in `bench/inkling/logs/sweep/`)** (`./cohercer serve --preset inkling --daemon` under `flock /tmp/inkling-model.lock`, `MemAvailable = 18.339 GiB >= 17 GiB`, default preflight `--n-cpu-moe 0` and `-c 32768`; figures below were recorded interactively and have no saved log file in `bench/inkling/logs/`):
  - **Completion** (`prompt_n = 86`, `n_predict = 500`, `temperature = 0.0`, `seed = 42` to `http://127.0.0.1:8080/completion`):
    - `prompt_ms`: `2303.65 ms` (`37.33 t/s`)
    - `predicted_ms`: `48637.73 ms` (`10.26 t/s`, `500` tokens)
  - **Memory**: `peak_rss = 10.886 GiB`, `peak_gtt = 6.236 GiB`, `min_mem_avail = 1.877 GiB`
  - **NPU stats**: `npu_t1_dispatches=0`, `slices=0`, `cpu_fallbacks_no_bundle=0`, `cpu_fallbacks_other=0`, `hw_faults=0`
  - **Cleanup**: `./cohercer stop` exited `0` (`Stopped PID 428717`); `pgrep -af llama-server` confirmed no `llama-server` process remained.


