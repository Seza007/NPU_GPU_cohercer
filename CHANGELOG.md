# Changelog

All notable changes to `NPU_GPU_cohercer` and `ggml-xdna` are documented in this file.

## [2.0.0] - 2026-12-06

### Added
- **Qwen4-35B-A3B support**: `--preset qwen4-35b` (IQ2_M preferred) on its own `~/llama.cpp-qwen4` tree (falls back to `~/llama.cpp-inkling` with a notice), mmap + lazy loading, `--no-op-offload`. Measured at 32k ctx: pp512 210.8 t/s, tg128 16.3 t/s, GTT peak 10.50 GiB.
- **Memory safety layer**: header-only MoE placement model (`scripts/moe_place.py`), hybrid KV model (`scripts/hybrid_kv.py`), cgroup v2 guarded launcher (`scripts/launch_guard.py`, `systemd-run --user --scope`), memory census tool (`scripts/mem_census.py`), and the Rust `xdna-memguard` watchdog (`tools/memguard`, static musl, libc only). MoE presets refuse launches that do not fit unless `--force`.
- **v2 co-execution infrastructure** (off by default, `GGML_XDNA_V2_COEXEC`): wave executor, planner, split tables, CPU co-engine. Measured: the planner correctly declines CPU co-execution on this CPU.
- **`GGML_XDNA_MIN_N`**: opt-in N-aware NPU gate for small `MUL_MAT` shapes (gated nodes run on the in-process CPU path, never fall through to Vulkan).
- **NPU dispatch caches**: single-victim T1 context eviction and T2 instruction-stream cache (`GGML_XDNA_T2_STREAM_CACHE=0` disables).
- Staging buffer accounting in stats (gated).

### Changed
- **`--preset 9b` now runs all layers on plain Vulkan** (pp512 215.8 vs 85.5 t/s hybrid). The old hybrid NPU mode is `--preset 9b-npu`.
- `inkling` preset uses mmap/lazy loading; with the guard it refuses on 22 GiB machines unless about 20 GiB is free.
- `MUL_MAT_ID` is no longer claimed by the NPU in ACCEL mode by default (`GGML_XDNA_CLAIM_MUL_MAT_ID=1` restores it).
- MoE preflight uses a 1 GiB GTT compute margin and fits against the 10.88 GiB stop line.

### Known limitations
- The NPU is about 2.5× slower than Vulkan on dense prefill that fits in GTT; it only helps where work would otherwise run on CPU. 27B NPU-vs-CPU comparison not yet measured.
- T2 stream cache and T1 eviction changes are not yet exercised on silicon by a T2 or >14-shape workload.
- Inkling Unbound v3.1 Q4_K_M does not fit this machine under the guard.

## [1.0.3] - 2026-11-29

### Added
- **Inkling 2 Mini model mode tuning** in `./cohercer serve --preset inkling`: thread, CPU affinity, ubatch, batch, flash-attention and `--xdna` / `--no-xdna` settings. By default one thread per physical core, derived from sysfs and the allowed CPU set. Any speed gain from pinning is within run-to-run variation (`bench/inkling/TUNING.md`).
- **Inkling bring-up work**: MoE `--n-cpu-moe` memory preflight (calibration not yet validated), guarded benchmark harness under `bench/inkling/`, and review reports.

### Fixed
- `-1` expert ids in `MUL_MAT_ID` / `ADD_ID` no longer reach a CPU backend that cannot handle them (out-of-bounds access on stock `llama.cpp`).
- Gate/execute cache agreement in the XDNA backend.

### Known limitations
- Inkling 2 Mini records zero NPU dispatches, so the NPU gives it no speedup.
- Full GPU offload of Inkling does not fit this hardware's GTT limit.
- The Inkling quality gate (perplexity) has not been run.
- Ops the XDNA device declines are placed by the scheduler on CPU without the `-1` id handling; only `llama.cpp` trees that handle `-1` produce those ids.

## [1.0.2] - 2026-11-28

### Added
- **`./cohercer harness opencode` integration**: emits or merges a `cohercer` OpenAI-compatible provider block (`cohercer/qwen3.8-27b`, `cohercer/qwen3.5-9b`, `interleaved.field = "reasoning_content"`, unlimited stream timeouts) into `~/.config/opencode/opencode.jsonc` (`--write`) and reloads the OpenCode daemon.
- **`--reasoning-format deepseek`** (default on `./cohercer serve`, configurable via `--reasoning-format deepseek|none|deepseek-legacy`) so `llama-server` separates `<think>` blocks into `message.reasoning_content` for OpenCode and OpenAI clients.
- **Swap-aware preflight hint**: `check_serve_memory_preflight` reports `SwapFree` in the OOM guard message when substantial swap headroom (`>= 4 GiB`) is available for `--force` overrides.

## [1.0.1] - 2026-11-28

### Added
- **Live `/proc/meminfo` `MemAvailable` OOM preflight guard & GTT ceiling check** in `./cohercer serve` (`check_serve_memory_preflight`): verifies estimated UMA against live `MemAvailable - 768 MiB` and GPU GTT against `gtt_total - 512 MiB` before mutating `state_dir` or spawning `llama-server`, preventing Linux global OOM kills when active desktop/browser/IDE processes occupy RAM. Pass `--force` to override.
- **`--preset auto` smart selection** (now the default for `./cohercer serve` when neither `--preset` nor `--model` is provided): selects `27b` when `>= 18 GiB` RAM is free (`MemAvailable`), or safely falls back to `9b` @ `32K` context alongside active desktop applications.
- **Live `MemAvailable` (`avail=...`) visibility in `ctx-budget`**: reports live `mem_available_bytes` in `budget["host"]` and `Host Limits`, plus a live desktop headroom note when active RAM is tighter than clean-boot UMA capacity.

## [1.0.0] - 2026-11-28

### Added
- **Zero-fork `libggml-xdna.so` ABI v2 dynamic backend** targeting unmodified `llama.cpp` (`b1-ece963f`) on AMD Ryzen AI 300 ("Krackan 1" / Strix, XDNA 2 AIE2P NPU + RDNA 3.5 Vulkan iGPU) via `amdxdna` (`/dev/accel/accel0`) and XRT `2.21.75+`.
- **Mode 2a (`GGML_XDNA_MODE=accel`) hybrid NPU+iGPU execution**: overflow host layers sit in `XDNA_Host` (`AMDXDNA_BO_SHARE`) at zero `amdgpu` GTT cost, prefill batches (`M >= 32`) dispatch to `XDNA0`, and decode (`M = 1`) executes in place on Zen 5 CPU with automatic CPU fault recovery.
- **T1 IRON profile compiler (`ggml-xdna/scripts/build_model_profile.py`)**: precompiles model-targeted `.xclbin` + `.insts.bin` kernel bundles with named profiles (`qwen38-27b`, `qwen35-9b`, `qwen25-1.5b`, `inkling2-mini`) and GGUF header-only shape auto-discovery.
- **Native `mlir-aie 1.4.5` v0.1 4-word `OP_BLOCKWRITE` validator** in `xdna-seq` and Peano AIE2P fast-math `q4k` / exact `q5k`/`q6k` kernels with hot-path BO and `xrt::run` reuse.
- **Portable `./cohercer` CLI launcher (`ggml-xdna/scripts/cohercer.py`)**: stdlib-only Python 3.10+ harness with `doctor`, `install`, `ctx-budget`, `serve` (foreground & `--daemon`, Web UI + OpenAI API), `status`, `stop`, and `chat` (single-shot & interactive REPL).
- **MIT License** (`LICENSE`), public documentation (`README.md`, `ggml-xdna/README.md`), and end-to-end benchmark/soak evaluation scripts.

### Verified on Live Silicon
- Hardware: AMD Ryzen AI 7 350 w/ Radeon 860M, 24 GB UMA (`11.38 GiB` GTT), Linux `7.2.14-arch1-1`, XRT `2.21.75`, NPU Firmware `1.1.2.64`.
- `Huihui-Qwen3.8-27B-abliterated-Q4_K` (`15.66 GiB`, `ngl=36`): `42.18 t/s` prompt (`pp512`), `3.53 t/s` generation (`tg64`), `471` NPU T1 dispatches (`2.37 TFLOPS` wall / `3.21 TFLOPS` kernel), `0` hardware faults — running cleanly where stock Vulkan+CPU crashed with `radv/amdgpu` GTT OOM.
- `Huihui-Qwen3.5-9B-abliterated.Q4_K_M` (`5.24 GiB`, `ngl=16`) and `Qwen2.5-1.5B-Instruct Q4_K_M`: hybrid NPU+iGPU prefill and multi-turn KV coherence verified with `0` hardware faults.
