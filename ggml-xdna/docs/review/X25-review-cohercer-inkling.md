# X25 adversarial review — cohercer v1.0.3 inkling tuning (uncommitted)

Scope: uncommitted `ggml-xdna/scripts/cohercer.py` (v1.0.3), `ggml-xdna/README.md`, `ggml-xdna/tests/py/test_inkling_tuning.py`, `bench/inkling/TUNING.md`. Read-only review. No model or server was started. Checks used: unit tests, `serve --dry-run` (text and `--json`), synthetic sysfs trees, `llama-server` argument parsing with `--version` (exits before model load), and reading llama.cpp `common/common.cpp`, `common/arg.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c` (at the llama.cpp-inkling checkout, build 2391).

Verdict: **PASS-WITH-FIXES**. Default `--preset inkling` path emits the measured `-t 8 -C 0xff --cpu-strict 1`, and Qwen argv/env is byte-identical to HEAD. Two override-path defects silently change CPU placement, and the TUNING/README performance claims go beyond what the logs show.

## Findings

### 1. important — auto mask is unioned with user `--cpu-range` (and vice versa)

- Repro: `./cohercer serve --preset inkling --dry-run --cpu-range 8-15` emits `-t 8 -C 0xff -Cr 8-15 --cpu-strict 1`.
- llama.cpp sets both `-C` and `-Cr` into the same `cpumask` with `||` (`parse_cpu_mask`/`parse_cpu_range`, common/arg.cpp:1520-1538, common/common.cpp:370-420). Effective mask is 0-15, not 8-15.
- With `--cpu-strict 1`, ggml pins thread k to the k-th set bit (`ggml_thread_cpumask_next`, ggml-cpu.c:2875). 8 threads therefore land on CPUs 0-7, the exact opposite of the requested 8-15. The same happens for `--cpu-range 0-3 --cpu-mask 0xf0` (mask union 0-7).
- Failure: user pins to a chosen CPU set and gets silently different placement, with no notice.
- Fix: when the user supplies `--cpu-mask` or `--cpu-range`, drop the auto-derived mask and range as a unit (the auto mask is a whole mode, not per-key). Alternatively reject mixing mask and range with an error.

### 2. medium — explicit mask does not resize the auto thread count

- Repro: `serve --preset inkling --dry-run --cpu-mask 0xf` emits `-t 8 -C 0xf --cpu-strict 1`.
- Strict placement wraps (`ggml_thread_cpumask_next` restarts at index 0 when the mask is exhausted), so threads 4-7 double up on CPUs 0-3. Oversubscription with strict pinning.
- Fix: when the user sets a mask and not `--threads`, set threads to popcount(mask); when the user sets `--threads` and the auto mask is in use, either warn or pick the mask to match. Refusing `threads > popcount(mask)` with strict is also acceptable.

### 3. medium — `--threads 4` with auto mask mixes big and little cores

- Repro: `serve --preset inkling --dry-run --threads 4` emits `-t 4 -C 0xff --cpu-strict 1`.
- Strict assignment is in mask-bit order, so threads go to CPUs 0,1,2,3 = big 0,2 plus little 1,3 (per TUNING.md's topology).
- TUNING Arm 3b measured the 4-big-core layout `-t 4 -C 0x55` (pp 28.38, tg 9.78). The mixed 4-thread layout that `--threads 4` produces was never measured, so the override is an untested configuration presented as a supported knob.
- Fix: when `--threads N` overrides the auto count, choose the mask from a documented policy (for example, the N highest-performing physical cores) or document that placement is order-based and not tuned.

### 4. medium — `-C 0XFF` passes cohercer validation and kills llama-server

- Repro: `serve --preset inkling --dry-run --cpu-mask 0XFF` succeeds and emits `-C 0XFF`.
- cohercer regex `(?:0[xX])?...` accepts uppercase `0X`. llama's `parse_cpu_mask` checks only lowercase `0x`, so `X` is an invalid hex digit.
- Verified: `llama-server -C 0XFF --version` prints `Invalid hex character 'X' at position 1` / `error while handling argument "-C": invalid cpumask`.
- Failure: the user gets a late llama-server startup error instead of a cohercer error.
- Fix: accept only lowercase `0x` (or normalize to lowercase `0x` before emitting).

### 5. low — `--cpu-range lo-hi` accepts lo > hi

- Repro: `--cpu-range 5-2` passes validation. llama's `parse_cpu_range` loops from 5 to 2 (no bits set) and returns true. With the auto mask this is merged into 0-7 (finding 1). Without an auto mask, `mask_valid` is set with an empty mask and ggml silently skips pinning.
- Fix: reject `lo > hi` in `_coerce_cpu_affinity`. Also reject indices at or above the llama cap (`GGML_MAX_N_THREADS` = 512).

### 6. low (message) — `GGML_XDNA_DISABLE=1` text contradicts serve

- Verified: `GGML_XDNA_DISABLE=1 ./cohercer doctor` prints `[INFO] libggml-xdna.so : disabled (GGML_XDNA_DISABLE=1); serve will not set GGML_BACKEND_PATH/GGML_XDNA_*`. `GGML_XDNA_DISABLE=1 ./cohercer serve --preset inkling --dry-run` still prints `GGML_BACKEND_PATH=...` and all `GGML_XDNA_*` env.
- Runtime is still safe: the plugin self-disables (`src/ggml-xdna.cpp:196`) and the MoE estimate already uses `xdna_backend_active` (false in this case). The defect is the doctor text and the report, not the launched process.
- Fix: either drop env in serve when `GGML_XDNA_DISABLE=1` (matching doctor) or correct the doctor text. Also make doctor's `ok` consistent with the chosen behavior.

### 7. low — Qwen `serve --dry-run --json` is not byte-identical to HEAD

- Text dry-run for `27b` and `9b`: identical to HEAD (verified with a `git archive HEAD` copy; only the `GGML_BACKEND_PATH` line differs in the `--json` case because the copy lives in a temp dir).
- `--json` dry-run for `27b` and `9b`: adds `"xdna": true` and a `"tuning"` object (`threads`, `threads_batch`, `cpu_affinity`, `ubatch`, `batch`, `flash_attn`). argv and env unchanged.
- Failure: any consumer that compares the Qwen JSON plan exactly, or validates a fixed key set, breaks. I found no in-repo JSON consumer of `serve --json`, so impact is limited.
- Fix: omit the new keys for non-inkling presets, or state the schema change in the changelog.

### 8. medium (docs) — README/TUNING performance claims exceed the logs' spread

I checked every number in TUNING.md and README against `bench/inkling/logs/sweep/*.log`. All table values match their logs (arm1 10.30/41.34, arm2 10.24/41.92, 3a 10.55/41.77, 3b 9.78/28.38, 3c 9.92/41.76, 3d 8.44/41.88, arm4 10.14/42.34, best 10.38/42.33, e2e 9.99 gen / 43.46 prompt, `npu_t1_dispatches=0` everywhere). The problems are in the interpretation:

- **Same configuration, two runs.** `-t 8 -C 0xff --cpu-strict 1` is `tg128 10.55 ± 0.03` (arm3a) and `10.38 ± 0.04` (best_combo). The two runs differ by 0.17 t/s, larger than either stated spread. `pp512` is 41.77 vs 42.33 (0.56 apart). Run-to-run drift is larger than the claimed gain (+0.08 to +0.25 tg).
- **XDNA-off control.** Arm2 (XDNA off, no pinning) gives `pp512 41.92` vs baseline `41.34`, a 0.58 t/s gap that has nothing to do with pinning. That is the same size as the pinning pp gain (+0.43 arm3a, +0.99 best_combo), so the pp attribution is not isolated.
- **Wrong spread quoted.** TUNING Arm 3 verdict says "pp512 +0.43 t/s, tg128 +0.25 t/s vs ±0.02/0.03 spread." The pp spread for arm3a is ±0.32 and for baseline ±0.28, so the pp gain is inside noise. Recommendation 1 ("the only change that beats baseline … beyond repeat spread") is not supported.
- **README range.** "`10.38 ± 0.04` to `10.55 ± 0.03` t/s vs `10.30 ± 0.02`" merges two runs of one configuration into a range and reads as a measured spread. "~1–2%" is 0.8% to 2.4%.
- **No end-to-end baseline.** The e2e run with the "winning settings" gives 9.99 t/s generation, below the baseline `llama-bench` 10.30. TUNING runs no e2e baseline without pinning, so there is no evidence that the pinning default helps `llama-server`. The text does not mention the gap.
- **Daemon verification has no log.** The "live daemon verification" numbers (prompt 86 tokens, 10.26 t/s, 500 tokens) appear only in TUNING.md. No log file in `bench/inkling/logs/` contains them. Not verifiable from the repo.
- **XDNA recommendation.** "Keep XDNA accel" rests on tg 10.24 ± 0.03 vs 10.30 ± 0.02 with zero NPU dispatches. Within spread and no mechanism.
- **Minor.** TUNING says zero dispatches came "with `-ngl 99` / `--n-cpu-moe 0`", but no Arm 1 command passes `--n-cpu-moe`.

Fix: state the default as "no measurable regression, topology-correct placement" rather than "beats baseline". Re-run the pinned and unpinned configurations interleaved, at least 5 repeats each, plus an e2e pair, before claiming gains. Remove or log the daemon numbers.

## Checked and found no defect

- **Topology derivation** (synthetic sysfs, via `derive_physical_core_affinity`): full 8C/16T host gives `0xff` with 8 threads; cpuset `0-3,8-11` gives `0xf`/4; SMT-only cpuset `8-15` gives `0xff00`/8; cpu8 offline gives `0xff`; cpu0 offline picks cpu8 (`0x1fe`, one CPU per physical core); missing or inconsistent topology returns None (fallback to llama defaults); 96-CPU and 128-CPU masks emit correct hex. Threads always equal popcount of the derived mask. llama accepts up to 128 hex digits (512 CPUs); beyond that it truncates silently (nit, not reachable on this host).
- **Qwen text dry-run** (`27b`, `9b`): identical to HEAD.
- **Qwen rejection of inkling-only flags** works. Qwen keeps `--ubatch`/`--batch` and no new flags reach argv.
- **Test suites:** `ggml-xdna/tests/py` 271 tests OK (includes 24 new); `bench/inkling/harness/tests` 121 OK.
- **`--no-xdna` in serve:** dry-run prints a note; the non-dry-run child env pops `XDNA_ENV_KEYS` when disabled. `status` and `parse_stats_json` tolerate a missing stats file.
- **Preflight:** backend choice and `ubatch` now match serve for default, `--no-xdna`, and preset `xdna=false`.

## Test gaps (non-blocking)

The new tests cover the happy path and fallbacks but do not cover: auto mask combined with a user range (finding 1), mask/threads mismatch (2), `--threads` with auto mask (3), uppercase `0X` (4), `lo > hi` (5), `GGML_XDNA_DISABLE=1` on serve (6), or the Qwen `--json` key set (7).

## Required before merge

1. Fix finding 1 (drop the auto affinity when the user sets any affinity key, or reject the mix).
2. Fix finding 2 (thread count follows mask, or error).
3. Fix finding 4 (lowercase `0x` only) and finding 5 (`lo <= hi`).
4. Correct the TUNING/README performance claims (finding 8).

Findings 3, 6, and 7 can follow in a later change, but each should be documented.

## Resolution

All eight findings were addressed in the uncommitted working tree:

1. **Finding 1 (auto affinity union):** `resolve_serve_tuning` in `ggml-xdna/scripts/cohercer.py` now drops the entire `auto` affinity pair when the user supplies any `--cpu-mask`, `--cpu-range`, `--cpu-strict`, `--cpu-mask-batch`, `--cpu-range-batch`, or `--cpu-strict-batch` flag.
2. **Findings 2 & 3 (auto thread/mask pair & sizing):** `auto` thread count and `auto` affinity are applied only together as the measured pair. Overriding `--threads` drops the auto affinity; overriding any affinity drops `auto` threads, and supplying `--cpu-mask`/`--cpu-range` without `--threads` (or `--cpu-mask-batch`/`--cpu-range-batch` without `--threads-batch`) sizes `-t` (or `-tb`) via `_affinity_popcount` to prevent oversubscription. Documented in `serve --help` and `ggml-xdna/README.md`.
3. **Findings 4 & 5 (mask prefix & range validation):** `_coerce_cpu_affinity` now rejects uppercase `0X` prefixes (requiring optional lowercase `0x`), rejects reversed ranges (`lo > hi`), rejects out-of-bounds CPU indices (`>= 512`, matching `GGML_MAX_N_THREADS`), and validates `strict`/`batch_strict` consistently (rejecting booleans and non-`0`/`1` values).
4. **Finding 6 (`GGML_XDNA_DISABLE=1` doctor message):** `cmd_doctor` now reports that under `GGML_XDNA_DISABLE=1` the plugin self-disables at load while `serve` still sets `GGML_BACKEND_PATH`/`GGML_XDNA_*` unless `--no-xdna` is passed.
5. **Finding 7 (Qwen `--dry-run --json`):** `cmd_serve` now emits `"xdna"` and `"tuning"` in `--dry-run --json` only for `--preset inkling`, keeping `27b` and `9b` text and JSON identical to `HEAD`.
6. **Finding 8 (documentation accuracy):** Updated `ggml-xdna/README.md` and `bench/inkling/TUNING.md` to match `bench/inkling/logs/sweep/*.log` (describing pinning throughput gains as unproven/marginal within run-to-run variation, correcting `pp512` spread figures, noting that `e2e` has no unpinned baseline, and noting that live daemon verification numbers have no saved log).

### Verification

- `python3 -m unittest discover -s ggml-xdna/tests/py -v`: **274 tests OK** (includes regression tests in `ggml-xdna/tests/py/test_inkling_tuning.py` for findings 1–7).
- `python3 -m unittest discover -s bench/inkling/harness/tests -v`: **121 tests OK**.
- Default `cohercer serve --preset inkling --dry-run`: confirmed `-t 8 -C 0xff --cpu-strict 1` in emitted command.
- `cohercer serve --preset 27b --dry-run` and `9b` (text and `--json`): compared against `git show HEAD:ggml-xdna/scripts/cohercer.py` in a temporary copy; argv, env keys, text output (excluding temp `GGML_BACKEND_PATH`), and JSON key sets/values match `HEAD`.
