# W3 Routing Tests Verification (`test_hax_routing`)

**Branch:** `dev/inkling2-npu-2026-11-29` (HEAD `73a9a91`)  
**Builds verified:**
- `ggml-xdna/build` (v2 / stock `/home/eternal_whisker/llama.cpp`, commit `ece963f41b0b`)
- `ggml-xdna/build-v3` (v3 / `/home/eternal_whisker/llama.cpp-inkling`, commit `115deee8`)

---

## 1. CMake Re-configure & `XDNA_TEST_CPU_ACCEPTS_NEG_IDS`

Both build directories were re-configured with their existing cache flags preserved:

```bash
cmake -S ggml-xdna -B ggml-xdna/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/home/eternal_whisker/llama.cpp \
  -DLLAMA_BUILD_BIN_DIR=/home/eternal_whisker/llama.cpp/build/bin \
  -DGGML_XDNA_ALLOW_ABI_DRIFT=ON \
  -DGGML_XDNA_ENABLE_XRT=ON

cmake -S ggml-xdna -B ggml-xdna/build-v3 \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/home/eternal_whisker/llama.cpp-inkling \
  -DLLAMA_BUILD_BIN_DIR=/home/eternal_whisker/llama.cpp-inkling/build/bin \
  -DGGML_XDNA_ALLOW_ABI_DRIFT=ON \
  -DGGML_XDNA_ENABLE_XRT=ON
```

Configure output & `flags.make` confirmed `XDNA_TEST_CPU_ACCEPTS_NEG_IDS=1` is set **for `build-v3` only**:
- `ggml-xdna/build`: `-- ggml-xdna: linked ggml-cpu rejects -1 MUL_MAT_ID ids (KNOWN-BUG expected)` (no `XDNA_TEST_CPU_ACCEPTS_NEG_IDS` in `ggml-xdna/build/CMakeFiles/test_hax_routing.dir/flags.make`)
- `ggml-xdna/build-v3`: `-- ggml-xdna: linked ggml-cpu accepts -1 MUL_MAT_ID ids (CPU parity enabled)` (`-DXDNA_TEST_CPU_ACCEPTS_NEG_IDS=1` present in `ggml-xdna/build-v3/CMakeFiles/test_hax_routing.dir/flags.make`)

---

## 2. Build & Test Runs (under `flock /tmp/inkling-model.lock`, `-j4`)

Initial `ctest` on `ggml-xdna/build` hung inside `test_hax_routing`'s forked `-1`-id child probe (`futex_do_wait` in the child after parent threads were already created by Vulkan/XRT/threadpool). After fixing the test probe (Section 4), both builds were rebuilt and run under `flock /tmp/inkling-model.lock`:

```bash
flock /tmp/inkling-model.lock bash -c '
  cmake --build ggml-xdna/build -j4 --target test_hax_routing &&
  cmake --build ggml-xdna/build-v3 -j4 --target test_hax_routing &&
  ctest --test-dir ggml-xdna/build --output-on-failure > bench/inkling/logs/w3/ctest_v2.log 2>&1
  ctest --test-dir ggml-xdna/build-v3 --output-on-failure > bench/inkling/logs/w3/ctest_v3.log 2>&1
  ./ggml-xdna/build/test_hax_routing > bench/inkling/logs/w3/test_hax_routing_v2.log 2>&1
  ./ggml-xdna/build-v3/test_hax_routing > bench/inkling/logs/w3/test_hax_routing_v3.log 2>&1
'
```

### Pass Counts per Build

| Build | CTest Result | `test_hax_routing` Time | `test_hax_routing` Checks | `RESULT: PASS` Printed? | Log Files |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ggml-xdna/build` (stock) | **6 / 6 passed** (`100% tests passed out of 6`, 9.61s) | 0.28s | `253 checks, 0 failure(s)` | Yes | `bench/inkling/logs/w3/ctest_v2.log`, `bench/inkling/logs/w3/test_hax_routing_v2.log` |
| `ggml-xdna/build-v3` (inkling) | **6 / 6 passed** (`100% tests passed out of 6`, 9.59s) | 0.25s | `262 checks, 0 failure(s)` | Yes | `bench/inkling/logs/w3/ctest_v3.log`, `bench/inkling/logs/w3/test_hax_routing_v3.log` |

---

## 3. W3 `matrix.json` Regex Verification

All 11 `pass.all` regexes from `W3-expert-route` in `bench/inkling/harness/matrix.json` were checked against the captured outputs:

| # | `W3-expert-route` Regex | `build` (stock) | `build-v3` (inkling) | Notes |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `=== \d+ checks, 0 failure\(s\) ===` | MATCH | MATCH | `253` (v2) / `262` (v3) |
| 2 | `RESULT: PASS` | MATCH | MATCH | Printed at end of both runs |
| 3 | `\[test\] MUL_MAT_ID supports_op routing: plain accept, ids required, ACCEL M gate: PASS` | MATCH | MATCH | |
| 4 | `\[test\] MUL_MAT_ID src\[3\] weight scale rejected: PASS` | MATCH | MATCH | |
| 5 | `\[test\] MUL_MAT_ID src\[4\] activation scale rejected: PASS` | MATCH | MATCH | |
| 6 | `\[test\] MUL_MAT_ID graph fallback counters: plain node above/below threshold: PASS` | MATCH | MATCH | |
| 7 | `\[test\] MUL_MAT_ID scaled graph \(src\[3\]\+src\[4\]\): HAX route, parity with CPU: PASS` | MATCH | MATCH | |
| 8 | `\[test\] MUL_MAT_ID two MUL_MAT_ID nodes share weights: fallback counters and CPU parity: PASS` | MATCH | MATCH | |
| 9 | `\[test\] MUL_MAT_ID token counts, expert counts, -1 ids, ids view, strided activations: CPU parity: PASS` | MATCH | MATCH | |
| 10 | `\[test\] MUL_MAT_ID src\[3\]/src\[4\] scale layouts, dtypes, zero shapes, off/auto/accel routing: PASS` | MATCH | MATCH | |
| 11 | `\[test\] MUL_MAT_ID neg-ids-stock-cpu: KNOWN-BUG \(aborts in CPU fallback\)` | MATCH | NO MATCH | Expected: v2 reports stock `KNOWN-BUG`; v3 executes `-1` id CPU parity instead |

---

## 4. Fixes Made

1. **`ggml-xdna/tests/test_hax_routing.cpp` (`probe_neg_ids` / `main`)**:
   - **Root cause:** In the `!defined(XDNA_TEST_CPU_ACCEPTS_NEG_IDS)` (stock) build, `probe_neg_ids()` called `fork()` after Vulkan/RADV, XRT, and `ggml-cpu` threadpools had spawned background threads, and then ran non-async-signal-safe `ggml_backend_cpu_init()` / `moe_compute()` directly in the child. The child deadlocked in `futex_do_wait` while the parent blocked in `waitpid`.
   - **Fix:** Added a `--probe-neg-ids` mode (`run_neg_id_probe_child()`) handled at the start of `main(int argc, char ** argv)` before any threads are created, and updated `probe_neg_ids()` to `fork()` + `execv("/proc/self/exe", ["--probe-neg-ids"])` so the probe runs in a clean single-threaded process.
   - No files under `ggml-xdna/src/` were modified.

2. **`bench/inkling/harness/matrix.json` (`W3-expert-route-v3`)**:
   - Added a separate `W3-expert-route-v3` row running `{XDNA_BUILD_V3}/test_hax_routing` and `{XDNA_BUILD_V3}/test_seq_validator`, retaining the original `W3-expert-route` stock row.
   - `W3-expert-route-v3` asserts the 10 matching `all` regexes and puts `\[test\] MUL_MAT_ID neg-ids-stock-cpu: KNOWN-BUG` in `none`.

### Harness Verification
- `python3 -m unittest discover -s tests` (in `bench/inkling/harness`): **Ran 121 tests in 5.547s — OK**
- `./run_matrix.sh --dry-run`: **17 selected check(s)**, clean dry-run.
- `flock /tmp/inkling-model.lock bash -c 'cd bench/inkling/harness && ./run_matrix.sh --only W3'`: **2 passed, 0 failed, 0 skipped, 0 deferred** (`W3-expert-route` and `W3-expert-route-v3` both `RESULT: PASS`).

---

## 5. B3 Benchmark Logs Status (Read-Only)

- **`bench/inkling/logs/b3_warmup.log`**: **Completed** (`rc=0`, `STATUS OK`).
  - Command: `/home/eternal_whisker/llama.cpp-inkling/build/bin/llama-bench -m /home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf -o json -ngl 99 -p 64 -n 16 -r 1`
  - `MemAvailable at start=18567560 kB`
  - `n_prompt=64`: `avg_ts = 40.008537` t/s (`avg_ns = 1599658608`)
  - `n_gen=16`: `avg_ts = 10.159648` t/s (`avg_ns = 1574857772`)
  - Memory: `ru_maxrss_MiB=11132`, `peak_VmRSS_MiB=11133`, `peak_RssAnon_MiB=11078`, `peak_RssFile_MiB=55`, `peak_GTT_MiB=4925`.
- **`bench/inkling/logs/b3_a_ngl99.log`**: **Did NOT complete** (2 lines / 208 bytes only).
  - Contains only `MemAvailable at start=18615944 kB waited=0s` and `CMD: /home/eternal_whisker/llama.cpp-inkling/build/bin/llama-bench -m /home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf -o json -ngl 99 -p 512 -n 128 -r 5`.
  - No samples, no JSON output, and no `rc=` / `STATUS` footer were recorded.
