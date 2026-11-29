# Negative `MUL_MAT_ID` Expert ID Fix Verification (`negid-verify`)

**Branch:** `dev/inkling2-npu-2026-11-29`
**Builds verified:**
- `ggml-xdna/build` (stock `/home/eternal_whisker/llama.cpp`)
- `ggml-xdna/build-v3` (inkling `/home/eternal_whisker/llama.cpp-inkling`)

---

## 1. CMake Re-configure & Build (`-j4` under `flock /tmp/inkling-model.lock`)

```bash
flock /tmp/inkling-model.lock bash -c '
  cmake -S ggml-xdna -B ggml-xdna/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR=/home/eternal_whisker/llama.cpp \
    -DLLAMA_BUILD_BIN_DIR=/home/eternal_whisker/llama.cpp/build/bin \
    -DGGML_XDNA_ALLOW_ABI_DRIFT=ON \
    -DGGML_XDNA_ENABLE_XRT=ON > bench/inkling/logs/negid/cmake_v2.log 2>&1 &&
  cmake -S ggml-xdna -B ggml-xdna/build-v3 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR=/home/eternal_whisker/llama.cpp-inkling \
    -DLLAMA_BUILD_BIN_DIR=/home/eternal_whisker/llama.cpp-inkling/build/bin \
    -DGGML_XDNA_ALLOW_ABI_DRIFT=ON \
    -DGGML_XDNA_ENABLE_XRT=ON > bench/inkling/logs/negid/cmake_v3.log 2>&1 &&
  cmake --build ggml-xdna/build -j4 > bench/inkling/logs/negid/build_v2.log 2>&1 &&
  cmake --build ggml-xdna/build-v3 -j4 > bench/inkling/logs/negid/build_v3.log 2>&1
'
```

- **Exit status:** `0` for both configure and build in both directories.
- **Compiler warnings:** `0` warnings (`grep -i "warning:"` returned no matches in `build_v2.log` or `build_v3.log`).

---

## 2. Full `ctest`, `test_hax_routing`, & Harness Verification

```bash
flock /tmp/inkling-model.lock bash -c '
  ctest --test-dir ggml-xdna/build --output-on-failure > bench/inkling/logs/negid/ctest_v2.log 2>&1
  ctest --test-dir ggml-xdna/build-v3 --output-on-failure > bench/inkling/logs/negid/ctest_v3.log 2>&1
  ./ggml-xdna/build/test_hax_routing > bench/inkling/logs/negid/test_hax_routing_v2.log 2>&1
  ./ggml-xdna/build-v3/test_hax_routing > bench/inkling/logs/negid/test_hax_routing_v3.log 2>&1
  (cd bench/inkling/harness && python3 -m unittest discover -s tests) > bench/inkling/logs/negid/harness_unittest.log 2>&1
  (cd bench/inkling/harness && ./run_matrix.sh --only W3) > bench/inkling/logs/negid/run_matrix_w3.log 2>&1
'
```

### Counts & Results

| Check | Result | Details | Log |
| :--- | :--- | :--- | :--- |
| `ctest` (`ggml-xdna/build`) | **6 / 6 passed** (`100% tests passed out of 6`, `9.65 sec`) | `test_hax_routing` `0.30 sec` | `bench/inkling/logs/negid/ctest_v2.log` |
| `ctest` (`ggml-xdna/build-v3`) | **6 / 6 passed** (`100% tests passed out of 6`, `9.61 sec`) | `test_hax_routing` `0.26 sec` | `bench/inkling/logs/negid/ctest_v3.log` |
| `test_hax_routing` (`build`) | **264 checks, 0 failure(s)** (`RESULT: PASS`) | `neg-ids: PASS` present | `bench/inkling/logs/negid/test_hax_routing_v2.log` |
| `test_hax_routing` (`build-v3`) | **264 checks, 0 failure(s)** (`RESULT: PASS`) | `neg-ids: PASS` present | `bench/inkling/logs/negid/test_hax_routing_v3.log` |
| Harness unit tests (`unittest`) | **Ran 121 tests in 5.554s — OK** | All 121 passed | `bench/inkling/logs/negid/harness_unittest.log` |
| `./run_matrix.sh --only W3` | **2 passed, 0 failed, 0 skipped, 0 deferred (2 selected)** | `W3-expert-route` (`0.4s`) and `W3-expert-route-v3` (`0.3s`) both `RESULT: PASS` | `bench/inkling/logs/negid/run_matrix_w3.log` |

### `neg-ids` Lines Observed

- **Both builds (`build` and `build-v3`):**
  ```
  [test] MUL_MAT_ID neg-ids: PASS (unused -1 slots never reach the CPU; skipped rows zeroed, rest matches reference)
  ```
- **Raw stock-CPU `[note]` line (`ggml-xdna/build`):**
  ```
    [note] raw stock ggml-cpu on -1 ids: leaves rows unwritten (src/ keeps these ids off the CPU fallback)
  ```

---

## 3. Fixes Needed

None. All builds, `ctest` suites, `test_hax_routing` checks, harness unit tests, and W3 matrix rows compiled cleanly and passed on the first run.

---

## 4. Mutation Test (Proving `test_hax_routing` Catches the Bug)

- **Target:** `node_needs_id_patch()` in `ggml-xdna/src/xdna-stage.cpp` (temporarily forced to `return false && ...` in the stock `ggml-xdna/build` target `test_hax_routing`, then restored immediately in the same `try/finally` block).
- **Mutated run (`./ggml-xdna/build/test_hax_routing`):**
  - **Crashed with `EXIT=-11` (`SIGSEGV`)** right after `[test] MUL_MAT_ID two MUL_MAT_ID nodes share weights: fallback counters and CPU parity: PASS`, inside the `-1` id test before `neg-ids: PASS` could be reached (`bench/inkling/logs/negid/mutation_v2.log`).
- **Restored & rebuilt (`ggml-xdna/build`):**
  - `./ggml-xdna/build/test_hax_routing` exited `0` with `=== 264 checks, 0 failure(s) ===` and `RESULT: PASS` (`bench/inkling/logs/negid/post_restore_v2.log`).
- **Diff check:** `git diff --stat ggml-xdna/src/xdna-stage.cpp` and `rg -n "return false &&" ggml-xdna/src/` confirmed no temporary change remains.

---

## 5. ASan Verification (`test_hax_routing`)

`valgrind` is not installed on this host, so `test_hax_routing` was built and run with AddressSanitizer (`-fsanitize=address -fno-omit-frame-pointer`, `ASAN_OPTIONS=detect_leaks=0`) in a temporary build directory (`/tmp/ggml-xdna-asan-$$`, removed on exit) against stock `/home/eternal_whisker/llama.cpp`:

- **Exit status:** `0` (`=== 264 checks, 0 failure(s) ===`, `RESULT: PASS`, no ASan errors).
- **Log:** `bench/inkling/logs/negid/asan_test_hax_routing.log`.
