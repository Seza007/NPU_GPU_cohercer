# Third-Round `negid` Fix Verification (`negid3-verify`)

**Branch:** `dev/inkling2-npu-2026-11-29`
**Builds verified:**
- `ggml-xdna/build` (stock `/home/eternal_whisker/llama.cpp`)
- `ggml-xdna/build-v3` (inkling `/home/eternal_whisker/llama.cpp-inkling`)

---

## 1. CMake Re-configure & Build (`-j4` under `flock /tmp/inkling-model.lock`)

```bash
mkdir -p bench/inkling/logs/negid3 && flock /tmp/inkling-model.lock bash -c '
  cmake -S ggml-xdna -B ggml-xdna/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR=/home/eternal_whisker/llama.cpp \
    -DLLAMA_BUILD_BIN_DIR=/home/eternal_whisker/llama.cpp/build/bin \
    -DGGML_XDNA_ALLOW_ABI_DRIFT=ON \
    -DGGML_XDNA_ENABLE_XRT=ON > bench/inkling/logs/negid3/cmake_v2.log 2>&1 &&
  cmake -S ggml-xdna -B ggml-xdna/build-v3 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR=/home/eternal_whisker/llama.cpp-inkling \
    -DLLAMA_BUILD_BIN_DIR=/home/eternal_whisker/llama.cpp-inkling/build/bin \
    -DGGML_XDNA_ALLOW_ABI_DRIFT=ON \
    -DGGML_XDNA_ENABLE_XRT=ON > bench/inkling/logs/negid3/cmake_v3.log 2>&1 &&
  cmake --build ggml-xdna/build -j4 > bench/inkling/logs/negid3/build_v2.log 2>&1 &&
  cmake --build ggml-xdna/build-v3 -j4 > bench/inkling/logs/negid3/build_v3.log 2>&1
'
```

- **Exit status:** `0` for both configure and build in both directories (no source or test fixes required).
- **Compiler warnings:** `0` warnings (`grep -i "warning:" bench/inkling/logs/negid3/build_v2.log bench/inkling/logs/negid3/build_v3.log` returned no matches).

---

## 2. Full `ctest`, `test_hax_routing`, Harness Unit Tests, & `W3` Matrix

```bash
flock /tmp/inkling-model.lock bash -c '
  ctest --test-dir ggml-xdna/build --output-on-failure > bench/inkling/logs/negid3/ctest_v2.log 2>&1 &&
  ctest --test-dir ggml-xdna/build-v3 --output-on-failure > bench/inkling/logs/negid3/ctest_v3.log 2>&1 &&
  ./ggml-xdna/build/test_hax_routing > bench/inkling/logs/negid3/test_hax_routing_v2.log 2>&1 &&
  ./ggml-xdna/build-v3/test_hax_routing > bench/inkling/logs/negid3/test_hax_routing_v3.log 2>&1 &&
  (cd bench/inkling/harness && python3 -m unittest discover -s tests) > bench/inkling/logs/negid3/harness_unittest.log 2>&1 &&
  (cd bench/inkling/harness && ./run_matrix.sh --only W3) > bench/inkling/logs/negid3/run_matrix_w3.log 2>&1
'
```

### Counts & Results

| Check | Result | Details | Log |
| :--- | :--- | :--- | :--- |
| `ctest` (`ggml-xdna/build`) | **6 / 6 passed** (`100% tests passed out of 6`, `9.67 sec`) | `test_hax_routing` `0.33 sec` | `bench/inkling/logs/negid3/ctest_v2.log` |
| `ctest` (`ggml-xdna/build-v3`) | **6 / 6 passed** (`100% tests passed out of 6`, `9.63 sec`) | `test_hax_routing` `0.29 sec` | `bench/inkling/logs/negid3/ctest_v3.log` |
| `test_hax_routing` (`build`) | **311 checks, 0 failure(s)** (`RESULT: PASS`) | All T1-T4, pending-ids, and ADD_ID cases executed and passed | `bench/inkling/logs/negid3/test_hax_routing_v2.log` |
| `test_hax_routing` (`build-v3`) | **311 checks, 0 failure(s)** (`RESULT: PASS`) | All T1-T4, pending-ids, and ADD_ID cases executed and passed | `bench/inkling/logs/negid3/test_hax_routing_v3.log` |
| Harness unit tests (`unittest`) | **Ran 121 tests in 5.544s — OK** | All 121 passed | `bench/inkling/logs/negid3/harness_unittest.log` |
| `./run_matrix.sh --only W3` | **2 passed, 0 failed, 0 skipped, 0 deferred (2 selected)** | `W3-expert-route` (`0.3s` / `0.0s`) and `W3-expert-route-v3` (`0.3s` / `0.0s`) both `RESULT: PASS` | `bench/inkling/logs/negid3/run_matrix_w3.log` |

---

## 3. Fixes Applied

None — both trees configured, built cleanly with 0 warnings, and passed all checks on the first run.

---

## 4. Fail-Before & Mutation Proof (Temp Copies Only)

All experiments were run in isolated `/tmp/negid3-*` directories (`rsync` excluding `build`/`build-v3`, cleaned up via `trap`); the working tree was never mutated.

### A. Committed `HEAD` `ggml-xdna/src/*` + Current `tests/test_hax_routing.cpp`

Copied `ggml-xdna` to `/tmp/negid3-head-*`, replaced `src/*` with `git show HEAD:ggml-xdna/src/<file>`, and built/ran `test_hax_routing` against both llama trees:

- **Compile:** Both `v2` and `v3` compiled cleanly (`head_build_v2.log`, `head_build_v3.log`) because the new tests use no new `src/` API.
- **Stock (`v2`, `bench/inkling/logs/negid3/fail_before_head_v2.log`):** **Crashed (`EXIT=139`, `SIGSEGV`)** immediately at `test_mul_mat_id_neg_ids` (after `two MUL_MAT_ID nodes share weights`), because committed `HEAD` `src` performs no `-1` id patching and stock `ggml-cpu` indexes with raw `-1`.
- **Inkling (`v3`, `bench/inkling/logs/negid3/fail_before_head_v3.log`):** `EXIT=0` (`311 checks, 0 failure(s)`, `RESULT: PASS`), because `llama.cpp-inkling`'s CPU backend natively handles `-1` ids in `MUL_MAT_ID` and `ADD_ID` and `HEAD` `src` had no `XdnaCpuIdPatcher` to mis-patch anything.

### B. Mutated `flush_hax`: `patcher.prepare(node)` Called Before `compute_upto(i, &st)`

In a temp copy (`/tmp/negid3-mut-*`), swapped lines 706-716 of `ggml-xdna/src/ggml-xdna.cpp` inside `flush_hax` so `patcher.prepare(node)` runs before `compute_upto(i, &st)` dispatches the preceding segment:

- **Stock (`v2`, `bench/inkling/logs/negid3/fail_before_mut_v2.log`):** **Caught (`EXIT=139`, `SIGSEGV`)**:
  - `MUL_MAT_ID ids view over an in-graph producer; stale has -1, fresh does not: FAIL` (`pending ids (fresh values, not the poisoned ones) match the CPU reference`)
  - Next test (`MUL_MAT_ID ids view over an in-graph producer; stale has no -1, fresh does`): `prepare()` scanned the stale non-negative buffer before the producer ran, saw no `-1`, and let fresh `-1` reach stock `ggml-cpu` raw, causing `SIGSEGV`.
- **Inkling (`v3`, `bench/inkling/logs/negid3/fail_before_mut_v3.log`):** **Caught (`EXIT=1`, `311 checks, 3 failure(s)`, `RESULT: FAIL`)**:
  - `MUL_MAT_ID ids view over an in-graph producer; stale has -1, fresh does not: FAIL` (`pending ids (fresh values, not the poisoned ones) match the CPU reference`)
  - `MUL_MAT_ID ADD_ID stale ids and in-graph producer: -1 copies src0, valid keeps its bias row: FAIL` (`ADD_ID keeps the fresh bias row (stale unused, fresh valid): no stale expert substitution`)
  - `MUL_MAT_ID ADD_ID bias produced in-run: snapshot taken after the producer: FAIL` (`ADD_ID in-run bias snapshot sees the scaled values`, T4)

---

## 5. ASan Verification (`test_hax_routing`)

Built and ran `test_hax_routing` with `-DCMAKE_BUILD_TYPE=RelWithDebInfo -fsanitize=address -fno-omit-frame-pointer` (`ASAN_OPTIONS=detect_leaks=0`) in a temporary directory (`/tmp/negid3-asan-*`, removed on exit) for both trees:

- **Stock (`llama.cpp`, `bench/inkling/logs/negid3/asan_test_hax_routing_v2.log`):** `EXIT=0`, `=== 311 checks, 0 failure(s) ===`, `RESULT: PASS`, no ASan errors.
- **Inkling (`llama.cpp-inkling`, `bench/inkling/logs/negid3/asan_test_hax_routing_v3.log`):** `EXIT=0`, `=== 311 checks, 0 failure(s) ===`, `RESULT: PASS`, no ASan errors.
