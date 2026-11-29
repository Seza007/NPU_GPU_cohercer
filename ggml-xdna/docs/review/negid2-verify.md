# Second-Round `negid` Fix Verification (`negid2-verify`)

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
    -DGGML_XDNA_ENABLE_XRT=ON > bench/inkling/logs/negid2/cmake_v2.log 2>&1 &&
  cmake -S ggml-xdna -B ggml-xdna/build-v3 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CPP_DIR=/home/eternal_whisker/llama.cpp-inkling \
    -DLLAMA_BUILD_BIN_DIR=/home/eternal_whisker/llama.cpp-inkling/build/bin \
    -DGGML_XDNA_ALLOW_ABI_DRIFT=ON \
    -DGGML_XDNA_ENABLE_XRT=ON > bench/inkling/logs/negid2/cmake_v3.log 2>&1 &&
  cmake --build ggml-xdna/build -j4 > bench/inkling/logs/negid2/build_v2.log 2>&1 &&
  cmake --build ggml-xdna/build-v3 -j4 > bench/inkling/logs/negid2/build_v3.log 2>&1
'
```

- **Exit status:** `0` for both configure and build in both directories (after the three minimal fixes in Section 3).
- **Compiler warnings:** `0` warnings (`grep -i "warning:" bench/inkling/logs/negid2/build_v2.log bench/inkling/logs/negid2/build_v3.log` returned no matches).

---

## 2. Full `ctest`, `test_hax_routing`, Harness Unit Tests, & `W3` Matrix

```bash
flock /tmp/inkling-model.lock bash -c '
  ctest --test-dir ggml-xdna/build --output-on-failure > bench/inkling/logs/negid2/ctest_v2.log 2>&1 &&
  ctest --test-dir ggml-xdna/build-v3 --output-on-failure > bench/inkling/logs/negid2/ctest_v3.log 2>&1 &&
  ./ggml-xdna/build/test_hax_routing > bench/inkling/logs/negid2/test_hax_routing_v2.log 2>&1 &&
  ./ggml-xdna/build-v3/test_hax_routing > bench/inkling/logs/negid2/test_hax_routing_v3.log 2>&1 &&
  (cd bench/inkling/harness && python3 -m unittest discover -s tests) > bench/inkling/logs/negid2/harness_unittest.log 2>&1 &&
  (cd bench/inkling/harness && ./run_matrix.sh --only W3) > bench/inkling/logs/negid2/run_matrix_w3.log 2>&1
'
```

### Counts & Results

| Check | Result | Details | Log |
| :--- | :--- | :--- | :--- |
| `ctest` (`ggml-xdna/build`) | **6 / 6 passed** (`100% tests passed out of 6`, `9.70 sec`) | `test_hax_routing` `0.33 sec` | `bench/inkling/logs/negid2/ctest_v2.log` |
| `ctest` (`ggml-xdna/build-v3`) | **6 / 6 passed** (`100% tests passed out of 6`, `9.61 sec`) | `test_hax_routing` `0.28 sec` | `bench/inkling/logs/negid2/ctest_v3.log` |
| `test_hax_routing` (`build`) | **279 checks, 0 failure(s)** (`RESULT: PASS`) | `pending-ids` (`stale-no-(-1)/fresh-(-1)`) & `ADD_ID` (`stale-valid/fresh-(-1)`) gated as `[note]` | `bench/inkling/logs/negid2/test_hax_routing_v2.log` |
| `test_hax_routing` (`build-v3`) | **287 checks, 0 failure(s)** (`RESULT: PASS`) | All `pending-ids` and `ADD_ID` cases executed and passed | `bench/inkling/logs/negid2/test_hax_routing_v3.log` |
| Harness unit tests (`unittest`) | **Ran 121 tests in 5.543s — OK** | All 121 passed | `bench/inkling/logs/negid2/harness_unittest.log` |
| `./run_matrix.sh --only W3` | **2 passed, 0 failed, 0 skipped, 0 deferred (2 selected)** | `W3-expert-route` (`0.5s` / `0.0s`) and `W3-expert-route-v3` (`0.3s` / `0.0s`) both `RESULT: PASS` | `bench/inkling/logs/negid2/run_matrix_w3.log` |

---

## 3. Fixes Applied (Minimal)

1. **`ggml-xdna/src/ggml-xdna.cpp:735`**: `XdnaCpuIdPatcher::patched(...)` was renamed to `needs_post_zero(...)` in `ggml-xdna/src/xdna_common.hpp:355`, causing a compile error in `flush_hax`. Updated `!patcher.patched(static_cast<size_t>(i))` to `!patcher.needs_post_zero(static_cast<size_t>(i))`.
2. **`ggml-xdna/tests/test_hax_routing.cpp:2183-2187`**: `want` in `run_pending_ids_case` is `std::vector<float>` (not `std::vector<std::vector<float>>`), causing a compile error on `expect_parity(..., got[0], want[0])`. Updated to `expect(got.size() == 1 && !want.empty(), ...)` and `expect_parity(..., got[0], want)`.
3. **`ggml-xdna/tests/test_hax_routing.cpp:2154`**: `ggml_cpy(f.ctx, f.fresh, f.src)` returns a view of `f.src` (`f.cp->view_src == f.src`), so `ggml_view_2d(f.ctx, f.cp, ...)` resolves `f.ids_view->view_src` to `f.src` rather than `f.cp`. Updated the check to `expect(f.ids_view->view_src == f.src && f.cp->view_src == f.src, "pending ids consumer reads an in-graph view")`.

---

## 4. Mutation Results

Each mutation was applied one at a time, built and tested in both `ggml-xdna/build` and `ggml-xdna/build-v3`, restored immediately via `trap`, rebuilt green, and verified clean (`rg` + `git diff`).

### Mutation (a): `flush_hax` prepares everything up front again
- **Change:** `if (any_produced)` -> `if (false && any_produced)` in `ggml-xdna/src/ggml-xdna.cpp:705`.
- **`ggml-xdna/build` (`bench/inkling/logs/negid2/mutation_a_v2.log`):** **Caught (`EXIT=1`, `279 checks, 2 failure(s)`, `RESULT: FAIL`)**:
  - `MUL_MAT_ID ids view over an in-graph producer; stale has -1, fresh does not: FAIL`
  - `MUL_MAT_ID ADD_ID stale ids and in-graph producer: -1 copies src0, valid keeps its bias row: FAIL` (`ADD_ID keeps the fresh bias row (stale unused, fresh valid): no stale expert substitution`)
  - Note: the `stale_negative=false, fresh_negative=true` direction is gated out on stock `build`.
- **`ggml-xdna/build-v3` (`bench/inkling/logs/negid2/mutation_a_v3.log`):** **Caught (`EXIT=1`, `287 checks, 2 failure(s)`, `RESULT: FAIL`)**:
  - Same two `stale_negative=true, fresh_negative=false` tests failed (`MUL_MAT_ID` pending-ids and `ADD_ID`).
  - **Not caught by the reverse-direction sub-cases in `build-v3`:** `MUL_MAT_ID ids view over an in-graph producer; stale has no -1, fresh does: PASS` and `ADD_ID -1 slots copy src0 (stale valid, fresh unused): ids come from the in-graph producer` (did not fail) — because `llama.cpp-inkling`'s CPU backend natively handles `-1` ids (zeroing skipped `MUL_MAT_ID` rows and copying `src0` for `ADD_ID`), so letting raw `-1` reach `ggml-cpu` in `build-v3` still produces the reference output.

### Mutation (b): `shadow_add_id` behaves like `MUL_MAT_ID` shadow (substitutes expert `0`)
- **Change:** `(id < 0) ? static_cast<int32_t>(n_rows) : id;` -> `(id < 0) ? 0 : id;` in `ggml-xdna/src/xdna-stage.cpp:835`.
- **`ggml-xdna/build-v3` (`bench/inkling/logs/negid2/mutation_b_v3.log`):** **Caught (`EXIT=1`, `287 checks, 1 failure(s)`, `RESULT: FAIL`)**:
  - `ADD_ID -1 slots copy src0 (stale valid, fresh unused): ids come from the in-graph producer` -> `FAIL`
  - `MUL_MAT_ID ADD_ID stale ids and in-graph producer: -1 copies src0, valid keeps its bias row: FAIL`
- **`ggml-xdna/build` (`bench/inkling/logs/negid2/mutation_b_v2.log`):** **Not caught (`EXIT=0`, `279 checks, 0 failure(s)`, `RESULT: PASS`)**:
  - In `build`, `test_add_id_negative_ids` skips the `stale valid, fresh -1` case behind `#if defined(XDNA_TEST_CPU_ACCEPTS_NEG_IDS)` and has no leaf-ids `ADD_ID` test with `-1`, so `shadow_add_id` is never exercised on stock `build` by the current test suite.

### Post-Restore Verification
- Both `ggml-xdna/build` (`post_restore_v2.log`: `279 checks, 0 failure(s)`) and `ggml-xdna/build-v3` (`post_restore_v3.log`: `287 checks, 0 failure(s)`) rebuilt and passed after restoration.

---

## 5. ASan Verification (`test_hax_routing`)

Built and ran `test_hax_routing` with `-fsanitize=address -fno-omit-frame-pointer` (`ASAN_OPTIONS=detect_leaks=0`) in temporary build directories (`/tmp/ggml-xdna-asan-v2-*` and `/tmp/ggml-xdna-asan-v3-*`, removed on exit) for both trees:

- **Stock (`llama.cpp`):** `EXIT=0`, `=== 279 checks, 0 failure(s) ===`, `RESULT: PASS`, no ASan errors (`bench/inkling/logs/negid2/asan_test_hax_routing_v2.log`).
- **Inkling (`llama.cpp-inkling`):** `EXIT=0`, `=== 287 checks, 0 failure(s) ===`, `RESULT: PASS`, no ASan errors (`bench/inkling/logs/negid2/asan_test_hax_routing_v3.log`).
