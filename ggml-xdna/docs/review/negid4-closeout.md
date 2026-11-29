# negid4 Closeout: Gate `XdnaCpuIdPatcher` on Linked `ggml-cpu` `-1` Support

## Changes

1. **Shared fail-safe CMake detection (`ggml-xdna/CMakeLists.txt`, `ggml-xdna/tests/CMakeLists.txt`, `ggml-xdna/tests/test_hax_routing.cpp`):**
   - Moved the `i02 == -1` source detection from `ggml-xdna/tests/CMakeLists.txt` to `ggml-xdna/CMakeLists.txt`.
   - Detection now requires **both** `${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/ggml-cpu.c` and `${LLAMA_CPP_DIR}/ggml/src/ggml-cpu/repack.cpp` to exist and contain `i02 == -1`. If either file is missing or lacks the check, `GGML_XDNA_CPU_ACCEPTS_NEG_IDS` remains `FALSE` (fail-safe: patching stays enabled).
   - When `GGML_XDNA_CPU_ACCEPTS_NEG_IDS` is `TRUE`, `ggml-xdna-objs` defines `GGML_XDNA_CPU_ACCEPTS_NEG_IDS=1` as a `PUBLIC` compile definition shared by `ggml-xdna` and all test targets.
   - Updated `ggml-xdna/tests/test_hax_routing.cpp` to use `GGML_XDNA_CPU_ACCEPTS_NEG_IDS` instead of `XDNA_TEST_CPU_ACCEPTS_NEG_IDS`.

2. **Compile out `XdnaCpuIdPatcher` on `v3` (`ggml-xdna/src/xdna_common.hpp`, `ggml-xdna/src/xdna-stage.cpp`, `ggml-xdna/src/ggml-xdna.cpp`, `ggml-xdna/src/xdna-exec.cpp`):**
   - Guarded `XdnaCpuIdPatcher` declaration (`xdna_common.hpp`), implementation and patcher-only helpers (`xdna-stage.cpp`), `flush_hax` node-splitting/patching (`ggml-xdna.cpp`), and `recompute_single_node_on_cpu` patching (`xdna-exec.cpp`) behind `#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)`.
   - When `GGML_XDNA_CPU_ACCEPTS_NEG_IDS=1` (`build-v3`), `flush_hax` dispatches `[start, end)` in a single `ggml_backend_graph_compute` call with no extra graph splits or `ADD_ID` bias copies, and `recompute_single_node_on_cpu` dispatches `dst` directly.
   - NPU-path zeroing (`xdna_zero_negative_id_rows`, `xdna_zero_out_of_range_id_rows` in `xdna-stage.cpp` and `xdna-exec.cpp`) remains unconditionally compiled and active on both trees.

3. **X24 B1 resolution (`ggml-xdna/docs/review/X24-review-negid3.md`):**
   - Appended `## Resolution` documenting that B1 is accepted as out of scope and not to be fixed (only `llama.cpp-inkling` produces `-1` ids via `llama-moe-cache` `cpu_map` and its CPU handles them; stock `llama.cpp` has no such producer; `ggml_backend_xdna_device_supports_op` is unchanged).

4. **Stray tracked stats file cleanup (`.gitignore`, repo root):**
   - Deleted `test_hax_routing_stats.json` at repo root and added `test_hax_routing_stats.json` to `.gitignore`.

## Verification (no model run)

Logs stored in `bench/inkling/logs/negid4/`:

- **CMake + builds (`-j4`, inside `flock /tmp/inkling-model.lock`):**
  - `ggml-xdna/build` (stock `~/llama.cpp`): `cmake_build.log`, `compile_build.log` — exit 0, `-- ggml-xdna: linked ggml-cpu rejects -1 MUL_MAT_ID ids (CPU fallback patcher enabled)`.
  - `ggml-xdna/build-v3` (inkling `~/llama.cpp-inkling`): `cmake_build_v3.log`, `compile_build_v3.log` — exit 0, `-- ggml-xdna: linked ggml-cpu accepts -1 MUL_MAT_ID ids (CPU fallback patcher disabled)`.
- **Build flags & `nm -C` symbol check (`symbols_check.log`):**
  - `ggml-xdna/build`: `GGML_XDNA_CPU_ACCEPTS_NEG_IDS` absent from `flags.make`; `nm -C ggml-xdna/build/libggml-xdna.so` shows `XdnaCpuIdPatcher::{prepare,shadow_add_id,shadow_mul_mat_id,zero_skipped_rows}` and `xdna_zero_{negative,out_of_range}_id_rows`.
  - `ggml-xdna/build-v3`: `-DGGML_XDNA_CPU_ACCEPTS_NEG_IDS=1` present in `ggml-xdna-objs.dir/flags.make` and `test_hax_routing.dir/flags.make`; `nm -C ggml-xdna/build-v3/libggml-xdna.so` has zero `XdnaCpuIdPatcher` symbols while retaining `xdna_zero_negative_id_rows` and `xdna_zero_out_of_range_id_rows`.
- **CTest:**
  - `ctest --test-dir ggml-xdna/build --output-on-failure` (`ctest_build.log`): **6/6 passed** (`test_hax_routing`: **311 checks, 0 failures**).
  - `ctest --test-dir ggml-xdna/build-v3 --output-on-failure` (`ctest_build_v3.log`): **6/6 passed** (`test_hax_routing`: **311 checks, 0 failures**).
- **Harness unit tests (`harness_unit.log`):**
  - `python3 -m unittest discover -s tests -v`: **Ran 121 tests in 5.549s — OK**.
- **Matrix `W3` (`matrix_w3.log`):**
  - `./run_matrix.sh --only W3 --verbose`: **2 passed, 0 failed, 0 skipped, 0 deferred (2 selected)** (`W3-expert-route` and `W3-expert-route-v3`, `test_hax_routing` **311 checks, 0 failures**; `test_seq_validator` **34742 checks, 0 failures**).
