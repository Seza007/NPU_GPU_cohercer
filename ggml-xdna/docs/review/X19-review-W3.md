# X19 review — W3 MUL_MAT_ID runtime tests

**Verdict: PASS-WITH-FIXES**

## Findings

- **MAJOR — `ggml-xdna/tests/test_hax_routing.cpp:1328`** — The negative-ID case is excluded from CPU parity/runtime fallback, although the suite title and W3 regex claim `-1 ids ... CPU parity`. W3’s required line therefore does not prove CPU behavior for skipped experts. The linked Inkling CPU implementation explicitly accepts `-1` and skips adding the row (`/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-cpu/repack.cpp:4860`); the comment claiming it dereferences `-1` is stale or refers to another implementation/path. Add an actual CPU parity case for negative IDs and retain the HAX grouping assertion.

- **MAJOR — `ggml-xdna/tests/test_hax_routing.cpp:1305`** — W3 expects all-same expert and `n_expert_used=8` as demonstrated CPU parity cases, but the current table’s `eight-token-hot` uses `n_used=1`, while `used8-view-strided` has varied IDs. The fixture has `all_same_ids` and `n_used=8` capabilities but does not combine them. Add a dedicated `n_used=8, all_same=true` case.

- **MINOR — `bench/inkling/harness/matrix.json:304`** — W3’s row requires `RESULT: PASS` and `ALL TESTS PASSED`, but `test_hax_routing` prints neither; it ends with `=== ... checks, 0 failure(s) ===`. As configured, the W3 harness will fail its regex despite ctest passing. Align the pass rules to actual output or add the promised markers.

## Cross-checks

- CMake defaults to `$HOME/llama.cpp`; `build` links `/home/eternal_whisker/llama.cpp/build/bin/libggml-cpu.so`, while `build-v3` links `/home/eternal_whisker/llama.cpp-inkling/build/bin/libggml-cpu.so`. Thus the CPU reference differs between the two build trees. The Inkling implementation in `repack.cpp` explicitly permits `i02 == -1` and skips it, so the worker’s blanket segfault claim is not supported for this configured Inkling build.
- Inkling model source uses `ggml_mul_mat_id_ext` for expert routing, but no negative-ID emission was established from source in this review. XDNA grouping ignores `-1`; when T2 is unavailable, HAX/CPU fallback can receive the original IDs. A crash risk remains possible for the default `llama.cpp` CPU build until its implementation is checked; it is not established for Inkling’s configured implementation. The negative-ID runtime test should determine the actual supported behavior.
- Assertions generally execute actual device supports-op, graph compute, counters, and CPU parity. `json_u64` returns zero for missing/malformed keys, so counter checks can falsely pass if the stats file/key is absent; make parse failures explicit. The required summary lines are printed as expected by the binary, but the output also lacks the two generic W3 markers.
- `ctest --test-dir ggml-xdna/build --output-on-failure`: 6/6 pass. `ctest --test-dir ggml-xdna/build-v3 --output-on-failure`: 6/6 pass. Available memory was 15 GiB before running. The test’s relative parity tolerance is 1e-5 times max reference magnitude; no observed failures/flakiness in these runs.
