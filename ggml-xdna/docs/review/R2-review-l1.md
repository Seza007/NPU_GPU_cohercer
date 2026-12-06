# V3-R2 review (L1)

**Verdict: PASS**

## Findings

- No blocking findings. With all `GGML_XDNA_MIN_N*` variables unset, `min_n` and the override count default to zero, so `mul_mat_n_below_gate()` is false. The new gate therefore leaves the prior `supports_op` and graph routing predicates unchanged. The INFO log is also silent in this state. See `ggml-xdna/src/xdna_common.hpp:101-115` and `ggml-xdna/src/ggml-xdna.cpp:345-365,464-470,956-961,1421-1428`.
- The gate uses `src0->ne[1]`, which is N/output width for weights shaped `[K,N]`; K remains `src0->ne[0]`. This matches the stats shape convention such as `q5k_n8192_k4096`. See `ggml-xdna/src/ggml-xdna.cpp:459-470`.
- Admission and compute use the same `mul_mat_n_below_gate()` predicate for dense `MUL_MAT`. Their batch tests also use the same ACCEL batch measure and threshold. The helper checks the op kind, so it is inert for `MUL_MAT_ID`; the call sites are in the ACCEL-only admission branch and dense `MUL_MAT` graph branch, leaving IGPU routing untouched. See `ggml-xdna/src/ggml-xdna.cpp:452-470,954-970,1388-1428`.
- Parsing rejects empty, malformed, negative, overflowed, and over-limit values. Config loading already holds `g_cfg_mu`; the new warnings use direct `fprintf` rather than `XDNA_LOG`, so they do not re-enter `XdnaConfig::get()` while that mutex is held. See `ggml-xdna/src/ggml-xdna.cpp:100-119,245-289,370-382`.
- The focused test has equality-boundary cases (N=1023 refused, N=1024 claimed) and opposing K/N cases, so it detects `<` versus `<=` and use of K in the supports predicate. The prebuilt `build-v3/test_min_n_gate` ran successfully: 67 checks, 0 failures. The test calls `supports_op` rather than graph compute; graph-path coverage is from source inspection, not this test. See `ggml-xdna/tests/v2/test_min_n_gate.cpp:129-158,203-219`.

## Scope

Reviewed the requested V3-R2 changes in `ggml-xdna/src/ggml-xdna.cpp`, `ggml-xdna/src/xdna_common.hpp`, and `ggml-xdna/tests/v2/test_min_n_gate.cpp`. Ignored concurrent edits to `src/xdna-exec.cpp` and scripts. No source files were changed.
