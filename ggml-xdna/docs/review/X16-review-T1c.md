# X16 review: T1c Inkling harness

Scope: read-only review of `bench/inkling/harness/`, the v2 plan, and existing scheduler logs. Ran the requested Python self-tests and `./run_matrix.sh --dry-run`; no model-loading command ran.

## Findings

- **MAJOR — `bench/inkling/harness/matrix.json:13-60` (W0-baseline-mem):** The active P0 row does not meet plan acceptance. It takes only two repetitions for most cases (and one for `-ot`), samples current memory/GTT rather than peak GTT/RSS/locked memory/paging, and checks for generic strings instead of ownership, no paging/OOM/throttling, >=1 GiB reserve and <=10.5 GiB GTT. `GTT_USED unavailable` still satisfies the required `GTT_USED` pattern. Thus the row can pass without measurements that plan P0 requires. **Fix:** collect three or more matched repetitions and medians, fail when required instrumentation is unavailable, and gate measured reserve, high-water GTT, paging and placement evidence.

- **MAJOR — `bench/inkling/harness/check_placement.py:35,58-68,79-95`; `matrix.json` V1-placement row:** The log parser correctly matches the observed debug-line shape (`node #136 (MUL_MAT_ID): ffn_moe_gate_up-0 ... [ CPU ]`) and backend truncation to `Vulka`; it fails absent nodes and CPU placement. However, the row's 0-19 layer range and generic requirement for at least one matching node per layer do not prove all expected expert operations/layers were observed. Existing model log shows additional expert layers beyond 19. A truncated/partial run can pass if every checked layer emits one matching node. **Fix:** derive expected layer/op inventory from the actual model and require each expected kind, with an explicit successful complete-run marker and relevant scaled-op evidence.

- **MINOR — `bench/inkling/harness/check_greedy_match.py:1-4,62-83`:** The row's exact detokenized-text comparison is honestly documented and avoids a false token-ID claim, but it does not establish token-ID equality. A text serializer can map distinct token sequences to identical text. **Fix:** either obtain token IDs from a stable artifact or keep the acceptance label explicitly at transcript equality (do not call it token match).

- **MINOR — `bench/inkling/harness/matrix_runner.py:143-160`; `harness_guarded_run.sh:13-40`:** Lock order and exit handling are sound: model flock wraps guard, and guard exit 77 is converted to SKIP; command status otherwise propagates through `exec`. There remains an unavoidable interval between MemAvailable sampling and starting the child, during which unrelated processes can consume memory. The model lock only coordinates harness participants. **Fix:** document this as a cooperative guard and, if hard assurance is required, reserve memory or recheck in the model launcher immediately before allocation.

- **MAJOR — `bench/inkling/harness/matrix.json` W3 row (src34-coverage) and `ggml-xdna/tests/test_hax_routing.cpp`:** The reported W3 FAIL is correct. The source file contains no `MUL_MAT_ID`, `src[3]`, or `src[4]` references, so the required grep has no matches and returns nonzero; this is not a vacuous pass. The test may still exercise behavior indirectly, but it does not substantiate the row's claimed batching/alias coverage. **Fix:** add named runtime tests for MUL_MAT_ID batching and src[3]/src[4] semantics, and assert their result summaries rather than grepping source.

## Verification

- `python3 -m unittest discover -s tests`: **71 passed**.
- `./run_matrix.sh --dry-run`: completed; 16 selected checks, nothing executed.
- `W1`, `W2`, `W7-live-run`, and `W8-speed-gate` are labeled deferred and excluded from pass/fail accounting.
- Quality gate math is consistent with G-K3: KLD threshold, ratio converted to percentage dPPL, and top-1 threshold are applied in the documented directions. Reports checker fails on absent required rows. These checks do not resolve P0 instrumentation gaps or prove P1 runtime coverage.

## Verdict

**FAIL** — W3 correctly fails for missing explicit coverage, and the active P0/P1 acceptance rows still permit incomplete evidence to pass.
