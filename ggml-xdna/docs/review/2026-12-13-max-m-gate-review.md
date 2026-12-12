# Review: per-dtype T1 max-M gate

**Verdict: fix-then-merge**

## Findings

- **P2 — `ggml-xdna/src/ggml-xdna.cpp:1016-1017` — Non-ACCEL batched matmuls gate on the product of batch axes.** `M` is `compute_effective_batch(node)` when `cfg.accel_mode` is false; for dense `MUL_MAT` that returns `src1->ne[1] * src1->ne[2] * src1->ne[3]`, while the documented gate dimension is `src1->ne[1]`. A batched/broadcast matmul with `src1->ne[1] <= max_m` can therefore be diverted to HAX solely because its batch axes make the product exceed the limit. For example, `ne[1]=1, ne[2]=32, ne[3]=1` and a limit of 1 may be gated at the threshold even though each matmul has M=1. Use the documented token-row dimension for the predicate or explicitly scope this gate to ACCEL mode.
- **P2 — `ggml-xdna/scripts/cohercer.py:5796` — Diff base is ahead of the feature branch.** The feature commits are based on `f880a15`, while local `dev/v2-parallel` points to `a8c8442` and includes two later merge commits. Consequently, the requested `git diff dev/v2-parallel..HEAD` shows unrelated removals, including cohercer's sleep inhibitor and transcript-to-agent-trace files. If this tree diff is used as the patch or the branch is merged without reconciling the intended base, those merged changes can be lost (including suspend protection for long model runs). Rebase/merge the current dev tip into the feature branch, or review the actual PR merge-base diff, before treating this range as the mergeable change set. The two max-M commits themselves only add/change the gate files and do not contain those removals.

## Gate review

Apart from the non-ACCEL batch-dimension issue above, parsing reuses the strict bounded integer parser: malformed, negative, trailing-junk, and overflowing values are ignored; a valid per-dtype zero overrides a nonzero global limit. In ACCEL mode, the gate receives `src1->ne[1]` through `compute_accel_batch`; batch axes remain independent/broadcast dimensions. It applies only to dense `MUL_MAT`, consistently with the documented scope, and does not gate `MUL_MAT_ID`. A gated node remains claimed by XDNA and falls through to the in-process HAX CPU range; the route records one `cpu_fallbacks_other` increment. The cohercer preset default is inherited only when the user has not set the key, is removed with the other backend variables under `--no-xdna`, and appears in dry-run JSON.

## Verification

Source and diff review only. The requested Python test command was started under `flock -w 3600 /tmp/inkling-model.lock`, but another model benchmark held the lock; the queued test run was stopped before it executed. The CMake/CTest suite was not run.

## Recheck (notesiitm)

**Verdict: merge**

The P2 batch-product issue is fixed in `src/ggml-xdna.cpp:1014-1020`: graph routing passes `src1->ne[1]` to the max-M predicate, checks `src[1]` for null first, and gates only dense `MUL_MAT`; `MUL_MAT_ID` remains on its independent route. The `M >= threshold` eligibility check is retained, so batch axes alone cannot trigger the max-M gate for a small per-matmul row count. A gated node keeps the default `HAX_OR_SKIP` route and is included in the CPU range; it increments `cpu_fallbacks_other` once. No executor/routing gap found.

Env handling reuses the bounded integer parser (0..1048576); invalid values are ignored, and a per-dtype zero overrides the global setting. The three supported per-dtype variables fit the override array. The cohercer 27b preset supplies Q6K=31 only when the inherited user value is blank/unset; `--no-xdna` avoids adding the preset and removes XDNA variables from the child environment. The Q6K preset and expected Q4K behavior are covered by the new CLI and command-builder tests.

The note matches the code and included benchmark table at the level reviewed: Q6K=31 routes all ordinary ACCEL-eligible Q6K matmuls to CPU, Q4K is left on NPU by the preset, and the end-to-end speedup is explicitly labeled an estimate. The previous diff-base concern does not apply to this checkout: `f880a15` is the feature branch base specified for this review.

- **P3 — `ggml-xdna/tests/v2/test_max_m_gate.cpp:217-232` — Batch-axis regression lacks a direct test.** The predicate tests use only 2D matmuls, so they would not catch a future graph-routing change that again supplies the product of `src1` batch axes. Add a batched matmul case with `src1->ne[1] <= max_m` and a batch product above the limit when convenient. The current graph code is correct; this is a non-blocking regression-test gap.

Source/diff review only; no workloads or tests were run for this recheck.
