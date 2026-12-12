# Review: per-dtype T1 max-M gate

**Verdict: fix-then-merge**

## Findings

- **P2 — `ggml-xdna/src/ggml-xdna.cpp:1016-1017` — Non-ACCEL batched matmuls gate on the product of batch axes.** `M` is `compute_effective_batch(node)` when `cfg.accel_mode` is false; for dense `MUL_MAT` that returns `src1->ne[1] * src1->ne[2] * src1->ne[3]`, while the documented gate dimension is `src1->ne[1]`. A batched/broadcast matmul with `src1->ne[1] <= max_m` can therefore be diverted to HAX solely because its batch axes make the product exceed the limit. For example, `ne[1]=1, ne[2]=32, ne[3]=1` and a limit of 1 may be gated at the threshold even though each matmul has M=1. Use the documented token-row dimension for the predicate or explicitly scope this gate to ACCEL mode.
- **P2 — `ggml-xdna/scripts/cohercer.py:5796` — Diff base is ahead of the feature branch.** The feature commits are based on `f880a15`, while local `dev/v2-parallel` points to `a8c8442` and includes two later merge commits. Consequently, the requested `git diff dev/v2-parallel..HEAD` shows unrelated removals, including cohercer's sleep inhibitor and transcript-to-agent-trace files. If this tree diff is used as the patch or the branch is merged without reconciling the intended base, those merged changes can be lost (including suspend protection for long model runs). Rebase/merge the current dev tip into the feature branch, or review the actual PR merge-base diff, before treating this range as the mergeable change set. The two max-M commits themselves only add/change the gate files and do not contain those removals.

## Gate review

Apart from the non-ACCEL batch-dimension issue above, parsing reuses the strict bounded integer parser: malformed, negative, trailing-junk, and overflowing values are ignored; a valid per-dtype zero overrides a nonzero global limit. In ACCEL mode, the gate receives `src1->ne[1]` through `compute_accel_batch`; batch axes remain independent/broadcast dimensions. It applies only to dense `MUL_MAT`, consistently with the documented scope, and does not gate `MUL_MAT_ID`. A gated node remains claimed by XDNA and falls through to the in-process HAX CPU range; the route records one `cpu_fallbacks_other` increment. The cohercer preset default is inherited only when the user has not set the key, is removed with the other backend variables under `--no-xdna`, and appears in dry-run JSON.

## Verification

Source and diff review only. The requested Python test command was started under `flock -w 3600 /tmp/inkling-model.lock`, but another model benchmark held the lock; the queued test run was stopped before it executed. The CMake/CTest suite was not run.
