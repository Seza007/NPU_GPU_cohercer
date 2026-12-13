# Review: Qwen4 n-gram default revert

**Verdict: merge.** No P0–P3 findings.

## Checks

- `qwen4-35b` now has `ngram_spec: False`, and no shipped preset enables it. The CLI and preflight default paths therefore emit no n-gram flags or memory charge. Explicit `--ngram-spec` remains opt-in and retains the 24/48/64 flags and host memory accounting.
- The resolver still handles `--no-ngram-spec`, MTP conflicts, user `--spec-*`/`LLAMA_ARG_SPEC*` passthrough, and unsupported builds. The changed tests cover the reverted default and preserve coverage of those paths. `--cache-ram 512`, `--ctx-checkpoints 8`, and guard implementation are unchanged in this diff.
- Row-24 JSON check artifacts and per-row summaries support the note's 7,168-token aggregate: B has 29 non-argmax and 6 clear tokens; A has 11 and 1. A2 covers the 2,048-token D-M1 subset and has 1 clear token. The trace-A2 check is absent as stated. The one-sided conditional binomial value is 0.0625; Fisher's one-sided value for 5/6 versus 10/31 is 0.03057, reported as 0.031.
- The llama.cpp citations match the described greedy sample/accept logic, batched verification positions, checkpoint restore and replay paths. The analysis note contains no prompt or generated output text. I did not inspect private trace text.

## Verification

Ran `flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py` from `ggml-xdna`. The suite ran 767 tests and ended with one known setup error in `TestPlanConformance`: its `setUpClass` cannot find the worktree-root `plan_ggml_xdna.md`. Two tests were skipped; the other discovered tests passed.

## Recheck (notesiitm)

**Verdict: merge. Findings: none (P0–P3).**

- Independently traced all shipped preset entries and the resolver: `qwen4-35b` is off, there is no environment variable that turns cohercer ngram on by default, and the plan JSON reports `enabled: false`, `source: "none"`, empty `emitted_args`, and zero charge when no explicit user spec is supplied. Both `serve` and `preflight` help describe the default as off. An explicit `LLAMA_ARG_SPEC*` or `--spec-*` remains user passthrough, not a default.
- Explicit `--ngram-spec` still selects ngram-mod 24/48/64 and charges the table plus rollback checkpoint. `--no-ngram-spec` suppresses a hypothetical preset-on setting. MTP conflicts are rejected across the explicit option and passthrough spec types; user spec passthrough is preserved; unsupported builds skip only a hypothetical preset default and reject explicit opt-in. Changed tests cover these paths and the default off plan. I reviewed the assertions but did not rerun tests.
- Raw saved row-24 JSON supports the reported clear counts: B is 2/2,048 D-M1 plus 4/5,120 trace; A is 1/2,048 plus 0/5,120; A2 has 1/2,048 and no trace check. B totals 29 non-argmax and 6 clear; A totals 11 and 1. The note correctly qualifies the trace A2 absence, the verifier noise, and the evidence as inconclusive. The conditional binomial value and exploratory Fisher value are consistent with the stated counts.
- The analysis note contains only synthetic row IDs, token IDs/positions, and aggregate metrics, with no private prompt or output text. I did not inspect private trace text. No default-enabling path or material overclaim found.
