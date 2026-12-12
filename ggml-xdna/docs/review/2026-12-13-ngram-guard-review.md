# Review: n-gram speculation and launch guard

**Verdict: fix-then-merge.** The guard's §7.1 arithmetic and the reduced qwen4 checkpoint default are internally consistent. The passthrough MTP conflict and recurrent-state charge need correction before merging.

## Findings

### P2 — User passthrough can enable MTP and ngram-mod together

**Location:** `scripts/cohercer.py:2832-2840`

When the qwen4 preset is active, `--spec-type=ngram-mod,draft-mtp` (or separate `--spec-type` values with both types) sets both `user_ngram` and `mtp_active`. This branch returns a plan with `enabled=True` and no emitted flags instead of rejecting the conflict. `MtpPlan` independently treats `draft-mtp` as active, so serve can launch both speculative implementations even though the resolver documentation and notes declare them mutually exclusive. The existing tests cover explicit `--ngram-spec` plus MTP, but not a passthrough list containing both. Reject the combination whenever both types are in the effective spec list, regardless of whether n-gram came from the preset or the user.

### P2 — qwen4 ngram-mod preflight charges recurrent rollback state that llama.cpp does not allocate

**Location:** `scripts/cohercer.py:5693-5695` (also preflight accounting at `scripts/cohercer.py:3300-3308`)

For qwen4exp with ngram-mod `n_max=64`, `spec_depth` is passed into `hybrid_kv.estimate()`, which treats it as the target context's `n_rs_seq` and adds recurrent replay state to GTT. The llama.cpp tree does not do that for ngram-mod: `common/common.h:418-428` returns nonzero `need_n_rs_seq()` only for draft MTP/Eagle/DFlash/etc. types, not `COMMON_SPECULATIVE_TYPE_NGRAM_MOD`; `common/common.cpp:1750` passes that result into the target context, and `src/llama-context.cpp:186-199` uses it to enable recurrent replay. Thus ngram-mod on its own leaves qwen4exp `n_rs_seq=0`. The reported roughly 109 MiB of GTT recurrent-state growth is not actually allocated by this server path. Meanwhile, with `n_rs_seq=0`, qwen4exp requires full sequence removal and the server's speculative checkpoint path can legitimately populate `slot.spec_ckpt`; the existing host checkpoint charge should remain. Pass `spec_n_max=0` for ngram-mod unless source support is added to enable recurrent rollback, and update the note's GTT/telemetry attribution. This GTT overcharge can incorrectly reject launch budgets, especially as slots/parallelism increase.

The shared ngram-mod lookup table charge itself is correct: `common/speculative.cpp:2584-2586` constructs one shared table with 4,194,304 `int32_t` entries, or 16 MiB, independent of slot count. The current recurrent-state estimate correctly scales when llama.cpp actually enables `n_rs_seq`; the bug is passing ngram-mod's `n_max` as if it enabled those snapshots.

## Guard and preflight review

The `scope_phys` and floor equations match §7.1: the free-memory margin is deducted once when computing the available scope and appears again in the required floor. The extra 0.5 GiB RAM term is the separate `MOE_RAM_MARGIN_BYTES`, so this is deliberate margin accounting rather than accidental duplication. The explanation in `docs/notes/2026-12-13-guard-refusals.md` accurately describes the arithmetic.

The MoE preflight's `fits` result is a placement/GTT estimate; it does not include the launch guard's hot CPU file and margin terms. Therefore it can choose an N that passes preflight and is refused by the launch guard. Increasing N cannot solve that mismatch because each moved expert reduces GTT by the same amount it adds to hot CPU file. This is a known boundary between the two checks, documented in the refusal note; the launch guard remains authoritative.

Forced limits are numeric, with `MemoryHigh = anon + hot` and `MemoryMax = anon + hot + margin` when the live scope is below the floor. This avoids the previous unbounded soft limit, and the loud warning plus `oom_score_adj=1000` make the opt-in override observable. A forced run can still create system memory pressure when the floor exceeds live capacity; that is inherent in proceeding after `--force`, rather than a silent/unbounded-cap regression. Calibration remains the explicit unbounded-high path.

## Other checks

- `--no-ngram-spec` removes the preset flags and associated table/depth charge; user-provided speculation settings remain user-owned.
- User `--spec-*` and `LLAMA_ARG_SPEC*` passthrough takes precedence for ordinary configurations. Explicit n-gram mode fills only missing flags, and `--spec-default` is recognized as the upstream ngram-mod 24/48/64 preset.
- Unsupported builds skip only the preset default with a notice; an explicit `--ngram-spec` errors. The detector requires both source support and a matching built flag when the source tree is available.
- `-np` is included in context checkpoint and n-gram table/rollback budgeting. The table itself is shared, while speculative checkpoint accounting is per slot (the P2 finding concerns separate GTT recurrent state).
- Serve dry-run JSON reports the `ngram_spec` plan and `guard` fields, including `forced`, `forced_shortfall_bytes`, and `memory_high_unbounded`. Preset checkpoints are emitted as 8, matching the guard's charge; explicit user checkpoint settings take precedence.
- The test suite ran 763 tests; 2 were skipped. Suite exit was 1 due to the known `TestPlanConformance.setUpClass` error: the worktree does not contain `plan_ggml_xdna.md`. No test failures were reported before that setup error.

## Recheck (notesiitm)

**Verdict: merge.** Both prior P2 findings are fixed in `97ef4e5`; I found no remaining P0–P3 issues in this cross-check. This was a static review; I did not run the suite.

### Prior findings verified

- **Passthrough ngram/MTP conflict — fixed.** `resolve_ngram_spec()` derives the effective type list from environment and every passthrough `--spec-type` (including comma-separated values), recognizes `--spec-default`, and rejects ngram plus MTP before its `cli_ngram=False` or preset-default branches (`scripts/cohercer.py:2797-2810`). The added regression test covers comma lists, repeated flags, `--spec-default` with `LLAMA_ARG_SPEC_TYPE`, and the opt-out case (`tests/py/test_cohercer_cli.py:2054-2073`). These cases would have returned without error before the early check.
- **Ngram depth charged as recurrent GTT — fixed.** The qwen4 reference `common/common.h:418-428` includes draft MTP and other draft-model types in `need_n_rs_seq()` but excludes `NGRAM_MOD`; `common/common.cpp:1750` passes that result to the target context. `_effective_spec_n_max()` now returns MTP depth only when the MTP block is loaded (`scripts/cohercer.py:5225-5236`), and all three preflight/serve call sites use it (`scripts/cohercer.py:5143, 5330, 5704-5716`). MTP passthrough still sets `load_mtp`, and its configured `mtp_plan.n_max` remains the recurrent depth. The new on/off guard GTT equality test would fail with the old ngram depth charge (`tests/py/test_cohercer_cli.py:2075-2082`); existing MTP preflight tests still assert depth values of 4 and 5 (`tests/py/test_moe_preflight.py:1894-1913`).
- **Per-slot speculative host checkpoint is still budgeted.** Serve computes a checkpoint size with MTP depth intact, multiplies context checkpoints by effective parallel slots, and separately charges one `spec_ckpt` sized checkpoint per slot even when `--ctx-checkpoints 0` (`scripts/cohercer.py:5712-5728`). The MoE report applies the same checkpoint-per-slot count (`scripts/cohercer.py:3302-3314`, called at `scripts/cohercer.py:5149-5151` and `5334+`). This matches qwen4 `server-context.cpp:3918-3950`, where a full-sequence-removal speculative rollback captures target state in `slot.spec_ckpt`; context-history checkpoints are independently per slot at `server-context.cpp:1650+`.

### Additional cross-checks

- qwen4's preset count is 8, and the preset emits `--ctx-checkpoints 8` because it differs from upstream's 32; passthrough and `LLAMA_ARG_CTX_CHECKPOINTS` overrides suppress that emission and are resolved into the budget (`scripts/cohercer.py:2487-2517, 5861-5873`). The updated slot tests assert default emission and precedence.
- Guarded launch construction uses numeric forced limits on failed or unreadable live-memory checks; `MemoryHigh=infinity` is emitted only by calibration limits. The sole serve branch selecting those limits is `--guard-calibrate`, which emits an explicit warning (`scripts/launch_guard.py:234-294`; `scripts/cohercer.py:6015-6067`).
- No other cross-check finding.
