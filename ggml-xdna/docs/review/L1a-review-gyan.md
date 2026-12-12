# WP-L1a review: commit e7ccd287

**Verdict: PASS-WITH-FIXES**

The core wiring is present, MTP is off in all built-in presets, and the specified llama.cpp behavior was checked read-only: `common.cpp:1727` sets `load_mtp` when `draft-mtp` is among speculative types; `common/arg.cpp:3102-3107` defines `--mtp` as a download option; `common/arg.cpp:3201-3207` defines `--nextn` for imatrix collection. `--spec-draft-n-max` is a server speculative-decoding option (`common/arg.cpp:4223+`). Not emitting `--mtp` or `--nextn` in the serving argv is correct.

## Findings

1. **P1 — The override regex misses upstream channelized expert tensor names.** `ggml-xdna/scripts/cohercer.py:2039-2046` emits `blk\\.<layer>\\.ffn_.*_exps`, which matches ordinary `ffn_up_exps` names but not `ffn_up_chexps` (and equivalent down/gate variants). Upstream `LLM_FFN_EXPS_REGEX` at `~/llama.cpp-qwen4/common/common.h:1296` explicitly accepts both `(ch|)exps`; `std::regex_search` applies that expression to tensor names. The preflight classifier also recognizes the `ch` variant, so accounting can claim MTP experts are host-resident while `-ot` leaves those tensors unoverridden. **Fix:** generate a block-scoped equivalent of upstream’s exact expression, e.g. `blk\\.<layer>\\.ffn_(up|down|gate|gate_up)_(ch|)exps`, and test each channelized name as well as unrelated names.

2. **P1 — A passthrough `--spec-type` can silently disable MTP while preflight assumes it is loaded.** `ggml-xdna/scripts/cohercer.py:2889-2890` omits the generated `draft-mtp` type whenever any extra `--spec-type` is present. For example, `--mtp --extra-arg='--spec-type ngram'` results in only `ngram`; upstream then does not set `load_mtp`, despite preflight counting the MTP block and the expert `-ot`. The existing test at `tests/py/test_cohercer_cli.py` explicitly expects this inconsistent override behavior. **Fix:** preserve the requested speculative type(s) while ensuring `draft-mtp` is included, or reject a conflicting type with a clear error; add a dry-run test asserting argv and preflight agree.

3. **P2 — Preflight does not use the effective draft token count from passthrough args or environment.** `ggml-xdna/scripts/cohercer.py:3776-3844` and `:3916-3942` pass `spec_n_max` from the cohercer option/default, but `build_serve_command` lets extra `--spec-draft-n-max` through at the end (`:2915-2919`), where it wins in llama.cpp’s left-to-right parser. The flag also supports `LLAMA_ARG_SPEC_DRAFT_N_MAX` upstream. `hybrid_kv.estimate` consumes this value for recurrent-state sizing (`hybrid_kv.py:341-345`), so the GTT/RAM preflight can size K=1 while the server uses K=3. **Fix:** resolve this setting with `effective_server_setting` across passthrough, cohercer CLI, preset/default, and environment, then pass the resolved value to preflight and command construction.

4. **P2 — The host/file-backed test only covers `repack=False`.** `tests/py/test_moe_preflight.py`’s `_report` defaults to `repack=False`, and the asserted file-backed-byte equality is therefore not exercised with repacking enabled. `moe_place.py:357-362, 375-390` sends CPU-list, repackable weights to the anonymous repack pool when repacking is enabled, rather than `cpu_file`. The qwen4 preset currently forces `no_repack=True`, but the generic MTP path without that preset does not. **Fix:** either make MTP expert tensors file-backed regardless of repack policy, or explicitly constrain the feature to a no-repack mode; test both the normal/default and preset paths and report the actual host pool accurately.

## Verification

Ran only the permitted command:

```text
cd ggml-xdna && flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py
```

Result: **570 tests run, 2 skipped, 1 error**. The sole error is the known worktree-only `TestPlanConformance` setup failure because `plan_ggml_xdna.md` is missing. No other test failures were reported.
