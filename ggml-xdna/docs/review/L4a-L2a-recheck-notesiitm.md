# Recheck: WP-L4a and WP-L2a fixes

Commits reviewed: `1c6587d` (WP-L4a) and `1b48ecc` (WP-L2a). No code changes made.

## Verdicts

- **WP-L4a: PASS.** Both original L4a reviews' findings are addressed; no regression found in the first-N warm-up behavior.
- **WP-L2a: PASS.** Throughput and TTFT now follow the local llama-server definitions, and response output is retained for greedy comparison.

## WP-L4a findings and fixes

- **Warm-up missed explicit layer sets — fixed.** `scripts/cohercer.py:4258-4288,4567-4600` constructs a `warm_ranges.py --layers` invocation from the selected set (including the preflight-resolved set). `scripts/warm_ranges.py:36-38,41-80` recognizes the same routed expert weight families as the emitted `-ot` regex, including `gate_up` and optional `ch` names, and filters by the exact block set. The first-N selection predicate remains `blk_idx < n_cpu_moe`, with the optional MTP block handled as before (`warm_ranges.py:75-79`). Reads still use `O_RDONLY`/`pread` and check cgroup headroom before each chunk (`warm_ranges.py:212-245`).
- **Unmodeled tensor overrides could invalidate preflight — fixed.** `scripts/cohercer.py:2757-2802` detects both argv aliases (`-ot` and `--override-tensor`, including underscore-normalized long spelling and `=` form) and nonempty `LLAMA_ARG_OVERRIDE_TENSOR`. The guard runs for serve and preflight only when a layer set is active (`cohercer.py:3013-3016,3919-3923`); with `--cpu-moe-layers` unused, this check does not refuse an override. This matches the local llama.cpp parser aliases in `common/arg.cpp:2745` and first-matching override behavior in `src/llama-model-loader.cpp:1389-1410`.
- **Huge ranges expanded before validation — fixed.** `scripts/cohercer.py:1883-1918` validates range endpoints before expansion and caps unbounded pre-metadata input at 1,024 layers. Model-bounded ranges are rejected before materialization when their high endpoint exceeds `max_layer`. Tests cover malformed, descending, out-of-range, and huge ranges.

## WP-L2a findings and fixes

- **Throughput counted the first generated token as a decode step — fixed.** `bench/v3/moe/agent_trace/replay.py:287-305,348-379` uses `predicted_n - 1` decode steps for fallbacks and aggregate throughput. I checked the local read-only `~/llama.cpp-qwen4/tools/server/server-common.h:509-527` and `server-common.cpp:154-161`: `n_gen_steps()` is `n_gen - 1`, and `predicted_per_second` is derived from those steps over generation time.
- **TTFT added a decode step after prompt evaluation — fixed.** `replay.py:307-311` reports `prompt_ms` as the server-derived TTFT approximation. The local server source defines that as time through the final prompt batch, while its first generated token comes from that batch's logits.
- **Generated output was not retained — fixed.** `replay.py:218-245,319-345,403-415,495-505` stores output text on each request, token IDs when returned, output hashes, and a compact per-request comparison list. Text is sufficient for comparing greedy output when chat responses do not provide token IDs. Missing timing and requested draft fields mark rows and aggregates incomplete (`replay.py:248-256,486-505`).

## Verification

Ran the requested command from `ggml-xdna`:

```text
flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py
Ran 596 tests in 18.694s
FAILED (errors=1, skipped=2)
```

The only error is the known worktree-only `TestPlanConformance` setup failure: `tests/py/test_scripts_and_contracts.py:1567` cannot read the absent worktree-root `plan_ggml_xdna.md`. Two tests were skipped; the rest completed.
