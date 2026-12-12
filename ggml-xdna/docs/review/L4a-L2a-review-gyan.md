# Review: WP-L4a and WP-L2a

Reviewed commits `977db5b7` and `d81c780d` against `docs/v3_moe_npu_plan_r1.md` and `docs/test_queue.md` rows 10 and 12. No implementation changes made.

## WP-L4a — PASS-WITH-FIXES

The explicit set is parsed as inclusive, zero-based ranges; rejects empty, descending, malformed, negative, and model-out-of-range indices. The `-ot` pattern is anchored to listed blocks and matches routed expert weight names, including `*_chexps`; it excludes routers, shared experts, norms, and other block tensors. In `llama.cpp-qwen4`, Qwen3.5 MoE constructs routed experts with the `weight` suffix (`src/models/qwen35moe.cpp:103-107,130-133`), and upstream defines `LLM_FFN_EXPS_REGEX` with both optional `ch` and `gate_up` alternatives (`common/common.h:1296`). Its `-ot` parser uses `std::regex_search` (`src/llama-model-loader.cpp:1389-1405`), so anchors correctly constrain the match. I found no Qwen4 routed expert tensors with a missing `.weight` suffix. GTT placement uses the same expert-name family in `moe_place.py`; layer-set accounting selects the requested expert rows. The selection is applied independently of first-N, and the `moe-cache` arena remains added to GTT need. MTP expert tensors at `blk.{n_layer}` are selectable when MTP is loaded and otherwise remain skipped by the existing loader accounting.

Flag conflict checks cover cohercer `--n-cpu-moe`, passthrough `--n-cpu-moe`/`-ncmoe`/`--cpu-moe`, and effective `LLAMA_ARG_N_CPU_MOE`/`LLAMA_ARG_CPU_MOE` through `_user_cpu_moe_from_args` and `effective_server_setting`.

- **High — `scripts/cohercer.py:4450-4471`:** `--warm-experts` still resolves only a first-N value and invokes `warm_ranges.py --n-cpu-moe`. For an explicit set such as `10-21`, `n_cpu_moe` is `None`, so it warms nothing; with an env/passthrough N it warms the first N layers instead of the `-ot` set. Add a layer-set mode to `warm_ranges.py` and pass the selected indices/ranges (including the selected MTP layer when applicable).

The tests exercise parsing, regex boundaries, preflight, and dry-run argv. They do not cover `--warm-experts` with an explicit set or environment conflicts end-to-end, which allowed the warm-range gap through.

## WP-L2a — PASS-WITH-FIXES

The replay order and seed are deterministic; request count cycles entries explicitly. Request construction forces temperature 0, seed, non-streaming mode, and the generation cap after merging extra JSON. JSONL/HTTP errors are surfaced. The fixture server tests request payloads, cycling, endpoint construction, fallback fields, and acceptance aggregation.

- **High — `bench/v3/moe/agent_trace/replay.py:213-216,251-273`:** Throughput fallback and aggregate recompute `generated_tokens / predicted_ms`, but llama-server defines `predicted_per_second` as `(predicted_n - 1) / predicted_ms`: the first generated token is free from prompt logits (`tools/server/server-common.h:507-528`). The direct server field is used per request when present, but the aggregate is still inflated, and fallback overstates throughput by counting the free token. Compute using decode steps (`max(gen_tokens - 1, 0)`) over predicted time, or aggregate the server-defined rate consistently.
- **Medium — `bench/v3/moe/agent_trace/replay.py:218-227`:** TTFT adds one mean decode-step duration to `prompt_ms`. Server stats explicitly state that the first token comes from the final prompt batch and `n_gen_steps()` excludes it (`server-common.h:507-520`), so this adds a decode step that did not produce the first token. Report prompt completion time as the server-derived TTFT approximation (or label a separately measured wall-clock first-token metric); update the fixture expectation accordingly.

`draft_n_accepted / draft_n` matches the server's recorded definition and handles no-draft requests. The tests currently encode the throughput/TTFT assumptions above rather than checking them against the upstream server definitions.

## Verification

Ran the requested command from `ggml-xdna`:

```text
flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py
Ran 573 tests in 17.161s
FAILED (errors=1, skipped=2)
```

The sole error was the known worktree-only `TestPlanConformance` setup failure: it looks for the absent worktree-root `plan_ggml_xdna.md` (`tests/py/test_scripts_and_contracts.py:1567`). The remaining discovered tests completed; two were skipped.
