# WP-L4a / WP-L2a independent review

Commits reviewed: `977db5b7` (explicit CPU MoE layer placement) and `d81c780d` (agent trace replay).

## Verdicts

- **WP-L4a: Changes requested.** The modeled explicit set and emitted regex align for the supported expert tensors, and a layer set does not produce `--n-cpu-moe`. However, other tensor overrides accepted by llama-server are not included in the preflight, so an override can put additional tensors in GTT and invalidate the fit result. Also, the parser expands arbitrarily large ranges before it knows the model's layer limit.
- **WP-L2a: Partial; insufficient for WP-L2b quality comparison.** Replay records token throughput, request wall time, and draft/accepted counts when returned by the server. It does not retain generated text or token IDs, so greedy output quality cannot be compared. Draft lengths are also silently reported as absent if the server response omits those timing fields.

## Findings

### [High] Preflight can under-count GTT when another tensor override wins

`ggml-xdna/scripts/cohercer.py:2933-2940,2972-2976,3834-3841` builds the layer-set preflight from only `cpu_moe_layers`, while the launch also accepts passthrough arguments and the inherited `LLAMA_ARG_OVERRIDE_TENSOR` environment setting. Neither is incorporated into `place_tensors`' modeled placement. In llama.cpp `src/llama-model-loader.cpp:1390-1410` (read-only `~/llama.cpp-qwen4`), overrides are checked in order with `std::regex_search`, and the first matching override wins. Therefore an earlier environment `-ot` matching one of the selected expert names can send it to Vulkan; conversely an override matching additional weights can send more tensors to a GTT buffer than the selected-set estimate includes. The anchored regex emitted by this change itself behaves as intended with `regex_search`, but that does not make the whole argv/env placement equivalent to the preflight.

**Fix:** Resolve all effective tensor overrides in the same order llama.cpp parses them and model them in preflight, or reject passthrough/environment tensor overrides while `--cpu-moe-layers` is active. Ensure the guard uses the same effective placement as the emitted command.

### [Medium] Huge ranges are materialized before model-bound validation

`ggml-xdna/scripts/cohercer.py:1868-1880` expands each range into a Python set. The serving path calls the parser without `max_layer` at `3834-3841` and only later validates against model metadata in `compute_moe_preflight` (`2340-2349`). A user input such as `--cpu-moe-layers 0-999999999999` can exhaust memory or stall before it is rejected. The model layer count is available during preflight, but this early parse also occurs before metadata is read.

**Fix:** Parse ranges into compact intervals first, validate endpoints against the model's trunk and MTP layer bounds, then materialize only the bounded set; impose a reasonable cardinality cap for paths that parse before loading metadata.

### [Medium] Replay does not retain generated output for greedy quality checks

`ggml-xdna/bench/v3/moe/agent_trace/replay.py:187-248,323-348` extracts timing and token counts but discards the server's generated text/token IDs. WP-L2b requires a greedy quality comparison; the recorded trace and metrics alone cannot establish whether speculative replay changed output. The response summary also turns missing token counts into zero, and absent draft timing fields into `null`, without marking the run incomplete, which can make a report look valid when it cannot support the comparison.

**Fix:** Store each response's generated text (or token IDs where available) alongside its request ID, and expose a comparison-friendly output artifact for baseline vs speculative runs. Validate that required token and draft timing fields exist for the requested mode, or explicitly mark the report incomplete instead of substituting zero.

## Checks and observations

- The emitted regex is `^blk\.(... )\.ffn_(?:up|down|gate|gate_up)_(?:ch)?exps\.weight$` (without the display spacing); the `^`/`$` anchors make `std::regex_search` equivalent to a full-name match for this pattern. The loader's first-match behavior matters for other overrides.
- `--cpu-moe-layers` is mutually exclusive with parsed `--n-cpu-moe`/`--cpu-moe` values, including `LLAMA_ARG_N_CPU_MOE` and `LLAMA_ARG_CPU_MOE`; argv construction emits either the layer `-ot` or computed N, never both. `LLAMA_ARG_OVERRIDE_TENSOR` is the placement-precedence gap above.
- MTP tensors are included in the modeled expert inventory when `load_mtp` is enabled (`cohercer.py:2351-2353`), but the explicit set validator only accepts indices below `general.block_count` (`2340-2349`). An MTP block after the trunk cannot be explicitly selected; it remains outside the selected regex and is separately modeled according to its ordinary placement. If explicit MTP placement is intended, define and validate its index separately.
- Ran the authorized command: `flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py` from `ggml-xdna`. It ran 573 tests, skipped 2, and failed only at the known `TestPlanConformance` setup because the worktree lacks `/home/eternal_whisker/.t3/worktrees/NPU_GPU_cohercer/plan_ggml_xdna.md`.
