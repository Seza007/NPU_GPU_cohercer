# WP-L1a review — e7ccd287

**Verdict: PASS-WITH-FIXES**

## Findings

1. **[P2] MTP draft-context KV is missing from preflight.** `ggml-xdna/scripts/cohercer.py:2328-2337` calls `hybrid_kv.estimate()`, whose layer set is the trunk (`hybrid_kv.py`, `slots = list(range(n_layer))`). The later GTT and host estimates use only that result (`cohercer.py:2404-2416`). In the read-only llama.cpp tree, `src/llama-model.cpp:3490-3496` shows that Qwen4EXP's `LLAMA_CONTEXT_TYPE_MTP` context allocates attention and indexer cache for the MTP block itself, with no recurrent layer. Thus MTP's own cache is additional to the recurrent-state growth modeled by `spec_n_max`, but is absent from both GTT and host totals. This understates preflight memory for MTP and can make the fit decision optimistic. **Fix:** estimate the MTP context's attention/indexer KV from its MTP layer metadata and the actual context/sequence/KV settings, then add it to the correct GTT/host pool. Add a test that asserts this cache contributes a positive, correctly placed delta at representative context and K values.

2. **[P2] The Qwen4 MTP expert test does not exercise default repacking or the stated file-backed placement.** `tests/py/test_moe_preflight.py` sets `repack=False` in `_report()` (the `_report` definition near the new MTP tests), so `test_gtt_increase_is_bounded_and_experts_are_host_bytes` proves file backing only with repacking disabled. The real serving path defaults to repacking (`cohercer.py:3800-3845` and `cmd_preflight` around `3938-3942` pass `repack=not no_repack`). The fixture's `blk.40` expert tensors are `q4_0`; on x86_64, `q4_0` is a host repack type (`moe_place.py:128-147`). With repacking enabled and mmap, the CPU-listed MTP experts are classified into `cpu_repack_anon`, not `hot_cpu_file` (`moe_place.py:358-362,399-403`). The anonymous amount is included in the RAM estimate, so this is primarily a placement/reporting and K-C2 cache-eligibility mismatch rather than an omitted-RAM finding. **Fix:** make the production choice explicit for MTP experts so they remain file-backed if that is required, or revise the plan/report contract to accept repacked anonymous weights; test both the default path and `--no-repack` against the actual fixture tensor types.

## Checks that passed

- The generated server flags are accepted by the inspected llama.cpp parser: `--spec-type draft-mtp`, `--spec-draft-n-max`, and `-ot '<regex>=CPU'`.
- `common/common.cpp:1727` sets `load_mtp` for `draft-mtp`; `src/llama-model-loader.cpp:1389-1410` uses `std::regex_search` and stops on the first matching override. The emitted MTP-specific regex matches the intended layer's `ffn_*_exps` tensors. For Qwen4EXP metadata in the fixture, `block_count=41` and `nextn_predict_layers=1`, so the MTP block is `blk.40` and the commit's `n_layer` calculation is correct.
- The generated `-ot` is emitted after the generated `--n-cpu-moe`. For the MTP experts both select CPU, and the loader's first-match behavior therefore preserves the intended CPU placement. `--n-cpu-moe 41` does not double-count the MTP experts in the preflight test.
- `--spec-type` / `--spec-draft-n-max` passthrough values are preserved; note that an explicit passthrough `--spec-type` that omits `draft-mtp` deliberately prevents MTP loading even if `--mtp` is also supplied.

## Tests

Ran the required command:

```text
cd <wt>/ggml-xdna && flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py
```

Result: **570 tests run, 2 skipped, 1 known setup error**. `TestPlanConformance.setUpClass` fails because `plan_ggml_xdna.md` is absent from the worktree. The new MTP CLI and preflight tests completed without reported failures.
