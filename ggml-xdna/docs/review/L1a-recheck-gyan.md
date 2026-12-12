# WP-L1a recheck: commit 35790d92 on e7ccd287

**Verdict: PASS-WITH-FIXES**

The four findings in the original reviews are substantively fixed. MTP expert matching now covers Qwen4 channelized names; passthrough speculative types no longer suppress the required `draft-mtp`; preflight K follows the same effective value used to construct serving argv; and host repack placement is reflected in the reported pools. The Qwen4 MTP KV estimate matches the inspected upstream context: it uses the target context length and sequence count, default draft cache type F16 (unless draft-specific flags/env override it), and counts the MTP block's attention and indexer cache without recurrent/PLE state.

## Findings

1. **P2 — Default-off preflight JSON is not byte-identical to the e7ccd287 output.** The sizing arithmetic remains unchanged when MTP is off: `load_mtp` gates MTP KV bytes to zero, and the new `--spec-draft-n-max` emission remains inside the MTP-enabled branch. However, every preflight row now serializes `mtp_kv_gpu_bytes` and `mtp_kv_cpu_bytes` at `cohercer.py:2619-2620`, and the top-level report always serializes the new MTP pool/KV fields and `spec_n_max` at `cohercer.py:2760-2768`. These fields were not in e7ccd287, so literal preflight output changes with MTP off. **Fix:** omit the new MTP-only JSON keys when MTP is not loaded (or otherwise preserve the old default-off report schema); retain the new fields when MTP is active.

2. **P3 — `effective_spec_types` is membership-equivalent for valid names, but not an exact upstream accumulation.** The helper correctly reads `LLAMA_ARG_SPEC_TYPE` before passthrough occurrences and appends each comma-separated value for the MTP-presence check. It strips whitespace and deduplicates at `cohercer.py:2070-2075`, while upstream `common_speculative_types_from_names` preserves duplicate entries and does not trim names (`~/llama.cpp-qwen4/common/speculative.cpp:2954-2969`). Thus `MtpPlan.spec_types` can differ from the actual effective list; duplicate valid types and whitespace-padded values are not faithfully represented. This does not defeat the tested MTP inclusion cases, but the helper's “effective” list and serve JSON should not claim exact upstream semantics. **Fix:** preserve upstream split values and multiplicity for reporting/membership, or rename/document the helper as a normalized membership probe and separately validate/report the actual upstream list.

## Requested path checks

- `--mtp` alone resolves K=3, emits both `--spec-type draft-mtp` and `--spec-draft-n-max 3`, and preflight uses K=3. This matches the inspected upstream default (`common/common.h:346`).
- With `--mtp`, cohercer `--spec-draft-n-max K` wins over env and is emitted; passthrough `--spec-draft-n-max K` wins over cohercer CLI/env, is retained at the argv tail, and suppresses the generated duplicate; env K is resolved and emitted as the same value; with none set, K=3 is explicitly emitted. The preflight call receives `mtp_plan.n_max`, so these paths agree.
- `--mtp --extra-arg='--spec-type ngram'` appends `draft-mtp`; env types are read before argv types, matching upstream handler order. `--mtp` with an env list already containing `draft-mtp` does not emit a duplicate MTP type.
- `mtp_expert_pattern` now matches ordinary and `_chexps` expert tensors while anchoring the exact block. Repack-on accounting places repackable MTP experts in `cpu_repack_anon`; repack-off with mmap accounts them as `cpu_file`.
- The read-only Qwen4 source confirms `common/speculative.cpp:3247-3256` sets MTP context type, uses target `n_ctx`, and sets `n_rs_seq=0`; `llama-model.cpp:3489-3498` filters Qwen4EXP MTP cache to the MTP block's attention and indexer layers. `estimate_mtp` follows these inputs and estimates the extra context cache separately from trunk recurrent state.

## Tests

Ran only the requested command:

```text
cd <wt>/ggml-xdna && flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py
```

Result: **581 tests run, 2 skipped, 1 error**. The sole error is the known worktree-only `TestPlanConformance` setup failure because `plan_ggml_xdna.md` is absent. No other test failures were reported.
