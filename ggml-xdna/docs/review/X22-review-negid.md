# X22 review: negative MUL_MAT_ID ids (-1) never reach a CPU backend

Scope: uncommitted diff under `ggml-xdna/src/` (ggml-xdna.cpp, xdna-exec.cpp, xdna-stage.cpp, xdna_common.hpp). Read-only review. No builds, no tests, no edits outside this file. The patching was present in src when read (no mutation observed).

Reference behaviour checked: `~/llama.cpp-inkling/ggml/src/ggml-cpu/ggml-cpu.c:1799-1806` (skip row, memset `ne0` floats, `i02 == -1` only), `ggml-cpu.c:1648-1690` (`ggml_compute_forward_mul_mat_id_scale`, reads `dst->src[2]` ids and `dst->src[3]` scale, skips `expert < 0`), `ggml-cpu.c:1674`, `repack.cpp:4856`, `ops.cpp:745-760` (ADD_ID), `ggml.c:3507` (`ids->ne[2] == 1 && ids->ne[3] == 1` for mul_mat_id).

## Verdict: FAIL (one correctness path, one scope gap). Leaf-ids case PASSES.

For MUL_MAT_ID whose ids tensor is a graph leaf or was populated before the HAX run starts, the design is sound: the CPU never sees -1, the shadow is valid, and the skipped rows are zeroed before any consumer runs. The failures are below.

---

### F1 — important — ids scanned before they are produced (stale snapshot)

- Where: `ggml-xdna.cpp:674` (`patcher.prepare(cgraph->nodes + start, ...)` at the top of `flush_hax`), `xdna-stage.cpp:659-685` (`shadow_node` snapshots ids values at prepare time), `xdna-stage.cpp:701-` (`prepare` scans ids).
- Problem: a HAX run `[start, end)` is computed only after `prepare()` has scanned every MUL_MAT_ID in the run. If an ids producer (e.g. ARGSORT/top-k, which is HAX-routed and so sits in the same run) is itself in `[start, end)`, its output is not yet written at scan time. The scan and the shadow copy read stale memory.
- Failing scenario A (raw -1 to CPU): HAX-routed MUL_MAT_ID (K above the APR chunk limit, or unsupported dtype, so it falls back) with ids produced in the same run. Prior-token ids contain no `-1`, so `any_patched()` is false, the original cgraph is dispatched, and the freshly produced `-1` reaches stock ggml-cpu (`ggml-cpu.c:1799` asserts/indexes raw id; OOB once `-DNDEBUG`). This is exactly the case the diff claims to prevent.
- Failing scenario B (silent wrong output): stale ids contain `-1` but fresh ids do not. The shadow substitutes expert 0 for rows that are now valid, and the zeroing step (`zero_skipped_rows_at`, `xdna_zero_negative_id_rows` reads live ids at `xdna-stage.cpp:624`) zeroes only rows that are negative at zero time. Result: valid rows computed with expert 0 instead of their real expert, no zeroing where it should happen, wrong logits with no error.
- Note: the scan is also wrong for a MUL_MAT_ID that consumes a view of an in-run producer.
- Fix (recommended): do not scan ids for nodes whose ids are produced inside the current run. Simplest correct form: in `flush_hax`, split the run before any MUL_MAT_ID whose `src[2]` is not a leaf (`op != GGML_OP_NONE`, walk through views) and call `prepare()` on each sub-segment only after its producers have run. Alternative: compute node by node and re-check ids live before each MUL_MAT_ID. Add a regression test where ids come from an in-run producer that emits `-1` only on the second graph compute.

### F2 — important (scope gap) — GGML_OP_ADD_ID with -1 ids is not covered

- Where: `xdna-stage.cpp:690-697` (`node_needs_id_patch` only matches `GGML_OP_MUL_MAT_ID`); `ops.cpp:745-760` in inkling (ADD_ID accepts `-1` and copies src0).
- Problem: ADD_ID is CPU-only (never NPU-routed), so every ADD_ID reaches the CPU. Inkling tolerates -1 (copies src0 without zeroing). Stock ggml-cpu has no -1 handling for ADD_ID, so `src1 + i11*nb11` with `i11 = -1` is an out-of-bounds read.
- Failing scenario: graph with ADD_ID ids containing -1, run on stock llama.cpp via this backend: OOB read, no patch, no error.
- Status: unknown whether any producer emits -1 into ADD_ID ids in the graphs this backend runs. If yes, FAIL against the stated intent. If no, document that ADD_ID is inkling-only, or extend the patcher (substitution must preserve ADD_ID's copy-src0 semantics, which a plain expert-0 substitute does NOT: it would add expert 0's bias instead of copying).
- Fix: decide scope. Either document as a known limit, or add an ADD_ID shadow that replaces `src[2]` with a sentinel-free equivalent (e.g. zero `src1` row) and keep the copy semantics.

### F3 — perf (hot path) — deque heap allocation on every flush

- Where: `xdna_common.hpp:350` (`std::deque<Shadow> shadows_;`), constructed as a local in `ggml-xdna.cpp:674` on every `flush_hax` call.
- Problem: libstdc++ `std::deque` default constructor allocates its map and first block. This runs on every HAX flush, including the common case with no -1 anywhere, and the "allocation-free when nothing carries a negative id" claim in the header comment (`xdna_common.hpp`, class doc) is false.
- Also: `prepare()` runs `node_needs_id_patch` twice (`xdna-stage.cpp:701-` any-scan, then the loop), so each MUL_MAT_ID's ids are scanned twice on the patched path.
- Fix: hold shadows as `std::vector<std::unique_ptr<Shadow>>` (or construct the deque lazily), and do one scan. Keep the no-patch path to zero allocations.

### F4 — perf — extra graph computes per patched node

- Where: `ggml-xdna.cpp:695` and `706`; `xdna-exec.cpp:249`.
- Problem: each patched MUL_MAT_ID splits the run into one `ggml_backend_graph_compute` call per segment (up to 2 extra calls per patched node). Each call re-plans and re-syncs the threadpool. With a MoE model of ~40 layers and -1 slots present, this is ~80+ extra compute calls per token. Also the substituted expert 0 computes real rows and may page in expert-0 weights (relevant if `llama-moe-cache` is active); this is not measured here.
- Fix: measure with -1 present. If costly, reduce splits by substituting so that rows are zeroed by a cheap post-pass that does not need a split (only the rows of the patched node must be zero before its consumers; a consumer-aware split is needed only when a consumer is in the same segment).

### F5 — nit — `sub.size` overwritten

- Where: `ggml-xdna.cpp:694`, `705` (`sub.size = sub.n_nodes;`).
- `size` is the allocated capacity of `nodes`, not a count. Compute reads `n_nodes`, so this is harmless today, but it is misleading and breaks the invariant that `size >= n_nodes` for the original array. Drop the assignment.

### F6 — pre-existing nit — ids >= n_expert on the NPU path

- Where: `xdna-stage.cpp:506-507` (`continue; // Defensive`), and the zeroing helper `xdna-stage.cpp:624` only zeroes negative ids.
- Ids >= n_expert are dropped by grouping; their dst rows are never written and never zeroed, so they keep stale memory. The CPU path would read out of bounds. Not a `-1` issue, but the same contract gap. Pre-existing for the grouping; not introduced by this diff.

### F7 — pre-existing — flags not restored on exception

- Where: `xdna-exec.cpp:248-250`. `dst->flags |= COMPUTE` is restored only if `ggml_backend_graph_compute` returns; an exception leaves the flag set. Not changed by this diff.

---

## Checks that PASS

- **Zeroing order (patched run):** `ggml-xdna.cpp:695-699` computes `[cursor, i]` then zeroes node i before `cursor` advances, so later nodes in the run read zeros. PASS.
- **Zeroing order (single node):** `xdna-exec.cpp:249-253` zeroes only after success. On failure it returns false and the caller fails the graph (`ggml-xdna.cpp` returns FAILED on FAILED_UNRECOVERABLE). PASS.
- **Scale src[3]:** the scale op is part of MUL_MAT_ID (`ggml-cpu.c:1648`), reads ids from `dst->src[2]` (the shadow), and multiplies in place inside the node compute, before zeroing. The shadow keeps `src[3]`. Substituted expert 0 is in range for per-expert scales. PASS. NPU path routes scaled ops to CPU (`op_has_unsupported_scale_or_prec`), so they are patched. PASS.
- **Shadow ids validity:** `shadow_node` sets `nb[0]`, `nb[1]`, `nb[2]`, `nb[3]` contiguous, which matches ggml's `ids->ne[2] == ne[3] == 1` assertion (`ggml.c:3507`). Reference CPU reads only `data`, `nb[0]`, `nb[1]` (`ggml-cpu.c:1674`, `:1799`, `repack.cpp:4856`); none checks `buffer`. PASS on inkling's CPU path. Stock ggml-cpu was not checked for `buffer` reads; verify.
- **Lifetime/threading:** `values` storage is owned by a deque element (stable references on push_back), `order_` is not modified after prepare, and `ggml_backend_graph_compute` is synchronous. PASS. (Stability depends on F3 fix keeping references stable.)
- **Views/strides:** shadow `ids` copies `view_src` as nullptr and `view_offs` 0 after `data` already resolves to the view address (`xdna-stage.cpp:672-677`). Ids stored with arbitrary strides are gathered into contiguous storage. PASS for I32 ids. Non-I32 ids are rejected (`shadow_node`, `xdna_ids_have_negative`). PASS.
- **dst aliasing:** dst is written before parents are freed in ggml's allocator, so dst should not alias ids for the same node. Zeroing reads live ids after compute. Not verified by test; reasoning only. Low risk.
- **n_expert_used > 1:** dst is `[N, n_used, n_tokens]` and ids `[n_used, n_tokens]`; zero helper uses `min(ids->ne[0], dst->ne[1])` and `min(ids->ne[1], dst->ne[2])`, mapping slot/token 1:1 (`xdna-stage.cpp:624-657`). PASS.
- **Empty groups:** `xdna-exec.cpp:2897-2901` zeroes rows before returning OK_NPU when all slots are unused. PASS. The success path also zeroes at `xdna-exec.cpp:3073`. PASS.
- **Fault recovery:** `handle_fault_recovery` (`xdna-exec.cpp:1167-1195`) and batch recovery (`:1198-1240`) route through `recompute_single_node_on_cpu`, which now patches. Recompute overwrites every row, including zeroing skipped ones. PASS.
- **Negative ids other than -1:** shadow maps every negative to 0 (`xdna-stage.cpp:673`), zeroing covers every negative (`xdna-stage.cpp:624-657`), grouping drops every negative. Consistent. Also safer than inkling itself, which only special-cases `-1` (`ggml-cpu.c:1800` `i02 == -1`), so an id of -2 is OOB on inkling. PASS.
- **Hot-path (no -1):** `flush_hax` falls through to the original single dispatch when `any_patched()` is false (`ggml-xdna.cpp:676-680`). Apart from F3's deque allocation and the double scan, no extra work. PASS with F3 fix.

## Recommended order

1. F1 (correctness; silent wrong output or raw -1 to CPU).
2. Decide F2 scope and record it in the header comment (`xdna_common.hpp`).
3. F3 (allocation on every flush) and F4 measurement.
4. F5 drop; F6/F7 leave as pre-existing.

No commit, no build, no test run performed.
