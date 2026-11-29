# negid3: rebuild `flush_hax` by construction, delete the alias analysis

Follow-up to `X22-review-negid.md` (F1-F7) and `X23-review-negid2.md` (N1-N6).
This round deletes the alias-detection design instead of repairing it.

## What was removed

- `xdna_ids_resolve_storage` — view-chain walker, depth-cap 16 (X23 N1 tail).
- `xdna_ids_written_between` — writer detector that only matched a writer's
  **inputs**, so a real ids producer was invisible (X23 N1).
- `xdna_ids_have_negative` — negativity-only scan. Its answer is not what decides
  whether a node may be handed to a CPU, so it is gone; `prepare()` scans live
  ids for *out-of-range* values instead.
- `XdnaCpuIdPatcher::prepare(nodes, n)`, `data()`, `needs_post_zero(i)`,
  `zero_skipped_rows_at(i)`, the `order_`/`patched_` vectors and the per-run
  `produced_here` array. No batch-level state is left to get out of order.

## What changed

### `flush_hax` (ggml-xdna.cpp)

Correct by construction, no producer detection:

1. Walk the run in graph order. Non-consumer nodes accumulate into a pending
   segment, so a run with no `MUL_MAT_ID`/`ADD_ID` is still exactly one
   `ggml_backend_graph_compute` and allocates nothing (X22 F3 / X23 N5).
2. On an id consumer, dispatch `[cursor, i)` **first**, so every earlier node of
   the run has computed. Only then does `prepare()` read that node's ids (and, for
   `ADD_ID`, copy its bias). No id or bias value is read before its producers ran.
3. `prepare()` returns false -> the graph fails with an error status. A consumer
   whose ids cannot be bounded never reaches a CPU raw.
4. Patched `MUL_MAT_ID`: dispatch, then zero its out-of-range rows before the next
   node (`cursor` advances first, so the zeroing is not skipped on a later path).
5. `ADD_ID`: no post-pass, the shadow is exact (zero bias row).

Handles: two consecutive patched nodes, a patched node first (segment before it is
empty), a patched node last, and status propagation from every dispatch.

### ADD_ID for the real shapes (xdna-stage.cpp)

`shadow_add_id` no longer rejects `bias rows != ids slots` (X23 N2). It now:
- requires the ggml_add_id shape contract (`a->ne[0] == b->ne[0]`,
  `a->ne[1] == ids->ne[0]`, `a->ne[2] == ids->ne[1]`) and F32/contiguous rows,
- copies **all** `b->ne[1] == n_expert` bias rows, then appends one zero row,
- redirects every id outside `[0, n_expert)` to that zero row, so the CPU computes
  `src0 + 0` (the copy-src0 contract) in range.

Ids are rewritten over the whole tensor (all four dims, strided/view/offset safe),
not just the first `[ne0, ne1]` plane (the CPU only reads that plane, but the
shadow must stay representable).

### Removal of the stock/v3 test gates

`XDNA_TEST_CPU_ACCEPTS_NEG_IDS` no longer gates any XDNA-path direction:
- `test_mul_mat_id_pending_ids`: both stale/fresh directions always run.
- `test_add_id_negative_ids`: both directions always run, bias now `[kMoeN, kMoeE]`.

The surviving `#if !defined(XDNA_TEST_CPU_ACCEPTS_NEG_IDS)` blocks are the
fork/exec stock-CPU probe, the `[note]` that reports its outcome, and the child
entry point in `main`. They gate no XDNA-path assertion.

## New tests (T1-T4)

| Test | Verdict line | Would fail before this change |
| :--- | :--- | :--- |
| T1 `test_add_id_leaf_ids_real_bias_shape` | `ADD_ID leaf ids with [-1, n_expert] bias: unused slots copy src0` | X23 N2 (shadow rejected the real bias shape) |
| T2 leaf-ids `-1` | folded into T1 (leaf ids, no producer) | X23 mutation (b) — stock now exercises `shadow_add_id` |
| T3 `test_mul_mat_id_get_rows_ids_producer` | `ids from an in-graph GET_ROWS producer with no dst input` | X23 N1 (producer invisible; valid ids pre-filled, fresh `-1` unpatched) |
| T4 `test_add_id_in_run_bias` | `ADD_ID bias produced in-run: snapshot taken after the producer` | X23 N3 (bias copied before `scale` ran) |

T3 uses `GGML_OP_GET_ROWS` on an I32 table: neither src is the consumer's dst, so a
consumer-side producer scan cannot see it. The producer's output buffer is
pre-filled with in-range ids, so a pre-run scan finds nothing to patch.

T3's MUL_MAT_ID has `n_expert_used = kMoeE = 4` and the ids are a mix of valid
experts and `-1`, so both the substitute path and the zero path run.

## Note on ids >= n_expert

`shadow_mul_mat_id` treats every id outside `[0, n_expert)` — including `>= n_expert`
— as a skipped row: substitute 0 for the CPU, then zero the dst row. That is a
deliberate CPU-fallback decision, not a claim about what the reference CPU does
(stock indexes out of bounds; inkling only special-cases `-1`). Tests cover `-1`
only; ids `>= n_expert` is left as the defensive path above and is not asserted.

## Must verify at build time

1. **Compile**: `xdna-stage.cpp`, `xdna-exec.cpp`, `ggml-xdna.cpp`,
   `test_hax_routing.cpp`. Every signature was checked against `xdna_common.hpp`
   (`prepare(struct ggml_tensor *)`, `any_patched()`, `node()`,
   `needs_post_zero()`, `zero_skipped_rows()`, `zero_skipped_rows()` const).
2. **`ctest`** in `ggml-xdna/build` (stock) and `ggml-xdna/build-v3` (inkling).
3. **`test_hax_routing`** in both: `=== N checks, 0 failure(s) ===` and
   `RESULT: PASS`, with the four new verdict lines present in both builds.
4. **W3 matrix** rows `bench/inkling/harness/matrix.json`: both rows now require
   the three new/renamed verdicts and the `neg-ids: PASS` line.
5. **ASan** run of `test_hax_routing` on stock: the raw `-1` direction now runs
   there, so a regression in the split ordering shows up as an OOB write.
