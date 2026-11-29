# X23 review: negid2 (second-round fix for -1 MUL_MAT_ID / ADD_ID ids)

Scope: uncommitted diff under `ggml-xdna/src/` and `ggml-xdna/tests/test_hax_routing.cpp`, plus the claims in `ggml-xdna/docs/review/negid2-verify.md`.
Method: read-only. No builds, no test runs, no commits. Read the diff, the stock ggml source at `~/llama.cpp`, and the test fixtures. Line numbers are the current file state.
Reference: stock `~/llama.cpp/ggml/src/ggml.c:2120-2139` (ggml_add_id), `~/llama.cpp/ggml/src/ggml-cpu/ops.cpp:704-752` (ADD_ID), `~/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:1633` (MUL_MAT_ID reads raw id into `matrix_row_counts[i02]`).

## Verdict: FAIL

The X22 findings are not all closed. Three correctness defects remain (F1 detection, ADD_ID shape gate, bias snapshot), and the test gating the verify report relies on hides exactly the stock-build failures. The fixes are small and listed in section 4.

---

## 1. Status of X22 findings

| X22 | Status | Evidence |
| :--- | :--- | :--- |
| F1 stale ids scan | **NOT CLOSED.** Split is keyed on a detector that checks the wrong direction (N1 below). Works for the `ggml_cpy` fixture only by accident. | `ggml-xdna.cpp:667-672`, `xdna-stage.cpp:654-685` |
| F2 ADD_ID with -1 | **NOT CLOSED for real shapes.** Shadow is rejected whenever bias rows != ids slots (N2). Test fixture uses the one shape that passes. | `xdna-stage.cpp:811-819`, `test_hax_routing.cpp:2255` |
| F3 deque alloc / double scan | **PARTIAL.** `std::deque` gone. Still allocates per flush (see N5). Header claim false. | `xdna_common.hpp:341-342`, `ggml-xdna.cpp:697`, `xdna-stage.cpp:876` (`prepare()`) |
| F4 extra compute calls | **OPEN, unmeasured.** The any-produced path now splits every node of a run that has an in-run producer, patched or not. | `ggml-xdna.cpp:704-721` |
| F5 `sub.size` overwrite | **CLOSED.** No `sub.size` assignment in the new code. | `ggml-xdna.cpp:729-756` |
| F6 ids >= n_expert, NPU paths | **CLOSED on NPU.** Zeroed on success path and empty-groups path. **Still open on CPU fallback:** ids >= n_expert are not patched, so stock reads out of bounds (`ops`/`ggml-cpu.c:1633`). Header claims otherwise. | `xdna-exec.cpp:2909-2910`, `xdna-exec.cpp:3084-3085`, `xdna_common.hpp:291-296` |
| F7 flag leak on exception | **CLOSED** for `recompute_single_node_on_cpu`. | `xdna-exec.cpp:252` (`FlagGuard`) |

---

## 2. Q1: F1 deep check (ids producers, aliasing, ordering, status)

### N1 (important) — producer detector checks the wrong direction

- Where: `xdna-stage.cpp:654-685` (`xdna_ids_written_between`), called from `ggml-xdna.cpp:667-672`.
- Code: for each in-run `writer`, it loops over `writer->src[0..n_src)` and returns true if any *input* resolves to the ids' base. It never checks the writer's *output* (`writer` itself, resolved through `view_src`).
- Consequence: a producer's own output is never compared to the ids base. The only reason the current fixture detects anything is that `ggml_cpy(fresh, src)` takes its destination `src` as `src[1]`, so the cpy node "reads" the base. A real ids producer (`GGML_OP_ARGSORT` / top-k, `src[0]` = probs) has no such input, so it is invisible.
- Failing scenario S1 (raw -1 reaches stock CPU): HAX graph `[A = ARGSORT(probs) -> ids, N = MUL_MAT_ID(src2 = view(A))]`, both in one run, N not NPU-routed (M below threshold or unsupported dtype).
  - Previous step's ids contain no -1, so the outer `prepare()` (`ggml-xdna.cpp:694`) snapshots no negatives and `any_patched()` is false.
  - `ids_unfinished(N)` is false (no in-run "reader" of the base other than N itself, which is skipped), so no split.
  - Fresh ids contain -1, so stock `ggml-cpu.c:1633` writes `matrix_row_counts[-1]`. Out-of-bounds write.
- Failing scenario S2 (silent wrong output): same graph, stale ids contain -1 at odd slots, fresh ids are all valid.
  - Outer prepare shadows N with expert 0 for the stale -1 slots. Rows whose fresh id is valid compute with expert 0 instead of their real expert.
  - Zeroing reads live ids (`zero_skipped_rows_at` -> `xdna_zero_negative_id_rows`), finds no -1, zeroes nothing. Wrong logits, no error.
- Masking: in real MoE graphs the same ids also feed `get_rows(probs, ids)`. If that node lands in the same run it spuriously makes the detector true. The split then depends on graph shape, not on the producer. The test suite has no producer other than `ggml_cpy`.
- Fix (exact): replace the body of `xdna_ids_written_between` so the test is on the writer's output:
  ```cpp
  for (int i = from; i < to; ++i) {
      const struct ggml_tensor * out_base = nullptr;
      if (nodes[i] != nullptr && nodes[i] != node &&
          xdna_ids_resolve_storage(nodes[i], &out_base) && out_base == base) {
          return true;
      }
  }
  ```
  `ggml_cpy` into a view of a leaf resolves to that leaf (`cp->view_src == src`), so the existing `ggml_cpy` fixture still matches. Also add a byte-range overlap check (`writer->data` .. `+ggml_nbytes`) against the ids range, to cover storage that is shared without `view_src`. Pointer compare only, so cheap.
- Also: `xdna_ids_resolve_storage` stops after 16 hops and returns the 16th ancestor silently (`xdna-stage.cpp:638`). Return false (treat as unknown -> unfinished) when the depth cap is hit.

### N2 (important) — ADD_ID shadow rejects every real shape

- Where: `xdna-stage.cpp:811-819`.
- Code: `if (n_rows != n_slots || ...) return false;` with `n_rows = src1->ne[1]` (bias rows) and `n_slots = ids->ne[0]` (= `n_expert_used`).
- Stock ggml constrains only `a->ne[1] == ids->ne[0]` and `a->ne[2] == ids->ne[1]` (`ggml.c:2126-2128`). `b->ne[1]` is `n_expert`, not `n_used`. In a real MoE, `n_expert` is 8x to 256x `n_expert_used`.
- Failing scenario S3 (stock, the case the patch exists for): `a[256, 2, T]`, `b[256, 4]`, `ids[2, T]`, one slot = -1.
  - `shadow_add_id` returns false, `prepare()` pops the shadow (`xdna-stage.cpp` `prepare`), raw -1 reaches `ops.cpp:746` (`GGML_ASSERT(i11 >= 0 ...)`). Debug: abort. Release: `src1 + (-1)*nb11` reads one row before `b`, silently wrong bias.
- Why the tests miss it: fixture `test_hax_routing.cpp:2255` builds `b` as `[kMoeN, kMoeUsed]`, so `n_rows == n_slots == 2`. The only shape that passes the gate is the shape the test uses. `kMoeE = 4` (`test_hax_routing.cpp:1095`) is never used for ADD_ID bias.
- Fix (exact): delete the `n_rows != n_slots` term at `xdna-stage.cpp:819`. Keep `n_rows >= std::numeric_limits<int32_t>::max()`. Fix the comment at `xdna-stage.cpp:816-818`: ggml_add_id asserts `a->ne[1] == ids->ne[0]` only; bias rows are `n_expert`, and the shadow appends one zero row at index `n_rows`, which is valid for any `n_rows`. Also check `src1->ne[0] == src0->ne[0]` (ggml asserts it, but a shadow should not rely on it).

### N3 (important) — bias (src[1]) snapshot taken before its in-run producer runs

- Where: `xdna-stage.cpp:826` (`shadow_add_id` copies `src1->data` into `sh.bias` at prepare time), and `ggml-xdna.cpp:667-672` (`ids_unfinished` only inspects `node->src[2]`).
- Scenario S4 (silent wrong output): HAX run `[B = ggml_scale(bias_leaf) -> bias, C = ADD_ID(a, B, ids_leaf)]`, ids_leaf contains -1.
  - Outer prepare copies `B`'s memory before `B` computes. `ids_unfinished(C)` is false (ids are a leaf), so no split. Shadow bias = stale or uninitialised memory. Valid rows add garbage.
- Fix: in `ids_unfinished`, for ADD_ID also run the same writer check on `node->src[1]`. Any in-run writer of src[1] must force the per-node path. Alternatively, restrict shadow_add_id to `src1` whose base is a leaf or outside `[run_start, run_end)`. The first is simpler.

### Other F1 sub-questions

- **View of view:** `resolve` follows `view_src` up to 16 hops (see N1 fix).
- **In-place ops:** ggml in-place ops return `view_tensor(a)` with `view_src = a`, so resolve covers them. OK.
- **Different tensors sharing buffer ranges, no `view_src`:** not detected. Covered by the byte-range check added in the N1 fix.
- **Producer in an earlier async / NPU dispatch:** not a live risk. NPU runs are waited synchronously (`xdna-exec.cpp:3064`, `wait2`; `synchronize()` is a no-op, `xdna-exec.cpp:3336`). NPU ops output F32, so they cannot produce I32 ids. `mm_batch` is flushed before any HAX run starts (`ggml-xdna.cpp:830`, `854`, `863`).
- **Split ordering:** correct per node. Node i is prepared after its predecessors ran, in the any-produced path (`ggml-xdna.cpp:704-721`). Zeroing happens before later nodes in the patched path (`ggml-xdna.cpp:736-745`).
- **Error status:** propagated from every `ggml_backend_graph_compute` in `flush_hax` (`ggml-xdna.cpp:716-718`, `742-744`, `752-754`). On failure zeroing is skipped, which is fine because the graph fails.
- **ADD_ID shadow, n-dim, strides, offsets:** shadow ids copy `ne[]`, recompute `nb[]` contiguously over `(n_slots, n_tokens)`, and gather through strided `read_id_at`. Correct for `ids->ne[2] == ne[3] == 1`, which ggml enforces for ADD_ID. `view_offs = 0` is correct because `data` already includes the offset. PASS.
- **ADD_ID dst aliasing src0/src1:** `dst` is a fresh allocation; ggml's allocator does not alias a node's dst with its own parents. The bias and ids are private copies, so there is no read/write conflict. PASS (not tested; reasoning only).
- **MUL_MAT_ID shadow, scale src[3]:** scale is read live from the original node at compute time, not from the shadow. Correct.

---

## 3. Q2: is the stock-build gating justified?

**No.** The gating is a leftover of the pre-fix behaviour and now hides the regression it was meant to test.

- Source: `shadow_add_id` and `shadow_mul_mat_id` are not `#ifdef`-gated. The XDNA path patches on stock already. Stock ggml-cpu cannot take raw -1 for ADD_ID (`ops.cpp:746` asserts) or MUL_MAT_ID (`ggml-cpu.c:1633` has no check). So patching on stock is required, not optional.
- Tests: `test_hax_routing.cpp:2209-2213` (pending-ids raw direction) and `2328-2335` (ADD_ID fresh -1) run only when `XDNA_TEST_CPU_ACCEPTS_NEG_IDS` is defined. The reference oracles in those tests are computed analytically (`pending_ids_reference`, and the ADD_ID `want` loop at `test_hax_routing.cpp:2297-2305` sets `bv = 0` for `id < 0`), **not** by running the CPU on -1. The reason for the gate (running raw -1 through the CPU on stock) therefore does not apply to the XDNA path once `src/` patches the node.
- Once N1 is fixed, the raw -1 cases must reach the CPU patched on stock too. If N1 regresses, the stock build is the only one where the bug shows as an out-of-bounds write, so it must run there.

Exact changes:

1. `ggml-xdna/tests/test_hax_routing.cpp:2209-2213`: remove the `#if`. Always call
   `run_pending_ids_case("ids view over an in-graph producer; stale has no -1, fresh does", false, true, true);`
2. `ggml-xdna/tests/test_hax_routing.cpp:2142-2178` (`run_pending_ids_case`): drop the `run_xdna == false` branch. Keep the parameter only if other callers need it.
3. `ggml-xdna/tests/test_hax_routing.cpp:2328-2335`: remove the `#if`. Always call the `ADD_ID -1 slots copy src0 (stale valid, fresh unused)` case. Remove the `[note]` branch.
4. `ggml-xdna/tests/test_hax_routing.cpp:1967-1983` and `1493-1567` (the fork probe): keep as informational. It documents stock behaviour and does not gate anything.
5. Add these cases (each must fail on the current tree and pass after the section 4 fixes):
   - T1: ADD_ID with `b` shaped `[kMoeN, kMoeE]` (`kMoeE = 4`, `kMoeUsed = 2`). Fails today by N2 (shadow rejected, raw -1 reaches stock).
   - T2: ADD_ID with leaf ids containing -1 and no producer. Exercises `shadow_add_id` on stock without pending-ids machinery. Catches mutation (b) on stock.
   - T3: pending-ids with an **ARGSORT-style** producer (`ggml_argsort` or equivalent I32 producer, `src[0]` = F32 probs), and the MUL_MAT_ID as its sole in-run consumer. Fails today by N1 (S1 and S2).
   - T4: ADD_ID whose `src1` is produced in the same run (bias = `ggml_scale(leaf)`), ids leaf with -1. Fails today by N3 (S4).
6. Keep the stock `ASan` run from negid2 section 5; with the gate removed it now covers the raw-direction cases on stock.

---

## 4. Other findings

### N5 (nit, perf) — per-flush allocations and wasted outer prepare

- `ggml-xdna.cpp:694` runs `patcher.prepare()` over the whole run before the any-produced check. In the any-produced path its shadows are built from stale values and then discarded. Move it below the branch (after `if (any_produced) { ... }`).
- `prepare()` pushes every node into `order_` and `patched_` on every call, so a local `XdnaCpuIdPatcher` allocates on every flush even with no -1. `ggml-xdna.cpp:697` (`std::vector<char> produced_here`) also allocates each flush. The header claim `xdna_common.hpp:341-342` ("Allocation-free when nothing carries a negative id") is false. Fix: `reserve` once per graph, or cache the patcher in `XdnaBackendContext`.
- `ids_unfinished` now runs `xdna_ids_written_between` (O(run length) per MUL_MAT_ID / ADD_ID) on every flush, whether or not any id is negative. This is required for correctness (the decision cannot depend on negativity at scan time), but it should be cached per graph (set of resolved bases written in the graph) rather than rescanned per node per flush. Measure on the W3 graph before accepting it.

### N6 (nit, doc) — header claims overstated

- `xdna_common.hpp:291-296`: "Every MUL_MAT_ID the XDNA backend hands to a CPU fallback must therefore carry only in-range ids." False for ids >= n_expert on the CPU fallback path (stock `ggml-cpu.c:1633` indexes out of range; not patched). Either patch ids >= n_expert in `shadow_mul_mat_id` (substitute 0 and add it to `needs_post_zero` / `zero_skipped_rows_at`) or narrow the comment to -1.
- `xdna-stage.cpp:816-818`: wrong assert description (see N2).

### F4 (perf, unmeasured) — compute-call splitting

- Cost per patched node is two extra `ggml_backend_graph_compute` calls (chunk before, chunk after). The any-produced path adds one call per node for every run with an in-run producer. Measure with -1 present on the W3 graph before merging.

---

## 5. Test-claim check of `negid2-verify.md`

- Section 4 mutation (a) (`if (false && any_produced)`) is caught only on the stale-`-1` direction, and the `build` log shows the raw direction is not run on stock. That is consistent with N1/Q2 above: stock never exercises the raw direction.
- Section 4 mutation (b) (ADD_ID substitutes expert 0) passes on stock. Under Q2 change 3 it must fail on stock. It is not a fix for the test; it is a gap the gate hides.
- Section 3, fix 3: the report's change to `ggml_cpy(f.ctx, f.fresh, f.src)` view check is a test-side adjustment that matches the current (buggy) detector. It is not evidence the detector is right.
- The report's "279 / 287 checks PASS" is for the current tests. None of T1-T4 exist, so those counts do not cover N1-N3.

---

## 6. Required fixes before PASS (ordered)

1. N1: rewrite `xdna_ids_written_between` to check writer output resolution plus byte overlap; depth-cap returns unknown. (`xdna-stage.cpp:638`, `654-685`)
2. N2: delete `n_rows != n_slots` (`xdna-stage.cpp:819`) and fix the comment (`816-818`).
3. N3: treat ADD_ID `src[1]` in-run writers as unfinished (`ggml-xdna.cpp:667-672`).
4. Q2 changes 1-3: remove the three `XDNA_TEST_CPU_ACCEPTS_NEG_IDS` gates in the pending-ids and ADD_ID paths.
5. Add T1-T4; confirm each fails on the current tree before the fixes (so the test is proven to catch N1-N3), then passes after.
6. N5 perf cleanup and F4 measurement; N6 header comment fix.
7. Re-run: stock `build` and inkling `build-v3` `test_hax_routing`, stock ASan run, and W3 matrix. Report counts.

No commit, no build, no test run performed for this review.
