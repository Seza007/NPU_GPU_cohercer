# X24 review: negid3 (rebuilt `flush_hax`, one-node patcher, tests T1/T3/T4)

**Reviewer:** read-only sub-agent. Working tree not modified. All experiments ran in
`/tmp/x24/` copies (`base/` = working tree snapshot, `work/` = mutated copy, builds
`build-v2` = stock `/home/eternal_whisker/llama.cpp`, `build-v3` = inkling
`/home/eternal_whisker/llama.cpp-inkling`). No model was run. Builds used
`flock /tmp/inkling-model.lock` and `-j4`.

**Verdict: FAIL.** One blocking defect: the goal "-1 expert ids never reach a CPU that
cannot handle them" does not hold on stock. Ids consumers that the XDNA device declines
are placed by the ggml scheduler on the stock CPU backend, which never passes through
`flush_hax` or the patcher. Reproduced below (abort, rc 134).

---

## Part 1: attack

### Blocking

**B1. Id consumers the device declines bypass the patcher; stock ggml-cpu gets raw `-1`.**

The patcher only runs on nodes that XDNA *claims* (they enter the HAX run through
`ggml_backend_xdna_device_supports_op`) and on the NPU-fallback `recompute_single_node_on_cpu`.
Any id op the device declines goes to the scheduler's next backend (CPU), and `flush_hax`
never sees it. Three declines reach that case:

1. **IGPU, foreign WEIGHTS buffer.** `ggml-xdna.cpp:1280` calls
   `op_has_foreign_weight_buffer(op)` (`ggml-xdna.cpp:386-413`). That returns true for any
   `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` buffer that is not an XDNA type, so CPU-resident
   weights count as foreign. An `ADD_ID` whose bias (or a `MUL_MAT_ID` whose experts) sits in
   an ordinary CPU weights buffer is declined. That covers a partial `-ngl` split, where
   CPU-resident layers are the common case.
2. **ACCEL mode.** `ggml-xdna.cpp:1212-1236`: `ADD_ID` is never claimed in ACCEL, and
   `MUL_MAT_ID` is claimed only when `compute_accel_batch(op) >= T`, so decode (M=1) is declined.
3. **Unhealthy latch / non-host buffers.** After a fault, `supports_op` declines everything
   except preallocated tensors (`ggml-xdna.cpp:1181-1192`). `hax_supports_op` also declines any
   non-host buffer (`ggml-xdna.cpp:471-480`).

Measured with `T24_ONLY=ROUTE` (scratch test, `/tmp/x24/test_filtered.cpp`):

| mode | case | `supports_op` |
| :--- | :--- | :--- |
| accel | ADD_ID, all XDNA_Host | 0 |
| accel | ADD_ID, bias in CPU WEIGHTS | 0 |
| accel | MUL_MAT_ID decode n_tok=1, XDNA_Host | 0 |
| igpu | ADD_ID, all XDNA_Host | 1 |
| igpu | ADD_ID, bias in CPU WEIGHTS | 0 |
| igpu | MUL_MAT_ID decode n_tok=1, XDNA_Host | 1 |

Reproduction (`T24_ONLY=ROUTE_COMPUTE`, IGPU, bias in CPU WEIGHTS buffer, all ids `-1`,
sched over `{xdna, cpu}`):

- stock (`build-v2`): `[route-compute] ADD_ID placed on backend 'CPU'`, then
  `ggml-cpu/ops.cpp:746: GGML_ASSERT(i11 >= 0 && i11 < ne11) failed`, **rc=134 (SIGABRT)**.
- inkling (`build-v3`): `RESULT: PASS` (inkling's ADD_ID does `memcpy(src0)` for -1).

The MUL_MAT_ID case with CPU-resident expert weights uses the same predicate. I did not run it,
but it follows from the same code path. Stock indexes the row table with the raw `-1` (the
HEAD-tree SIGSEGV in `negid3-verify.md` §4A is the same failure).

Scope: the guarantee in `xdna_common.hpp` and in the `flush_hax` comment ("A consumer whose ids
cannot be rewritten fails the compute instead of reaching a CPU raw") holds only for XDNA-claimed
nodes. The `cfg.disabled` case (device fully off) is out of scope.

Fix direction (not applied, reviewer does not edit):
- In `ggml_backend_xdna_device_supports_op`, claim `ADD_ID` and `MUL_MAT_ID` whenever the
  node is host-backed (`hax_supports_op`). The exception is a foreign non-CPU weights buffer, which
  is what R-6 excludes. Plain CPU WEIGHTS buffers should be allowed for id ops, since the HAX CPU
  is that same CPU. Apply this in ACCEL too, for `ADD_ID` and decode `MUL_MAT_ID`. Then every id
  consumer enters `flush_hax` and the patcher.
- Add a regression test: scheduler over `{xdna, cpu}`, bias in CPU WEIGHTS, `-1` ids, expect
  PASS on stock. The probe in `/tmp/x24/route_probe.txt` (`t24_route_compute`) is a starting point.

### Non-blocking

**N1. `flush_hax` split correctness, checked and clean.** Checked by reading:
- No double compute. A non-patched consumer leaves `cursor = i`, so the node is computed in the
  next segment. A patched node sets `cursor = i+1`.
- Status: every `compute_upto` and patched compute propagates its status. `prepare` false returns
  `GGML_STATUS_FAILED`.
- `sub.nodes` can dangle after the loop, but `compute_upto` early-returns when `cursor >= upto`,
  so it is never read stale.
- Segment boundaries (first, last, consecutive patched nodes) are covered by the algebra above.

**N2. Zeroing vs. later nodes and aliasing.** `zero_skipped_rows` writes the same bytes the
reference writes (`memset` at `slot*nb1 + token*nb2`, matching inkling `ggml-cpu.c:1803`), and it
runs before any later node. No later node reads across it. No defect found.

**N3. `recompute_single_node_on_cpu`.** `prepare` runs before the COMPUTE flag is set. `FlagGuard`
restores flags on every path. Zeroing reads live ids after compute. No defect found.

**N4. ADD_ID shape vs real `ggml_add_id` semantics.** Asserts match in both trees
(`ggml.c:2126-2128` stock, `ggml.c:2170-2172` inkling). The shadow stride math matches the CPU
reads (`nb20`/`nb21` for ids, `nb11` for bias rows). `for_each_id` flattens in `i0`-fastest
order, which matches the contiguous `nb` the shadow declares. No defect found.

**N5. Sign of zero.** The shadow computes `src0 + 0`, so `src0 = -0.0f` becomes `+0.0f`. Inkling
`memcpy`s and keeps `-0.0f`. They compare equal (`==`) but differ bitwise. Only a bit-exact
comparison would notice. Non-blocking.

**N6. Out-of-range ADD_ID ids.** Ids `>= n_rows` (not `-1`) are silently redirected to `src0`.
Both reference trees assert there, so this differs only where the reference aborts. Non-blocking.

**N7. Test gap: no ADD_ID with an in-run ids producer.** T1 and T4 use leaf ids, and T3 is
MUL_MAT_ID only. A regression that snapshots ADD_ID *ids* early would pass the suite. I did not
run this as a mutant, so it is by reading only.

**N8. T3 is blind on inkling.** On inkling the stale-ids mutants (M1, M5) pass, because the
un-patched `-1` reaching inkling is handled correctly. T3 therefore detects the ordering bug on
stock only. Acceptable, since the bug is a stock problem. Note that `negid3-impl.md`'s table does
not say this.

**N9. Performance.**
- Extra `ggml_backend_graph_compute` calls. Microbench (`/tmp/x24/bench/graph_split.cpp`, stock
  CPU, 120 nodes, idle host): one call vs 120 single-node calls gives **+1.2 µs per call at 8
  threads, +2.2 µs at 16, +0.09 µs at 1**. A 40-layer MoE with about 3 id consumers per layer is
  about 120 extra calls, roughly 0.1-0.3 ms per token. Small. (A first run during a parallel
  build showed 89 µs; that was load noise, not used.)
- The `ADD_ID` shadow copies the whole bias `[n_bias x n_expert]` each call when any `-1` is
  present. Estimate, not measured: a 2048 x 256 F32 bias is 2 MB per call, about 80 MB per token
  over 40 layers, roughly 5-15 ms per token at 5-15 GB/s. This matters only when `-1` appears on
  every token. Suggest measuring with real bias sizes, or caching the shadow per
  (bias pointer, bias version).

**N10. `prepare` failure on degenerate ids.** `ids_valid` requires `ne[0] > 0 && ne[1] > 0`. A
zero-token graph would fail the whole compute instead of being a no-op. Not reachable in practice.

---

## Part 2: do T1, T3, T4 catch their bugs individually?

Each test was run alone via `T24_ONLY=T1|T3|T4` (scratch filter, `/tmp/x24/run_one.sh`).
Mutants were applied to `/tmp/x24/work/src` by `/tmp/x24/mutate.py`. The sweep is `/tmp/x24/sweep.sh`,
and logs are in `/tmp/x24/logs/`.

Mutant definitions:
- **H**: committed HEAD `ggml-xdna/src/*` (no patcher).
- **M1**: `prepare` (ids and bias) runs before the preceding segment is computed. This is the
  `negid3-verify` §4B mutant.
- **M3**: `shadow_add_id` rejects `bias rows != ids slots`. This reintroduces X23 N2.
- **M4**: ADD_ID patched from a snapshot taken before its segment (bias and leaf ids), MUL_MAT_ID
  after. Isolates the ADD_ID bias ordering.
- **M5**: MUL_MAT_ID ids snapshotted early, ADD_ID late. Isolates the MUL_MAT_ID ids ordering.

Results (`ok` = all checks pass; `FAIL` = check failure; `abort` = process aborted on GGML_ASSERT):

| variant | stock T1 | stock T3 | stock T4 | inkling T1 | inkling T3 | inkling T4 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| BASE (working tree) | ok | ok | ok | ok | ok | ok |
| H (HEAD src) | abort | FAIL | abort | ok | ok | ok |
| M1 | ok | FAIL | FAIL | ok | ok | FAIL |
| M3 | FAIL | ok | FAIL | FAIL | ok | FAIL |
| M4 | ok | ok | FAIL | ok | ok | FAIL |
| M5 | ok | FAIL | ok | ok | ok | ok |

Per test:
- **T1 (ADD_ID leaf ids, real bias shape).** Catches its bug (M3) on both trees, 2 failures each.
  It does not catch ordering bugs (M1, M4, M5). That is correct, because its ids are leaves. On HEAD
  stock it dies in `GGML_ASSERT` before its own check, which is still a catch.
- **T3 (GET_ROWS ids producer).** Catches the ordering bug (M1, M5) on **stock only**. On inkling it
  is blind (N8). The HEAD stock failure is a value mismatch, not a crash.
- **T4 (ADD_ID bias produced in-run).** Catches the bias ordering bug (M4, and M1) on **both**
  trees, with the expected check text "ADD_ID in-run bias snapshot sees the scaled values".

All three pass on BASE for both trees, so there is no false positive. Unpatched BASE is clean.

---

## Other checks

- Build and tests in `negid3-verify.md` were not re-run here. The BASE rebuild in `/tmp/x24`
  built and passed T1/T3/T4 individually on both trees.
- Working tree unchanged: `git status` matches the session start. Only this file was added.

## Required before PASS

1. Fix B1 (claim host-backed id ops, or equivalent) and add the scheduler-placement regression
   test. Re-run the sweep on the fix.
2. Optional: N7 test, N9 measurement.

---

## Resolution

**B1 is accepted as out of scope and is NOT to be fixed.** Only `llama.cpp-inkling` trees produce `-1` expert ids (via `llama-moe-cache` `cpu_map`), and `llama.cpp-inkling`'s CPU backend handles `-1` natively in both `MUL_MAT_ID` and `ADD_ID`. Stock `llama.cpp` has no such `-1` producer. `ggml_backend_xdna_device_supports_op` is left unchanged.
