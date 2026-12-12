# Review: d5ed87b (K-W1 / WP-L3)

## Verdict: PASS-WITH-FIXES

### Findings

- **P1 — Warm-up budget does not fully bound in-flight page-cache growth** — `ggml-xdna/scripts/warm_ranges.py:470-475` (budget check and 64 MiB `WILLNEED` hint; constants at `:42-48`). The live check accounts for `to_read` (at most 32 MiB), then issues an asynchronous hint for as much as 64 MiB. The hint overlaps the chunk, and the 64 MiB headroom covers that window under a quiet scope, but `memory.current` does not necessarily include advised pages that are still in flight. A later check can therefore observe stale headroom while earlier advice is still populating the page cache; concurrent server allocations create the same check-to-use gap. The code's claim that warm-up cannot pass `memory.high` is stronger than this sequence guarantees. **Fix:** account for the entire advised window and outstanding advised bytes in the budget before issuing `WILLNEED` (or advise no more than the checked chunk), retain headroom for concurrent scope growth, and avoid claiming a hard bound from a racy snapshot. Add a test that models delayed page-cache charging across consecutive hints.

### Review checks

- **Warm-up access:** the model is opened with `os.O_RDONLY` at `warm_ranges.py:442`; the residency map is `PROT_READ | MAP_SHARED`, and there are no file writes. `_resident_subranges` aligns the mmap file offset to the system page size, rounds the end, sizes the mincore vector with `ceil(length / page)`, and unmaps in `finally`. Mapping or `mincore` errors fall back to reading the full range. This is a valid advisory mincore pattern on the Linux target.
- **Parent exit:** cohercer always supplies `--wait-health` for its `--warm-experts` path (`cohercer.py:5005-5023`); that path captures the parent PID, installs `PR_SET_PDEATHSIG`, and checks the PID during health polling and before each chunk. Standalone helper use without `--wait-health` has no parent-death monitoring.
- **Margin calibration:** the L3 notes and raw result record 9.97 GiB at `-ub 512`, 10.77 GiB at `-ub 1024`, and a guard kill at 10.92 GiB for `-ub 2048`, with a 10.88 GiB stop limit. The measured first interval is 0.80 GiB / 512 tokens = 1.6 MiB/token. Applying that slope to `-ub 2048` adds 2.4 GiB over the historical base; it is conservative against the observed kill point, and the preflight test asserts N=11 no longer fits. The 2048 point is a lower bound from a killed run, so it validates rejection but does not independently calibrate the extrapolated slope.
- **Existing defaults:** `-ub 512` / `-b 2048` still produces exactly the historical 1 GiB margin. Lower ubatch values do not reduce the margin. Larger `-b` adds margin only above `max(ubatch, 2048)`.
- **Batch passthrough:** `_resolve_serve_cpu_moe` recognizes `-b` and `--batch-size`, including inline `=value` and underscore normalization through `_last_flag_value`, matching `effective_server_setting`'s parsing behavior for valid arguments. The resolved value is passed into preflight.

### Tests

Ran the requested command:

```text
cd <worktree>/ggml-xdna && flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py
```

Result: 634 tests ran; 2 skipped; suite exited with one setup error in the known worktree-only `TestPlanConformance`, because `plan_ggml_xdna.md` is absent. No other test failures were reported.

### Evidence reviewed

- `ggml-xdna/docs/notes/2026-12-12-KW1.md`
- `ggml-xdna/docs/notes/2026-12-12-L3.md`
- Raw K-W1 and WP-L3 artifacts under the main checkout's `ggml-xdna/docs/results/2026-12-12/`
