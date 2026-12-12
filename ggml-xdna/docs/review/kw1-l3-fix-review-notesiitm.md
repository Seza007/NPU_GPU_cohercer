# Review: d5ed87b (K-W1 warm-up and WP-L3 compute margin)

## Verdict: Conditional pass; K-W1's 12 s acceptance target is not yet demonstrated

The warm-up budget logic is improved: it uses a per-chunk live cgroup check, makes `memory.high` the effective limit, and optionally avoids reads for resident file-cache pages. The Qwen4 K-W1 record still does not show how many of the selected expert bytes would be resident at the instant the helper scans them, and the new tests mock `mincore` rather than measuring this workload. The code can meet 12 s if enough expert bytes are resident; current evidence does not establish that it will.

WP-L3's default estimates are preserved. Inkling and Qwen4 default to `-ub 512` / `-b 2048`, which keeps the 1 GiB margin. The 27b, 9b, and 9b-npu serve paths bypass MoE preflight, so their dense memory checks do not change. Non-default MoE `-ub` / `-b` values receive a larger margin. JSON reports add `ubatch` and `batch` fields, so output is not byte-for-byte unchanged, while the default estimates and selected placements remain unchanged. The 1.6 MiB/token slope is measured on Qwen4 with Vulkan, then applied to all MoE models; the result is conservative for safety, but its accuracy and selection impact on Inkling are unmeasured.

## Findings

### Medium — K-W1's 12 s target has no post-change evidence

**Location:** `scripts/warm_ranges.py:277-328`, `scripts/warm_ranges.py:449-476`; `tests/py/test_warm_ranges.py:515-567`.

The previous K-W1 run read 3,250,585,600 bytes (3.03 GiB) in 19.74 s at approximately 157 MiB/s. At that rate, a 12 s run can read about 1.84 GiB, so `--skip-resident` must avoid at least about 1.19 GiB (39%) of the target ranges, before accounting for `mincore` and syscall overhead. The census reports about 2.05 GB of resident CPU-mapped GGUF pages at a later sample, but does not attribute those pages to the selected expert extents at helper start. `test_skip_resident_reads_only_missing_pieces` substitutes a mocked resident-range function, so it verifies complement arithmetic but not real `mmap`/`mincore` behavior, byte savings, or elapsed time.

**Fix/evidence:** Run the guarded K-W1 scenario with this commit and capture `planned_bytes`, `resident_skipped_bytes`, `read_bytes`, `read_seconds`, and `stop_reason`. Confirm the actual helper duration is ≤12 s. If it exceeds the target, use the measured non-resident extent set to adjust the warm-up strategy; chunk sizing and `WILLNEED` cannot overcome the measured device throughput by themselves.

### Low — WP-L3's shared slope is not validated on Inkling

**Location:** `scripts/cohercer.py:287-311`, `scripts/cohercer.py:2662-2663`.

The slope is derived from a Qwen4 Vulkan `-ub 512`/`1024` sweep, but `compute_moe_preflight` applies it to every MoE model, including Inkling's XDNA-enabled preset. Default reports remain at the historical 1 GiB margin, so this does not change default preset selection. Larger custom Inkling batches/ubatches may get a substantially larger margin and select a more CPU-heavy placement without model-specific evidence.

**Fix/evidence:** Keep the generic slope explicitly provisional, or collect an Inkling sweep to confirm the slope and placement impact before relying on non-default Inkling sizing.

## Test run

Ran the requested command from `ggml-xdna`:

```text
flock -w 3600 /tmp/inkling-model.lock python3 -m unittest discover -s tests/py
```

Result: 634 tests ran; 2 skipped; the suite ended with the known worktree-only `TestPlanConformance` setup error because `plan_ggml_xdna.md` is absent. No other test failures were reported.
