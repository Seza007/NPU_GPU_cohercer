# Y8 review: WP-21 graph_compute integration

Verdict: **FAIL**

## Findings

1. **I6 is violated by stats JSON when co-execution is off.** `xdna_stats_dump()` unconditionally appends `v2_coexec` fields with defaults (`mode: off`, zero counters). Thus telemetry output is not identical to committed HEAD even when the environment is unset/off. The mode-off path does avoid constructing a co-engine/table and passes null pointers to the batch executor, but that does not satisfy the full bit-for-bit invariant.
2. **Integration test does not establish the requested cross-mode equivalence.** The off and CPU cases run in one process against global stats state; stats are dumped at backend free and overwritten cumulatively. The CPU case checks output against the first off result, but its `compare_f32` accepts NMSE ≤ 1e-7, so it is not a strict bit-identical assertion. More importantly, the required temporary mutation proof was not performed, so sensitivity of the test to a broken co path is unverified.
3. The changed row-view helper builds temporary contexts/tensors and frees them synchronously after dispatch. This appears lifetime-safe for the current synchronous NPU/CPU paths. It copies row strides and offsets from src1/dst and redirects `mm->data` to the dst view. No hardware XRT M-split registration check was run.

## Checks

- Existing `XdnaCpuIdPatcher`, `flush_hax`, and `recompute_single_node_on_cpu` implementations are not modified by this diff.
- Shutdown explicitly resets `co` before `hax_cpu_backend`; the CPU co-engine destructor/join implementation is outside the four-file diff and was not independently revalidated here.
- Both requested builds completed. All 15 CTests passed in `build-v2-api2` and `build-v2-api3`.
- NPU-slice failure after co submission, post-submit co failure, R-9 fault ordering, and XRT tile registration behavior were not fault-injected or hardware-verified.
- The requested temporary test mutation and restoration were not performed.

## Resolution (orchestrator)

- Finding 1 fixed: the stats JSON now writes the v1.0.3 byte layout unless the v2
  mode is not `off`. `v2_coexec` appears only when co-execution ran.
- Finding 2 fixed: `compare_f32` now requires zero bit mismatches (rows are
  independent, so the CPU co-engine must be bit-identical to mode off). Mutation
  proof: offsetting the co-engine output pointer by 4 bytes makes
  `test_v2_integration_cpu` fail at the swiglu comparison; restored afterwards and
  all 15 CTests pass in both API trees.
- Finding 3 stays open: the tile rule (no new xclbin/hw_context under an M-split) and
  the NPU-slice/R-9 failure orderings are not verified on silicon or by fault
  injection. They belong to WP-30 (needs a T1 bundle) and are NOT covered by this
  commit.
