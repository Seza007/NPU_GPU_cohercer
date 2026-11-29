# X9 adversarial review — P3c

Scope: uncommitted C++ changes in `ggml-xdna/src/` and C++ tests. Source was reviewed read-only; no model was loaded.

## Findings

- **MINOR — repeated filesystem scan on eligible T1 shapes.** [xdna-exec.cpp:1395](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-exec.cpp:1395) calls `t1_scan_bundles` from the graph-time shape gate, while dispatch uses cached `t1_index` ([xdna-exec.cpp:1507](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-exec.cpp:1507)). This repeats directory/file inspection on every graph evaluation for N/K geometries outside the default tile but bundle-eligible. Correctness is unaffected; likely small but avoidable prefill overhead.

## Review conclusions

- Device `supports_op` claims some shapes without an NPU kernel, but graph compute routes these to `HAX_OR_SKIP`, flushes the HAX graph range, and computes them with the CPU backend. The targeted graph fallback test verifies compute success and fallback telemetry. This is correct and preserves the documented scheduler-placement policy, with CPU performance as the tradeoff.
- The guards cover extra MUL_MAT/MUL_MAT_ID sources, v3 scale-requiring dtypes, Q8_0/NVFP4, explicit F32 precision, and FA extra sources/precision. Execute paths repeat relevant checks. No wrong-result op was found in the reviewed code.
- FA precision access uses `ggml_flash_attn_ext_get_prec` on both API versions. The v3 test sets precision through `ggml_prec_set_acc`; v2 uses its setter. The reported source confirms `ggml_prec_set_acc` is used by the fixtures.
- Tests are meaningful: the hardening suite directly exercises shape gates, device supports_op in both modes, precision/dtype/extra-source rejections, plus an actual graph fallback. One caveat: execute-path duplicate guards are not directly isolated in tests, but they defend dispatch invariants.
- `GGML_XDNA_INJECT_FAULT` now only fires when dispatch reaches an eligible NPU execution path. Shape/dtype/precision-rejected ops bypass dispatch and therefore do not count as injected hardware faults. This is a reasonable semantic boundary for a fault-injection knob; existing health-latch tests still exercise the dispatch path.
- Rejecting Q8_0/NVFP4 at device supports_op can change scheduler routing in IGPU and ACCEL, allowing another backend to claim those ops. This is acknowledged in the author report and creates a possible performance/GTT regression for existing models. It does not create a correctness defect; validate routing against the supported model/backend matrix before release.

## Verdict

**SHIP**, with one minor performance follow-up (cache bundle lookup) and one acknowledged routing risk (Q8_0/NVFP4). No blocker or major correctness issue found.

Counts: **0 blocker, 0 major, 1 minor**.

Top three:
1. Cache the non-default-geometry bundle scan.
2. Verify Q8_0/NVFP4 scheduler routing on existing non-Inkling presets.
3. Keep the graph-level CPU fallback test as a regression check for the intentional supports_op/dispatch split.
