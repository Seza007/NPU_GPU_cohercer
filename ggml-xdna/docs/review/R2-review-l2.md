# V3-R2 review (routing pipeline)

**Verdict: FAIL**

## Findings

1. **High: the N gate can move a rejected graph node onto Vulkan and add weight copies.**
   `ggml_backend_xdna_device_supports_op` rejects dense MUL_MAT when `N < min_n`
   ([src/ggml-xdna.cpp:1424-1429](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:1424)),
   while the ACCEL placement rationale immediately below says unbundled shapes must remain
   claimed so host-resident weights do not fall through to CPU placement and then Vulkan's
   offload pass ([src/ggml-xdna.cpp:1442-1453](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:1442)).
   The N gate has the same placement consequence for *bundled and unbundled* small-N nodes:
   they leave XDNA's graph partition, and Vulkan may take them and copy the XDNA_Host weight
   into its compute buffer. This can add copies and GTT use, undermining the stated small-N
   routing goal. Consider retaining XDNA/HAX ownership for gated nodes and selecting the CPU
   fallback there, or otherwise proving scheduler placement avoids the Vulkan offload.

2. **Medium: cohercer does not preserve or scrub the new gate environment variables.**
   `XDNA_ENV_KEYS` omits `GGML_XDNA_MIN_N` and all seven accepted per-type variables
   ([scripts/cohercer.py:250-260](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/scripts/cohercer.py:250));
   it is used to retain/drop inherited XDNA settings ([scripts/cohercer.py:804-813](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/scripts/cohercer.py:804)).
   Consequently `serve` can drop the user's N-gate configuration when XDNA is enabled, or
   leave it inherited when XDNA is disabled. Add the global and override names to that tuple.

## Pipeline checks

- The N check correctly uses `src0->ne[1]` as N, is limited to dense MUL_MAT, and runs after
  the existing M/min_batch admission check in both `supports_op` and graph route selection
  ([src/ggml-xdna.cpp:464-470](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:464),
  [src/ggml-xdna.cpp:1415-1429](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:1415),
  [src/ggml-xdna.cpp:954-961](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:954)).
- T1 selection remains downstream of that check; the N threshold itself does not alter bundle
  lookup. The override table includes all five T1 tags (Q4_K/Q5_K/Q6_K/BF16/F16), plus Q4_0,
  which has T2 support, and Q8_0, which is listed by the sequencer but explicitly rejected by
  the NPU support predicate. Thus the extra names do not leave an actually supported type
  without an override; Q8_0 is currently inert until its explicit rejection is removed
  ([src/ggml-xdna.cpp:122-137](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:122),
  [src/xdna-exec.cpp:647-655](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-exec.cpp:647),
  [src/ggml-xdna.cpp:1257-1266](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:1257)).
- WP-M1 remains independent: ACCEL still rejects MUL_MAT_ID unless
  `GGML_XDNA_CLAIM_MUL_MAT_ID` is enabled, and the new helper returns false for non-MUL_MAT
  ops ([src/ggml-xdna.cpp:1412-1414](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:1412),
  [src/ggml-xdna.cpp:464-467](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:464)).
- The v2 planner is unchanged and has no min-N awareness: it plans wave nodes from split-table
  costs ([src/xdna-exec.cpp:2894-2895](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-exec.cpp:2894),
  [src/v2/xdna-coexec-plan.cpp:20-39](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/v2/xdna-coexec-plan.cpp:20)).
  In normal scheduler operation the support gate should keep rejected ops out of XDNA's graph;
  if a gated op nevertheless reaches that execution path, this planner does not itself enforce
  the threshold. The graph executor's route gate does, but planner dispatch is a separate path
  and should be checked against the scheduler ownership behavior.
- No new stats JSON field is strictly needed to implement gating: existing dispatch/fallback
  counts remain valid, and threshold configuration is logged when enabled
  ([src/xdna-exec.cpp:334-351](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-exec.cpp:334)).
  A recorded gate threshold or gated-node count would help interpret per-run statistics, but
  is an observability enhancement rather than a correctness requirement.


## Re-review (V3-R2 fix)

**Verdict: FAIL**

The two original findings are resolved. `supports_op` continues to claim eligible ACCEL
MUL_MAT nodes regardless of the N threshold, and `graph_compute` sends an N-gated node down
the HAX route while it remains in the XDNA partition
([src/ggml-xdna.cpp:943-957](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:943),
[src/ggml-xdna.cpp:1436-1451](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/ggml-xdna.cpp:1436)).
The global and all seven per-type gate variables are in `XDNA_ENV_KEYS`
([scripts/cohercer.py:254-272](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/scripts/cohercer.py:254)).
With the gate unset, the predicate is false; the `supports_op` admission logic is unchanged,
and graph routing retains its prior shape-support call and decision. The default config also
emits no new gate log. The helper is hidden: `nm -D --defined-only build-v3/libggml-xdna.so`
does not list it, while ordinary `nm` shows it as a local (`t`) symbol.

**Remaining finding — Medium: gated nodes inflate the “no bundle” statistic.** At
`src/ggml-xdna.cpp:960-965`, the combined `no_npu_kernel || n_gated` case passes
`cfg.accel_mode && cfg.t1.profile != "off"` as the `no_bundle` argument. Therefore every
N-gated node under an active T1 profile increments `cpu_fallbacks_no_bundle`, even when a
matching bundle exists and was skipped solely because of the N threshold. The stats writer
labels that counter specifically as `cpu_fallbacks_no_bundle`
([src/xdna-exec.cpp:322-350](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-exec.cpp:322)),
so the reported reason is misleading. Record gated nodes as an “other” fallback (or expose a
separate gate counter); keep the existing no-bundle classification for `no_npu_kernel`.

**Verification:** `./build-v3/test_min_n_gate` passed (101 checks, 0 failures), including the
graph-compute HAX path. No builds or model loads were performed.
