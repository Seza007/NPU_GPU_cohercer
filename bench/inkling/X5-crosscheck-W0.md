# X5 cross-check of W0 baseline

## Verdicts

1. **AGREE, with corrected citations** — NVFP4 expert `MUL_MAT_ID` execution is CPU for blocks 0–19 in the `-ngl 99` run and the `-ot` Vulkan override run. In `diag_sched2_ngl99.log`, block 0 gate/up and down are lines 1488 and 1502; block 19 gate/up and down are lines 117296 and 117306. The cited 1483/1493 are wrong (1483 is the preceding SCALE node), and “1173x” is not a correct line citation. Q5_K block 20 executes on Vulkan: gate/up line 117397 and down line 117407. In `diag_ot_nvfp4_vulkan_sched2.log`, block 0 gate/up/down are lines 1488 and 1502, and block 19 gate/up/down are lines 110653 and 110663. The `MUL_MAT_ID` rows themselves say `[ CPU ]` in both runs.

   The override affects buffer placement, not compute placement. For example, in `diag_ot_nvfp4_vulkan_sched2.log`, block 0 gate/up weight is shown as `364M [Vulka...]` at line 112604, yet the `MUL_MAT_ID` row at 1488 assigns `ffn_moe_gate_up-0` to CPU. The down weight is similarly Vulkan-buffered (`182M`) at line 112618 while its node at 1502 is CPU. This is the material distinction: Vulkan-resident expert weights do not establish Vulkan execution.

2. **AGREE on the listed buffer figures; MISCITED allocation evidence** — Later final model-buffer records confirm stock Vulkan values: `diag_ot_nvfp4_vulkan_sched2.log:50571-50573` gives CPU 9841.52 MiB, Vulkan0 5518.80 MiB, Vulkan_Host 469.31 MiB. XDNA host-expert values are confirmed at `diag_xdna_host_exps.log:50574-50577`: CPU 10935.02, Vulkan0 3635.55, Vulkan_Host 469.31, XDNA_Host 789.75 MiB. These are model buffer allocation sizes, distinct from initial tensor-load rows reporting 0.00 MiB. The subsequent final breakdown for stock Vulkan is `diag_ot_nvfp4_vulkan_sched2.log:139494-139496`; compute-buffer sizes are `139497-139498`. W0’s cited ranges 50571-50573 and 50574-50577 correctly contain the sizes, though the former line 50571 is an offload count, not a size. XDNA host breakdown cited lines 139490-139492 are task termination, not memory accounting; correct breakdown is `diag_xdna_host_exps.log:139493-139496` (line 139496 includes the host row; Vulkan0 is 139495). Dense/cohercer claims require their own final accounting lines and were not used to infer missing sizes here.

3. **AGREE** — No XDNA0 dispatch is reported: `diag_xdna_host_exps.log:139496` gives `npu_t1_dispatches=0`, zero slices, zero shapes, and six other CPU fallbacks. This is corroborated by `diag_xdna_host_exps_stats.json:6` (dispatch count zero; inspect lines 1–16 for the empty per-shape summary). The claim is about no observed dispatch in this run, not proof that the hardware can never execute operations.

## Count

- AGREE: 2 claims (1 and 3)
- DISAGREE: 0 claims
- MISCITED: 1 claim (2’s XDNA-host breakdown references; claim 1 also has corrected example line citations)

## Plan-relevant correction

The `-ot` override does **not** move NVFP4 expert compute to Vulkan: it places gate/up expert weights in Vulkan buffers while their `MUL_MAT_ID` nodes remain CPU. Do not treat the override as a compute-offload path; the current placement evidence still supports CPU expert execution and provides no basis for expecting XDNA dispatch.
