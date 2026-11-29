# X15 Review — W5d MoE preflight

## Findings

- **MAJOR — Calibration does not meet the stated 10% acceptance criterion.** `ggml-xdna/docs/review/X11-review-W5c-preflight.md` (Calibration table; implementation context [scripts/cohercer.py:1196](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/scripts/cohercer.py:1196)): reported GTT errors are −13.2%, −22.9%, −8.6%, and −4.5%; two of four exceed 10%, including N=7 by a wide margin. Since the same placement is predicted at N=0/7/14 but measured peaks vary by 1075 MiB, an omitted or variable baseline is plausible, but the report does not establish that each-domain peak estimate is within 10%. **Failure scenario:** users treat the reported memory need as calibrated within the plan's tolerance; a tight GTT budget is materially overestimated or underestimated. **Suggested fix:** either collect per-domain peaks with a recorded idle baseline and demonstrate <=10% on representative runs, or revise acceptance to explicitly include baseline uncertainty and label those figures unvalidated rather than claiming the plan criterion passed.

- **MINOR — Requested pytest verification is unavailable in this environment.** `ggml-xdna/tests/py/test_moe_preflight.py`: the exact requested invocation exits before collection with `/home/eternal_whisker/bin/python3: No module named pytest`. **Failure scenario:** regressions in the new suite may remain undetected. **Suggested fix:** install/provide pytest in the project environment and rerun `cd ggml-xdna && python3 -W error::ResourceWarning -m pytest tests/py -q`.

## Checks

- Placement logic models stock scaled NVFP4 weights in CPU, CPU-list weights in XDNA_Host when supported, then Vulkan_Host or CPU; stock placement and `--n-cpu-moe` behavior match the W5d description. `--no-host` and explicit mmap route CPU-list fallback to CPU; auto load mode is anonymous per the write-up.
- The 48-slot KV result (8 full, 40 SWA) and header-only preflight output match the expected model metadata. The local preflight completed without loading weights.
- `XDNA_WEIGHT_TYPES` matches the source's dtype logic: Q8_0 and NVFP4 are rejected, and the table has bf16/f16/q4_0/q4_k/q5_k/q6_k. The `mul_mat_scale.comp` source marker probe found the selected tree lacks the marker, thus stock Vulkan.
- CLI handling inspected: `--strict-preflight` refuses only on failed fit and only absent `--force`/`--dry-run`; `--force` permits launch; explicit `--n-cpu-moe` is retained; `--no-xdna` disables XDNA estimation.
- `git diff --check` is clean. Requested header-only preflight command succeeded and reported N=0 selected on current free memory.

## Verdict

**PASS-WITH-FIXES** — implementation checks are consistent with the described placement model, but the 10% calibration acceptance criterion is not demonstrated. The Python suite could not be executed because pytest is missing.
