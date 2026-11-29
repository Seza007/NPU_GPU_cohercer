# X1 independent cross-check of L1

Checked against current source and logs. Verdicts assess L1's stated load-bearing claim and cited evidence.

| L1 row | Verdict | Independent evidence and note |
|---|---|---|
| Vulkan `supports_op` rejects any weight-scale op | AGREE | `~/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp:16738-16740` returns false when `ggml_get_src_scale(op, 0)` is non-null. |
| NVFP4 experts CPU, Q5_K/Q8_0 Vulkan in those logs | AGREE | The Vulkan rejection is above; `bench/inkling/logs/diag_ot_nvfp4_vulkan_sched2.log:138407-138408` shows CPU MoE nodes. L1 correctly limits this to observed runs; Vulkan allocation lines alone would not prove per-tensor routing. |
| NPU minimum compiled M tile is 128 | AGREE | `ggml-xdna/scripts/build_model_profile.py:477-483` explicitly rejects M_tile below 128; `ggml-xdna/kernels/iron/xgemm_q4k_q6k.py:102-113` validates macro multiples. Runtime tile list includes 64/32 at `ggml-xdna/src/xdna-exec.cpp:384`; L1's scope distinction is sound. |
| Top-8/128 at 512 tokens gives exactly 32 rows per expert | AGREE | 32 is the uniform arithmetic mean, not a routing guarantee. `ggml-xdna/src/xdna-exec.cpp:2736-2738,2796-2801` groups actual assignments and derives M from each group's assignment count. |
| No T1 MoE bundle path; serial per-group run/wait | AGREE | `ggml-xdna/src/xdna-exec.cpp:2725-2731` says no T1 path; `2796-2801,2886-2898` iterates groups and starts/waits per group. |
| 1.04 s/batch NPU launch overhead | AGREE | The dispatch structure is verified above, but `ggml-xdna` contains no measurement establishing the assumed 92.3 μs per call. The 11,264 count and multiply are conditional estimates, not observed latency. This weakens the claimed launch wall as a plan-changing fact. |
| `ggml-xdna` ignores `MUL_MAT_ID src[3]` scale | AGREE | For API v3, `ggml-xdna/src/ggml-xdna.cpp:1023-1028,1110-1115` rejects extra src at index 3 and above; `ggml-xdna/src/xdna-exec.cpp:1235-1239,2727-2731` rejects/falls back. It does not silently execute the scaled op. |
| ggml-xdna can offload NVFP4/Q8_0 weight ops | AGREE | Rejected at `ggml-xdna/src/ggml-xdna.cpp:1060-1066,1075-1083`; execution-side checks also reject at `ggml-xdna/src/xdna-exec.cpp:1203-1212`. |
| Q5_K throughput 0.193 TFLOPS | AGREE | L1 correctly marks this unverified from allowed repo evidence: the cited plan repeats an external attribution, which does not independently establish the measurement in repo logs. |
| Vulkan0-resident weights directly consumable by XDNA0 | AGREE | `ggml-xdna/src/xdna-exec.cpp:2839-2843` stages/copies through XRT buffers; `ggml-xdna/src/xdna-buffer.cpp` implements separate XDNA host buffers. No direct interop is shown by those paths. |
| `0.00 MiB` means zero allocation / empty successful load | AGREE | `bench/inkling/logs/diag_no_xdna_ngl99.log:1065-1067` has zeros; later `:4284-4286` reports CPU 10935.02, Vulkan0 4425.30, Vulkan_Host 469.31 MiB. “Early diagnostics” is accurate; the specific log's zero lines precede actual nonzero buffer reporting. |
| `--n-cpu-moe` proves `.scale` is sole cause of NVFP4 Vulkan ineligibility | AGREE | The scale rejection is verified at Vulkan lines 16738-16740, but the log and option values do not demonstrate the whole placement decision or sole causality. |
| `MUL_MAT_ID` dispatches all 128 experts every time | AGREE | `ggml-xdna/src/xdna-exec.cpp:2736-2739,2796-2801` groups routed assignments and skips empty groups. |
| `XDNA_T1_RUN_COST_ROWS=160` is measured physical latency | AGREE | `ggml-xdna/src/xdna-exec.cpp:385,480-483` defines it as padded-row cost in a heuristic, not time. |
| Vulkan `.scale` patch estimate is 120–160 LOC / 0.5–1 day | AGREE | These are forecast estimates, not source facts; L1 appropriately leaves them unverified. |

## Headline findings

All three headline conclusions are supported: 1.04 s is an assumed-cost extrapolation; XDNA rejects/falls back for the extra scale source rather than silently computing; and the zero buffer lines are followed by real allocation sizes in the same log. Vulkan's `ggml_get_src_scale(op, 0)` rejection is confirmed exactly at `ggml-vulkan.cpp:16738-16740`.

No L1 error found that changes the plan. The 1.04 s estimate should remain a sensitivity case rather than a measured launch wall; the other two conclusions strengthen the current plan's diagnosis and avoid attributing false execution behavior to XDNA or the loader.
