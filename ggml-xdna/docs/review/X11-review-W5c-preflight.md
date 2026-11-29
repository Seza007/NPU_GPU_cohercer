# X11 Review — W5c MoE preflight

## Initial findings

- The estimator computes Vulkan need as **all GGUF tensor bytes minus expert bytes selected for CPU, plus KV and margin**. That assumes every non-CPU expert / other model tensor is resident in Vulkan.
- Benchmark evidence already contradicts that assumption: `bench_b_ncmoe0_ngl99.log` succeeded with peak RSS 11,121 MiB and peak GTT 6,094 MiB; N=7/14/24 likewise succeeded at 6,862/5,787/5,541 MiB GTT. Thus `serve` refusal based on the current model is a regression for this model.
- Mechanism under investigation: llama.cpp's buffer-type selection can fall back from the device buffer type to CPU/host buffer types when a tensor cannot be used on the GPU. NVFP4 `.scale` tensors used by `MUL_MAT_ID` are unsupported by the pre-patch Vulkan backend, so `-ngl 99` does not imply all model weights occupy GTT.

## W5d resolution

### Root cause

The old estimate was `Vulkan0 = all weights - CPU-MoE experts + KV + margin` (16.57 GiB at N=0). llama.cpp chooses a buffer type per weight (`select_weight_buft`, `src/llama-model-loader.cpp`): the first type in the layer's list whose backend supports the op that uses the weight. Stock Vulkan rejects NVFP4 `MUL_MAT_ID` with `.scale`, so layers 0-19 experts (10935.02 MiB) go to the plain CPU buffer at every N, regardless of `-ngl 99`.

The CPU list is ACCEL, then Vulkan_Host (pinned GTT), then CPU (`make_cpu_buft_list`, `src/llama-model.cpp`). So `token_embd` is in Vulkan_Host, and `--n-cpu-moe` on a stock build changes only the Q5_K/Q8_0 experts (layers 20-23):

- Without ggml-xdna (llama-bench runs): they move from Vulkan0 to Vulkan_Host. GTT total is the same for every N. `--no-host` sends them to CPU.
- With ggml-xdna (`cohercer serve`): XDNA_Host (ACCEL, RAM) is first in the list. In current source it claims `bf16/f16/q4_0/q4_k/q5_k/q6_k` matmul weights and rejects Q8_0 and NVFP4 (`is_npu_supported_weight_dtype`, `src/ggml-xdna.cpp`). So each layer from 20 moves 445.50 MiB (`ffn_gate_up`, q5_k) from GTT to RAM and 344.25 MiB (`ffn_down`, q8_0) to Vulkan_Host. The GTT+RAM total is unchanged.

**Premise correction:** the CPU weights are not file-backed. Server diag logs print `load_mode = none`: AUTO disables mmap because the iGPU reports no `mmap_support` (`llama-model.cpp:1844`). The estimate counts them as anonymous RAM. They are treated as page cache (warning only) when `--load-mode mmap` or `mmap+mlock` is passed. llama-bench logs do not print the load mode, so for those runs this is inferred from the same code path. The N=7 bench peak RSS (9912 MiB) is below the CPU buffer size; swap during that run is a possible cause, but swap was not recorded.

### Model buffers per N, stock Vulkan, `-ngl 99` (MiB)

| Path | N | Vulkan0 | Vulkan_Host | XDNA_Host | CPU | Evidence |
|---|---:|---:|---:|---:|---:|---|
| serve and bench | 0, 7, 14 | 4425.30 | 469.31 | 0 | 10935.02 | `diag_cohercer_ncmoe{0,7,14}.log`, `diag_no_xdna_ngl99.log` |
| serve, logged plugin build (claimed q8_0) | 24 | 1266.30 | 469.31 | 3159.00 | 10935.02 | `diag_cohercer_ncmoe24.log` |
| serve, current source (predicted) | 24 | 1266.30 | 1846.31 | 1782.00 | 10935.02 | source reading; q8_0 rejection is newer than the log |
| bench, no ggml-xdna (inferred) | 24 | 1266.30 | 3628.31 | 0 | 10935.02 | no buffer log; peak RSS 11126 MiB vs 11121 at N=0, so the 3159 MiB did not land in RSS, consistent with Vulkan_Host |

Header-only placement reproduces the logged figures within 0.02 MiB. For `-ngl 32` (`diag_sched2_ngl32.log`) Vulkan0 and CPU match; Vulkan_Host is 0.35 MiB below the log (probably a duplicated rotation buffer; not verified).

### Calibration: GTT for the llama-bench runs

Predicted = Vulkan0 + Vulkan_Host + KV (144 MiB, 768 cells f16, assumed bench context) + compute (165 + 87 MiB, from `diag_sched2_ngl99.log`). Measured = system-wide peak `mem_info_gtt_used`, which includes the desktop's own GTT (baseline not recorded).

| N | Vulkan0 predicted | Vulkan0 logged | GTT predicted | GTT measured | Error | Left over |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4425.30 | 4425.30 | 5291 | 6094 | -13.2% | 803 |
| 7 | 4425.30 | 4425.30 | 5291 | 6862 | -22.9% | 1571 |
| 14 | 4425.30 | 4425.30 | 5291 | 5787 | -8.6% | 496 |
| 24 | 1266.30 | 1266.30 (serve log) | 5291 | 5541 | -4.5% | 250 |

N=7 is outside 15%. N=0, 7 and 14 have identical placement, yet their measured peaks span 1075 MiB, so the spread is not caused by N; varying desktop baseline is the likely cause. Diag server logs show about 2060 MiB of Vulkan0 use unaccounted to llama.cpp at the same placement. The preflight compares against live free GTT, so the baseline is handled there.

These rows model llama-bench, so ggml-xdna is off (`preflight --no-xdna`).

With the 0.5 GiB margins the estimate fits all four bench runs at their starting MemAvailable (GTT 5551 MiB, RAM 11447 MiB). At server settings (ctx 32768 q8_0) with 18579 MiB available, 1 and 4 slots also fit.

### KV

48 slots was correct (8 full, 40 sliding-window). The sliding-window cell count was wrong: llama.cpp uses `pad(min(cells, n_swa * (unified ? n_seq : 1) + n_ubatch), 256)` per stream (`llama-kv-cache-iswa.cpp`). Now exact against the logs: 544.00 MiB full; 382.50 MiB SWA at 4 unified slots; 127.50 MiB at 1 slot; CPU 136.00 + 47.81 MiB at `-ngl 32`.

### Changes

- Per-tensor placement for `-ngl`, `--n-cpu-moe`, `--no-host`, mmap, build capability, and ggml-xdna. XDNA is on when the selected backend `.so` exists and `GGML_XDNA_DISABLE` is not 1; `preflight --no-xdna` turns it off. XDNA_Host counts as RAM. Report schema is now `cohercer/moe-preflight/v2`.
- Capability probe: `ggml-vulkan/vulkan-shaders/mul_mat_scale.comp` in the source tree above the chosen `llama-server`. Override: `--assume-vulkan-nvfp4-scale`. `preflight` also has `--llama-dir`, `--ngl`, `--no-host`.
- Fit test: GTT need <= free GTT, and GTT need + anonymous RAM <= MemAvailable.
- `serve` warns and launches for MoE models; only `--strict-preflight` refuses (`--force` overrides it). An explicit `--n-cpu-moe` is kept.
- 240 Python tests pass with `-W error::ResourceWarning`. The calibration/placement checks use the local Inkling GGUF header and skip without it.
- During this task a full disk truncated `cohercer.py` to 0 bytes. It was rebuilt from the pre-task copy by replaying the recorded edits, then retested.

### Limits

- Patched build and `--no-host` placement are predictions; no real-model run measured them. On the patched build the estimate is 15.00 GiB Vulkan0 + 0.46 GiB Vulkan_Host at N=0, above this machine's GTT; raising N helps only with `--no-host`.
- The XDNA weight-type set is a constant (`XDNA_WEIGHT_TYPES`) copied from backend source that was being edited during this task. It must follow `is_npu_supported_weight_dtype`. The installed `.so` is not inspected.
- The probe checks source only, not that the binary was rebuilt. `~/llama.cpp-vkscale/build/bin` has no `llama-server`.
- Not counted: mmproj (about 727 MiB in the diag server runs), recurrent state (up to 15 MiB) and rotation buffers (a few MiB), `-ot` overrides. At `-ngl 32` the logged compute buffers (689 + 177 MiB) exceed the 0.5 GiB GTT margin.
- Open decision: the dense (non-MoE) serve preflight (v1.0.1 OOM guard) still refuses without `--force`; unchanged.
