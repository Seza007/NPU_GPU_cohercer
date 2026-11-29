# Inkling placement baseline

This is an evidence audit of the saved diagnostic runs. The requested four controlled `llama-bench` runs (`pp512`, `tg128`, `-r 2`) are **not present** in the supplied logs. Existing `print_timing` entries are short server diagnostics with different prompt/generation sizes and cannot be reported as those benchmark results. Peak RSS and matched GTT measurements are likewise unavailable in these logs. No new model loads were started in this audit.

## Placement verdicts

1. **TRUE — NVFP4 expert `MUL_MAT_ID` computation falls back to CPU under Vulkan `-ngl 99` and expert tensor override.** In `logs/diag_sched2_ngl99.log`, graph node records show block 0 gate/up at line 1483 and down at 1493 assigned `[ CPU ]`; blocks 1–19 show the same pattern (for example block 19 lines 1173x; use the block 19 records in that log). By contrast, Q5_K expert block 20 is assigned Vulkan at line 117407 (down) and 117408 (weighted op), with gate/up at the adjacent graph record. This is scheduler graph evidence of backend execution, not merely layer offload reporting. All lines reporting `0.00 MiB` at initial tensor load are early diagnostics; later allocation records are the meaningful sizes.

2. **Buffer placement, logged configurations (MiB):**

| Configuration | CPU model | Vulkan0 model | Vulkan_Host model | XDNA_Host model | Memory evidence |
|---|---:|---:|---:|---:|---|
| Stock Vulkan `-ngl 99` / NVFP4 override diagnostic | 9841.52 | 5518.80 | 469.31 | — | `logs/diag_ot_nvfp4_vulkan_sched2.log:50571-50573` |
| XDNA host experts | 10935.02 | 3635.55 | 469.31 | 789.75 | `logs/diag_xdna_host_exps.log:50574-50577` |
| XDNA host dense | See initial/final detailed records | See log | See log | See log | `logs/diag_xdna_host_dense.log:139778-139782` (final memory accounting and compute-buffer sizes) |
| Cohercer `--n-cpu-moe 14` | 10935.02 | 4425.30 | 469.31 | — | `logs/diag_cohercer_ncmoe14.log:4687-4689` |
| Cohercer `--n-cpu-moe 24` | See log | See log | See log | — | `logs/diag_cohercer_ncmoe24.log:4687-4689` |

For Vulkan0 device budget/free and actual runtime use, see the final memory-breakdown rows: stock Vulkan `logs/diag_ot_nvfp4_vulkan_sched2.log:139494-139496`; XDNA host experts `logs/diag_xdna_host_exps.log:139490-139492`; cohercer 14 `logs/diag_cohercer_ncmoe14.log:8987-8989`. The reported breakdown includes model, context, compute, and unaccounted categories; the model-buffer columns above are not peak process RSS. XDNA host is host RAM storage (`XDNA_Host`), not NPU SRAM/dispatch.

3. **FALSE — no evidence that any operation executes on XDNA0 for Inkling today.** XDNA expert-host stats end with `npu_t1_dispatches=0`, `npu_t1_slices=0`, `shapes=0` and six CPU fallbacks at `logs/diag_xdna_host_exps.log:139496`; the JSON repeats zero dispatches and empty `per_shape` at `logs/diag_xdna_host_exps_stats.json:5-16`. Cohercer 24 also has zero dispatches and 24 other CPU fallbacks at `logs/diag_cohercer_ncmoe24.log:9631`.

## Requested benchmark matrix

| Config | Requested settings | pp512 tok/s | tg128 tok/s | Peak RSS | GTT | Status |
|---|---|---:|---:|---:|---:|---|
| (a) Stock Vulkan | `-ngl 99`, default | — | — | — | — | Not measured; no controlled bench log |
| (b) Vulkan CPU-MoE | best fitting of `{0,7,14,24}` | — | — | — | — | `--n-cpu-moe 14` has diagnostic evidence only (`diag_cohercer_ncmoe14.log:8965-8968`); no pp512/tg128 run |
| (c) Vulkan + XDNA build | if loadable | — | — | — | — | Diagnostic host-expert run exists, but it is not `llama-bench` and has zero NPU dispatches |
| (d) CPU only | CPU backend | — | — | — | — | Not measured; no CPU-only bench log |

The existing diagnostics establish placement and fallback behavior, but they do not settle comparative throughput or peak RSS/GTT for the four requested benchmark configurations. No unavailable measurement is inferred from a short server diagnostic.

## Throughput (measured)

Run by `llama-bench -m Inkling-2-Mini-UD-Q4_K_M.gguf -p 512 -n 128 -r 2 -o json` plus the listed flags, binary `~/llama.cpp-inkling/build/bin/llama-bench` (Vulkan-only build: `ggml-vulkan`, one device `Vulkan0: AMD Radeon 860M`, no XDNA). Each run held `flock /tmp/inkling-model.lock`. MemAvailable was above 17 GiB at every start (18.2–19.0 GB), so no run waited or was skipped.

| Config | Flags | pp512 tok/s | tg128 tok/s | Peak RSS (MiB) | GTT peak (MiB) | Status |
|---|---|---:|---:|---:|---:|---|
| (a) Stock Vulkan | `-ngl 99` | 16.27 | 5.89 | 11104 | 6754 | OK |
| (b) Vulkan, CPU-MoE 0 | `-ngl 99 -ncmoe 0` | 41.19 | 9.92 | 11121 | 6094 | OK |
| (b) Vulkan, CPU-MoE 7 | `-ngl 99 -ncmoe 7` | 38.61 | 9.78 | 9912 | 6862 | OK |
| (b) Vulkan, CPU-MoE 14 | `-ngl 99 -ncmoe 14` | 34.02 | 8.58 | 11101 | 5787 | OK |
| (b) Vulkan, CPU-MoE 24 | `-ngl 99 -ncmoe 24` | 36.21 | 10.04 | 11126 | 5541 | OK |
| (c) Vulkan + XDNA | `-ngl 99` | — | — | — | — | NOT PRESENT: no llama-bench linked with ggml-xdna. `libggml-xdna.so` exists in `ggml-xdna/build*`, but no run. Log: `logs/bench_c_vulkan_xdna_NOT_PRESENT.log` |
| (d) CPU only | `-ngl 0` | 28.63 | 10.29 | 11212 | 6473 | OK |

Method notes:
- Peak RSS = `ru_maxrss` of the llama-bench child (`resource.getrusage(RUSAGE_CHILDREN)`), because `/usr/bin/time` is not installed. Values are MiB (kB / 1024).
- GTT peak = max of `/sys/class/drm/card1/device/mem_info_gtt_used` sampled every 1 s during the run (bytes → MiB).
- `-r 2` gives two repetitions only. The output has no stddev that was kept in the table.
- Raw logs: `logs/bench_a_vulkan_ngl99.log`, `logs/bench_b_ncmoe{0,7,14,24}_ngl99.log`, `logs/bench_d_cpu_ngl0.log`. Runner script is outside the repo, in the session scratchpad.

Caveats:
- (b) `-ncmoe 0` is the same setup as (a) but ran about 2.5× faster on pp512 (41.2 vs 16.3) and tg128 (9.9 vs 5.9). The two should match. (a) ran first in the sequence, so cold page cache or first-load effects are likely. Not confirmed, and no rerun was done. Treat (a) as suspect until it is rerun.
- CPU-only (d) pp512 (28.6) beats Vulkan `-ngl 99` (16.3) on this run. This matches the placement verdict above: NVFP4 expert `MUL_MAT_ID` runs on CPU under Vulkan.
- The GTT peak does not track the `-ncmoe` count monotonically. Only single runs were made, so the spread is not a trend.
