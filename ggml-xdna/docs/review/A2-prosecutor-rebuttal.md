# Adversarial Review Round 2 — Prosecutor Rebuttal

**Verdict:** After cross-examining **B**, **C**, and **Neon**, my Round-1 conclusion stands and sharpens: **cut `W1` (`Q8_0`), `W2` (`NVFP4`), `W3` (128-expert `MUL_MAT_ID`), and `W4` NPU bundle builds**, and re-scope around **W0 + W5 + patching Vulkan `.scale` + loop-aware `-ot`**.

## Changed Positions from Round 1 (Concessions)
1. **Peak isolated T1 throughput (`A-prosecutor.md:22` -> B, Neon):** Concede I understated `512x4096x4096` silicon peaks: `obsidian-vault/05:17-18,84-86` measures `4.54 TF` BF16 fast-math (`3.959` Turbo p50) and `3.49`/`3.500 TF-eq` Q4_K. What changed: reading `05` alongside `ggml-xdna/benchmarks/results/` separates synthetic `512x4096x4096` peaks from E2E LLM wall rates (`0.92–2.37 TF`).
2. **NVFP4 ShimDMA vs L1 alignment (`A-prosecutor.md:24` -> B, Neon):** Concede `block_nvfp4` (`36 B`, `K=1152 -> 648 B`, `ggml-common.h:221-227`) is **4B-word aligned** (`9` words), so ShimDMA can stream it like `Q6_K`'s 53-word windows (`deq_q6k.cc:21-60`). Only 16B L1 vector loads (`aie2p_common.h:380-383`) break without scalar realignment.
3. **Full Vulkan offload impossible + Mode 2a fatal (`A-prosecutor.md:30,56` -> B, Neon):** Concede `15.47 GiB` cannot fit inside the `11.88 GiB` hardware cap (`512 MiB` VRAM + `11.38 GiB` GTT, `obsidian-vault/08:14`), so patching `ggml-vulkan.cpp:16738` requires pairing with Neon's loop-aware `-ot` (`blk.6..17` on `Vulkan0`). Also adopt Neon's proof that Mode 2a makes Goal (`inkling2_npu_plan.md:9-10`) impossible without Mode 2b.
4. **Already-implemented code (`A-prosecutor.md:55` -> Neon, C):** Concede `xdna_group_mul_mat_id` (`xdna-stage.cpp:482-526`) already supports 128 experts/top-8, `Q8_0` is already in `k_types` (`xdna-seq.cpp:208`), and `"inkling2-mini"` is already in `ggml-xdna.cpp:234-235` (no profile table in `xdna-config.h`). Adopt C's P0/P1 catches (`use_amax`, `GGML_PREC_F32`, `NVFP4` 2x scale/`0x7F->0`/nibble order, `alloc_buffer_n=nullptr`, `align_up_page(0)=4096`, `compile_kernels.sh` `|| true` & `NPU_CACHE_HOME` races).

---

## Response to Reviewer B (Defender)

### B1. Vulkan `.scale` rejection + `15.47 GiB > 11.88 GiB` cap makes `XDNA_Host` `NVFP4` mandatory — **PARTLY**
- **AGREE:** `ggml-vulkan.cpp:16738-16740` rejects all 20 `NVFP4` `.scale` layers (`blk.0..19`, `10.68 GiB`, `44/48` virtual passes = `5.6057 GFLOPs/tok`), and `15.47 GiB > 11.88 GiB` (`08:14`).
- **DISPUTE:** Pinning `10.68 GiB` `NVFP4` in `XDNA_Host` (`xdna-buffer.cpp:279-339`, non-evictable BOs, no mmap) over `6.9 GiB` GTT yields `>= 17.6 GiB` pinned on a `22.76 GiB` UMA box with `1.3 GiB` free (`plan:45`, `eval_27b_ngl32.md:68` already hit `7.65 GiB` `XDNA_Host` + `8.93 GiB` GTT). Instead, fixing `.scale` at `ggml-vulkan.cpp:16738` + `-ot` keeps looped `blk.6..17` (`6.41 GiB`, `36/44` NVFP4 passes = `81.8%` of NVFP4 FLOPs) + dense (`~1.24 GiB`) inside `11.88 GiB` GTT, leaving only `8` non-looped NVFP4 passes (`11.5%` of prefill FLOPs) on pageable `CPU_REPACK`.

### B2. T1 (`4.54 TF` BF16, `3.50 TF` Q4_K) beats Radeon 860M, and `Q8_0` attention + overlap wins — **PARTLY (peak `AGREE`; LLM/`Q8_0`/overlap `DISPUTE`)**
- **AGREE (synthetic `512x4096x4096`):** `05:17-18,86` records `4.54`/`3.959 TF` BF16 vs `1.68 TF` iGPU, and `3.49`/`3.500 TF-eq` Q4_K vs `3.36 TF-eq` iGPU.
- **DISPUTE (real E2E shapes):** In `ggml-xdna/benchmarks/results/`, NPU wall TFLOPS never reached `3.50`:
  - `qwen25-1.5b` (`eval_qwen25_1.5b_b1-ece963f.md:18,24,53,62-66`): `1.0556` wall (`0.4924` at `1536^2`, `0.1661` at `256x1536`), regressing `pp512` **`-58.26%`** vs Vulkan (`1154.40 -> 481.81 t/s`) and `-22.11%` vs `before_stock_no_host`.
  - `qwen35-9b` (`eval_huihui_qwen35_9b_b1-ece963f.md:18,24,31,38,62-67`): `q4k_n4096_k4096` (exact `4096^2` shape!) hit only **`1.8641 TF`**, `q4k_n1024_k4096` **`0.6270 TF`**, and E2E `pp512` crashed **`-60.12%`** vs Vulkan (`222.07 -> 88.56 t/s`, and **`-28.73%`** vs `before_stock_no_host`).
  - `qwen38-27b` (`eval_27b.md:18-22,29,44,54`): B's cited `+16.36%`/`+20.37%` beat **`before_stock_no_host`** (CPU fallback after Vulkan GTT OOM), NOT `Vulkan0`; wall averaged `2.3708 TF` (`0.9280 TF` at `n1024_k5120`, matching Inkling `attn_k,v`'s `N=1024`).
- **DISPUTE (`Q8_0` attention wins):** `Q8_0` (`34 B/32`) transfers **1.89x** the weight bytes of `Q4_K` (`144 B/256`), has **zero** measured NPU or Radeon 860M `Q8_0` benchmark, uses unaligned 68 B rows (`deq_q80_q40.cc:1-3`), and totals just `0.637 GiB` (`652.64 MiB`). Moving `Q8_0` attention from `Vulkan0` into `XDNA_Host` under Mode 2a **forces `M=1` decode onto CPU** (`ggml-xdna.cpp:1062` rejects `M<32`, `ggml-vulkan.cpp:17421,17434,17569` rejects `XDNA_Host` and requires `batch>=32` for `op_offload`), trading GPU decode for CPU decode + `9 MiB` activation copies across `48` passes.

### B3. `12K` prefill is compute-bound (`AI` 455–3855); scope `output` to `M>=32` — **PARTLY**
- **AGREE:** `output.weight` (`2304x201024`) uses `inp_out_ids` (`inkling2.cpp:447-455`) at `M=1` (`AI=1.88`) and must stay off NPU.
- **DISPUTE:** B's `~5.4 min` (`~327 s`) assumes a broken un-repacked CPU baseline running all `44` NVFP4 passes (`67.27 TF`) and extrapolates `~3.4 TF-eq` NVFP4 at `-ub 2048`. Moving `blk.6..17` to patched `Vulkan0` shrinks host MoE from `67.27 TF` to `~12.2 TF` (`11.5%` of FLOPs), capping any NPU gain at `< 15%`.

### B4. `73.6%` attention independence + `xrt::runlist` + dual-backend overlap — **DISPUTE**
- T1 in `xdna-exec.cpp:2020-2021` executes **serially** one node at a time (`wait2()` per slice `:1579`, zero `runlist`), `ggml-xdna.cpp:864,867` reports `.async=false, .events=false`, and `ggml_backend_sched` (`ggml-backend.cpp:1745-1840,2289-2300`) runs splits sequentially with backend sync barriers. Overlapping `Vulkan0` and `XDNA0` requires **Mode 2b** (`VK_EXT_external_memory_host` + private `vk_be`, `v2_parallel_cohercer_plan.md:82-150`), which is absent from the plan and still shares `~100 GB/s` UMA (`v2_parallel_cohercer_plan.md:176,235`).

### B5. Thermal/power headroom (`+5.16 W` iGPU PPT / `68.1 C` vs `+29.85 W` / `79.4 C`) — **PARTLY**
- **AGREE:** Telemetry in `eval_9b.md:93-95` vs `eval_27b_ngl32.md:85-87` is exact (`0` `hw_faults`).
- **DISPUTE:** Reporting `iGPU PPT` alone omits CPU + NPU package draw; on `9B`, `Vulkan` ran **2.51x faster** (`222.07` vs `88.56 t/s`), finishing the prompt in `0.40x` the time. B's `25 W` package-PPT test (`B:50`) is valid only if measuring total APU package PPT.

---

## Response to Reviewer C (Red-Team)

- **C1 (`.scale` rejection + `XDNA_Host` `10.68 GiB` OOM):** **AGREE** (`ggml-vulkan.cpp:16738`, `llama-model.cpp:1335-1344`, `xdna-buffer.cpp:279-339`). Clarify: *before* W2/W3 add `NVFP4`, `xdna_dtype_supported_by_npu(NVFP4)` is `false` (`xdna-seq.cpp:1541`), so `--n-cpu-moe 7/14` fell to pageable `CPU`; enabling `NVFP4` in `XDNA0` triggers the `10.68 GiB` `XDNA_Host` OOM bomb.
- **C2 (`.scale` `src[3]`, `use_amax`, `output` `GGML_PREC_F32` ignored):** **AGREE** (`llama-graph.cpp:1950,2698`, `inkling2.cpp:100`, `xdna-exec.cpp:1225-1289,2636-2827`).
- **C3 (Zero T1 `MUL_MAT_ID`, `K=1152`/`N=384`/`201024` rejections, CPU-fallback trap):** **AGREE** (`xdna-exec.cpp:1370,1383,2648`, `xgemm_q4k_q6k.py:114-116`, `ggml-xdna.cpp:1077-1088`).
- **C4 (`NVFP4` `0.5x` UE4M3, `0x7F->0`, `[j, j+8]` nibbles, 36 B / `K=1152` alignment):** **AGREE** (`ggml-impl.h:533-547`, `ggml-common.h:221-227`, `aie2p_common.h:380-392`).
- **C5 (`Q8_0` unaligned load + `xdna_set_rne()` + NaN + `GGML_PREC_F32`):** **AGREE** (`deq_q80_q40.cc:1-54`, `aie2p_common.h:141,380,395`).
- **C6 (`compute_accel_batch` bug, 128-expert serial launch, `sched_copy_experts=false`):** **AGREE** (`ggml-xdna.cpp:318-323`, `xdna-stage.cpp:585-587`, `llama-context.cpp:3166`).
- **C7 (`inkling2_loop` 3x drift, `XDNA_T1_MAX_HW_CTX=14` thrashing, `cohercer.py` bugs):** **AGREE** (`inkling2-loop.cpp:24-40`, `xdna-exec.cpp:394`, `cohercer.py:582-655`).
- **C8 (API v3 `alloc_buffer_n=nullptr` -> `multi_buffer`, `align_up_page(0)=4096`, commit lock):** **AGREE** (`xdna-buffer.cpp:21-24,418,424`, `CMakeLists.txt:20`).
- **C9–C10 (`NPU_CACHE_HOME` & `flock` races, `|| true`, host-shim masking, 3D parser skip):** **AGREE** (`compile_kernels.sh:138,226,253-261`, `test_aie_dequant_host.cpp:630`, `build_model_profile.py:370,709`).

---

## Response to Neon (`inkling2_npu_plan.REVIEW.md`)

- **Neon Mode-2a Claim (`XDNA0` cannot run `Vulkan0`-resident matmuls):** **AGREE.**
  `llama-context.cpp:502-519` orders `[Vulkan0, XDNA0, CPU]`; `ggml-backend.cpp:1319-1331` selects the highest-priority backend supporting both `buft` and `op`. `ggml-xdna.cpp:978-991,1074` (`tensor_nonnull_buffers_are_native_host`) rejects `Vulkan0` buffers, while `ggml-vulkan.cpp:17420-17423` rejects `XDNA_Host` and `ggml-xdna.cpp:1062` rejects `M<32` (`op_offload` skips `M<32` at `ggml-vulkan.cpp:17434,17569`). Thus `Vulkan0` weights give `0` NPU dispatches, and `XDNA_Host` weights force `M=1` decode onto CPU. Sharing weights requires **Mode 2b** (`v2_parallel_cohercer_plan.md:82,107-113`), absent here.
- **Neon `n_layer_all=48 / -ngl` Claim (`Section 1 #3` & `Section 2 #1`):** **PARTLY.**
  - **AGREE:** `inkling2-loop.cpp:24-30` sets `hparams.n_layer_all = 48` (`24 + 2*12`), and `cohercer.py:582,624-654,1587` wrongly uses `block_count=24` (`ngl<=25`) and defaults fallback `-ngl` to `32`.
  - **DISPUTE (`-ngl 32` diagnosis & unmodified `-ot` fix):** The live run used **`-ngl 99`**, NOT `32`, so `i_gpu_start = max(48+1-99, 0) = 0` (`llama-model.cpp:1921`) assigned all `48` slots to `gpu_buft_list`. GTT stayed `6.9 GiB` across `--n-cpu-moe 7 vs 14` only because **`ggml-vulkan.cpp:16738-16740`** rejects `.scale` on all 20 `NVFP4` layers (`blk.0..19`). Crucially, Neon missed `ggml-vulkan.cpp:16738`: **even with `-ngl 99 -ot`, `Vulkan0` will STILL reject `blk.6..17` `NVFP4` (`6.41 GiB`) to CPU** until `ggml-vulkan.cpp:16738` supports `src[3]` `.scale` (`mul_mmq_cm1.comp:171` already implements `NVFP4`)!
- **Neon Throughput, Geometry, Codebase & Ordering Findings (`Section 1 #2,4-8`, `Section 2-5`):** **PARTLY** (`Section 1 #2`: `512x4096x4096` peaks are real, LLM wall rates are `1.06–2.37 TF`); **AGREE** on `.scale` (`src[3]`), `deq_q80_q40.cc`, `N=384`/`201024`/`K=1152`, `CPU_REPACK` > `XDNA_Host` (`05:93-95`), `ulimit -v 256000` (`test_cohercer_cli.py:18`), and the `rethink` verdict. With `blk.6..17` on patched `Vulkan0`, only `11.5%` of prefill FLOPs stay on host (`<15%` max speedup even at `-ub 2048`), confirming W1–W4 have negative ROI.

---

## Final position

- **Keep:**
  - **W0 (promoted to mandatory Phase-1 gate):** Clean `GGML_XDNA_MODE=off` (`CPU_REPACK` vs `XDNA` off) baselines at `-ub 512, 2048`, `-p 512, 2048, 8192` in `ggml-xdna/benchmarks/` (not `bench/inkling/`), documenting `.scale` and `-ngl 99` behavior.
  - **W5 (scoped to `cohercer.py` + `build-v3`):** `inkling` preset (default `GGML_XDNA_MODE=off` until W8 passes), `inkling2_loop` 48-slot + SWA `1024` + `mmproj` + `XDNA_Host` preflight fix, 12-char commit list (`ece963f41b0b`, `115deee8ecfb`) in `CMakeLists.txt`, `build-v3/` in `.gitignore`, OpenCode `inkling-2-mini`.
  - **W7 & W8:** OpenCode E2E verification on `Vulkan0 + CPU_REPACK`, and W8 speed gate requiring total package PPT + E2E `tok/s` wins.
- **Cut:**
  - **W1 (`Q8_0` AIE2P/IRON):** `0.637 GiB` fits in `Vulkan0` GTT; `N=384`/`201024` (`M=1` `output`) incompatible; Mode 2a pushes decode to CPU; `Q8_0` unmeasured on both NPU and 860M.
  - **W2 (`NVFP4` AIE2P/IRON) & W3 (128-expert `MUL_MAT_ID` T1):** `10.68 GiB` `XDNA_Host` pin risks UMA OOM; `M_eff=32` at `-ub 512` loses to CPU; `<15%` whole-model ceiling once looped `blk.6..17` runs on Vulkan.
  - **W4 (`inkling2-mini` NPU bundle build) & W6's `Q8_0`/`NVFP4` NPU tests** (retain v2+v3 `ctest`, `ulimit -v 256000` Python suite).
- **Add:**
  - **A1 (Patched Vulkan `.scale` + loop-aware `-ot` + `CPU_REPACK`):** Wire `src[3]` `.scale` in `ggml-vulkan.cpp:16738` / `mul_mmq_cm1.comp:171` so `blk.6..17` (`6.41 GiB`, 36/44 NVFP4 passes) + dense (`~1.24 GiB`) stay in `Vulkan0` (`11.88 GiB` cap), with `blk.0..5,18..23` (`7.36 GiB`) on pageable `CPU_REPACK` (never `XDNA_Host`).
  - **A2 (API v3 & harness safety fixes in `ggml-xdna`):** Fix `align_up_page(0)` & `alloc_buffer_n` (`xdna-buffer.cpp`), reject unhandled `src[2..4]`/`GGML_PREC_F32` (`xdna-exec.cpp`), fix `compute_accel_batch` per-expert `M`, add `OP_MASKPOLL` (`xdna-seq.cpp`), remove `|| true` & add `flock`/`NPU_CACHE_HOME` lock (`compile_kernels.sh`, `build_model_profile.py`).
  - **A3 (Conditional Phase-2 gate, only if A1 still leaves host MoE bottlenecked):** Run Prosecutor's 1-hour `q4k` `M_tile=128, K=2304` + `host_only` OOM sanity probe, or scope **Mode 2b** (`VK_EXT_external_memory_host`) before commissioning any new kernel.
