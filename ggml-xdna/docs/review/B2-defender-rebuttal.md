# Reviewer B (Defender) — Round 2 Rebuttal (`inkling2_npu_plan.md`)

Round 1 ([B-defender.md](B-defender.md)) overreached on `Q8_0` attention and full `10.68 GiB` `XDNA_Host` offload. Answering **A** ([A-prosecutor.md](A-prosecutor.md)), **C** ([C-redteam.md](C-redteam.md)), and **Neon** ([../inkling2_npu_plan.REVIEW.md](../inkling2_npu_plan.REVIEW.md)) forces a tighter scope that **still wins on prefill** without Mode 2b or OOM.

---

## 1. Highlighted Questions

### 1.1 Neon's Mode-2a Blocker & How `Qwen3.8-27B` Won `+16.36%` (`+20.37%`)
- **AGREE (concede Round-1 `Q8_0` Mode-2a scope; changed by re-tracing `ggml-xdna.cpp:978-1088` + `eval_27b`):** `llama-context.cpp:502-519` orders `[Vulkan0, XDNA0, CPU]`, and `ggml-backend.cpp:1319-1331` requires *both* `supports_buft` and `supports_op`. `ggml-xdna.cpp:978-991,1074` rejects `Vulkan0` weights, and `ggml-vulkan.cpp:17420-17428` rejects `XDNA_Host`. Thus `Vulkan0` weights never hit `XDNA0`, while `XDNA_Host` weights run `M=1` decode on `HAX CPU` (`ggml-xdna.cpp:1062-1064,1088`), not `Vulkan0`.
- **Why `Qwen3.8-27B` still won `+16.36%` (`-ngl 36`) and `+20.37%` (`-ngl 32`):** `Qwen3.8-27B` (`15.65 GiB`, `65` layers) exceeds the `11.88 GiB` (`512 MiB` VRAM + `11.38 GiB` GTT) ceiling. At `-ngl 36`, `llama-model.cpp:1921` spilled `30` layers (`~6.8 GiB`) off `Vulkan0`: `before_stock_default` crashed with GTT OOM (`11649.59 MiB`), `before_stock_no_host` ran those `30` spilled layers on `CPU_REPACK` (`pp512 = 36.25 t/s`, `tg64 = 3.48 t/s`, [eval_27b.md:18-30](../benchmarks/results/eval_huihui_qwen38_27b_b1-ece963f.md)), and `after_hybrid_npu_igpu` moved *only* those `30` spilled layers to `XDNA_Host` (`6801.40 MiB` unevictable, `:68`). `Vulkan0` kept `blk.30..64`, `XDNA0` accelerated prefill of the spilled layers (`471` dispatches, `2.37` wall / `3.21` kernel TFLOPS vs `~0.75` CPU), and `tg64` held flat (`3.53 t/s`) because those spilled layers *already* decoded on CPU. (`-ngl 32`: `540` dispatches, `+20.37%`, `7649.48 MiB` `XDNA_Host`, [eval_27b_ngl32.md:27-70](../benchmarks/results/eval_huihui_qwen38_27b_ngl32_b1-ece963f.md)).
- **Inkling implication:** Moving GPU-fittable `Q8_0` attention (`0.645 GiB`) to `XDNA_Host` under Mode 2a **regresses** dense decode onto CPU (cut `Q8_0` until Mode 2b). Conversely, **DISPUTE Neon's claim (`REVIEW.md:37,54,86`)** that `-ngl 99` + `-ot` keeps `blk.6..17` on `Vulkan0`: inspecting `/home/eternal_whisker/models/Inkling-2-Mini-UD-Q4_K_M.gguf` proves **all `blk.0..19` (including `blk.6..17`) are `NVFP4` with `F32[128]` `.scale`**, which `ggml-vulkan.cpp:16738-16740` unconditionally rejects (`false`). Unmodified `llama.cpp-inkling` forces all `44/48` NVFP4 passes (`5.61 GFLOPs/tok`, `63.5%` of prefill) onto host — the exact Mode-2a win regime of `27B`!

### 1.2 A's `1.04 s` Per-Expert Launch Overhead
- **PARTLY:** Concede **A1** at default `-ub 512` (`8/128` uniform routing -> `M_expert = 32`): `xdna-exec.cpp:2647` lacks T1 `MUL_MAT_ID`, `ggml-xdna.cpp:318-323` masks starvation via `8 * n_tokens`, `M_tile = 128` (`xgemm_q4k_q6k.py:108`) wastes `75%` compute, and `11,264` serial `xrt::run`s (`92.3 us` `G-LAT`, [05 - Benchmarks.md:39](../../../obsidian-vault/05%20-%20Benchmarks%20%26%20Test%20Results.md)) cost `1.04 s/ubatch` (`~450 ms` even with `runlist(8)` at `40 us`), losing to Zen 5 CPU (`~0.75 TFLOPS-eq`).
- **DISPUTE that launch kills `-ub 2048` on `blk.6..17`:** At `-ub 2048`, `M_expert = 2048 * 8 / 128 = 128` (`0%` padding on `m_core=32`), yielding `36 * 2048 * 8 * 2 * (2304^2 + 1152*2304) = 9.393 TFLOPs` across `36` passes (`9,216` expert runs max). With `xrt::runlist` (`40 us` from `33.6-51.6 us`, `xdna-exec.cpp:2350`), launch overhead is **`369 ms`** (`~12%` of a `3.1 s` compute wall at `~3.0 TFLOPS-eq` -> **`~2.7 TFLOPS-eq` net**, `>3.5x` Zen 5 CPU), not `17.7 s`! A layer-batched descriptor kernel (future) would drop `9,216` runs to `72` (`6.6 ms`).

### 1.3 C's Dropped `.scale` & `GGML_PREC_F32`
- **PARTLY:** **Concede `dst->src[3]` `.scale` (`C2`) and `GGML_PREC_F32` (`output`):** `inkling2_npu_plan.md:64` is wrong (`llama-graph.cpp:1950`, `ggml-cpu.c:1648-1691` apply `.scale` inside `MUL_MAT_ID`, and `ggml-xdna` ignores `src[2..4]`). However, Inkling `.scale` is a **per-expert scalar `F32[128]`** — applying `s[expert]` in `xdna_scatter_expert_output_f32` (`xdna-stage.cpp:588`) is **~6 lines of host C++** with zero kernel impact, while `supports_mul_mat_shape` rejects `src[2]` on `MUL_MAT`, `src[4]`, or non-per-expert `src[3]`.
- **Concede `GGML_PREC_F32` check, dispute impact:** `inkling2.cpp:100` sets `GGML_PREC_F32` on `output` (`M=1` via `inp_out_ids`, `:447`), which we **cut**; `ggml-xdna` should reject `GGML_PREC_F32` explicitly. Meanwhile `NVFP4` MoE itself sets **`GGML_PREC_BF16`** (`llama-graph.cpp:1955-1957`), matching AIE2P BF16/BFP16 accumulation, and `use_amax` (`llama-graph.cpp:2698-2712`) wraps outside `MUL_MAT_ID` via `ggml_mul`.

---

## 2. Claim-by-Claim Matrix (A, C, Neon)

| Reviewer & Main Claim | Ruling | Evidence & Resolution (Concede vs Hold) |
|---|---|---|
| **A1 / C6:** Top-8/128 `M_e=32`, serial `MUL_MAT_ID`, `compute_accel_batch`, OOB scatter | **PARTLY** | Concede `-ub 512`, `ggml-xdna.cpp:318`, `xdna-exec.cpp:2647`, `xdna-stage.cpp:585` bounds + `-1` zeroing (`C6`). Hold win at `-ub 2048` (`M_e=128`) + `M>=64` per-expert gate + `runlist`. |
| **A2 / C1:** `.scale` forces `blk.0..19` to CPU; `XDNA_Host` `10.68 GiB` pins OOM `22.76 GiB` UMA | **AGREE** | Concede (`ggml-vulkan.cpp:16738`, `xdna-buffer.cpp:279-339`, `17.6 GiB` pinned risk). **Fix:** put *only* `blk.6..17` (`6.41 GiB`, <= `27B`'s proven `6.80 GiB`) in `XDNA_Host`; keep `blk.0..5,18..19` (`4.27 GiB`) pageable `CPU_REPACK`. |
| **A3 / C4:** `NVFP4` 36B alignment, `raw*0.5f`/`0x7F=0`, `j`/`j+8` nibbles, vs `Q5_K` `0.193 TF` | **PARTLY** | Concede all `block_nvfp4` semantics (`ggml-impl.h:533-547`) & naive `deq_q5k.cc` loss (`eval_9b.md:67`). Hold AIE2P viability: `36B = 9` words (4B ShimDMA + 16B L1 realign like `deq_q6k.cc:49`), `512B` UE4M3 LUT, `bfp16ebs8` (`deq_q4k.cc:131`), `K_CORE=64` (`K=1152`). |
| **A4 / C5:** Cut `Q8_0` (`0.645 GiB` in GTT, `N=384`/`201024`, unaligned `deq_q80_q40.cc`) | **AGREE** | Concede (changed from R1 by Mode 2a + A4). Keep all `Q8_0` attn + `output` on `Vulkan0`. |
| **A5 / C9-C10:** Inverted order (W0/W8), `|| true`, host-shim `memcpy`, `flock`, `3D` parser, `G-K3` | **AGREE** | Concede all (`compile_kernels.sh:138,253`, `build_model_profile.py:370`, `run_e2e_benchmarks.py:24`). Gate W2–W4 behind W0; require `--hw-test` at `K=1152,2304` + `G-K3`. |
| **C3 / C7 / C8:** No T1 `MUL_MAT_ID`, `1152/384/201024`, `1077-1088` CPU trap, `48` loops, `hw_ctx=14`, v3 `size=0` | **PARTLY** | Concede `1077-1088` HAX trap (fix: `-ot` keeps non-NPU experts off `XDNA_Host`), `align_up_page(0)` (`xdna-buffer.cpp:21`), `CMakeLists.txt:20`. Scoping to `2` `NVFP4` shapes uses `2` `hw_ctx` (<< `14`, zero thrashing). |
| **Neon1 / Neon2 / Neon4-8:** Mode-2a blocker, stale `0.04-0.1 TF`, `BFP16` requirement, `cohercer.py` & `OP_MASKPOLL` | **AGREE** | Concede all (`05 - Benchmarks.md:17-23`, `cohercer.py:582-654`, `xdna-seq.cpp:818-877`). |
| **Neon3:** `48` slots + `-ngl 32` explains `GTT=6.9 GiB`; `-ngl 99` + `-ot` puts `blk.6..17` on `Vulkan0` | **PARTLY** | Concede `48`-slot `i_gpu_start=17` mechanics (`inkling2-loop.cpp:24`, `llama-model.cpp:1921`). **Dispute** `-ot` `Vulkan0` `blk.6..17`: `.scale` (`ggml-vulkan.cpp:16738`) blocks all `blk.0..19` on unmodified Vulkan. |

---

## 3. Minimal Surviving NPU Scope (How It Wins)

1. **Placement split (0 GTT overflow, `<= 6.8 GiB` `XDNA_Host`):**
   - `Vulkan0`: `attn_*` (`Q8_0`), `output`, norms/convs/routers, `blk.20..23` (`Q5_K`/`Q8_0` experts) -> dense & decode stay on iGPU (`~6.9 GiB` GTT).
   - `XDNA_Host` -> `XDNA0`: **only `blk.6..17` `NVFP4` experts (`6.41 GiB`)**, capturing **`81.8%` (`36/44`) of NVFP4 MoE passes / `51.9%` (`4.59 GFLOPs/tok`) of total prefill**.
   - Pageable `CPU_REPACK`: non-looped `blk.0..5,18..19` (`4.27 GiB`, `11.5%` of FLOPs), saving `4.27 GiB` pinned RAM and `-41.6%` `XDNA_Host` CPU penalty (`05 - Benchmarks.md:93-95`).
2. **Only 1 kernel family, 2 shapes, 2 `hw_ctx`:** `NVFP4` `bfp16ebs8` (`K_CORE=64`, 4B ShimDMA + 16B L1 realign, `256`-entry UE4M3 LUT, `xdna_set_rne()`) at `M_tile=128` (`m_core=32`) for `(2304,2304)` and `(1152,2304)`.
3. **Hard speed-gate at `-ub 2048`:** Run W0 first (incl. testing if patching `ggml-vulkan.cpp:16738` works and fits `11.38 GiB` GTT). Build `NVFP4` T1 only if host `blk.6..17` still dominates prefill; ship NPU routing only if `NPU+Vulkan` beats `Vulkan+CPU_REPACK` (and patched Vulkan if viable) at `<=` package power and `G-K3` parity.

---

## Final position

### Keep
- **W0 (first, blocking gate):** `llama-bench` (`off`, `CPU_REPACK`, `-ub 512` & `2048`) + optimal `-ngl 99`/`-ot` placement audit (into `ggml-xdna/benchmarks/`).
- **W2 (scoped):** `NVFP4` T1 `bfp16ebs8` kernel (`K_CORE=64`, 4B-aligned ShimDMA + 16B L1 realign, UE4M3 LUT matching `ggml-impl.h:533-547`), `(2304,2304)` & `(1152,2304)` at `M_tile=128` only.
- **W3 (rewritten):** T1 `try_execute_t1_id` with per-expert `M >= 64` gate, `xrt::runlist`, `dst->src[3]` `[128]` scalar apply + `-1` zeroing + bounds check, `#if GGML_BACKEND_API_VERSION >= 3`.
- **W4 (after W2):** 2-shape `inkling2-mini` profile (`3D` + `40: nvfp4` + `K%64` + `NPU_CACHE_HOME` wipe).
- **W5:** `inkling` preset (`-ngl 99`, `-ot` split, `mmproj`, `build-v3`), 48-slot + SWA + `XDNA_Host` preflight, 12-char commit list in `CMakeLists.txt`, `.gitignore`.
- **W6 / W7 / W8:** Silicon `--hw-test` at `K=1152,2304` (remove `|| true`, `flock`), `build-v3` CTest, `G-K3` parity, OpenCode E2E, power/speed gate.

### Cut
- **W1 (`Q8_0` T1 kernel & `deq_q80_q40` IRON):** `0.645 GiB` stays on `Vulkan0` (Mode 2a decode safety).
- **`output.weight` (`201024`), `attn_rel` (`384`), `Q5_K blk.20..23`, and `M_tile < 128`:** Out of scope.
- **Unconditional `10.68 GiB` `XDNA_Host` placement:** Cut `blk.0..5,18..19` from `XDNA_Host` (`-4.27 GiB` pinned RAM).

### Add
- **Vulkan `.scale` spike in W0:** Verify whether `ggml-vulkan.cpp:16738` + existing `matmul_id_subgroup_nvfp4_q8_1` (`ggml-vulkan.cpp:2975`) can run `blk.6..17` directly on `Vulkan0` inside `11.38 GiB` GTT (strongest rival).
- **Runtime/safety fixes:** `align_up_page(0)` early-out (`xdna-buffer.cpp:21`), `GGML_PREC_F32` / unhandled `src[2..4]` rejection, `OP_MASKPOLL` in `ValidatorV01` (`xdna-seq.cpp:818`), and `-ot` isolation so non-NPU host experts stay on `CPU_REPACK` rather than `XDNA_Host`.
