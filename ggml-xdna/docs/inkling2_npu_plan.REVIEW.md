# Review: `inkling2_npu_plan.md` (draft v1)

## 1. Factual Errors in the Plan

1. **Goal contradicts `GGML_XDNA_MODE=accel` mechanics** (`inkling2_npu_plan.md:9-10`).
   The plan assumes weights and decode stay on `Vulkan0` while `GGML_XDNA_MODE=accel` runs prefill matmuls on the NPU. In reality, `llama-context.cpp:502-519` orders backends `[Vulkan0, XDNA0, CPU]`, and `ggml-backend.cpp:1318-1330,1398-1410` assigns a weight op to the highest-priority backend supporting *both* the weight's buffer type and the op. `ggml-xdna.cpp:978-991,1074` rejects non-host weights (`Vulkan0`), and `ggml-vulkan.cpp:17420-17422` rejects `XDNA_Host`. Any weight on `Vulkan0` **never** reaches `XDNA0`; any weight moved to `XDNA_Host` so `XDNA0` can run prefill (`M >= 32`) falls back to **CPU** at decode (`M = 1`, `ggml-xdna.cpp:1062`), not `Vulkan0`. Sharing weights between Vulkan decode and NPU prefill requires Mode 2b (`VK_EXT_external_memory_host`), which is absent from this plan.
2. **Stale kernel throughput premise (off by 35×–58×)** (`inkling2_npu_plan.md:41`).
   `0.04–0.1 TFLOPS` was the naive W2-7 baseline (`0.060` Q4_K / `0.099` BF16). Live Krackan 1 silicon numbers (`obsidian-vault/04:11-16`, `05:15-23,81-86`, `08:43-48`) are **2.47 / 4.54 TFLOPS** (BF16 exact / BFP16 fast-math) and **1.77 / 3.50 TFLOPS-eq** (Q4_K exact / BFP16 fast-math — beating Radeon 860M's `3.36 TFLOPS-eq`). However, only `mm_bf16.cc` and `deq_q4k.cc` have the MemTile 4D-DMA + BFP16 optimization; unoptimized `deq_q5k.cc` ran at `0.193 TFLOPS` (`obsidian-vault/08:71`).
3. **Why `--n-cpu-moe 14` vs `7` did not move GTT is already explained in code** (`inkling2_npu_plan.md:46,55,84`).
   `inkling2-loop.cpp:24-30` expands `hparams.n_layer_all` from 24 physical layers to **48 logical slots** (24 + 2×12 loop passes). `llama-model.cpp:1921` sets `i_gpu_start = max(48 + 1 - n_gpu_layers, 0)`. Under `cohercer.py:1587`'s fallback `-ngl 32`, `i_gpu_start = 17`, so `blk.0..16` (including 11 of 12 looped layers = 39/48 logical layers!) were **already on host (`XDNA_Host`)** and only `blk.17..23` + `output` (~5.4 GiB weights + ~1.5 GiB KV/compute ≈ `6.9 GiB`) were on `Vulkan0`. Both `--n-cpu-moe 7` (`blk.0..6`) and `14` (`blk.0..13`) only targeted layers already off GPU. Meanwhile `cohercer.py:582,624-654` reads `block_count=24`, clamps `ngl=25` (estimating 100% of `15.46 GiB` on GPU), and ignores SWA `1024` and `--n-cpu-moe`, producing the bogus `17.9 GiB` preflight figure.
4. **`.scale` is NOT a separate ggml op** (`inkling2_npu_plan.md:64`).
   `llama-model.cpp:2523-2555` attaches `*.scale` (`F32[128]`) to `w_scales`; `llama-graph.cpp:1944-1953` calls `ggml_mul_mat_id_ext`, which puts `scale_weight` directly into **`dst->src[3]`** of the single `GGML_OP_MUL_MAT_ID` node (`ggml.c:3515-3527`), applied inside `ggml_compute_forward_mul_mat_id_scale` (`ggml-cpu.c:1648-1691,1888`). Leaving it to an "existing ggml op" does not exist — `ggml-xdna` must apply `src[3]` itself.
5. **`deq_q80_q40.cc` is not dequant-only, and its loads fail on silicon** (`inkling2_npu_plan.md:40,59`).
   `deq_q80_q40.cc:116-151` already defines fused GEMM cores (`xgemm_q80_core_{64,32}x64x32`) and `compile_kernels.sh:164` already builds `deq_q80_q40.o`. More critically, `deq_q80_q40.cc:1-3,52-53` uses `aie::load_unaligned_v<16>` on 34 B blocks (`qs` at `+2`), which silently returns truncated-address data on real AIE2P silicon (`aie2p_common.h:380-381`, `deq_q6k.cc:43-44`).
6. **Impossible/unsupported shapes in W1, W2, and W4** (`inkling2_npu_plan.md:31,36,60,65`).
   - `attn_rel` (`N=384`) and `output` (`N=201024`) are NOT divisible by `N_macro=256` (`xgemm_q4k_q6k.py:114-115`); `201024 % 128 == 64` fails even `n_core=16`, and `xdna-exec.cpp:1391,1543` has **no N-tiling loop** (exact `(dtype, N, K)` lookup, M-slicing only).
   - `ffn_down_exps` has **`K=1152`**, which fails `K % 256 == 0` in `build_model_profile.py:346` and `xgemm_q4k_q6k.py:116` (`1152 % 64 == 0`, so `nvfp4`/`q80` need `K % 64 == 0`).
   - `build_model_profile.py:479-483` rejects `M_tile < 128` (`M_macro = 4 * m_core >= 128`), so W1 cannot build `M=32, 64` from `ALLOWED_M_TILES` without a new generator layout.
7. **`MUL_MAT_ID` facts inverted** (`inkling2_npu_plan.md:68-71`).
   `xdna-stage.cpp:482-526` (`xdna_group_mul_mat_id`) **already** handles arbitrary `n_expert` (128) and `n_slots` (8). What is actually missing is any T1 path for `MUL_MAT_ID` (`xdna-exec.cpp:1370,2647-2652` explicitly falls back to CPU unless `allow_t2`), per-expert `M` gating (`ggml-xdna.cpp:318-323` gates on `8 * n_tokens`), and `no_bundle` accounting (`xdna-exec.cpp:2861` logs `cpu_fallbacks_other`). Also `GGML_TYPE_Q8_0` is *already* in `xdna-seq.cpp:208` (`xdna_dtype_supported_by_npu(Q8_0) == true`), while `t1_dtype_tag` (`xdna-exec.cpp:414-423`) lacks it.
8. **Codebase / GGUF detail mismatches**:
   - `src/xdna-config.h` has **no profile table** (`inkling2_npu_plan.md:73`); the C++ allow-list is `ggml-xdna.cpp:234-235` and already includes `"inkling2-mini"`.
   - `build_model_profile.py:370` skips 3D tensors (`n_dims != 2`) and non-`blk.*` (`output.weight`), and `GGML_TYPE_MAP:63-93` lacks `40: "nvfp4"` and uses `"q8_0"` vs W3's `"q80"`.
   - Tensor table (`inkling2_npu_plan.md:26-38`) omits 48 F32 `loop_*_ctrl_down` `(4608,64)`, 96 F32 `loop_*_ctrl_{gain,forget}` `(64,2304)`, 24 F32 `ffn_gate_inp` `(2304,128)`, 32 BF16 `attn_{sink,k_conv,v_conv}_proj` (`0.004 GiB`), and `token_embd` Q8_0 (`0.458 GiB`, folded into the `2.90 GiB` total); `201024` is padded (`vocab_size_unpadded = 200058`).
   - `CMakeLists.txt:20,35` matches 12-char commits (`ece963f41b0b`; Inkling is `115deee8ecfb`), not 7–8 chars (`inkling2_npu_plan.md:85`). Existing benchmark dir is `ggml-xdna/benchmarks/` (not `bench/inkling/`), and Python tests enforce `ulimit -v` of `250 MiB` (`obsidian-vault/05:68`), not `4000000` KB (`inkling2_npu_plan.md:120`).

---

## 2. Missing Work Items & Ordering/Dependency Errors

**Ordering bugs** (`inkling2_npu_plan.md:106-109`):
- **W0 must gate everything** (not run in parallel with W1/W2/W4/W5/W6): W0 decides layer placement and whether any NPU kernel can beat `Vulkan0 + CPU_REPACK`. W5 literally consumes W0's offload parameters.
- **W4 cannot run in parallel with W1/W2**: compiling `~/.cache/ggml-xdna/profiles/inkling2-mini/` requires W1/W2's `.o` microkernels and IRON generators first.
- **W6 test writers** should wait on finalized dtype tags (`q80` vs `q8_0`), `src[3]` contract, and target op list.

**Missing work items**:
1. **Optimal loop-aware layer placement (`-ngl 99` + `-ot`)**: `blk.6..17` run **3× per token** (36 of 48 logical MoE layers = 75% of MoE FLOPs) and weigh only `6.41 GiB` experts + `1.70 GiB` dense = **`8.11 GiB`**, which fits in the `11.38 GiB` GTT ceiling! `--n-cpu-moe N` evicts `blk.0..N-1` (kicking looped `blk.6..N-1` off GPU first). Using `-ot` to keep `blk.6..17` + dense on `Vulkan0` and move only non-looped `blk.0..5` + `blk.18..23` (`7.36 GiB` experts) to host is strictly superior and must be benchmarked in W0 before any kernel work.
2. **Preventing `XDNA_Host` from sabotaging CPU-only tensors**: `make_cpu_buft_list` (`llama-model.cpp:1335-1344`) puts `XDNA_Host` before `CPU_REPACK`, cutting host-CPU prefill by ~42% (`obsidian-vault/05:93-95`). Unbundled host layers need `CPU_REPACK` (not `XDNA_Host`).
3. **Full T1 `MUL_MAT_ID` engine**: `try_execute_t1_id` in `xdna-exec.cpp`, per-expert `M` threshold (small-M experts fall back to CPU per-expert, not per-op), `dst->src[3]` F32 scale application, `expert_id == -1` zeroing, and `#if GGML_BACKEND_API_VERSION >= 3` guards for `GGML_TYPE_NVFP4` so API v2 (`ece963f41b0b`) still compiles.
4. **Fast-math BFP16 microkernels in W1/W2**: naive `deq_q5k`-style kernels (~`0.19 TFLOPS`) lose to Zen 5 CPU (`0.75 TFLOPS-eq`). Any kernel built must use `deq_q4k.cc`'s MemTile 4D-DMA + `bfp16ebs8` (`mac_8x8_8x8T_conf`) architecture.
5. **Tooling gaps**: `xrt_harness.py:168-233,378` (add `q8_0`/`nvfp4` `--hw-test`), `build_model_profile.py` (3D experts, `40: nvfp4`, `K % 64 == 0`, `_ensure_kobjs`, `NPU_CACHE_HOME` wipe), `ValidatorV01` (`OP_MASKPOLL` in `xdna-seq.cpp:818-877`), and `cohercer.py` (`--mmproj` support + 610 MiB budget, per-preset `backend_so`/`llama_dir`, `inkling2_loop` 48-slot + SWA `1024` budget, OpenCode `--set-default` choices).

---

## 3. Can the NPU Win for Inkling-2-Mini?

Across 48 logical layers (`24` physical, `blk.6..17` × 3), linear prefill cost is **8.83 GFLOPs/tok**:
- **NVFP4 MoE** (44 logical layers, `blk.0..19`): `5.61 GFLOPs/tok` (**63.5%**)
- **Q8_0 Attention** (48 logical layers, 6 projections): `2.58 GFLOPs/tok` (**29.2%**)
- **Q5_K/Q8_0 MoE** (4 logical layers, `blk.20..23`): `0.51 GFLOPs/tok` (**5.8%**)
- **F32/BF16 loop_ctrl + router + sink/conv_proj**: `0.14 GFLOPs/tok` (**1.6%**)
- **Q8_0 LM head (`output.weight`)**: `0.93 GFLOPs` total **at `M=1`** (`~0%` of normal prefill)

**Why baseline prefill was only `36.7 t/s` (`~0.32 TFLOPS`):** because `-ngl 32` put 39/48 logical layers on un-repacked host CPU (`XDNA_Host`), NOT because Vulkan is slow (`3.36 TFLOPS-eq` on Q4_K, with native NVFP4 shaders at `ggml-vulkan.cpp:1734,1798,1853`). Because `15.46 GiB` exceeds the `11.38 GiB` GTT ceiling, ~6–7.4 GiB of experts must stay on host. **The NPU only competes against Zen 5 CPU (`~0.75 TFLOPS-eq`) on those host-resident layers** — never against `Vulkan0` on GPU-resident layers (especially while Mode 2b doesn't exist).

**Per-expert `M` math (top-8 / 128):**
- At default `-ub 512`: mean `M = 512 × 8 / 128 = 32` rows/expert. Minimum IRON `M_tile = 128` wastes **75% of compute** on zero-padding, and `128 × 2` synchronous XRT calls/layer × `92.3 µs` (`obsidian-vault/05:39`) = **`23.6 ms/layer`** of launch overhead alone (`~0.5–0.7 TFLOPS-eq` net — **loses to Zen 5 CPU**).
- At `-ub 2048`: mean `M = 128` (fits `M_tile = 128` with minimal padding, `~1.5–2.2 TFLOPS-eq` if BFP16 fast-math + `xrt::runlist` + per-expert `M >= 64` cutoff). However, if `blk.6..17` stay on `Vulkan0`, only **8 logical NVFP4 layers** (`11.5%` of total prefill FLOPs!) remain on host — capping whole-model speedup from a hero NVFP4 kernel at **< 15%** even at `-ub 2048`!

| Op Group | Share of Prefill | Verdict | Rationale |
|---|---:|---|---|
| **Q8_0 Attn** (`q,gate,k,v,o`) | 28.2% | **Best NPU fit, but only if Mode 2b or host-forced** | Full `M=ubatch` (512/2048), 3–4 clean shapes (`N,K % 256 == 0`), compute-bound (`964 FLOPs/B` at `M=512`), BFP16 Q8_0 can hit `3.0–3.5 TFLOPS-eq`. **Catch:** all 24 layers are only `0.645 GiB`; keeping them on `Vulkan0` is tiny in GTT and avoids CPU decode under Mode 2a. |
| **NVFP4 MoE** (`blk.0..5,18..19` on host) | 11.5% (or 63.5% if all host) | **Conditional (`-ub 2048` + BFP16 only)** | Loses at `-ub 512` (`M=32`). Only wins over CPU on host-resident layers if `-ub 2048`, fast-math BFP16, `K=1152` support, and `M >= 64` per-expert gating all land. |
| **Q8_0 LM head** (`output.weight`) | ~0% (normal) | **Do NOT offload** | `inkling2.cpp:447-455` applies `inp_out_ids` (`M=1` in chat/OpenCode/`llama-bench`); `N=201024` isn't divisible by 256/128; `xdna-exec.cpp` has no N-tiling; only `0.458 GiB` on `Vulkan0`. |
| **Q5_K/Q8_0 MoE** (`blk.20..23`) | 5.8% | **Do NOT offload** | Only 4 non-looped layers; `deq_q5k.cc` is `0.193 TFLOPS` (4× slower than CPU); Q8_0 down has `K=1152` and small per-expert `M`. |
| **Small ops** (`attn_rel`, `loop_ctrl`, `router`, BF16 projs) | 2.6% | **Do NOT offload** | Non-256 `N` (`24..384`), F32 weights, negligible FLOPs. |

---

## 4. Risks & Concrete Fixes

| Category | Risk | Concrete Fix |
|---|---|---|
| **Numerics** | Missing `dst->src[3]` per-expert `.scale` silently corrupts NVFP4 outputs (`ggml.c:3526`). | Multiply by `src[3][expert]` in `xdna_scatter_expert_output_f32`; reject unhandled `src[2]`/`src[3]`/`src[4]` in `supports_mul_mat_shape`. |
| **Numerics** | UE4M3/E2M1 mismatch (`kvalues_fp4` doubled; `ggml_ue4m3_to_fp32` returns `raw*0.5f`, maps `0x00` & `0x7F` to `0`, ignores bit 7; `ggml-impl.h:533-547`) and 3× loop drift amplification under BFP16. | Use a 256-entry BF16/F32 UE4M3 LUT (512 B in L1) generated directly from `ggml_ue4m3_to_fp32` + 16-entry `kvalues_fp4` LUT; call `xdna_set_rne()`; test W6 perplexity on both exact and `--fast-math`. |
| **Numerics** | `xdna_group_mul_mat_id` (`xdna-stage.cpp:506`) skips `expert_id == -1` without zeroing `dst` (`ggml-cpu.c:1803`). | Explicitly zero `dst` rows for `expert_id == -1` before scatter. |
| **Silicon** | `aie::load_unaligned_v` silently truncates addresses on AIE2P (`aie2p_common.h:380`). Hits both `Q8_0` (`34 B`, `qs` at `+2`) and `NVFP4` (`36 B`, `36 % 16 == 4`). | Stream 4B-aligned chunks (`K_CORE=64`: 68 B for Q8_0, 36 B for NVFP4 -> tiny 2.3–4.4 KB B FIFOs), realign via scalar `uint32_t` loads into 16B-aligned L1 scratch (like `deq_q6k.cc:49-60`), verify via `--hw-test`. |
| **Silicon** | `build_model_profile.py:709` reuses `NPU_CACHE_HOME` without wiping; stale `.xclbin` silently masks `.o` fixes. Also `ValidatorV01` rejects `OP_MASKPOLL` (`xdna-seq.cpp:818-877`). | Clear `NPU_CACHE_HOME` before compile in `build_model_profile.py`; add `OP_MASKPOLL` case to `ValidatorV01::parse_op`. |
| **Silicon / ABI** | Exceeding `XDNA_T1_MAX_HW_CTX=14` (`xdna-exec.cpp:394`) causes 180 ms/re-reg thrashing; unguarded `GGML_TYPE_NVFP4` breaks API v2 (`ece963f41b0b`). | Cap profile to `<= 12` bundles; guard all `GGML_TYPE_NVFP4` code with `#if GGML_BACKEND_API_VERSION >= 3`. |
| **Memory** | `XDNA_Host` pins unevictable RAM (`xdna-buffer.cpp:323`); pinning 7–10 GiB of MoE + 610 MiB `mmproj` + 7–9 GiB GTT on a `22.76 GiB` host (`1.3 GiB` free) risks OOM-kill. | Pin looped `blk.6..17` + dense (`8.11 GiB`) on `Vulkan0`; route non-NPU host experts to pageable `CPU` (not `XDNA_Host`) so Linux can page and `CPU_REPACK` stays active; fix `cohercer.py` preflight to track `XDNA_Host` pinned bytes + `mmproj` + 48-slot SWA KV. |

---

## 5. Ranked Plan Edits

1. **Gate all kernel work behind W0 + smart `-ot` placement**: Run W0 *first* (sequentially before W1–W4) with `-ngl 99` and `-ot` placing `blk.6..17` + dense on `Vulkan0` and `blk.0..5,18..23` on `CPU` (with `GGML_XDNA_MODE=off` vs `CPU_REPACK`), at `-ub 512` and `-ub 2048`. Measure exact prefill/decode tok/s and GTT/RAM before writing a single AIE2P kernel.
2. **Resolve the Mode 2a weight-placement contradiction in Goal & W3**: Either (a) target *only* host-resident layers (accepting CPU decode for those layers, and ensuring non-NPU host layers use `CPU_REPACK` rather than `XDNA_Host`), or (b) promote Mode 2b (`VK_EXT_external_memory_host`) into scope so `Vulkan0` decode and `XDNA0` prefill share weights.
3. **Update throughput numbers and require BFP16 fast-math**: Replace `0.04–0.1 TFLOPS` with the real `obsidian-vault/05,08` numbers, and mandate `deq_q4k.cc`-style 4D-DMA + `bfp16ebs8` in any new kernel (naive kernels will lose to Zen 5 CPU).
4. **Drop `output.weight` (`201024 tiled`) and `attn_rel` (`384`) from W1; drop `Q5_K` until optimized**: Scope W1 (if justified after W0) strictly to the 3–4 clean Q8_0 attention shapes (`N,K ∈ {1024,2304,3072}`), and fix `deq_q80_q40.cc`'s unaligned loads.
5. **Rewrite W2 + W3 for real NVFP4 & T1 `MUL_MAT_ID` requirements (only if W0 shows host MoE is the bottleneck at `-ub 2048`)**: Specify 16B-realigned 36 B block loads, `K=1152` (`K % 64 == 0`), UE4M3 LUT matching `ggml-impl.h:533-547`, `try_execute_t1_id` with per-expert `M >= threshold` gating, `dst->src[3]` `.scale` application, `expert_id == -1` zeroing, `xrt::runlist` batching, and `#if GGML_BACKEND_API_VERSION >= 3` guards.
6. **Fix W4/W5/W6 scope and dependencies**: Sequence W4 after W1/W2; extend `build_model_profile.py` (3D tensors, `40: nvfp4`, `K % 64`, `q80`/`q8_0` unification, `NPU_CACHE_HOME` wipe) and `xrt_harness.py`; fix `cohercer.py` (`inkling2_loop` 48-slot + SWA `1024` budget, `-ot` preset, `--mmproj`, `build-v3` + `~/llama.cpp-inkling` discovery, OpenCode choices); use 12-char commit hashes in `CMakeLists.txt`; add `OP_MASKPOLL` to `ValidatorV01`; keep `ggml-xdna/benchmarks/` and `250 MiB` `ulimit -v`.

---

## Verdict: **rethink**

This plan should be **rethought** before commissioning W1–W4 in parallel. Its core architectural premise—weights and decode on `Vulkan0` while `GGML_XDNA_MODE=accel` runs prefill matmuls on the NPU—cannot work in `ggml_backend_sched` without Mode 2b, its throughput baseline (`0.04–0.1 TFLOPS`) is 35×–58× stale, and its "unexplained" `--n-cpu-moe` behavior was caused by `inkling2_loop`'s 48 logical slots interacting with `-ngl 32` to dump 39/48 logical layers onto un-repacked `XDNA_Host` CPU. Fixing placement first (`-ngl 99` + `-ot` keeping the 3×-looped `blk.6..17` and dense weights on `Vulkan0`, only `7.36 GiB` of non-looped experts on pageable `CPU_REPACK`) is likely to deliver a multi-fold prefill/decode jump over the broken `36.7 t/s` baseline with zero kernel work, leaving just 11.5% of prefill FLOPs in host NVFP4 experts (where top-8/128 at `-ub 512` gives `M=32`, below IRON's `M_tile=128` minimum and slower than CPU). Run W0 + W5 (`cohercer` + optimal `-ot` placement + clean Vulkan/CPU baselines at `-ub 512,2048`) as a standalone Phase 1 gate; only proceed to fast-math BFP16 NVFP4/Q8_0 NPU kernels (or Mode 2b shared-host Vulkan weights) if Phase 1 proves enough host-side prefill time remains for the NPU to beat Zen 5 CPU at equal or lower power.
