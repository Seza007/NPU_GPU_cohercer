# Reviewer C Red-Team Report: Inkling-2-Mini NPU + iGPU Plan

Target: `ggml-xdna/docs/inkling2_npu_plan.md` | Scope: Correctness, Numerics, Execution, ABI v3, Concurrency, Memory/OOM.

---

## Ranked Failure Modes

### 1. [P0] Vulkan Rejects `.scale` Tensors → `--n-cpu-moe` No-Op + `XDNA_Host` Eager Allocates 10.68 GiB and OOMs 22 GiB UMA
- **Where:** `~/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp:16738-16740`, `ggml/src/ggml-impl.h:108-115`, `ggml/src/ggml.c:1379-1389`, `src/llama-model-loader.cpp:1054-1063,1155-1159,1334-1359,1394-1431`, `src/llama-model.cpp:1331-1360,1875-1880,2031-2069`, `ggml-xdna/src/ggml-xdna.cpp:866,1062-1088`, `ggml-xdna/src/xdna-buffer.cpp:272-376`.
- **How it fails (explains GTT + OOM):**
  1. All 20 NVFP4 MoE layers (`10.68 GiB`, plan lines `32-39`) carry mandatory F32 `.scale` tensors (`ggml_needs_scale(NVFP4)==true`). At load time `weight_buft_supported` passes `scale_meta` in `op->src[3]` (`MUL_MAT_ID`), and `ggml_backend_vk_device_supports_op` returns **`false`** whenever `ggml_get_src_scale(op, 0) != nullptr`.
  2. Both `Vulkan0` and `Vulkan_Host` (whose device is `Vulkan0` at `llama-model.cpp:1356`) reject all 20 NVFP4 layers before `--n-cpu-moe` matters—explaining baseline `6.9 GiB` GTT and why moving `--n-cpu-moe` from `14` to `7` (through NVFP4 layers `7..13`) moves **0 bytes** out of GTT. Note `llama-moe-cache.cpp:1027` is blocked by the same `supports_op` check.
  3. Worse, with `GGML_XDNA_MODE=accel`, `make_cpu_buft_list` puts `XDNA_Host` FIRST (`llama-model.cpp:1335-1344`), appended to `gpu_buft_list` (`1879`). Right now `--n-cpu-moe` `Q5_K` experts land in `XDNA_Host`; once W2/W3 add `NVFP4`/`Q8_0` to `xdna_dtype_supported_by_npu`, `ggml_backend_xdna_device_supports_op` accepts dummy probe `M=512 >= min_batch`, hijacking **all `10.68 GiB`** NVFP4 weights into `XDNA_Host` instead of CPU file `mmap`. Because `buffer_from_host_ptr=false` (`ggml-xdna.cpp:866`), `load_tensors` cannot mmap (`llama-model.cpp:2039`) and calls `xdna_buft_alloc_buffer`, eagerly pinning/mapping writable RAM on a box with only `1.3 GiB` free RAM → **immediate OOM on 22 GiB UMA**.
- **Test that catches it:** Load GGUF with `-v` and `GGML_XDNA_MODE=accel` (both before and after W2/W3); assert per-buffer breakdown shows zero NVFP4/MoE weight bytes in `Vulkan0` or `XDNA_Host` when `Vulkan0` rejects `src[3]` scales, and RSS stays bounded without `xrt::bo` OOM.

### 2. [P0] Per-Expert `.scale`, `input_scale`, `amax_src1`, and `output` `GGML_PREC_F32` Silently Ignored by NPU
- **Where:** `~/llama.cpp-inkling/src/llama-graph.cpp:1872-1878,1949-1960,2698-2712`, `src/llama-arch.cpp:1515-1517`, `src/models/inkling2.cpp:100`, `ggml/src/ggml-cpu/ggml-cpu.c:1310-1340,1648-1691,1888-1906`; vs `ggml-xdna/src/xdna-exec.cpp:1225-1289,1370-1377,2636-2827`, `ggml-xdna/src/ggml-xdna.cpp:457-465,1053-1088`.
- **How it fails:**
  1. Plan W2 (`line 64`) suggests *"leaving `.scale` to the existing ggml op"*, but ggml has **no** separate post-scale op for weight `.scale`: CPU applies `src[2]` (`MUL_MAT`) / `src[3]` (`MUL_MAT_ID`) inside `ggml_compute_forward_mul_mat[_id]`. `ggml-xdna` never inspects `src[2]`/`src[3]`/`src[4]` in `supports_mul_mat_shape`, `try_execute_t1`, `execute_mul_mat_id_locked`, or `node_depends_on_pending_batch` (checks `src[0..1]` only). NPU runs unscaled GEMMs → **catastrophic logit corruption**.
  2. `inkling2` also triggers `use_amax` rescaling on `down_exps` (`llama-arch.cpp:1516`, `llama-graph.cpp:2698`) and requires `GGML_PREC_F32` accumulation on `output` (`inkling2.cpp:100`, Q8_0 lm_head), which NPU BF16×BF16 violates unchecked.
- **Test that catches it:** Unit test calling `ggml_mul_mat_ext` and `ggml_mul_mat_id_ext` through `XDNA0` with non-unit per-expert/per-channel `.scale` (`[128]`, `[N, 128]`) and `GGML_PREC_F32` dst precision vs `ggml-cpu` FP32 reference (`NMSE <= 1e-4`).

### 3. [P0] Zero NPU T1 Dispatches + Inkling Geometry Rejection + Greedy CPU-Fallback Trap
- **Where:** `ggml-xdna/src/xdna-exec.cpp:1273-1285,1370-1400,2030-2053,2648`, `ggml-xdna/src/ggml-xdna.cpp:1062-1088`, `ggml-xdna/scripts/build_model_profile.py:342-356`, `ggml-xdna/kernels/iron/xgemm_q4k_q6k.py:111-117`, `inkling2_npu_plan.md:28-36,59-65`.
- **How it fails:**
  1. `try_execute_t1` (`xdna-exec.cpp:1370`) requires `dst->op == GGML_OP_MUL_MAT` (rejecting **all** `MUL_MAT_ID` MoE ops) and exact `(N, K)` lookup (`1383`) with zero N-tiling (`201024 tiled` fails). Meanwhile `execute_mul_mat_id_locked` (`2648`) is T2-only and falls back to CPU unless `allow_t2=1` (and T2 lacks `Q8_0`/`NVFP4`).
  2. Inkling dimensions fail core geometry invariants: `ffn_down_exps` `K=1152` (`1152 % 256 = 128`), `attn_rel` `N=384` (`384 % 256 = 128`), `output` `N=201024` (`201024 % 256 = 64`).
  3. Because `ggml-xdna.cpp:1077-1088` claims ALL host-resident ops >= `min_batch` even without a T1 bundle, unsupported/unbundled Inkling shapes routed through `XDNA_Host` get trapped in single-node HAX CPU fallback instead of Vulkan0 `op_offload` (`ggml-backend.cpp:1401-1406`).
- **Test that catches it:** Routing + dispatch test on Inkling graph shapes `(2304x384)`, `(1152x2304x128)`, `(2304x201024)` asserting T1 dispatch vs clean Vulkan fallback (`cpu_fallbacks_no_bundle == 0` when unbundled shapes must stay on Vulkan).

### 4. [P1] NVFP4 2× Scale Convention, Nibble Split Order, and 36-Byte Block Alignment Hazard
- **Where:** `~/llama.cpp-inkling/ggml/src/ggml-common.h:221-227,1124-1129`, `ggml/src/ggml-impl.h:531-547`, `ggml/src/ggml-quants.c:381-414,592-615`, `ggml/src/ggml-cpu/quants.c:335-368`, `ggml-xdna/kernels/aie2p/aie2p_common.h:379-392`.
- **How it fails:**
  1. `block_nvfp4` is **36 B** (`d[4]` UE4M3 + `qs[32]`). `ggml_ue4m3_to_fp32` returns **`raw * 0.5f`** and maps both `0x00` and **`0x7F` to `0.0f`** (NOT NaN!) because `kvalues_fp4`/`kvalues_mxfp4` stores **2×** E2M1 (`{0,1,2,3,4,6,8,12,...}`). An unhalved UE4M3 decode or standard FP8 NaN on `0x7F` causes a 2× error or NaN tile poisoning.
  2. Within each 16-element sub-block `s`, `qs[s*8 + j]` packs elements `j` (low nibble) and **`j + 8`** (high nibble), not interleaved pairs.
  3. Plan W2 (`line 66`) warns only about `d[4]` alignment, missing that 36B blocks place **`qs` and alternating blocks** at mod-16 offsets `{4, 8, 12, 0}` and `K=1152` gives `648 B` rows (`% 16 == 8`). Using `xdna_load_u8x32_a16` (`16B` loads) faults or misreads; using `aie::load_unaligned_v` truncates to 32B boundaries on real AIE2P silicon (`aie2p_common.h:380`).
- **Test that catches it:** Dequant + GEMM test covering `K=1152` and `K=2304` on real NPU `--hw-test` with random bytes + adversarial UE4M3 (`0x00, 0x01, 0x7E, 0x7F`) and E2M1 nibbles against `dequantize_row_nvfp4` / `ggml_vec_dot_nvfp4_q8_0`.

### 5. [P1] Q8_0 Unaligned Silicon Load Bug + BF16 Rounding/Truncation on Looped & `output` Layers
- **Where:** `ggml-xdna/kernels/aie2p/deq_q80_q40.cc:1-54`, `kernels/aie2p/aie2p_common.h:137-145,233-238,380-402`, `src/xdna-stage.cpp:39-47,231-271`, `~/llama.cpp-inkling/src/models/inkling2.cpp:100`.
- **How it fails:** `block_q8_0` (`34 B / 32`: 2B fp16 `d` + 32B `qs`) forces `deq_q80_tile_32x64_bf16` to load `qs` (`blk+2`, `68 B` row stride) with `aie::load_unaligned_v<16>`, which silently truncates to 32B on real AIE2P silicon (`aie2p_common.h:380`). Any new kernel forgetting `xdna_set_rne()` corrupts ~49% of BF16 weights (`395`). Furthermore, `xdna-stage.cpp:42` canonicalizes NaNs to `0x7FC0` while `aie2p_common.h:141` preserves `(u>>16)|0x0040`, and casting BF16 activations/weights violates `GGML_PREC_F32` on `output` (`inkling2.cpp:100`, `K=2304`, `N=201024`).
- **Test that catches it:** Real-silicon `xrt_harness.py qgemm --dtype q8_0` across multi-row tiles verifying odd-row offsets (`row=1, 3, ...`, where `68*row % 32 != 0`) and comparing `ggml_prec_get_acc == GGML_PREC_F32` rejection.

### 6. [P1] `MUL_MAT_ID` 128-Expert / Top-8 Launch & Padding Explosion (`compute_accel_batch` Bug)
- **Where:** `ggml-xdna/src/ggml-xdna.cpp:318-323,336-341`, `src/xdna-stage.cpp:482-590`, `src/xdna-exec.cpp:2714-2825`, `~/llama.cpp-inkling/src/llama-context.cpp:3164-3168`.
- **How it fails:**
  1. `compute_accel_batch` gates `MUL_MAT_ID` on `src[2]->ne[0] * src[2]->ne[1] = 8 * n_tokens` (total slots), not per-expert `M`. At `n_tokens = 32` (`slots=256`), average per-expert `M = 2`.
  2. `execute_mul_mat_id_locked` executes up to 128 active experts **serially**, padding every expert to a full M tile (`>= 32` T2 / `128–256` T1) with synchronous BO sync + BD patch + `active_run.start()/wait2()` per expert (>98% wasted MACs; up to `48 * 2 * 128 = 12,288` launches per forward pass). Also `xdna_scatter_expert_output_f32` (`585-587`) never bounds-checks `a.token_col`/`a.slot_idx`, and `llama-context.cpp:3166` disables `sched_copy_experts` for `inkling2_loop` (forcing full 128-expert host→GPU copies if split).
- **Test that catches it:** Stress `MUL_MAT_ID` with `n_expert=128, topk=8, n_tokens={1,32,512}` covering sparse (`M_e=1`), skewed (1 hot expert `M_e=512`), and dense splits; assert per-expert gate rejects sub-threshold experts, no OOB scatter, and wall-time speedup over CPU.

### 7. [P1] Looped Layers 6–17 (3× Pass Amplification, Context Thrashing, Doubled Cache State)
- **Where:** `~/llama.cpp-inkling/src/models/inkling2-loop.cpp:3-4,24-40,65-122`, `src/models/inkling2.cpp:44-80,191-270`, `src/llama-model.cpp:3394-3450`, `ggml-xdna/src/xdna-exec.cpp:390-395`, `ggml-xdna/scripts/cohercer.py:586-658`.
- **How it fails:** Loop core `[6, 18)` runs `n_passes=3` passes, expanding `hparams.n_layer_all` to `n_slot = 24 + 2*12 = 48` cache slots (`inkling2-loop.cpp:24-30`), tripling dispatches and feeding quantized Q8_0/NVFP4 BF16 error recurrently through `mix` + `ctrl_down/gain/forget` (`2*2304 -> gate_rank -> 2304`) and `convolve` states across passes. With >14 distinct `(shape, m_tile)` xclbins across dense + MoE + FA ops, `XDNA_T1_MAX_HW_CTX=14` (`xdna-exec.cpp:394`) triggers ~180 ms LRU context eviction thrashing 3× per token batch. `cohercer.py:610-655` still uses raw `block_count=24`, SSM formulas instead of `n_sconv_channels`, and ignores `--n-cpu-moe`/`.scale` placement (no `inkling` preset at `40-61`).
- **Test that catches it:** 3-pass `inkling2_loop` differential perplexity + KV/conv memory audit (`llama-server -v` buffer sizes vs `cohercer.py ctx-budget`) verifying cache slot count = `48`, <=14 active T1 contexts, and 3-pass error < threshold.

### 8. [P1] GGML Backend API v3 Port Gaps (`alloc_buffer_n`, Zero-Size `no_alloc`, `multi_buffer`, Commit Lock)
- **Where:** `ggml-xdna/src/xdna-buffer.cpp:21-29,178-195,218,241-376,414-428`, `ggml-xdna/src/ggml-xdna.cpp:43-44,706,828,870`, `ggml-xdna/CMakeLists.txt:20-44`, `~/llama.cpp-inkling/ggml/src/ggml-backend.cpp:58-220,273-338,606-678,1088-1155,1900-2046,2437`.
- **How it fails:**
  1. `xdna-buffer.cpp:418,424` leaves `.alloc_buffer_n = nullptr` / `.get_alloc_size_n = nullptr` with `XDNA_SOFT_MAX_BUF_BYTES = 2 GiB` (`xdna_common.hpp:36`), forcing >2 GiB contexts (`10.68 GiB` NVFP4 or `2.90 GiB` Q8_0) through `ggml_backend_buft_alloc_buffer_n_default`, which emits a `ggml_backend_multi_buffer` (`get_base=NULL`). `.set_tensor_n = nullptr` works via scalar fallback (`ggml-backend.cpp:667-677`) since `.set_tensor_2d = nullptr`, bypassing batched staging.
  2. `align_up_page(0)` returns `4096` (`xdna-buffer.cpp:21-24`), causing every `size == 0` dummy buffer in `weight_buft_supported` (`llama-model-loader.cpp:1155`) and `--fit` `no_alloc` (`llama-model.cpp:2063`) to execute full `mmap(4096)` + `xrt::ext::bo` / `host_only` kernel ioctls.
  3. `.graph_optimize = nullptr` is safe by itself, but `node_depends_on_pending_batch` omits `src[2..4]`, `fast_async_host_input=false`, and `CMakeLists.txt:20` still hard-locks `ece963f41b0b`.
- **Test that catches it:** Allocate a `> 3 GiB` multi-tensor context + a `size=0` `--fit` `no_alloc` context on `XDNA_Host`, run `ggml_backend_tensor_set_n` across sub-buffers + `ggml_backend_sched` with `Vulkan0` `graph_optimize`, assert zero aborts/BO leaks and T1 `xrt::bo(*w_ctx->bo)` succeeds on every sub-buffer tensor.

### 9. [P1] Multi-Agent Shared Checkout & Single-NPU Concurrency Races
- **Where:** `ggml-xdna/kernels/compile_kernels.sh:137-138,164,235`, `ggml-xdna/scripts/build_model_profile.py:660,709`, `ggml-xdna/docs/inkling2_npu_plan.md:51,93`, `ggml-xdna/src/ggml-xdna.cpp:1019-1032`.
- **How it fails:**
  1. `compile_kernels.sh:138` runs `rm -rf "${NPU_CACHE_HOME}"` (`${BUILD_DIR}/npu_cache`) with **no lock**; concurrent W1/W2/W4 IRON compiles race on `.o`/cache files and `~/.cache/ggml-xdna/profiles/...`.
  2. Plan mandates `flock /tmp/ggml-xdna-npu.lock`, yet neither `compile_kernels.sh`, `xrt_harness.py`, `cohercer.py`, nor live `llama-server` holds it. Concurrent `--hw-test` runs collide with the live `:8080` server on `/dev/accel/accel0` hardware contexts, exhausting slots / triggering TDR timeouts and latching `dev_ctx->unhealthy = true` (`ggml-xdna.cpp:1019`). Shared checkout edits also collide on `compile_kernels.sh` / `CMakeLists.txt` / `build-v3/`.
- **Test that catches it:** Run two concurrent `compile_kernels.sh` jobs with shared cache under different `--dtype` targets without deleting each other's outputs, and verify `--hw-test` blocks on `/tmp/ggml-xdna-npu.lock`.

### 10. [P1] Test Gaps Allowing Silent Broken Builds & Fake Passes
- **Where:** `ggml-xdna/kernels/compile_kernels.sh:226,253-261`, `tests/test_aie_dequant_host.cpp:594-642`, `tests/ref_gemm_fp64.cpp:615-645`, `scripts/build_model_profile.py:369-376`, `run_tests.sh:15`, `inkling2_npu_plan.md:94`.
- **How it fails:**
  1. `compile_kernels.sh:253-261` (and `226`) tails **every** `--hw-test` invocation with **`|| true`**, returning exit code `0` even when XRT fails or numerics corrupt.
  2. `test_aie_dequant_host.cpp:630` exercises `deq_q80_tile_32x64_bf16` only on the host `memcpy` shim (`aie2p_common.h:234`), masking the real-silicon 32B unaligned truncation bug.
  3. `discover_gguf_shapes` (`build_model_profile.py:370`) skips `t["n_dims"] != 2 or not t["name"].startswith("blk.")`, silently dropping **all 3D MoE tensors** and **`output`**.
  4. `run_tests.sh:15` only runs `ctest` on `ggml-xdna/build` (API v2), skipping `build-v3`; `ref_gemm_fp64.cpp:618` only tests `MUL_MAT_ID` at `n_expert=4, topk=2` without execution; W6's 63/64 greedy / `<=0.5%` PPL check can pass even with broken or zero-dispatched MoE (`npu_t1_dispatches > 0` satisfied by dense projections alone).
- **Test that catches it:** Remove `|| true` in `compile_kernels.sh`, run `ctest --test-dir ggml-xdna/build-v3`, assert `discover_gguf_shapes` outputs 3D MoE shapes `[2304,2304,128]` / `[1152,2304,128]` and `output` `[2304,201024]`, and gate W6 on **per-op** `npu_t1_dispatches` (MoE `MUL_MAT_ID` vs dense) + real-silicon parity.
