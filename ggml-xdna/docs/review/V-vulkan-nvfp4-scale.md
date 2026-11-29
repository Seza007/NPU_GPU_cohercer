# V-vulkan-nvfp4-scale: Vulkan Scaled NVFP4 `MUL_MAT` / `MUL_MAT_ID` Assessment

**Verdict: GO** — Vulkan already has full RDNA3.5 NVFP4 prefill and decode kernels; Inkling-2-Mini's 20 MoE layers (10.68 GiB, F32 `.scale` `[128]`) fall back to CPU solely because [ggml-vulkan.cpp:16738](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L16738-L16740) rejects `ggml_get_src_scale(op, 0)`. A minimal ~120–160 LOC port of upstream PR `#29791`'s scale-only path (with two bug fixes) unlocks full GPU execution in ~0.5–1 day.

---

## 1. `.scale` / `input_scale` / `amax` Semantics

- **Weight `.scale` (`ggml_get_src_scale(op, 0)`)**: Defined in [ggml-impl.h:108](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-impl.h#L108-L115) as `op->src[2]` on `MUL_MAT` and `op->src[3]` on `MUL_MAT_ID`. Required for `ggml_needs_scale(type)` (`GGML_TYPE_NVFP4`, `GGML_TYPE_F8_E4M3` in [ggml.c:1379](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml.c#L1379-L1389)).
  - `MUL_MAT` ([ggml.c:3434](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml.c#L3434-L3444)): F32 scalar `[1]` or per-output-channel `[ne01]`.
  - `MUL_MAT_ID` ([ggml.c:3515](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml.c#L3515-L3536)): F32 scalar `[1]`, per-expert `[ne02]`, or per-channel-per-expert `[ne01, ne02]`.
  - **Reference CPU behavior** ([ggml-cpu.c:1310](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-cpu/ggml-cpu.c#L1310-L1339), [1648](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-cpu/ggml-cpu.c#L1648-L1691)): post-matmul multiply (`dst *= scale`), indexing `scale` via `expert = ids[i1, i2]` and **skipping `expert < 0` across all granularities** (preserving `0.0f` instead of `0 * Inf = NaN`).
- **Activation `input_scale` (`ggml_get_src_scale(op, 1)`)**: Optional F32 `op->src[3]` (`MUL_MAT`, scalar) or `op->src[4]` (`MUL_MAT_ID`, `[1]` or `[ne02]`). Not emitted by [inkling2.py](/home/eternal_whisker/llama.cpp-inkling/conversion/inkling2.py#L195-L310) (which writes only NVFP4 `.weight` + F32 `.scale` `[128]`), and **currently unimplemented in every backend** (`ggml_get_src_scale(op, 1)` has 0 callers in `ggml/src/`).
- **`amax` / Graph Wiring** ([llama-graph.cpp:1872](/home/eternal_whisker/llama.cpp-inkling/src/llama-graph.cpp#L1872-L1957), [2698](/home/eternal_whisker/llama.cpp-inkling/src/llama-graph.cpp#L2698-L2712)):
  - `build_lora_mm` and `build_lora_mm_id` forward weight/input scales into `*_ext` and set `GGML_PREC_BF16` acc for `NVFP4` (Vulkan allows this, selecting FP32 acc).
  - `build_amax_src1_f16` (`use_amax`) dynamically rescales `down_exps` inputs by a power of 2 to prevent F16 overflow and ends with `ggml_mul`, gated by `llm_arch_mmid_down_bf16(arch)` ([llama-arch.cpp:1633](/home/eternal_whisker/llama.cpp-inkling/src/llama-arch.cpp#L1633-L1643): `MISTRAL4`, `MELLUM`, `FLINT`, `LAGUNA` only — **false** for `INKLING2`).

---

## 2. Other Backends (CUDA, Metal) & Git History

Relevant `~/llama.cpp-inkling` commits (`HEAD = 115deee8`):
- `4c734444` `[Inkling 2] Support nvfp4 pass-through (#33062)`: conversion/test only ([inkling2.py](/home/eternal_whisker/llama.cpp-inkling/conversion/inkling2.py)); repacks HF NVFP4 experts + `.scale` `[128]`.
- `a3869501` `ggml: support quant scales for fp8 and nvfp4 (#28898)`: unified `.scale` support across CPU/CUDA/Metal + `test-backend-ops` cases.
- `0d69255c` (`CUDA: Optimize prefil via fuse of w_s scale in epilogue MMQ...`), `2a8bf0f5` (`cuda: fix NVFP4 MMQ y_scale over-read...`), `51831d47` (`metal: add NVFP4 support`), `37b0f9c3` (`vulkan: fix out-of-bounds NVFP4 UE4M3 scale lookup`).

How backends handle `.scale`:
- **CUDA** ([ggml-cuda.cu:2223](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-cuda/ggml-cuda.cu#L2223-L2782), [mmq.cuh](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-cuda/mmq.cuh), [mmvq.cu](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-cuda/mmvq.cu)): folds contiguous scalar (`MUL_MAT`) or per-expert (`MUL_MAT_ID`) `NVFP4` scale into MMQ/MMVQ epilogue (`x_scale`); falls back to post-matmul `ggml_cuda_op_mul_mat_scale` (`mul_mat_scale_dense` / `mul_mat_scale_id`) for strided/2D scales or non-folded kernels.
- **Metal** ([ggml-metal-ops.cpp:3231](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-metal/ggml-metal-ops.cpp#L3231)): always uses a dedicated post-matmul `ggml_metal_op_mul_mat_scale` dispatch (`kernel_mul_mat_scale`) and blocks matmul fusion when scaled ([ggml-metal-fusion.cpp:801](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-metal/ggml-metal-fusion.cpp#L801)).

---

## 3. Upstream Status (`115deee8` vs `origin/master` & Open PRs)

- **`origin/master`**: Fetched at `918fe468` (3 commits past `115deee8`: `cbb7652c`, `a43d06ef`, `918fe468`) — **0 Vulkan/NVFP4/scale changes**.
- **Open PR `#29791`** (`vulkan: add fp8 and scaled matmul support`, `0cc4m`, updated `2026-11-28`, unmerged): implements `mul_mat_scale.comp` + `mul_mat_vec` `d_F0` scale fold + FP8 shaders, with **3 issues to avoid**:
  1. `ggml_vk_mul_mat_scale` calls `ggml_vk_tensor_subbuffer(ctx, ids)` (and `dst`/`scale`) without `allow_misalign=true`, asserting at [ggml-vulkan.cpp:6476](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L6476) on unaligned `ids` views; `supports_op` also rejects unaligned `scale` views, needlessly forcing shifted/viewed scales onto CPU.
  2. `mul_mat_scale.comp` skips `expert < 0` only when `per_expert != 0`; scalar-scaled `MUL_MAT_ID` multiplies `0.0` by `data_s[0]` (`0 * Inf = NaN`).
  3. Deletes `ggml_get_src_scale(op, 0)` rejection without rejecting `ggml_get_src_scale(op, 1)` (`input_scale`).
- Other open PRs follow the same post-matmul shader pattern: `#33266` (WebGPU `mul_mat_scale`), `#33240` (OpenCL scaled mm).

---

## 4. Vulkan NVFP4 Shaders & Smallest Correct Patch

**NVFP4 kernels already exist for both prefill and decode on AMD Radeon 860M (`AMD_RDNA3`, `!rdna4`)**:
- **Prefill (CoopMat1 + Integer-Dot MMQ)**: `matmul_nvfp4_q8_1` and `matmul_id_subgroup_nvfp4_q8_1` ([ggml-vulkan.cpp:2902](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L2902), [2975](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L2975)) in [mul_mmq_cm1.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp) + [mul_mmq_cm1_funcs.glsl:464](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1_funcs.glsl#L464). (Scalar [mul_mmq.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp) omits NVFP4.)
- **Prefill (Float/CoopMat1 MM fallback)**: [mul_mm.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp) + [mul_mm_funcs.glsl:326](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_funcs.glsl#L326). ([mul_mm_cm2.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp) + [dequant_funcs_cm2.glsl:1363](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs_cm2.glsl#L1363) is `coopmat2`-only.)
- **Decode (`ne11 <= 8` / `ids->ne[1] <= 8`)**: `mul_mat_vec_nvfp4_*` and `mul_mat_vec_id_nvfp4_f32` ([ggml-vulkan.cpp:3379](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L3379), [3408](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L3408), [3483](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L3483)) in [mul_mat_vec.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec.comp) + [mul_mat_vec_base.glsl](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl) + [dequant_funcs.glsl:514](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl#L514). ([mul_mat_vecq.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp) omits NVFP4.) Supporting ops: [dequant_nvfp4.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/dequant_nvfp4.comp), [get_rows_quant.comp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/get_rows_quant.comp), [types.glsl:1843](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/types.glsl#L1843).

**Smallest correct design — post-matmul `mul_mat_scale.comp` (+ optional `mul_mat_vec` `d_F0` fold):**
1. **Why not `ggml_mul` in graph?** `ggml_mul` only broadcasts dims and cannot index `.scale[128]` via `ids[n_used, n_tokens]`.
2. **Why not epilogue in `mul_mm` / `mul_mmq_cm1`?** `vk_mat_mat_push_constants` ([ggml-vulkan-push-constants.h:8](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h#L8-L46)) already uses 112B of Vulkan's 128B cap, and `split_k_reduce` / `stream_k_fixup` aggregate partials across dispatches. A single post-matmul `mul_mat_scale.comp` handles all GEMM/MMQ/reduction paths and arbitrary scale shapes/strides with negligible bandwidth cost compared to reading NVFP4 weights.
3. **Decode `mul_mat_vec_base.glsl` fold (~35 extra LOC, recommended):** Reusing `d_F0` + `MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE*` when `!swap_inputs && ggml_is_contiguous(scale) && get_misalign_bytes(ctx, scale) == 0` eliminates 2 dispatches per MoE layer (`ffn_gate_up_exps` + `ffn_down_exps` = 40 dispatches/token across 20 layers). Guard `ggml_vk_can_fuse` to return `false` for scaled `MUL_MAT`/`MUL_MAT_ID` so scaling is never skipped or collided with `ADD`/`ADD_ID`/`MUL` in `d_F0`.

---

## 5. Effort, Tests & Concrete Patch Outline

- **Effort**: **0.5–1 day** (~120 LOC without `mul_mat_vec` fold; ~160 LOC with fold), zero changes outside `ggml-vulkan` + tests.
- **`test-backend-ops.cpp` coverage**: Line [13567](/home/eternal_whisker/llama.cpp-inkling/tests/test-backend-ops.cpp#L13567) currently tests only `NVFP4` `MUL_MAT_ID` with `n_mats=4, n_used=2, scale_gran=0, scale_view=true, skip=false`. Add cases for:
  1. `NVFP4` with `scale_gran={1, 2}`, `skip=true` (exercises negative IDs + shifted `NAN`-prefixed `scale_storage` views at [lines 6914–6939](/home/eternal_whisker/llama.cpp-inkling/tests/test-backend-ops.cpp#L6914-L6939), both `n=1` decode and `n=32` prefill).
  2. `NVFP4` `ids_offset=true` with scale (exposes PR `#29791`'s `ids` subbuffer alignment bug).
  3. Scalar `[1]` weight scale on `MUL_MAT_ID` with `skip=true` (exposes PR `#29791`'s `per_expert == 0` skip bug; note `test_mul_mat_id` currently creates `[n_mats]` or `[m, n_mats]`, so scalar `[1]` needs an extra granularity mode).
  4. Inkling-2-Mini MoE dimensions `n_mats=128, n_used=8` for `n=1` (`mul_mat_vec_id`) and `n=32` (`mul_mmq_cm1`/`mul_mm`).
- **Concrete Patch Outline** (cherry-pick scale pieces from PR `#29791`, drop FP8):
  1. Add `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_scale.comp` + `string_to_spv("mul_mat_scale_f32", ...)` in [vulkan-shaders-gen.cpp](/home/eternal_whisker/llama.cpp-inkling/ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp), handling `allow_misalign=true` element offsets (`d_offs`, `s_offs`, `ids_offs`) on `dst`/`scale`/`ids` and skipping `expert < 0` whenever `has_ids != 0` (scalar `[1]`, `[ne02]`, and `[ne01, ne02]`).
  2. Add `vk_op_mul_mat_scale_push_constants` (`ggml-vulkan-push-constants.h`), `pipeline_mul_mat_scale_f32` (`ggml-vulkan-types.h`, loaded in `ggml_vk_load_shaders`), and `ggml_vk_mul_mat_scale` called at the end of `ggml_vk_mul_mat` / `ggml_vk_mul_mat_id` unless folded.
  3. *(Optional decode opt)* Add `MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE*` (`0x10`/`0x20`/`0x40`) via `d_F0` in `mul_mat_vec_iface.glsl`, `mul_mat_vec_base.glsl`, `ggml_vk_mul_mat_vec_q_f16`, and `ggml_vk_mul_mat_vec_id_q_f16` (only when `ggml_is_contiguous(scale) && get_misalign_bytes(ctx, scale) == 0 && !swap_inputs`).
  4. Guard `ggml_vk_can_fuse` (`return false` if `ggml_get_src_scale(base, 0) != nullptr`), update `ggml-vulkan-debug.cpp` clone helpers to preserve weight scales, and update `ggml_backend_vk_device_supports_op`: remove `ggml_get_src_scale(op, 0)` rejection, **add** `if (ggml_get_src_scale(op, 1)) return false;`, validate `s->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst)` when `s = ggml_get_src_scale(op, 0)`.

**Recommendation: GO** — Start with steps 1–2 & 4 + new `test-backend-ops` cases, verify CPU parity, then layer step 3 (`mul_mat_vec` `d_F0` fold) for decode latency.
