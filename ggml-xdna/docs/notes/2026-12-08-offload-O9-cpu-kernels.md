# WP-O9: CPU Expert Kernels & AVX-512 Assessment (2026-12-08)

- **Branch:** `dev/v2-parallel`
- **Plan ref:** [offload_engines_plan_r1.md](file:///home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/offload_engines_plan_r1.md) (§3.2 T15, §6 WP-O9, §6 WP-O14, §9.1)
- **Target tree (read-only):** `/home/eternal_whisker/llama.cpp-qwen4` at commit `abc7f6f2`
- **CPU:** `AMD Ryzen AI 7 350 w/ Radeon 860M`

---

## 1. Host CPU AVX-512 Support (`/proc/cpuinfo`)

Command: `grep -o 'avx512[a-z_0-9]*' /proc/cpuinfo | sort -u` (and `avx512[a-z_]*`, which strips trailing `2` on `vbmi2`):

| Feature flag | Present | Notes |
|---|---|---|
| `avx512f`, `avx512cd`, `avx512bw`, `avx512dq`, `avx512vl` | Yes | Full AVX-512 foundation + 128/256-bit VL |
| `avx512_vnni` | Yes | 8-bit dot-product (`vpdpbusd`) |
| `avx512_bf16` | Yes | BF16 dot-product / convert |
| `avx512vbmi`, `avx512_vbmi2` | Yes | Byte permutes (`vpermb`) & shifts |
| `avx512ifma`, `avx512_bitalg`, `avx512_vpopcntdq`, `avx512_vp2intersect` | Yes | Integer/bit extensions |

Build config in `/home/eternal_whisker/llama.cpp-qwen4/build/CMakeCache.txt`:
- `CMAKE_BUILD_TYPE:STRING=Release`
- `GGML_NATIVE:BOOL=ON` (enables `-march=native`, exposing `__AVX512F__`, `__AVX512BW__`, `__AVX512DQ__`, `__AVX512VL__`, `__AVX512VNNI__`, `__AVX512VBMI__` at compile time even though `GGML_AVX512*:BOOL=OFF`)
- `LLAMA_BUILD_TESTS:BOOL=OFF`

---

## 2. `test-backend-ops` Microbenchmark Status

- `/home/eternal_whisker/llama.cpp-qwen4/build/bin/test-backend-ops` **does not exist** (`LLAMA_BUILD_TESTS:BOOL=OFF`).
- Existing binaries in `/home/eternal_whisker/llama.cpp-qwen4/build/bin/` are only `llama-bench`, `llama-cli`, `llama-perplexity`, and `llama-server`.
- Per WP-O9 constraints, no build was performed in `~/llama.cpp-qwen4`.

---

## 3. Code Audit: `MUL_MAT_ID` and `vec_dot` Paths in `ggml-cpu`

### 3.1 How `MUL_MAT_ID` Dispatches CPU Experts

1. `ggml_compute_forward_mul_mat_id` ([ggml-cpu.c:1693-1900](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/ggml-cpu.c#L1693-L1900)) first tries `ggml_compute_forward_mul_mat_id_tiled` ([ggml-cpu.c:1830](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/ggml-cpu.c#L1830)).
2. `ggml_compute_forward_mul_mat_id_tiled` ([tiled.cpp:1227-1245](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/tiled/tiled.cpp#L1227-L1245)) gates on `ggml_tiled_min_batch(cne1)` (`rows >= 8 || ggml_tiled_matmul_forced()`, [tiled.cpp:1202-1205](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/tiled/tiled.cpp#L1202-L1205)).
   - For **batch-1 decode (`cne1 = 1`)** and **MTP verify (`M <= 4`, `cne1 <= 4`)**, `tiled` returns `false` and **never runs**.
   - (`tiled` *does* cover `iq2_s`, `iq3_s`, `iq4_xs`, `iq3_xxs` via an `__AVX512VNNI__ && __AVX512VL__ && __AVX512DQ__` 8×16 microkernel at [tiled-kernel.cpp:83](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/tiled/tiled-kernel.cpp#L83), but only when `cne1 >= 8`, i.e., prompt processing / large batches.)
3. `MUL_MAT_ID` for decode therefore falls through to `ggml_compute_forward_mul_mat_id_one_chunk` ([ggml-cpu.c:1575-1636](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/ggml-cpu.c#L1575-L1636), [ggml-cpu.c:1874](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/ggml-cpu.c#L1874)), which calls `type_traits_cpu[type].vec_dot` ([ggml-cpu.c:1595,1629](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/ggml-cpu.c#L1595-L1629)).
4. None of `IQ2_S`, `IQ3_S`, `IQ4_XS`, or `IQ3_XXS` has an x86 repacked kernel in `arch/x86/repack.cpp`.

### 3.2 `vec_dot` Implementations for Target Types

All four types dispatch from `type_traits_cpu` in [ggml-cpu.c:358-400](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/ggml-cpu.c#L358-L400) to [arch/x86/quants.c](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/arch/x86/quants.c):

| Type | `vec_dot` symbol | Source (`file:line`) | AVX-512 path? | Active x86 SIMD branches (`file:line`) | Fallback | Repack (`repack.cpp`) | Tiled (`cne1 >= 8`) | Disassembly (`libggml-cpu.so.1.2.0`) |
|---|---|---|---|---|---|---|---|---|
| `iq2_s` | `ggml_vec_dot_iq2_s_q8_K` | `arch/x86/quants.c:3204` | **No** | `__AVX2__` (`:3217-3287`), `__AVX__` (`:3289-3379`) | `:3385` (`_generic`) | None | `tiled.cpp:625,1187` (AVX512 VNNI) | 0 `zmm`, 0 `vpdpbusd` (256-bit `ymm` AVX2) |
| `iq3_s` | `ggml_vec_dot_iq3_s_q8_K` | `arch/x86/quants.c:3513` | **No** | `__AVX2__` (`:3526-3607`), `__AVX__` (`:3609-3713`) | `:3719` (`_generic`) | None | `tiled.cpp:627,1191` (AVX512 VNNI) | 0 `zmm`, 0 `vpdpbusd` (256-bit `ymm` AVX2) |
| `iq4_xs` | `ggml_vec_dot_iq4_xs_q8_K` | `arch/x86/quants.c:4133` | **No** | `__AVX2__` (`:4146-4181`), `__AVX__` (`:4183-4229`) | `:4235` (`_generic`) | None (`amx/` only) | `tiled.cpp:622,1181` (AVX512 VNNI) | 0 `zmm`, 0 `vpdpbusd` (256-bit `ymm` AVX2) |
| `iq3_xxs` | `ggml_vec_dot_iq3_xxs_q8_K` | `arch/x86/quants.c:3389` | **No** | `__AVX2__` (`:3402-3446`), `__AVX__` (`:3448-3503`) | `:3509` (`_generic`) | None | `tiled.cpp:626,1189` (AVX512 VNNI) | 0 `zmm`, 0 `vpdpbusd` (256-bit `ymm` AVX2) |

Kernel-level details observed in `arch/x86/quants.c`:
- `iq2_s`, `iq3_xxs`, and `iq3_s` all unpack 8-byte / 4-byte grid entries via scalar LUT indexing (`iq2s_grid[...]`, `iq3xxs_grid[...]`, `iq3s_grid[...]`) loaded into 256-bit `ymm` registers via `_mm256_set_epi64x` / `_mm256_set_epi32`, apply sign-bit negation in `ymm`, and accumulate with `_mm256_maddubs_epi16` + `_mm256_madd_epi16` + `_mm256_fmadd_ps`. Notably, `iq3_s` at `:3569` comments that `_mm256_i32gather_epi32` was *slower* than `_mm256_set_epi32` on Ryzen 7950X.
- `iq4_xs` uses `mul_add_epi8` ([arch/x86/quants.c:69-73](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/arch/x86/quants.c#L69-L73)), which uses `_mm256_sign_epi8` + `_mm256_maddubs_epi16` (AVX2-only; unlike `mul_sum_us8_pairs_float` at `:105-119`, `mul_add_epi8` has no `__AVX512VNNI__` `dpbusd` branch).

### 3.3 Contrast: Where AVX-512 *Is* Used in `ggml-cpu`

- `ggml_vec_dot_f8_e4m3_f32` ([arch/x86/quants.c:1238-1248](file:///home/eternal_whisker/llama.cpp-qwen4/ggml/src/ggml-cpu/arch/x86/quants.c#L1238-L1248)): 512-bit `__AVX512F__` loop.
- `q2_0_unpack_32_avx2` (`:704-709`, `__AVX512VBMI__ && __AVX512VL__`, 256-bit `vpmultishiftqb`) and `mul_sum_us8_pairs_float` / `q2_0_dot_32_avx2` (`:106-109, 722-725`, `__AVX512VNNI__ && __AVX512VL__`, 256-bit `_mm256_dpbusd_epi32`).
- `arch/x86/repack.cpp`: `__AVX512F__` / `__AVX512VNNI__` / `__AVX512BW__ && __AVX512DQ__` kernels for repacked `Q4_0`, `Q4_K`, `IQ4_NL`, `Q8_0`, etc. (none for `iq2_s`, `iq3_s`, `iq4_xs`, `iq3_xxs`).
- `tiled/tiled-kernel.cpp:83`: `__AVX512VNNI__ && __AVX512VL__ && __AVX512DQ__` 8×16 microkernel for `rows >= 8`.

---

## 4. Verdict on WP-O14 (AVX-512 CPU Expert Kernels)

- **WP-O9 finding:** **Confirmed — zero AVX-512 `vec_dot` paths exist** for `iq2_s`, `iq3_s`, `iq4_xs`, or `iq3_xxs` in `~/llama.cpp-qwen4` (`abc7f6f2`), even though the Ryzen AI 7 350 supports `avx512f`, `avx512bw`, `avx512dq`, `avx512vl`, `avx512_vnni`, `avx512vbmi`, `avx512_vbmi2`, and `avx512_bf16`. Decode (`M=1`, and MTP `M <= 4`) always bypasses `tiled` (`cne1 < 8`) and executes AVX2 `vec_dot`.
- **Is WP-O14 worth doing now?** **DEFER until after K-C1.**
  1. **Gated by K-C1 (`cpu_share = 0`):** WP-O14 explicitly requires *"WP-O9 finds no AVX-512 path **and** K-C1 does not promote `cpu_share=0`"*. If K-C1 promotes `cpu_share = 0`, all host experts are uploaded to GTT and computed on the iGPU, leaving zero CPU `vec_dot` work in steady decode.
  2. **Small end-to-end ceiling:** CPU-expert layers at `N=10` represent only ~8% of decode time (`~0.19–0.48 ms/layer` out of `61.4 ms/token`, [offload_engines_plan_r1.md §1, §3.2 T15](file:///home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/offload_engines_plan_r1.md)). Even hitting WP-O14's `>= 1.3×` microbench bar on `iq2_s M=1` yields only **+1.3% to +2.7% `tg`** [E].
  3. **Kernel risk (`iq2s_grid` LUT):** `iq2_s` relies on scalar `iq2s_grid[...]` lookups (`1024 × uint64_t`), not pure arithmetic; naive 512-bit gather can regress on Zen (`arch/x86/quants.c:3569` precedent), so an AVX-512 `vpdpbusd` + `vpermb`/table-load kernel would need a scratch `test-backend-ops` build and `>= 1.3×` microbench proof first.
- **Recommended next step:** Do not start WP-O14 in Wave 0. Re-evaluate only if K-C1 fails to promote `cpu_share = 0` and CPU-side `N` remains `>= 10`; at that point, build `test-backend-ops` in a **scratch worktree** (not `~/llama.cpp-qwen4`) to baseline `MUL_MAT_ID -b CPU` for `iq2_s` (`M=1`) before writing an AVX-512 kernel.
