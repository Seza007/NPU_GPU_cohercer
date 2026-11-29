# P3: ggml backend API v3 port safety

Trees: v2 = `~/llama.cpp` (`ece963f4`), v3 = `~/llama.cpp-inkling` (`115deee8`).
Line numbers refer to the uncommitted working tree.
All test names are functions in `tests/test_api_v3_hardening.cpp` (CTest `test_api_v3_hardening`), numbered as the test prints them.

| Short name | Function |
|---|---|
| T1 | `test_zero_size_buffers` |
| T2 | `test_multi_buffer_and_set_tensor_n` (body is v3 only apart from the max-size check) |
| T3 | `test_exec_engine_claim_checks` |
| T4 | `test_device_supports_op_rejections` / `check_supports_op_mode` |
| T5 | `test_mul_mat_shape_gate` |
| T6 | `test_unbundled_shape_graph_fallback` |

(These T-numbers are test numbers, not the T1/T2 NPU dispatch paths.)

## Where shape rejection lives

Shape rejection is in the engine gate `XdnaExecEngine::supports_mul_mat_shape`, which controls NPU routing.
It is **not** in `ggml_backend_xdna_device_supports_op`.
`docs/v2_parallel_cohercer_plan.md` §0.2 records why: device `supports_op` keeps claiming unbundled shapes so they run on the in-process HAX CPU backend.
Rejecting them there would let op offload move those prefill matmuls to Vulkan, which copies the weights on every evaluation and grows GTT.
`supports_op` still returns true in ACCEL mode for an eligible dtype whose shape has no NPU kernel (asserted in test 6).

## Guards: device level (`src/ggml-xdna.cpp`)

A rejection here means XDNA does not claim the op; the scheduler picks another backend.

| Guard | Line | Test |
|---|---|---|
| API version 2 or 3 only | `ggml-xdna.cpp:43` | build, T4 (`reg api_version`) |
| v3 `caps.fast_async_host_input = false` | `ggml-xdna.cpp:878` | T4 |
| MUL_MAT `src[2..]`, MUL_MAT_ID `src[3..]` (scale, input_scale, extra) | `ggml-xdna.cpp:1021` | T4 |
| `GGML_PREC_F32` (MUL_MAT, MUL_MAT_ID, v3 src1, FLASH_ATTN_EXT) | `ggml-xdna.cpp:1041` | T4 |
| NVFP4 anywhere; Q8_0 or scaled types in MUL_MAT / MUL_MAT_ID | `ggml-xdna.cpp:1064` | T4 |
| The three checks above applied in both modes | `ggml-xdna.cpp:1120` | T4 |
| ACCEL FLASH_ATTN_EXT probes `supports_flash_attn_shape` | `ggml-xdna.cpp:1147` | T4 (positive control) |
| NPU-eligible weight dtype, ACCEL and IGPU | `ggml-xdna.cpp:1009`, `:1176`, `:1226` | T4 |

## Guards: engine level (`src/xdna-exec.cpp`)

A rejection here means the node runs on the HAX CPU backend.

| Guard | Line | Test |
|---|---|---|
| Weight dtype (Q8_0, NVFP4, v3 scaled types) | `xdna-exec.cpp:1203`, `:1268`, `:1316` | T3, T5 |
| Extra srcs and F32 precision; FA `src[4..]` covers sinks, v3 `kv_rows`, indexed bias | `xdna-exec.cpp:1215`, `:1309`, `:1417` | T3 |
| K: quantized K types need K % 256; others K % 64; Q6_K odd K/256 above 4096 rejected | `xdna-exec.cpp:1344-1361` | T5 (BF16 K=1100) |
| MUL_MAT_ID needs `GGML_XDNA_ALLOW_T2=1` and K ≤ 4096 | `xdna-exec.cpp:1371-1377` | T5 |
| T1 dtype required without T2 (Q4_0 has none) | `xdna-exec.cpp:1382-1385` | T5 |
| T1 N % 256 (Q6_K % 128) and K % 256, unless that exact bundle is installed | `xdna-exec.cpp:1386-1401` | T5 |
| T1 execute path re-checks scale, precision, dtype | `xdna-exec.cpp:1486` | not directly tested |
| T2 / fallback execute path re-checks the same | `xdna-exec.cpp:1791` | not directly tested |
| MUL_MAT_ID execute path re-checks the same | `xdna-exec.cpp:2770` | not directly tested |
| Shape-only rejections still counted in stats | `ggml-xdna.cpp:708-727` | T6 (MUL_MAT only) |

The non-default geometry exception exists because `build_model_profile.py --cols 4` halves the N macro tile, and `kernels/iron/xgemm_bf16.py` accepts K % 64.
M never disqualifies a shape; it is padded to an M tile.

One behaviour change: a node with no kernel path is now rejected before execution, so `GGML_XDNA_INJECT_FAULT` no longer triggers on it.

## Inkling dimensions (default config, no matching bundle)

| Shape | Result |
|---|---|
| N=384, Q4_K | reject (accept with an installed `--cols 4` bundle, or with T2) |
| N=384, Q6_K | accept by geometry (multiple of 128); without a bundle it falls back to CPU at dispatch |
| N=201024, Q4_K / Q5_K / Q6_K / BF16 | reject |
| K=1152, BF16 / F16 | reject (accept with an installed bundle, or with T2) |
| K=1152, Q4_0 | reject (accept with T2) |
| K=1152, Q4_K / Q5_K / Q6_K | cannot exist: ggml requires K % 256 for these types |
| Real Inkling tensors at these sizes (Q8_0, NVFP4) | reject by dtype |

T2 accept results are gate results only.
No T2 kernel was built or run for these shapes, and N=201024 under T2 is unverified.

## Guards: buffers (`src/xdna-buffer.cpp`)

| Guard | Line | Test |
|---|---|---|
| Zero-size allocation: no mapping, no accounting, null base | `xdna-buffer.cpp:22`, `:249` | T1 |
| Free skips accounting and unmap when nothing was mapped | `xdna-buffer.cpp:56`, `:65` | T1 |
| Zero-size buffers never become dirty | `xdna-buffer.cpp:107`, `:126`, `:163`, `:178` | T1 |
| v3 `set/get/cpy_tensor_n = nullptr` | `xdna-buffer.cpp:199-201` | T2 |
| v3 `get_alloc_size_n = nullptr` | `xdna-buffer.cpp:464` | T2 (>2 GiB planning) |
| v3 `alloc_buffer_n = nullptr` | `xdna-buffer.cpp:458` | not directly tested |

## `set_tensor_n = nullptr` verdict

**Confirmed: no data loss**, read from `~/llama.cpp-inkling/ggml/src/ggml-backend.cpp` and exercised in T2.

- `ggml_backend_tensor_set_n` (line 606) calls the buffer hook only when it is non-null and all tensors share one buffer type.
- Mixed buffer types are grouped by type and recursed.
- One tensor with uniform stride goes to `ggml_backend_tensor_set_2d` (line 562). With `set_tensor_2d = NULL` it calls `ggml_backend_tensor_set` once per copy.
- Every other case calls `ggml_backend_tensor_set` once per tensor.
- Each call reaches `xdna_buffer_set_tensor`, which copies the bytes and marks that tensor's buffer dirty.
- `get_tensor_n` follows the same pattern.
- `ggml_backend_tensor_copy_n` with `cpy_tensor_n = NULL` copies tensor by tensor, and `cpy_tensor` marks each destination dirty.

v2 headers have no batched API.

## FLASH_ATTN_EXT precision

Both trees store it in `op_params[3]` and read it with `ggml_flash_attn_ext_get_prec`.
The guards were already correct. The v3 test wrote index 0, which is the scale.
The v3 test now uses `ggml_prec_set_acc`; v2 uses `ggml_flash_attn_ext_set_prec`.

## Results

Clean builds with `-Wall -Wextra`: 0 warnings for v2 and 0 for v3.

| | v2 | v3 |
|---|---|---|
| `test_api_v3_hardening` | 155 checks, 0 failures | 187 checks, 0 failures |
| CTest | 6/6 | 6/6 |

`test_hax_routing` failed one check, `R-3 free > 0 with the default reserve`, while another process held the Inkling model (MemAvailable about 1.7 GB, below the 3 GiB default reserve).
It passed on both versions with about 19 GB available.
The check depends on free RAM.

## Open items (not changed)

- The non-default geometry check calls `t1_scan_bundles` uncached (`xdna-exec.cpp:1395`), on every graph evaluation for a matching node (N a multiple of the half macro tile but not the full one, or BF16 / F16 with K not a multiple of 256). It touches the filesystem. Fix if it shows up: cache it like `t1_index`.
- The device dtype guard rejects Q8_0 and NVFP4 in ACCEL and IGPU mode, so HAX no longer claims them. This is the same routing tension as §0.2: another offload backend may take those ops. Needs a decision and a live check.
- With repack enabled (opt-in), IGPU mode claims an `XDNA_Excl` weight without a shape check. Excl buffers hold native bytes (no repack transform exists in `src/`), so a CPU fallback reads valid data.
- `build_model_profile.py` rejects K % 256 for BF16 / F16, which is stricter than the generator.
