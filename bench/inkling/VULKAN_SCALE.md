# Vulkan NVFP4 per-expert scale

## Implementation

Added F32 weight-scale support to Vulkan `MUL_MAT` and `MUL_MAT_ID`. Matmul-vector decode folds contiguous, aligned scales into the existing epilogue; other supported matmul paths apply a dedicated scale kernel after the matmul. The scale kernel honors tensor offsets/strides and preserves zero output for negative expert IDs, including scalar scales. Activation `input_scale` remains unsupported and is rejected by `supports_op`.

Added CPU-parity backend cases for NVFP4 with Inkling dimensions (128 experts, top-8; gate/up K=2304, N=2304; down K=2304, N=1152) at batch sizes 1, 8, and 512, plus zero-token experts and scale-view/negative-ID coverage.

## Build and backend tests

Build command:

```sh
cmake --build build --target test-backend-ops llama-cli llama-bench -j$(nproc)
```

Result: successful.

- `build/bin/test-backend-ops -o MUL_MAT_ID -b Vulkan0`: **1264/1264 passed**; Vulkan0 OK.
- `build/bin/test-backend-ops -o MUL_MAT -b Vulkan0`: **2709/2709 passed**; Vulkan0 OK.
- `git diff --check`: passed.

The Vulkan device reported as AMD Radeon 860M Graphics (RADV KRACKAN1). Added Inkling-shaped NVFP4 MUL_MAT_ID decode, batch-8, batch-512, and zero-expert cases all reported `OK` against CPU.

## Real-model benchmark status

Not run. At check time, `/tmp/inkling-model.lock` was held by another process, and `/proc/meminfo` reported `MemAvailable: 13,881,892 kB` (about 13.2 GiB), below the required 17 GiB. The task requires both the lock and memory threshold before every model load. Consequently there are no valid before/after tok/s measurements, token-match result, or model-load logs confirming Vulkan execution for blocks 0–19 yet.

## Real-model results

Run date: 2026-11-29. Model: `~/models/Inkling-2-Mini-UD-Q4_K_M.gguf` (16.6 GB). Patched: `~/llama.cpp-vkscale` @ `556ea86` (branch `vk-nvfp4-scale`). Stock: `~/llama.cpp-inkling` @ `115deee8`. Every model run went through `flock /tmp/inkling-model.lock` and a `MemAvailable >= 17 GiB` check. The memory check passed on every run; no `SKIPPED-LOWMEM`. The only lock contention was Haiku B1's stock bench queue.

Measurement tooling: `/usr/bin/time` is not installed, so peak RSS comes from `ru_maxrss` and `VmHWM` sampled at 1 s. GTT comes from `/sys/class/drm/card1/device/mem_info_gtt_used` sampled at 1 s. The runner is `/tmp/claude-1000/-home-eternal-whisker-development-NPU-GPU-cohercer/d4ee5c3f-cb7c-4a6d-b517-e72e427c533a/scratchpad/v1_runner.py`.

### Verdict: patched build does not load the model on this machine

Patched Vulkan build with `-ngl 99` fails at model load with `ErrorDeviceLost` in every configuration tried:

| Run (patched, `llama-bench` / `llama-cli`) | Result | Log |
|---|---|---|
| `-ngl 99` (`-ncmoe` default 0) | FAIL at load, `radv/amdgpu: Not enough memory for command submission`, `ErrorDeviceLost`, ~3 s | `logs/v1_attempt1_bench_patched_ngl99.log` |
| `-ngl 99 -ncmoe 7` | FAIL at load, same error | `logs/v1_attempt1_bench_patched_ncmoe7.log` |
| `-ngl 99 -ncmoe 14` | FAIL at load, same error | `logs/v1_bench_patched_ncmoe14.log` |
| `GGML_SCHED_DEBUG=2`, `-ngl 99 -ncmoe 14 -n 1` | FAIL at load (no graph dump) | `logs/v1_sched2_patched_ncmoe14.log` |
| greedy `-ngl 99 -ncmoe 14` | FAIL at load | `logs/v1_greedy_patched_ncmoe14.log` |

Peak GTT on every patched attempt was 11.3–11.5 GB (≈12.2 GB GTT total on this box). The value was almost the same at `-ncmoe 0`, `7` and `14`. Stock GTT peak at `-ncmoe 14` was 5.8 GB, and at `-ncmoe 0` it was 6.1 GB. The patched build therefore appears to put the expert tensors in GTT even when `--n-cpu-moe` is set. This is inferred from the GTT numbers and has not been confirmed in the scheduler log, because no patched run reached graph construction.

Note: the patched `llama-cli` run's `GGML_SCHED_DEBUG=2` trace did not get far enough to show per-node placement. The placement proof for blk.0..19 `ffn_*_exps MUL_MAT_ID` → `Vulkan0` is therefore **not obtained**.

### Stock side (existing B1 bench logs, same model and flags)

Stock `-ngl 99` with the default `-ncmoe` (0) loaded and ran for B1. Stock greedy runs with `-ngl 99` (default `-ncmoe`) ended in `vk::DeviceLostError` after ~65 s, at `logs/v1_attempt1_greedy_stock.log` and `logs/v1_greedy_stock_ncmoe14.log`. That is a stock-side failure on this box, not a patched result.

| Config (stock, B1 logs) | pp512 t/s | tg128 t/s | peak RSS (MiB) | GTT peak (MiB) | Source |
|---|---:|---:|---:|---:|---|
| `-ngl 99` | 16.27 | 5.89 | 11104 | 6754 | `bench/inkling/logs/bench_a_vulkan_ngl99.log` |
| `-ngl 99 -ncmoe 0` | 41.19 | 9.92 | 11121 | 6094 | `bench_b_ncmoe0_ngl99.log` |
| `-ngl 99 -ncmoe 7` | 38.61 | 9.78 | 9912 | 6862 | `bench_b_ncmoe7_ngl99.log` |
| `-ngl 99 -ncmoe 14` | 34.02 | 8.58 | 11101 | 5787 | `bench_b_ncmoe14_ngl99.log` |
| `-ngl 99 -ncmoe 24` | 36.21 | 10.04 | 11126 | 5541 | `bench_b_ncmoe24_ngl99.log` |
| CPU only (`-ngl 0`) | 28.63 | 10.29 | 11212 | 6473 | `bench_d_cpu_ngl0.log` |

Patched: no numbers. Every patched `llama-bench` run failed at load.

Stock numbers above come from B1's `bench_*.log` files. `BASELINE.md` still holds the old audit and does not contain these values yet.

### Token match and perplexity

- Greedy match (stock vs patched, `-ncmoe 14`, 64 tokens, temp 0, seed 1): **not run**. The patched side never loaded. The stock side crashed mid-generation (device lost), so there is no complete stock transcript to compare.
- Perplexity: **not run**. `llama-perplexity` is not built in the patched tree, and the patched model cannot load.

### Open items

1. Patched build fails to load at `-ngl 99` with `-ncmoe` 0, 7 or 14 on a 12 GB GTT box. The GTT footprint does not shrink with `-ncmoe`. Needs investigation in the patched tree, not by the test agent (no source edits were made).
2. Stock greedy `-ngl 99` (default `-ncmoe`) device-lost after ~65 s in two attempts. Stock bench runs succeeded. Likely GTT pressure during decode. Unresolved.
3. Once a patched run loads, rerun placement (`GGML_SCHED_DEBUG=2`, blk.0..19) and greedy match.

## V1c fixes

Commit `d83f1d7e` on `vk-nvfp4-scale`, parent `556ea86`. No model was loaded. The model-load failure listed under "Open items" was not investigated.

### Findings

`docs/review/X8-review-V1-vulkan-scale.md` was a stub ("Review in progress") when read. Both MAJOR claims below come from the task brief. **Neither is reachable on `556ea86`.**

1. **Scale dropped by a mat-vec fusion: not reachable.** `ggml_vk_can_fuse()` already returns false when the first node of the pattern carries a weight scale. This check is load-bearing.
   - The uncommitted V1b change (skip scale folding when `num_additional_fused_ops > 0`) did not fix the case it targeted. The fused mat-vec writes `nodes[node_idx + num_additional_fused_ops]`, but the fallback `ggml_vk_mul_mat_scale()` writes `nodes[node_idx]`, the elided intermediate. For `MUL_MAT_ID + ADD_ID`, scaling afterwards would also be wrong: `(xW + b)s != xWs + b`.
   - The V1b change was discarded. `ggml_vk_mul_mat` and `ggml_vk_mul_mat_id` now assert `num_additional_fused_ops == 0 || weight scale == nullptr`, and the guard has a comment.
2. **Fallback shader expert-id mapping: correct.** `mul_mat_scale.comp` reads `ids[i1*inb0 + i2*inb1]`, with `i1` = expert slot, `i2` = token and `inb = ids->nb / 4`. This matches the `[n_expert_used, n_tokens]` layout and the CPU reference. The `ids` misalignment offset is applied. `b->ne[3]` and `ids->ne[2]` are always 1.
   - `supports_op` now accepts exactly the layouts that `ggml_mul_mat_id_ext` can build: `[1]`, `[n_as]` and `[n_out, n_as]`. This is defensive and closes no reachable gap.

Inkling-2 decode fusion: `down_exps` `MUL_MAT_ID` followed by `MUL` with the router weights (`MUL_MAT_ID_MUL`, eligible only at one token). The guard blocks it for scaled weights.

Correction to "Implementation" above: the down projection is K=1152, N=2304 (not K=2304, N=1152). The test cases use the correct shape.

### New tests

- 24 `MUL_MAT_ID` cases with a deterministic scale in [0.25, 4], permuted across experts: Inkling gate_up (K=2304, N=2304) and down (K=1152, N=2304), 128 experts top-8, `n_tokens` 1/8/512, per-expert and per-channel-per-expert scales, zero-token experts, and small cases with negative ids.
- 12 `MUL_MAT_ID_FUSION` cases: scaled `MUL_MAT_ID` followed by `ADD_ID`, `MUL`, or both.
- 2 `MUL_MAT_FUSION` cases: scaled `MUL_MAT` (per-tensor and per-channel) followed by `ADD`.

The older backend cases already used random per-element scales in [-1, 1], so scales were not uniform before.

### Fail-before / pass-after

Build directory `build-v1c`, device `Vulkan0`, run under `flock /tmp/inkling-model.lock`.

**The requested fail-before on unmodified `556ea86` does not occur.** All new tests pass there, because neither bug is reachable.

| Backend source (final tests) | `MUL_MAT_ID` | `MUL_MAT` | `MUL_MAT_ID_FUSION` | `MUL_MAT_FUSION` |
|---|---:|---:|---:|---:|
| `556ea86` unmodified | 1288/1288 | 2709/2709 | 26/26 | 1555/1555 |
| `556ea86`, `can_fuse` scale check removed (local mutation) | not run | not run | **16/26** | **1457/1555** |
| `d83f1d7e` (final) | 1288/1288 | 2709/2709 | 26/26 | 1555/1555 |

Sample mutation failures:

```
[MUL] ERR = 1.062383801 > 0.000500000   MUL_MAT_ID_FUSION(type_a=nvfp4,use_id=1,n_mats=128,n_used=8,m=2304,n=1,k=1152,scale_gran=1,add=0,mul=1): FAIL
[ADD_ID] ERR = 1.590099852 > 0.000500000   MUL_MAT_ID_FUSION(type_a=nvfp4,use_id=1,n_mats=128,n_used=8,m=2304,n=1,k=1152,scale_gran=1,add=1,mul=0): FAIL
[ADD] ERR = 0.995725489 > 0.000500000   MUL_MAT_FUSION(type_a=nvfp4,use_id=0,n_mats=1,n_used=1,m=2304,n=1,k=1152,scale_gran=1,add=1,mul=0): FAIL
```

- 10 of the 12 new `MUL_MAT_ID_FUSION` cases fail under the mutation. The other two (`n=8`, `MUL` only) cannot fuse, because `MUL_MAT_ID_MUL` needs one token.
- Both new `MUL_MAT_FUSION` cases fail. 96 older `MUL_MAT_FUSION` cases fail too, so the guard already had partial coverage.
- V1b change versus plain mutation (earlier test revision, per-tensor spread value 1.0): `MUL_MAT_ID_FUSION` 16/26 and `MUL_MAT_FUSION` 1458/1555 both with and without the V1b change.
- Final source with the guard removed: `test-backend-ops` aborts (rc 134) with `GGML_ASSERT(ctx->num_additional_fused_ops == 0 || ggml_get_src_scale(dst, 0) == nullptr) failed`.

"Not supported" counts are identical on `556ea86` and the final source (91, 627, 0, 229 log lines in table column order), so the tighter `supports_op` check removes no tested case. `git diff --check` passed.

## V1d

Run date: 2026-11-29. Worktree `~/llama.cpp-vkscale`, branch `vk-nvfp4-scale`, base `d83f1d7e`. Added NVFP4 scaled `MUL_MAT_ID` coverage at the Inkling shapes (128 experts, top-8): gate_up K=2304 and down K=1152, token counts 1/8/9/32, with non-uniform scales; added skipped negative-expert-ID cases at K=2304 and K=1152. The pre-existing uncommitted edit had the gate_up/down dimensions reversed in its comments but actual shape constructor arguments were the documented shapes; retained the valid cases and reduced redundant negative-ID cases to the requested two.

### Backend tests

Built `test-backend-ops` in existing `build-v1c`. Both requested commands ran under `flock /tmp/inkling-model.lock` and completed successfully:

| Command | Result |
|---|---|
| `test-backend-ops -o MUL_MAT_ID -b Vulkan0` | 1,306/1,306 tests passed; Vulkan0 OK; 2/2 backends passed |
| `test-backend-ops -o MUL_MAT_ID_FUSION -b Vulkan0` | 26/26 tests passed; Vulkan0 OK; 2/2 backends passed |

### ErrorDeviceLost A/B

**SKIPPED-LOWMEM.** Available memory did not reach the required 17 GiB during the 30-minute wait (readings ranged from 14.84 to 16.94 GiB; latest 16.76 GiB). Neither model run was started. There are no V1d load outcomes, failure points, expert tensor placement observations, or GTT samples/peak deltas.

**Verdict: inconclusive.** X17's A/B evidence criteria were not met because the low-memory gate prevented both runs. No causal claim about CPU-resident expert copies is made.

Test logs copied to `bench/inkling/logs/v1d/v1d-mul-mat-id.log` and `bench/inkling/logs/v1d/v1d-mul-mat-id-fusion.log` (gitignored).

## V1 A/B

Run date: 2026-11-29. Binary: `~/llama.cpp-vkscale/build-v1c/bin/llama-cli`; model: `~/models/Inkling-2-Mini-UD-Q4_K_M.gguf`; flags: `-ngl 99 -n 32 -v -st --simple-io -p "The capital of France is"` with `GGML_SCHED_DEBUG=2`, `</dev/null`, `timeout 300s`, serialized under `flock /tmp/inkling-model.lock` and `bench/inkling/harness/harness_guarded_run.sh 17`.

| Arm | Exit code | Tokens | Peak GTT | Min MemAvailable | Error |
|---|---:|---|---:|---:|---|
| A: op offload (default) | 1 | No | 11532.57 MiB (11.26 GiB) | 2.61 GiB (2734420 kB) | `ErrorDeviceLost` at model load |
| B: `--no-op-offload` | 1 | No | 11532.57 MiB (11.26 GiB) | 2.63 GiB (2755600 kB) | `ErrorDeviceLost` at model load |

Both arms failed identically during `llama_model_load` (`radv/amdgpu: Not enough memory for command submission.` -> `ggml_vulkan: device lost on Vulkan0` -> `llama_model_load: error loading model: vk::Queue::submit: ErrorDeviceLost`, lines 93584–93586 in both logs) with `Vulkan0 model buffer size = 15360.32 MiB` and `Vulkan_Host model buffer size = 469.31 MiB` (lines 93580–93581). In both arms, `GGML_SCHED_DEBUG=2` during startup graph checks placed all 1,344 `MUL_MAT_ID` expert ops (`blk.0`–`blk.47` `ffn_moe_gate_up` and `ffn_moe_down`, lines 1469–92496) on `Vulkan0` (`[Vulka         ]`), 0 on CPU. `dmesg` returned `Operation not permitted`; `journalctl -k` recorded repeated `amdgpu 0000:04:00.0: [drm] *ERROR* amdgpu_vm_validate() failed.` and `Not enough memory for command submission!` with no GPU reset or wedge. Logs and 1 s CSVs are under `bench/inkling/logs/v1ab/`.
