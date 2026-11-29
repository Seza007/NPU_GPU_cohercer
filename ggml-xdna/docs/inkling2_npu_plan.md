# Inkling 2 Mini on cohercer: NPU + iGPU plan

Status: draft v1 (2026-11-29). The review by Neon is pending. Owner: orchestrator (Claude Opus 5.5).

## Goal

Run `Inkling-2-Mini-UD-Q4_K_M.gguf` through `./cohercer serve`, with these properties:

- The weights and decode stay on the Radeon 860M (Vulkan0).
- The XDNA2 NPU (`GGML_XDNA_MODE=accel`) runs prefill matmuls where it beats or matches Vulkan.
- The server log shows `npu_t1_dispatches > 0` and `hw_faults = 0`, and the output matches XDNA off.
- OpenCode (`cohercer/inkling-2-mini`) completes a real tool-using task.

## Facts this plan is built on (measured 2026-11-29)

- llama.cpp: worktree `~/llama.cpp-inkling` at `115deee8`, `GGML_BACKEND_API_VERSION 3`. The old `~/llama.cpp` (`ece963f`, API v2) stays the Qwen3.8-27B stack.
- ggml-xdna builds against both API versions (`ggml-xdna/build` for v2, `ggml-xdna/build-v3` for v3). CTest passes 5/5 on both. The Python suite passes 193/193.
- Inkling GGUF header (`general.architecture = inkling2_loop`):
  - 24 blocks. Blocks 6..17 are looped 3 times (`loop.start 6`, `loop.end 18`, `loop.count 3`).
  - `n_embd 2304`, 24 Q heads and 8 KV heads, `head_dim 128`.
  - Sliding window 1024, with every 6th layer global.
  - 128 experts, 8 used per token, `expert_ff 1152`, fused `gate_up` (2×1152 = 2304).
  - Vocab 201024.
- Tensor dtypes and the matmul shapes that matter (ggml order: K, N[, experts]):

  | Tensor | Count | dtype | Shape | Op |
  |---|---|---|---|---|
  | attn_q, attn_gate | 24 + 24 | Q8_0 | 2304 × 3072 | MUL_MAT |
  | attn_k, attn_v | 24 + 24 | Q8_0 | 2304 × 1024 | MUL_MAT |
  | attn_output | 24 | Q8_0 | 3072 × 2304 | MUL_MAT |
  | attn_rel | 24 | Q8_0 | 2304 × 384 | MUL_MAT |
  | ffn_gate_up_exps | 20 | **NVFP4** | 2304 × 2304 × 128 | MUL_MAT_ID |
  | ffn_gate_up_exps | 4 | Q5_K | 2304 × 2304 × 128 | MUL_MAT_ID |
  | ffn_down_exps | 20 | **NVFP4** | 1152 × 2304 × 128 | MUL_MAT_ID |
  | ffn_down_exps | 4 | Q8_0 | 1152 × 2304 × 128 | MUL_MAT_ID |
  | output (lm head) | 1 | Q8_0 | 2304 × 201024 | MUL_MAT |

  Bytes by dtype: NVFP4 10.68 GiB, Q8_0 2.90 GiB, Q5_K 1.74 GiB, F32 0.14 GiB.
- `block_nvfp4` (ggml-common.h): `QK_NVFP4 64`. Each block holds 4 UE4M3 sub-block scales (one per 16 values) and 32 bytes of packed E2M1. Each expert tensor also has a per-expert F32 `.scale` tensor of shape (128).
- The NPU T1 dtypes today are `q4k q5k q6k bf16 f16`. **Q8_0 and NVFP4 have no T1 GEMM.** `deq_q80_q40.cc` exists only as a dequant object. So the reason for 0 NPU dispatches on Inkling today is dtype coverage, not shapes alone.
- Current kernel throughput is 0.04–0.1 TFLOPS (see the memory note on AIE2P facts). That is well below what the iGPU can do, so routing a matmul to the NPU can make prefill *slower*. A speed gate is mandatory (W8).
- Baseline Inkling numbers, Vulkan with the XDNA backend loaded but 0 dispatches, `--n-cpu-moe 7`:
  - Decode 5.45–5.87 t/s.
  - Prefill 36.7 t/s at 8.4K tokens.
  - GTT 6.9 GiB, about 1.3 GiB RAM available.
  - Changing `--n-cpu-moe` from 14 to 7 did not change GTT. This is unexplained.
- Silicon pitfalls (unaligned loads, RNE rounding, IRON cache staleness, 16 KB program memory, 2 S2MM channels): see the memory note on AIE2P facts. **Every kernel must pass `--hw-test` on the real NPU. Host-shim tests alone do not count.**

## Work items

Each item lists its owner files. Agents edit only their owner files, which avoids conflicts in the shared checkout. **The NPU is a single shared device.** Every `--hw-test`, `xrt-smi` or live-server run must hold `flock /tmp/ggml-xdna-npu.lock`.

### W0: Baseline and memory diagnosis (owner: `bench/inkling/`, new)
1. Record a Vulkan-only baseline (`GGML_XDNA_MODE=off`) and a no-XDNA-library baseline, both with `llama-bench -p 512,2048,8192 -n 128`.
2. Find out why `--n-cpu-moe` does not move GTT. Check `llama-server -v` buffer lines, `amdgpu_top` and `/proc/<pid>/smaps`. Then pick the `--n-cpu-moe` value with the best decode within RAM limits.
3. Output: `bench/inkling/BASELINE.md` with commands and numbers.

### W1: Q8_0 T1 GEMM (owner: `kernels/aie2p/deq_q80*.cc`, `kernels/iron/xgemm_q80.py`, its section in `compile_kernels.sh`)
1. Write an IRON design for Q8_0 × BF16 activations, reusing the `xgemm_q4k_q6k.py` structure. A Q8_0 block is 32 values with an fp16 scale.
2. Shapes: N ∈ {3072, 1024, 2304, 384, 201024 tiled}, K ∈ {2304, 3072}, M tiles from `ALLOWED_M_TILES`.
3. Output must match the ggml CPU reference to within the existing T1 tolerance, and it must pass silicon `--hw-test`.

### W2: NVFP4 T1 GEMM (owner: `kernels/aie2p/deq_nvfp4.cc`, `kernels/iron/xgemm_nvfp4.py`)
1. Dequant on the tile: E2M1 to BF16 through a 16-entry LUT, multiplied by the UE4M3 sub-scale. Apply the per-expert F32 `.scale` either in the kernel epilogue or by leaving it to the existing ggml op, whichever matches `inkling2.cpp`. Read `build_moe_ffn` to check where `.scale` is applied.
2. Shapes: gate_up K=2304, N=2304. Down K=1152, N=2304.
3. Silicon `--hw-test` must pass. An unaligned UE4M3 scale read is a known hazard; use 16 B-aligned loads.

### W3: Expert routing for Inkling (owner: `src/xdna-stage.cpp` MUL_MAT_ID section, `src/xdna-exec.cpp` dispatch for new dtypes)
1. Wire q80 and nvfp4 into `SUPPORTED_T1_DTYPES` and the dispatch tables, and extend `MUL_MAT_ID` grouping to 128 experts with top-8.
2. Prefill only: route only when per-expert M ≥ the configured threshold. With 8 of 128 experts, per-expert M is about tokens × 8 / 128, so it is small. Measure it.
3. Never route NVFP4 to the NPU without a bundle. Fall back to Vulkan cleanly (`cpu_fallbacks_no_bundle` counts it).

### W4: Real `inkling2-mini` profile (owner: `scripts/build_model_profile.py`, `src/xdna-config.h` profile table)
1. Replace the placeholder `INKLING2_MINI_SHAPES` with shapes taken from the GGUF header (`--gguf`).
2. Build bundles into `~/.cache/ggml-xdna/profiles/inkling2-mini/` and write a manifest.

### W5: cohercer integration (owner: `scripts/cohercer.py`, `ggml-xdna/CMakeLists.txt`, `.gitignore`)
1. Add an `inkling` preset with:
   - `--n-cpu-moe` from W0.
   - mmproj auto-detection.
   - `LLAMA_CPP_DIR` set to `~/llama.cpp-inkling`, with the build-v3 library.
   - The profile `inkling2-mini`.
   - Default `max_tokens` headroom for thinking.
2. Make the preflight GTT estimate account for `--n-cpu-moe` (expert bytes on the CPU). Today it reports 17.9 GiB, against 6.9 GiB actually used.
3. CMake: accept a list of locked commits (`ece963f` for v2, `115deee8` for v3) instead of a single lock.
4. Add `ggml-xdna/build-v3/` to `.gitignore`.
5. `./cohercer harness opencode` gains the `inkling-2-mini` model.

### W6: Tests (writers: DeepSeek V4.1 Flash, high, file-only; runner: Hydrogen)
1. Host numerics: q80 and nvfp4 dequant and GEMM against the ggml CPU reference at every Inkling shape, including NVFP4 edge codes (±0, max E2M1, UE4M3 subnormal).
2. MUL_MAT_ID: 128 experts with top-8 routing, empty experts, and one expert taking every token.
3. Python: inkling preset, the n-cpu-moe-aware preflight, the profile shape parser on the real header (fixture: a header-only GGUF slice).
4. Silicon: `compile_kernels.sh --dtype q8_0|nvfp4 --hw-test`, serialized by flock.
5. End to end: greedy decode of 64 tokens on 3 prompts with `GGML_XDNA_MODE=accel` and with `off`. At least 63 of 64 tokens must match on each prompt. Also compare `llama-perplexity` over a 2K-token text: the change must be ≤ 0.5%.

### W7: Live run (owner: orchestrator)
1. Run `cohercer serve --preset inkling --daemon`, then `opencode run -m cohercer/inkling-2-mini` with a small real task (read a file, edit, run a test).
2. Record tok/s, `npu_t1_dispatches`, `hw_faults`, temperatures and GTT/RAM.

### W8: Speed gate (owner: orchestrator)
1. Measure prefill at 2K and 8K for three setups: XDNA off, XDNA accel on all supported ops, and XDNA accel on the best subset.
2. Keep NPU routing only for ops where NPU+Vulkan is at least as fast as Vulkan alone at equal or lower package power. Otherwise ship the preset with the NPU off for that op, and record the reason.

## Order and agents

1. W0, W1, W2 and W4 run in parallel, on Hydrogen xhigh (Antigravity primary). W6 test writers (DeepSeek high) start at the same time from this spec.
2. W3 starts after W1 or W2 lands a silicon-passing kernel.
3. W5 runs in parallel with everything else.
4. W7 and W8 come last.
5. Escalation: after two failed attempts on a numerics or silicon problem, hand it to Sonnet 5.5 with the failing tensor dumps.
6. Notes: GPT-6 Luna xhigh mirrors progress into the project's Obsidian notes. Notes only; it does not touch code.

## Exit criteria

- Inkling serves through cohercer, and OpenCode completes the task.
- `npu_t1_dispatches > 0` and `hw_faults = 0` when the NPU is used, or a documented speed-gate result that leaves it off.
- Greedy match and perplexity are within the W6 limits.
- All suites are green:
  - CTest on v2 and v3.
  - Python tests under `ulimit -v 4000000`.
  - Silicon hw-tests.
- The Qwen3.8-27B (v2) stack still works unchanged.

## Later (not part of this build): raw tok/s todo

To revisit once Inkling works end to end:
- Decode speed: speculative decoding with the shipped `dspark-Inkling-2-Mini-Q8_0.gguf` draft (DFlash2 is in upstream), and MTP if it ships.
- Expert placement: tune `--n-cpu-moe` and `-ot` per layer, pin hot experts in GTT, test expert caching with `moe-cache`.
- Vulkan: check that FA, the fused Inkling ops and the NVFP4 pass-through path are active on RDNA3.5; tune `-ub` and `-b`.
- Reuse: prompt and slot caching for OpenCode's ~12K-token system prompt (`--slot-save-path`, cache reuse).
- KV cache: q8_0 vs q4_0 KV, and SWA KV trimming.
- Power and thermals: test a 25 W cap against decode tok/s.
- Comparison: what other engines do (ik_llama.cpp, FastFlowLM, vLLM-style batching).
