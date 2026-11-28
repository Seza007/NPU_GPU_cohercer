# ggml-xdna v2: Cohercer Parallel Engine (Architecture Plan)

Status: design. Target: the next build after the T1 Profile Engine (v1.1).
Hardware: AMD Krackan 1 APU, with an XDNA2 / AIE2P NPU, a Radeon 860M iGPU (RDNA 3.5) and Zen 5 CPU cores.
All three share 22.75 GiB of LPDDR5X UMA.
Constraint: `~/llama.cpp` stays unmodified. Every v2 mechanism must live in `ggml-xdna` and use only public ggml / ggml-backend APIs.

Provenance labels used below:

- **[M]**: measured on this machine. The note or command that produced it is cited.
- **[H]**: read from GGUF headers (tensor shapes and types) or from llama.cpp source. Exact.
- **[E]**: estimate. The formula is given so it can be replaced by a measurement.

---

## 0. Where v1.1 stands

These are the v1.1 changes in this build: `src/xdna-exec.cpp`, `src/ggml-xdna.cpp` and `src/xdna-config.h`.

| Area | v1.0 (Slot 1) | v1.1 |
|---|---|---|
| T1 hw_context LRU | `XDNA_T1_MAX_HW_CTX = 6` | `14`. Every T1-eligible (dtype, N, K) of Qwen3.5-9B (8 bundled + N=32) and Qwen3.8-27B (11 bundled + N=48) stays resident, so steady state has no ~180 ms xclbin re-registration. Each (shape, m_tile, `_fm` variant) is its own xclbin and hw_context, so this holds only with one m_tile per shape. A fixed ubatch (llama-bench `-ub 512`) gives that. A short tail ubatch or varying M selects a second tile and brings LRU pressure back, so **benchmark profiles should build one m_tile per shape**. |
| Instruction stream | `memcpy` + `sync` of `bo_inst` on every dispatch | Done only when `XdnaStageRing::last_t1_insts_path` differs. The tag is cleared by `ring.reset()`, by a `bo_inst` reallocation, by every T2/FA/batch writer of `ptr_inst`, and by `t1_evict_all()`. It is set only after a successful sync. |
| `xrt::run` | Built and destroyed for every M-slice | One run per `(b0, b1)` weight view, restarted with `start()`/`wait2()` across M-slices, the same pattern as `kernels/iron/xrt_harness.py`. No run outlives a `try_execute_t1` call, so eviction and teardown can never meet a stale run. |
| Kernel lookup | `xclbin.get_kernels()`, which allocates a vector and name strings, on every dispatch | Resident hit returns the cached `xrt::kernel` with no XRT calls. The name is cached in `LoadedXclbin::t1_kname`. |
| Per-call heap work | Key string concatenation, `std::to_string` ×2, a `T1Bundle` vector copy, `std::stable_sort` with its temporary buffer | Reused key buffer, a reused `const T1Bundle *` ranking vector, and an in-place stable insertion sort. |
| C read-back | `bo_c.sync(FROM_DEVICE, ec)`, which covers every padded row | `m_real * N * 4` bytes. A keeps the full `ea` sync because its zero-filled padding rows must reach the device. |
| Profiles | `qwen38-27b`, `qwen25-1.5b`, `inkling2-mini` | Adds `qwen35-9b`. Named profiles default to `fast_math=1`. |

The hot-path gains are **unmeasured** in this build, because silicon benchmarks were out of scope.
The v1.0 smoke baseline was 16–26 GFLOPS kernel rate on 256³-class shapes [M, Slot 1].
Re-measure with `GGML_XDNA_STATS_OUT` before quoting any improvement.

### 0.1 Unique T1 shapes per model [H]

These shapes come from GGUF tensor headers, filtered to `blk.*` 2-D weights. The F32 `ssm_conv1d` (a conv, never a T1 `MUL_MAT`) is excluded.

| Model | Unique (dtype, N, K) | Unbundled (N not multiple of 256) |
|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_K_M | 6 | none |
| Huihui-Qwen3.5-9B-abliterated Q4_K_M | 9: 8 bundled (Q4_K, Q5_K, Q6_K) + 1 unbundled | `ssm_alpha`/`ssm_beta`: Q4_K N=32, K=4096, ×24 each |
| Huihui-Qwen3.8-27B-abliterated Q4_K | 12: 11 bundled (Q4_K, Q6_K, incl. `nextn.eh_proj`) + 1 unbundled | `ssm_alpha`/`ssm_beta`: Q4_K N=48, K=5120, ×48 each |

> **Contract note for the profile builder:** the real Qwen3.5-9B GGUF uses **Q5_K** for `attn_qkv` (N=8192, K=4096, ×24).
> It has full-attention `attn_q` at N=8192 (×8) and no N=2048 projection.
> The built-in `QWEN35_9B_SHAPES` in `scripts/build_model_profile.py` does not match this.
> Build the `qwen35-9b` bundle set with `--gguf <path>`.

### 0.2 Unbundled-shape routing in ACCEL mode (decision)

**Decision:** keep claiming them. `ggml_backend_xdna_device_supports_op` still returns `true` for the NPU-eligible `MUL_MAT` whose weights sit in `XDNA_Host`.
At dispatch, `try_execute_t1` misses the cached `t1_index` entry in O(1).
The op then runs on the in-process HAX CPU backend straight from the host weights.
That path reports `OK_CPU_FALLBACK` and `no_bundle` in stats. It is never an R-9 fault.

This is why rejecting would be worse. Each step was traced in the llama.cpp source [H]:

1. `ggml_backend_sched_backend_from_buffer()` picks the highest-priority backend whose `supports_buft(XDNA_Host)` **and** `supports_op` are both true.
   - Vulkan's `supports_buft` accepts only Vulkan bufts, so Vulkan is skipped.
   - If XDNA rejects, the pick is the CPU backend. `is_host` is true for it, and it is the last backend.
2. CPU is `n_backends - 1` and the weight buffer is host memory. With `sched->op_offload` (llama-bench default `-nopo 0`, i.e. on), every higher-priority backend is then asked `supports_op && offload_op`.
3. `ggml_backend_vk_device_supports_op` does not inspect the source buffers.
   `ggml_backend_vk_device_offload_op` returns `batch >= op_offload_min_batch_size`, which is 32 unless `GGML_OP_OFFLOAD_MIN_BATCH` overrides it.
   So every prefill `MUL_MAT` of a host layer would move to **Vulkan0**.
   Its weight would be copied into Vulkan compute buffers on each graph evaluation. That grows GTT and adds a per-eval memcpy across UMA.

Rejecting would also break the Mode 2a premise behind the G-DEV/G-E2E memory gates: host layers stay off the iGPU and out of GTT.
The CPU fallback for the N=32/48 projections is cheap. Together they are under 0.3% of a layer's FLOPs [H: 2 × 4096·32 against the FFN's 3 × 4096·12288 alone].
A dedicated narrow-N T1 bundle (`n_core` 8, N padded to 64) is the right future fix. Changing routing is not.

---

## 1. Problem statement

v1 is **serial**. `ggml_backend_sched` runs one split at a time.

- **Mode 2a** (`GGML_XDNA_MODE=accel`, partial `-ngl`):
  - Vulkan0 runs layers `0..ngl-1`.
  - Then XDNA0 runs the prefill GEMMs of layers `ngl..L-1`. The HAX CPU backend runs their norms, RoPE, attention glue, DeltaNet scans and decode.
  - While XDNA0 runs, the iGPU is idle. While Vulkan0 runs, the NPU is idle.
  - The CPU is busy only for HAX glue and fallbacks.
- **Mode 2b** (zero-copy host import): Vulkan0 can read `XDNA_Host` weights in place through `VK_EXT_external_memory_host`. This removes copies but not serialization.
- llama.cpp's own pipeline parallelism (`cparams.pipeline_parallel`) needs `n_gpu_layers > n_layer_all` (full offload), `async` + `events` on every non-CPU device, and no tensor overrides [H: `src/llama-context.cpp`]. A partial-offload hybrid never qualifies, and XDNA reports neither `async` nor `events`.

Compute available at prefill, [M] at M=512, N=K=4096, from `obsidian-vault/05 - Benchmarks & Test Results.md`:

| Engine | Q4_K rate |
|---|---|
| XDNA0 NPU, BFP16 fast-math | 3.41–3.49 TFLOPS-eq (≈3.50 target) |
| Vulkan0 Radeon 860M | 3.36 TFLOPS-eq |
| CPU (Zen 5, AVX-512 BF16) | ≈0.7 TFLOPS-eq [E: llama.cpp CPU Q4_K GEMM at pp512] |

Serial use caps prefill at the faster single engine. With perfect overlap, the GEMM-bound portion could approach 2× [E].
Decode at M=1 is bandwidth-bound, so a different lever applies there (Section 2.3).

---

## 2. v2 design: three forms of parallelism

All three forms live inside the XDNA backend.
The XDNA backend already owns a private CPU backend (`hax_cpu_backend`) for recompute.
v2 adds a **private Vulkan backend instance** obtained through the registry, which keeps llama.cpp unmodified:

```
ggml_backend_dev_t vk = ggml_backend_dev_by_name("Vulkan0");
ggml_backend_t     vk_be = ggml_backend_dev_init(vk, nullptr);         // XDNA-owned instance
ggml_backend_buffer_t w = ggml_backend_dev_buffer_from_host_ptr(        // Mode 2b import
        vk, xdna_host_base, xdna_host_size, max_tensor);                // VK_EXT_external_memory_host
```

Vulkan exposes `buffer_from_host_ptr` in its device interface, even though `props.caps.buffer_from_host_ptr` reads `false` [H: `ggml-vulkan.cpp`].
The base and size must honour `minImportedHostPointerAlignment`. `XDNA_Host` already uses a page-aligned allocation.
The import is done **once per weight buffer** at load and cached. It is never done per op.

### 2.1 Intra-layer tensor-split prefill

FFN `gate_proj` and `up_proj` read the same normed activation `x` and are independent until `SiLU(gate) ⊙ up`.

```
            RMSNorm(x)  ──(CPU, HAX)──►  x_bf16  (XDNA_Host staging, 64-B aligned)
                 │                           │
   ┌─────────────┴───────────┐   ┌───────────┴─────────────┐
   │ XDNA0: gate = x·Wg (T1) │   │ Vulkan0: up = x·Wu      │   (Wu imported via 2b)
   └─────────────┬───────────┘   └───────────┬─────────────┘
                 └──────── barrier B1 ───────┘
                   CPU/HAX: h = SiLU(gate) ⊙ up
                   XDNA0 or Vulkan0: down = h·Wd   (whichever is idle; alternate per layer)
```

Execution path: in `graph_compute`, the XDNA backend pattern-matches the `MUL_MAT(gate)` / `MUL_MAT(up)` pair that shares `src1`. These pairs are already in the XDNA split under Mode 2a.

1. Submit `up` as a one-node `ggml_cgraph` to `vk_be` with `ggml_backend_graph_compute_async`. Vulkan reports `async` + `events`.
2. Run `gate` on T1 synchronously on the calling thread.
3. Wait on a `ggml_backend_event_record` / `ggml_backend_event_synchronize` pair on `vk_be`. This is barrier B1.

The output tensors live in an XDNA-owned host scratch that is also imported into Vulkan, so neither side copies.

Q/K/V projections split the same way: `attn_q`/`attn_gate` go to the NPU and `attn_k`+`attn_v` to the iGPU. On qwen35 the fused `attn_qkv` stays on one engine.

Split ratio: static per shape, from the `GGML_XDNA_STATS_OUT` per-shape `kernel_ns` (NPU) against a one-time Vulkan probe.
Rebalancing between `gate`/`up` and `down` is per layer, not per op.

Correctness invariants:

- Each output tensor is written by exactly one engine.
- B1 precedes any consumer.
- The R-9 fault path for the NPU half recomputes only `gate` on CPU, then joins B1 normally.
- A Vulkan error fails the whole node to HAX CPU.

Expected gain [E]: FFN is about 70–75% of the dense-layer GEMM FLOPs [H]. With 2 of 3 FFN GEMMs overlapped, the FFN time is about 0.67× of serial, and per-layer prefill is about 0.75×.

### 2.2 Micro-batch pipeline parallelism (pp ≥ 1024)

For long prompts, split the ubatch into micro-batches `MB_0..MB_{n-1}` of 256–512 tokens:

```
time ─►   t0        t1        t2        t3
Vulkan0:  MB0[0..g) MB1[0..g) MB2[0..g) MB3[0..g)        g = ngl
XDNA0+CPU:          MB0[g..L) MB1[g..L) MB2[g..L) ...
```

- Stage A (Vulkan0, layers `0..g-1`) on `MB_{k+1}` overlaps stage B (XDNA0 GEMMs + HAX CPU, layers `g..L-1`) on `MB_k`.
- Causal order: every layer processes micro-batches in increasing order. This keeps attention KV positions monotonic per layer.
- The KV cache of layer ℓ is written only by the stage that owns ℓ.
- Gated-DeltaNet recurrent state (Qwen3.5/3.8 `ssm_*`) is a strict sequential carry. `MB_{k+1}` at layer ℓ needs the ℓ-state after `MB_k`. Ownership by stage keeps the dependency inside one in-order engine, so no cross-engine state hand-off is needed.
- Hand-off: the stage-boundary activation `[n_embd, MB]` F32 lives in a double-buffered `XDNA_Host` region imported into Vulkan (2b). Vulkan writes it, then signals a ggml event. The XDNA thread waits on it.
- Without llama.cpp changes this runs inside one `llama_decode`: the XDNA backend sees the whole tail split. A front-end helper (`ggml-xdna` tool, not llama.cpp) issues `n_ubatch = MB` and keeps two ubatches in flight.
  - The fallback form needs no front-end. Only intra-split overlap from Section 2.1 applies, plus the CPU taking DeltaNet scans while the NPU runs the next GEMM.
- Bubble: `(stages − 1) / (n_mb + stages − 1)`. For pp=2048 and MB=256, `n_mb=8` and the bubble is about 11% [E].
- Balance `g` so `T_A(g) ≈ T_B(L − g)`. Use per-layer timings from the stats JSON.

### 2.3 Speculative decode and Mode 2b zero-copy decode

Decode reads every weight once per token, so M=1 is LPDDR5X-bound.

- Effective bandwidth is about 90–110 GB/s [E: the measured llama.cpp `tg` × model bytes on this class of APU. Verify with `tg128` × weight bytes].
- Upper bound for Qwen3.5-9B Q4_K_M: 5.23 GiB of weights [H], so ≈100 GB/s ÷ 5.6 GB ≈ 18 tok/s.
- Upper bound for Qwen3.8-27B Q4_K: 15.65 GiB [H], so ≈6.4 tok/s.

Adding engines does not raise the bandwidth ceiling. Two things help:

1. **Mode 2b zero-copy decode.** Vulkan0 decodes the `XDNA_Host` layers in place from the imported buffer. Weights are read once, by the engine with the best M=1 GEMV kernels, and nothing is staged. This removes the HAX CPU decode of the tail layers.
2. **Speculative decode.** Verify K draft tokens as one M=K batch (8–16). Each weight read then serves K tokens.
   - The verify pass becomes a small prefill and benefits from Sections 2.1 and 2.2.
   - Draft source, choice A: a small draft model (Qwen3.5-0.8B class) on CPU or NPU.
   - Draft source, choice B: self-speculative MTP. Qwen3.8-27B ships a `nextn.*` layer [H: `nextn.eh_proj.weight` 10240→5120], which drafts with no extra model memory.
   - Expected speedup: with acceptance α≈0.6–0.75 and K=8, decode TPS gains 1.8×–2.5× [E: standard speculative-decoding expectation `(1−α^{K+1})/(1−α)` tokens per verify, minus draft cost].
   - Verify parallelism: the M=K verify batch splits by layer between Vulkan0 (front layers) and XDNA0 (tail GEMMs). M=8..16 sits below `GGML_XDNA_MIN_BATCH`, so v2 adds a verify-batch T1 tile (`m_tile=16`) and sets `npu_decode`-style admission for verify batches only.

---

## 3. UMA RAM budget

Machine [M]:

- 22.75 GiB total UMA. `free` reports 22 GiB.
- VRAM carve-out 512 MiB (`mem_info_vram_total` = 536870912).
- GTT 11.38 GiB (`mem_info_gtt_total` = 12217565184).
- GPU cap: 512 MiB + 11.38 GiB = **11.88 GiB**.
- GTT and `XDNA_Host` both draw from the same physical 22.75 GiB.

Formulas:

- KV (F16) per token = `2 · n_attn_layers · n_kv_head · head_dim · 2 B`.
- Gated-DeltaNet state per sequence = `n_ssm_layers · (n_v_heads · d_k · d_v · 4 B + (conv_k − 1) · conv_ch · 4 B)`.
- OS, desktop and llama.cpp process overhead are assumed at about 3.0 GiB [E].

| Model (file) | Weights [H] | Layers / attn layers [H] | KV per token [H→E] | KV @ 8k / 32k | DeltaNet state [E] | Compute bufs [E] | Plan |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct Q4_K_M | 1.035 GiB (blk 0.734, embd 125 MiB, out 183 MiB) | 28 / 28, kv 2×128 | 28 KiB | 224 MiB / 896 MiB | n/a | ≈0.3 GiB | Fits fully in the GPU cap. For a hybrid benchmark use `-ngl 14`, which puts about 0.37 GiB in `XDNA_Host`. |
| Huihui-Qwen3.5-9B-abliterated Q4_K_M | 5.230 GiB (blk 3.920, embd 546 MiB, out 796 MiB) | 32 / 8 full-attn (interval 4), kv 4×256 | 32 KiB | 256 MiB / 1.0 GiB | 24 layers × (32·128·128·4 + 3·8192·4) ≈ 50 MiB | ≈0.6 GiB | Fits in the GPU cap. Hybrid: `-ngl 16`. That gives ≈1.96 GiB of tail blocks in `XDNA_Host` and ≈3.3 GiB in GTT. Total ≈ 9.1 GiB with 3 GiB OS, leaving ≈13 GiB free. |
| Huihui-Qwen3.8-27B-abliterated Q4_K | 15.646 GiB (blk 14.009, embd 682 MiB, out 995 MiB) | 65 (64 + 1 `nextn` MTP) / 16 full-attn (+1 MTP), kv 4×256 | 64 KiB (68 with MTP) | 512 MiB / 2.0 GiB | 48 layers × (48·128·128·4 + 3·10240·4) ≈ 150 MiB | ≈1.0 GiB | **Exceeds the GPU cap. Partial offload is mandatory.** GPU: out 0.97 + compute 1.0 + KV@8k 0.5 + state 0.15 leaves ≈9.2 GiB for blocks, about 42 layers at 0.2155 GiB/layer, so `-ngl ≈ 40` gives a safety margin. `XDNA_Host`: about 25 layers ≈ 5.4 GiB plus embd 0.67 GiB. Total ≈ 15.65 + 1.65 + 3.0 ≈ 20.3 GiB of 22.75, about 2.4 GiB headroom. Use `--no-mmap`, or plain mmap whose clean page cache is reclaimable. **Never `--mlock` with mmap:** it pins the whole 15.65 GiB mapping on top of the `XDNA_Host` and GTT copies, and the system runs out of memory. |
| Inkling-2-Mini UD-Q4_K_M | **not on disk; not loadable by current llama.cpp** (`inkling2_loop` arch absent) | Placeholder from `scripts/build_model_profile.py`: 16 loop blocks, d=2048, ffn 5632, kv 512 | — | — | — | — | Placeholder blocks are ≈45 M params/layer × 16 ≈ 0.72 B params, about 0.42 GiB at ≈5 bpw [E]. Embeddings unknown. Recompute from the GGUF header once the file and arch support ship. |

Rules derived from the table:

- `XDNA_T1_MAX_HW_CTX` budget (compile-time constant in `src/xdna-exec.cpp`): 14 T1 contexts plus FA. Krackan 1 has 16 slots. Above 16, the existing `t1_kernel` evict-all-and-retry keeps working at reduced speed. It is not a failure.
- The Section 2.2 hand-off buffers are double-buffered `[n_embd, MB]` F32: 27B at MB=512 needs 2 × 5120 × 512 × 4 = 20 MiB. Negligible.
- The Section 2.3 MTP draft adds 0 GiB because the `nextn` layer is already in the file. A separate 0.8B-class draft adds about 0.5 GiB [E].

---

## 4. Implementation phases and gates

| Phase | Scope | Gate |
|---|---|---|
| v2.0 | Private `vk_be` + Mode 2b one-time import of `XDNA_Host` weight buffers. Vulkan decode of host layers. | `tg128` ≥ 1.0× Mode 2a with no GTT growth (`mem_info_gtt_used` delta ≤ compute buffers). `test_hax_routing` unchanged. |
| v2.1 | Section 2.1 gate/up split with B1 event barrier. Per-shape static split table from the stats JSON. | `pp512` ≥ 1.25× Mode 2a on 9B. NMSE vs CPU ≤ 3e-5. R-9 fault injection mid-split recovers both halves. |
| v2.2 | Section 2.2 micro-batch pipeline for pp ≥ 1024, double-buffered hand-off, DeltaNet in-order per stage. | `pp2048` ≥ 1.4× Mode 2a on 27B. Logits bit-identical to MB = ubatch. |
| v2.3 | Section 2.3 verify-batch T1 tile (m_tile=16) and MTP/self-spec front end (ggml-xdna tool). | Decode ≥ 1.8× on 27B at α ≥ 0.6. Output distribution identical to greedy target. |

Risks:

- **Vulkan host-import alignment and size limits.** `maxMemoryAllocationSize` can force chunked imports.
- **Concurrent DMA bandwidth.** NPU plus iGPU streaming weights at the same time share the same ≈100 GB/s. Section 2.1 gains assume prefill is compute-bound, which holds at M ≥ 256 [E]. Measure that first.
- **XRT hw_context slot pressure** when FA, T2 and verify tiles coexist with 14 T1 contexts.
- **A llama.cpp scheduler refactor upstream.** Every hook here uses public `ggml-backend.h` entry points only.
