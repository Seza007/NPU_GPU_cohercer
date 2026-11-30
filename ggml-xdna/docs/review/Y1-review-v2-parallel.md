# Y1: Review of `v2_parallel_cohercer_plan.md`

Date: 2026-11-30. Branch: `dev/v2-parallel`. Reviewer role: read-only review sub-agent.
No builds, model loads, GPU runs, NPU runs or tests were run for this review. Every claim below was checked against source text only.

Trees checked:

- `~/llama.cpp` at `ece963f4` (2026-08-15). This is the stock tree. It has `GGML_BACKEND_API_VERSION 2` (`ggml/src/ggml-backend-impl.h:11`).
- `~/llama.cpp-inkling` at `115deee8` (2026-11-28). This tree is used for Inkling. It has API version 3 (`ggml/src/ggml-backend-impl.h:11`).
- `ggml-xdna/src` on this branch, working tree as found.

Labels: **[H]** means read from source or headers (file:line cited). **[M]** means measured, with the source cited. **[E]** means estimate or inference. **[U]** means unverified and needing a probe.

## Verdict

**The plan cannot be built as written.**

- Section 2.2 (micro-batch pipeline) cannot be done without changing llama.cpp.
- Section 2.3 duplicates speculative decoding that stock llama.cpp already ships (`--spec-type draft-mtp|draft-simple` [H: `common/speculative.cpp:33-43`]).
- Section 2.1 is the only part of the plan that can be built. It is feasible inside `graph_compute`. Its premise, Mode 2b zero-copy import, has upstream evidence of a severe amdgpu cost. Its stated gain does not survive a whole-model Amdahl calculation against an honest baseline.
- None of the v2 engine mechanisms can help Inkling, because Inkling makes zero NPU dispatches and has no separate gate/up pair.
- The v2.0–v2.2 gates cannot be measured today, because the Qwen GGUFs are on a detached SSD.

The refined plan, [`v2_parallel_cohercer_plan_r2.md`](../v2_parallel_cohercer_plan_r2.md), keeps one mechanism: an in-`graph_compute` co-execution executor. It hides each co-engine behind a fake-testable interface and gates Vulkan host import behind a probe.

## Blocking findings

### B1. Micro-batch pipeline parallelism (§2.2) is impossible without llama.cpp changes

1. `llama_decode` builds and computes one ubatch graph at a time on one thread. The graph for ubatch k+1 does not exist while the splits of ubatch k run. The XDNA backend only ever sees its own split of the current ubatch [H: `ggml_backend_sched_compute_splits`, `ggml/src/ggml-backend.cpp:1594-1765`].
2. Making XDNA asynchronous would be a data race. The CPU backend reads XDNA outputs straight from the `XDNA_Host` compute buffer:
   - `XDNA_Host` is `is_host`, and the CPU accepts host bufts, so `ggml_backend_sched_buffer_supported` is true.
   - Because of that, no input copy is created [H: `ggml-backend.cpp:1325,1399`].
   - Without an input copy there is no `ggml_backend_synchronize` before the consumer split. Synchronisation only happens on the copy path [H: `ggml-backend.cpp:1608-1627`].
   - Therefore **`ggml_backend_xdna_graph_compute` must return only after every output is written.** Any overlap must start and finish inside one `graph_compute` call.
3. llama.cpp's own pipeline mode needs `n_gpu_layers > n_layer_all`, no tensor overrides, and (in the Inkling tree) `moe_cache_size == 0` [H: `llama.cpp/src/llama-context.cpp:428-455`, `llama.cpp-inkling/src/llama-context.cpp:591-619`]. Mode 2a uses partial `-ngl`, and `--n-cpu-moe` is a tensor override, so neither qualifies.
4. The "front-end helper that keeps two ubatches in flight" would need two `llama_context`s with a shared KV and recurrent state. The public API has no such thing.

**Action:** cut §2.2 and gate v2.2. Re-open it only if one of these is accepted: a llama.cpp change, or a separate runner outside llama.cpp (which conflicts with the "handful of tuned modes" scope).

### B2. Layer order is backwards in §1 and §2.2

`i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)`. Layers below `i_gpu_start` go to the CPU buft list [H: `llama.cpp/src/llama-model.cpp:1350-1354`]. So under partial `-ngl`, the **first** layers sit in `XDNA_Host` and run on XDNA0/CPU. The **last** layers run on Vulkan0.

The plan says "Vulkan0 runs layers `0..ngl-1`, then XDNA0 runs `ngl..L-1`". That is reversed.

Consequences:

- XDNA splits run before Vulkan0's splits within each graph.
- A private Vulkan context shares `device->compute_queue` with Vulkan0 [H: `ggml_vk_init`, `ggml-vulkan.cpp:7594-7613`; queue handle `:318-345`]. Its submissions execute in queue order behind any Vulkan0 work still pending.
- Whether `llama_decode` drains Vulkan0 between ubatches was **not traced** [U]. For pp > ubatch, the first private `up` submission of ubatch k+1 may wait behind ubatch k's last Vulkan0 layers. In that case the gain is lost on the first layer or two.

### B3. Mode 2b host import has upstream evidence of a per-submit cost on amdgpu, and the plan's import contract is wrong

- **Cost.** The Inkling tree disables Vulkan host-memory sharing on AMD with the comment "amdgpu re-faults all pages of every imported host allocation on each submission" [H: `llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp:4568-4571`, commit `a8d9a7e1` 2026-10-16 "disable host memory buffer sharing on AMD due to amdgpu perf issue"]. This is upstream source evidence, not a measurement on this machine. The stock tree `ece963f4` predates the commit.
  - If it holds here, importing several GiB of weights taxes every submit on the shared `VkDevice`, including Vulkan0's own graph.
- **GTT accounting.** RADV imports a host pointer as an amdgpu userptr BO. Whether those pages count in `mem_info_gtt_used` and against the 11.38 GiB GTT limit is [U].
  - If they do, Mode 2b does not let the iGPU address more than the GTT cap.
  - That removes the 27B rationale ("weights exceed the GPU cap"). It also fails the v2.0 gate "no GTT growth" by construction.
- **Contract.** `ggml_backend_dev_buffer_from_host_ptr(vk, …)` returns a buffer whose buft is the **Vulkan device buft**, with base `vk_ptr_base = 0x1000` [H: stock `ggml-vulkan.cpp:2403,18647-18668`].
  - Vulkan kernels find their memory in one of two ways: through `ggml_vk_host_get` (only Vulkan's own pinned host allocations), or through `tensor->buffer->context` as a `ggml_backend_vk_buffer_context` [H: `:8058-8085` `ggml_vk_tensor_subbuffer`, `:9170-9187`].
  - A weight tensor that lives in `XDNA_Host` therefore cannot be handed to Vulkan directly. XDNA must build **shadow tensors**: `buffer` set to the imported buffer and `data` set to `0x1000 + offset`.
  - The same applies to `src1` (the activation lives in the CPU split's compute buffer) and to `dst`. Passing them as-is makes Vulkan read a CPU buffer context as a Vulkan one, which is undefined behaviour.
- **Import preconditions.** Pointer and size must be multiples of `minImportedHostPointerAlignment` [H: `:18626-18633`]. `XDNA_Host` is page-aligned only on the anonymous-mmap + userptr path.
  - The `host_only` BO fallback is a DRM mapping [H: `src/xdna-buffer.cpp:307-415`]. Its importability is [U].
  - `XDNA_SOFT_MAX_BUF_BYTES` is 2 GiB [H: `src/xdna_common.hpp:36`], so a 5.4 GiB tail means at least 3 imports.
- **Caps claim.** The plan's caps claim is correct: Vulkan reports `async=true, events=true, buffer_from_host_ptr=false` in both trees, and implements the device `buffer_from_host_ptr` hook anyway [H: stock `:17919-17923,18676`; inkling `:16718-16722,17541`]. Async is real on AMD: `support_async` is false only on Intel DG1 or with `GGML_VK_DISABLE_ASYNC` [H: stock `:6346-6352,17401`].

**Action:** Mode 2b becomes a "GPU needed, no model" probe with kill thresholds. Its expected outcome is a kill. Section 2.1 must not depend on it. The co-engine needs a weight source that does not use import: a private GTT replica of the selected weights, sized against the budget.

### B4. The §2.1 gain estimate and the v2.1 gate do not survive an Amdahl calculation or an honest baseline

- **Only host layers gain.** The 0.75× per-layer figure applies only to layers in `XDNA_Host`.
  - 9B at `-ngl 16`: half the layers are host layers. If NPU and GPU speeds are comparable, whole-model prefill is about 0.5 + 0.5 × 0.75 = 0.875×, i.e. **≈1.14×** [E]. The gate asks for 1.25×.
- **The 9B baseline is wrong.** 9B fits entirely in the GPU cap (the plan's own §3 table says so). The honest baseline is `-ngl 99` Vulkan, not Mode 2a. Beating a self-handicapped hybrid proves nothing for the 9B model mode.
- **27B baseline.** It is Mode 2a at `ngl 36`: 42.18 t/s pp512, 3.53 t/s tg64, 2.37 TFLOPS wall / 3.21 kernel, stock Vulkan OOM [M: `README.md:67`; source log not traced].
  - At that point about 29 of 65 layers are host layers.
  - A GTT replica of `ffn_up` for those layers costs about 25% of their block bytes, ≈1.5 GiB [E]. That pushes about 7 layers from GPU to host.
  - Net gain is [E] ≈1.0–1.1×. It must be measured before anything is promised.
- **NPU rate.** The "3.41–3.49 TFLOPS-eq" number is a kernel-only microbenchmark. The only end-to-end Mode 2a number is 2.37 TFLOPS wall [M: README]. The v1.0 smoke figure of 16–26 GFLOPS in §0 is a different workload. Quoting the three side by side misleads.

### B5. "A Vulkan error fails the whole node to HAX CPU" holds only before submit

The private context shares the `VkDevice` and queues with Vulkan0 [H: `ggml_vk_init` → `ggml_vk_get_device(idx)`]. A device-lost error ends the process for both. Only failures before submit (allocation, import, pipeline lookup, shadow-tensor setup) can fall back to the CPU. The invariant must say this.

### B6. The gates cannot be measured now

- The Qwen 9B/27B GGUFs are on an external SSD that is not attached. v2.0, v2.1 and v2.2 have no runnable gate today.
- Today's Inkling runs show the memory budget is the binding constraint on this machine:
  - one global OOM;
  - one watchdog stop at 0.56 GiB free (peak RSS 11.9 GiB + GTT 6.85 GiB) [M: user report, memory note `inkling-unbound-v31-memory-limit`].
- Any new gate that loads a model must run under the memory watchdog, and preflight must say "fits".

## Non-blocking findings

| # | Plan claim | Finding |
|---|---|---|
| N1 | `graph_compute` can pattern-match the gate/up pair | **Holds, with conditions** [H].<br>• `build_ffn` with `LLM_FFN_PAR` + SiLU ends in `ggml_swiglu_split(gate_out, up_out)` [H: `llama.cpp/src/llama-graph.cpp:1707-1775`].<br>• The graph is built left to right [H: `ggml.c:7135`], so `ffn_gate` is followed directly by `ffn_up`.<br>• ACCEL `supports_op` claims both, and claims none of the norms [H: `src/ggml-xdna.cpp:1220-1271`]. The two land in one XDNA split.<br>• `graph_compute` already batches them into one `execute_mul_mat_batch` wave that shares `src1` staging [H: `src/ggml-xdna.cpp:806-822`, `src/xdna-exec.cpp:2311-2400`].<br>• Condition: there is no `ffn_up_s`/`ffn_gate_s` scale tensor. Both are `TENSOR_NOT_REQUIRED` [H: `llama-model.cpp:1422-1429`]; if present, a `MUL` sits between them. Whether they are present in the Qwen GGUFs is [U].<br>• No sched dump in the repo shows adjacency, so this is [H], not [M].<br>• Note the order: **gate comes before up**, not up before gate. |
| N2 | A private second Vulkan backend instance is safe | **Mostly holds** [H].<br>• Each context owns its own fences, command pools and prealloc buffers. The device, pipelines and queues are shared. Queue submit is mutex-guarded (`vk_queue_handle_synchronized`) [H: stock `:318-345,7594-7613`].<br>• Several contexts per device already occur in practice (draft and target contexts).<br>• Hazards:<br>  (a) the same thread must drive it as the sched thread, or the shared device-global `diag_cgraph` and pipeline compile paths need care;<br>  (b) its `prealloc_x/y/split_k` buffers are extra, unbudgeted device memory;<br>  (c) it must be freed before the Vulkan registry is torn down;<br>  (d) look it up lazily via `ggml_backend_dev_by_name("Vulkan0")`, because `libggml-xdna.so` may load before Vulkan registers. The existing CPU lookup has the same pattern (`get_hax_cpu_device`). |
| N3 | Barrier B1 via `event_record` / `event_synchronize` | **Holds** [H]. Vulkan `event_record` submits a timeline-semaphore signal [H: stock `:17672-17708`], and the device `event_synchronize` exists. `ggml_backend_synchronize(vk_be)` is simpler, and correct because the private context has no other work. |
| N4 | Output scratch "also imported into Vulkan" | Lifetime hazard.<br>• Sched compute buffers in `XDNA_Host` can be reallocated by gallocr when the graph grows.<br>• Any import or replica keyed by pointer must be dropped in `XDNA_Host`'s `free_buffer` before `munmap`. The XRT BO is destroyed before `munmap` today [H: `xdna-buffer.cpp:61-66`], and the Vulkan import must go before both. |
| N5 | §2.3 needs an "MTP/self-spec front end (ggml-xdna tool)" | **Redundant.** Both trees ship `--spec-type` with `DRAFT_SIMPLE`, `DRAFT_MTP` and others, plus `--spec-draft-n-max` / `--draft-max` [H: `common/common.h:170-177` stock, `:176-183` inkling; `common/arg.cpp:4154,4077` stock].<br>• Speculative decode is a cohercer preset flag plus a measurement, not new engine code.<br>• Verify batches of M=K+1 ≤ 17 fall below `GGML_XDNA_MIN_BATCH`, so host layers verify on the CPU. An `m_tile=16` T1 tile is an optional later optimisation.<br>• "Adds 0 GiB" ignores the draft or MTP KV cache and compute buffers [E]. |
| N6 | §2.3 Mode 2b zero-copy decode | XDNA never sees decode nodes in ACCEL mode: `supports_op` rejects M < `min_batch` unless `npu_decode` [H: `src/ggml-xdna.cpp:1216,1244`]. Vulkan decode of host layers through XDNA would mean claiming every M=1 `MUL_MAT`. That adds a split and a Vulkan submit-and-wait per wave per token, on top of B3. Cut it. |
| N7 | §3 Inkling row "not loadable" | **Stale.** Inkling 2 Mini loads on `~/llama.cpp-inkling` (`inkling2`, `inkling2_loop` archs [H: `src/llama-arch.cpp:189-190`]). The current file is `Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf`, 16.55 GiB, with 15.19 GiB of experts [M: user]. No `--n-cpu-moe` fits with ggml-xdna loaded [M: user]. |
| N8 | §3 "OS ≈3.0 GiB" | **Too low with agents running.** 22.75 − (11.9 + 6.85) − 0.56 ≈ 3.4 GiB [E, derived]. That is an upper bound, because RSS and GTT can double-count touched host-visible Vulkan mappings. Treat 3.5 GiB as the floor while agents or builds run. The 27B row's 2.4 GiB headroom becomes ≈1.9 GiB before a second Vulkan context and before any replica. |
| N9 | §0.2 unbundled-shape routing | Consistent with the code comment and `supports_op` [H: `src/ggml-xdna.cpp:1259-1270`]. Not re-traced through `ggml_backend_sched_backend_from_buffer` in this review. |
| N10 | §1 `pipeline_parallel` conditions | **Correct** for stock. The Inkling tree also requires `moe_cache_size == 0`. |
| N11 | "llama.cpp unmodified" | Now covers two trees and two APIs: stock v2 (Qwen) and Inkling v3. Every new call must exist in both, and must compile under `#if GGML_BACKEND_API_VERSION >= 3` where the caps struct differs [H: `src/ggml-xdna.cpp:945-954`]. `ggml_backend_dev_buffer_from_host_ptr`, `ggml_backend_dev_by_name`, `ggml_backend_graph_compute_async` and the event API exist with the same signatures in both [H: `ggml-backend.h:190` stock / `:197` inkling for host-ptr]. |
| N12 | Threading | `execute_mul_mat_batch` holds `dev_ctx->exec_mu` and `impl_->mu` for the whole wave [H: `xdna-exec.cpp:2234-2238`]. A CPU co-engine on a helper thread must not use `hax_cpu_backend`: R-9 recovery and no-bundle fallbacks call it on the main thread, and the work buffer and threadpool are shared. It needs its own CPU backend instance, or a join before any fallback. |

## Which v2 gains can apply to Inkling

**None of the XDNA engine mechanisms.**

- Measured NPU dispatches for Inkling are zero [M: `bench/inkling/TUNING.md:37,150`, `bench/inkling/BASELINE.md` verdict 3].
- It is zero by construction:
  - experts are `ffn_gate_up_exps` (**fused** gate+up, `MUL_MAT_ID`) [H: `llama.cpp-inkling/src/models/inkling2.cpp:155`];
  - T1 has no `MUL_MAT_ID` bundle route [inkling2_npu_plan_v2 settled facts];
  - `ffn_down_exps` is Q8_0, which `is_npu_supported_weight_dtype` rejects, or Q5_0, which is absent from `k_types` [H: `src/ggml-xdna.cpp:1083-1085`, `src/xdna-seq.cpp:203-211`].
- Inkling has no gate/up pair, no host dense GEMM the NPU accepts, and no XDNA decode role.

What can help Inkling:

1. **Memory-budget correctness** in cohercer: a measured "other" floor and a watchdog. This is the binding constraint today.
2. **Speculative decoding** through existing llama.cpp flags. Whether the Inkling tree has a usable draft or MTP for `inkling2` is [U].
3. **Not loading ggml-xdna at all in the Inkling mode**, since it adds RSS for zero dispatches. Measure the RSS delta.

## Gate measurability

| Gate | Measurable now? |
|---|---|
| v2.0 `tg128` / GTT | No: needs the Qwen SSD, and the Mode 2b probe would kill it first. |
| v2.1 `pp512` ≥ 1.25× | No: needs the SSD. Also the baseline is wrong (B4). |
| v2.2 | Cut (B1). |
| v2.3 | No: needs the SSD and a stock `--spec-type` run. |
| NMSE / fault injection / barrier semantics | **Yes**, with fake engines and no XRT, Vulkan or model. See the r2 work packages. |

## Corrections the r2 plan applies

1. Cut §2.2. Cut Mode 2b decode.
2. Mode 2b import becomes probe-gated.
3. Section 2.1 is rebuilt as a co-execution executor inside the existing batch wave, with pluggable co-engines:
   - a fake engine (tests);
   - a private Vulkan context with a GTT replica (primary);
   - a dedicated second CPU backend (option).
   - The import path is behind the probe.
4. Gates are re-based on honest baselines and whole-model Amdahl.
5. Section 2.3 becomes a cohercer preset measurement using stock `--spec-type`.
6. Inkling is excluded from the engine work. Its packages are memory and preset only.
7. Layer order is fixed.
