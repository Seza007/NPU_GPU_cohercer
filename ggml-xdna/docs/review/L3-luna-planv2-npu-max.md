# L3 — Plan v2: maximize useful XDNA work for Inkling-2-Mini

**Position:** pursue the largest NPU contribution that demonstrates an end-to-end gain. Prioritize host-resident prefill work; keep decode on Vulkan unless shared weight residency (Mode 2b) is implemented. Isolated peak TFLOPS do not justify routing.

## Objective and architecture

Optimize prefill and decode tok/s against the best stable Vulkan/CPU placement on the Strix-class 24 GiB UMA system. Correct output, zero hardware faults, no OOM, and controlled package power are hard requirements. In Mode 2a, scheduler placement follows weight buffers: XDNA rejects Vulkan buffers, Vulkan rejects XDNA_Host buffers, and M=1 XDNA_Host decode falls to CPU. Thus Mode 2a cannot promise Vulkan decode for NPU-owned weights. Mode 2b must share host weights with Vulkan via VK_EXT_external_memory_host or equivalent before claiming same-weight Vulkan decode plus NPU prefill or overlap.

Inkling has 48 logical slots (24 physical, blocks 6–17 repeated 3x). Keep these hot looped blocks in GTT first. Total weights exceed the roughly 11.88 GiB VRAM+GTT ceiling. XDNA_Host is pinned memory; do not allocate all 10.68 GiB NVFP4 there absent measured headroom. MUL_MAT_ID grouping already handles arbitrary experts/top-k; missing work is T1 execution, per-expert M gating, scale semantics, and safe fallback.

## Work packages

| ID | Work and deliverable | Acceptance | Kill / hold |
|---|---|---|---|
| P0 Placement baseline | Compare Vulkan only, XDNA library loaded/off, and accel. Sweep -ngl 99, -ot keeping blk.6..17 plus dense on Vulkan, CPU_REPACK/pageable host for remaining layers, ubatch 512/2048 and CPU-MoE. Record per-buffer bytes, GTT, RSS, locked memory, pp/tg, total APU power. Explain prior -ngl 32/n-cpu-moe using 48 logical slots. | Three repeatable runs per point, commands/logs/telemetry, no OOM, select best non-NPU prefill and decode configs separately. | Stop any placement exceeding measured GTT/RAM reserve; NPU must beat best measured comparator. |
| P1 Vulkan NVFP4 scale | Port weight .scale for MUL_MAT_ID src[3], including strides/offsets, scalar/per-expert/per-channel scales, negative expert IDs. Explicitly reject input_scale src[4] unless implemented. Scale after reductions or fold correctly; protect decode fusion binding. | Vulkan op tests at decode/prefill boundaries, K=1152/2304, views/offset IDs, negative IDs, scale granularities, fused ops and BF16 accumulation; CPU parity and full-model logits/KL. | Removing supports_op rejection alone is not a patch. On failure retain fallback; do not place NVFP4 on GPU. |
| P2 Mode 2b | Prototype one host allocation usable by Vulkan and XDNA; specify lifetime, alignment, cache/coherency and scheduler contracts. API v3 safety includes >2 GiB multi-buffer/base access, zero-byte probe without XRT BO, tensor set and dirty sync; preserve v2 build with guarded NVFP4 types. | Hardware graph uses shared weights for Vulkan decode and XDNA prefill, without whole-weight copies, races, stale reads, faults or API regressions. | Kill if extension/import/sync unsupported or requires full weight copies. |
| P3 Kernel feasibility | Q8_0: replace silicon-unsafe 34-byte unaligned loads with aligned word streaming and scratch realignment. NVFP4: aligned 4-byte DMA for 36-byte blocks, aligned L1 gathers, exact UE4M3 semantics (0x00/0x7f/subnormals and half-scale convention), nibble order, RNE, K=1152/2304; use MemTile/BFP16 fast-math architecture. | Exact Inkling-shape hardware tests, no ignored failures; compare CPU reference including edge codes, looped logits/PPL; time repack, launches, transfers and imbalance. | Host shim is insufficient. Kill on silicon fault, API v2 break, silent CPU fallback, or P5 speed failure. |
| P4 T1 MUL_MAT_ID + profile | Implement try_execute_t1_id; gate by rows per expert, batch/runlist launches where supported, zero expert=-1 rows, apply src[3] scale, reject/implement src[2..4], precision/dependencies/non-contiguous activations. Accurate no-bundle counters. Profile 3D expert tensors/type 40, K%64 and 48-slot metadata; cap bundles below HW context limit and clear stale cache. | Routing tests for empty/skewed/all-to-one experts, top-8, -1 IDs, scales/dependencies and small-M fallback. Only supported bundles advertised. | No route if most experts below tile minimum, launch/churn cost dominates, or placement/device changes unexpectedly. Exclude N=384, padded N=201024 and output M=1 until real N tiling/eligibility exists. |
| P5 Speed/memory gate | Compare best Vulkan-only with NPU+Vulkan/CPU at pp512/2K/8K and tg128, ubatch 512/2048, three repetitions and soak. Report p50/p95, package power, energy/token, GTT/RSS/pinned bytes/faults. | NPU subset improves relevant end-to-end workload >=5% at equal or lower package energy/token; stable, no faults/OOM; quality KLD<=0.003, dppl<=0.3%, top1>=98.5%. Decode passes independently for interactive use. | Disable NPU for any op failing gate. Prefill gains do not excuse decode regression in interactive preset. |
| P6 Integration/live | Inkling preset after P0/P1; correct 48-slot/SWA memory estimate, mmproj plus measured ~610 MiB, per-preset llama dir/backend and 12-char locks, build-v3 ignore, OpenCode entry. Non-NPU host tensors use pageable CPU_REPACK, not accidental XDNA_Host. | Python suite at repo 250 MiB limit; v2 Qwen unchanged; real serve and OpenCode edit task; log actual placement, dispatches, faults, memory and speed. | No accel default if memory estimate is wrong, v2 breaks, or live placement differs from gated benchmarks. |

## Conditional decision table (P0 / V1r evidence pending)

| Evidence | Decision |
|---|---|
| P0 loop-aware -ot keeps hot loop and dense weights in GTT, beating current baseline | Adopt as comparator and deployment placement; proceed P1. |
| P1 scale patch correct and loop-aware Vulkan placement fits measured GTT | Keep looped NVFP4 on Vulkan; consider NPU only for residual host work or Mode 2b. |
| P1 fails but P0 finds material host NVFP4 cost and measured pinned-memory headroom | Prototype NVFP4 NPU only; never assume all NVFP4 can be pinned. |
| V1r passes and P0 fits NVFP4 on Vulkan | Deprioritize NVFP4 NPU. Test Q8_0 only for host-resident shapes in Mode 2a, or shared weights in Mode 2b. |
| Per-expert M mostly <64 at ubatch 512, but reaches >=64/128 at 2048 | No MoE route at 512; at 2048 test only experts meeting measured threshold and include launch/repack costs. |
| Kernel plus dispatch beats CPU_REPACK and clears P5 | Enable only that exact op/shape/ubatch subset. |
| Mode 2b passes and NPU improves prefill with no decode regression | Enable shared-weight NPU prefill while Vulkan handles M=1 decode. |
| Mode 2b fails or NPU fails P5 | Keep best P0 Vulkan/CPU placement; no NPU route in Inkling preset. |

## Explicit blocker resolutions

- **Residency contradiction:** Mode 2a limitations are explicit; Mode 2b is prerequisite for shared-weight Vulkan decode. No overlap claims until async/events and shared-memory synchronization are measured; scheduler split barriers count in timings.
- **Memory:** XDNA_Host is pinned. Budget model includes model, KV, scratch, mmproj, GTT, locked-memory and RAM reserve. Pageable CPU_REPACK is required for non-NPU host layers. Preflight uses 48 slots and SWA 1024.
- **Throughput:** 0.04–0.1 TFLOPS is stale; 4.54 BF16 / 3.5 Q4_K are isolated peaks, not Inkling E2E results. Q5-like 0.193 TFLOPS warns against naive kernels. Compare real shapes and full costs against CPU_REPACK/Vulkan.
- **MoE geometry:** mean rows/expert is tokens/16: M=32 at ubatch 512. Aggregate 8*tokens checks are invalid; per-expert gating, batching and launch cost are mandatory.
- **Scales/numerics:** NVFP4 .scale is MUL_MAT_ID src[3], not a separate op. Input scale src[4] must be implemented or rejected. Cover UE4M3 edge codes, half convention, nibble order, expert=-1 and loop drift. Vulkan scale must survive reductions, offsets, fusion, and negative IDs.
- **Q8_0/shapes:** 34-byte load must be realigned and silicon-proven. N=384, padded vocab N=201024 and output M=1 are excluded absent N tiling and eligibility. K=1152 is required.
- **API/profile/tooling:** cover API v2/v3, multi-buffer/base semantics, zero-size probes, set_tensor_n, src[2..4] dependencies, cache invalidation, HW context cap, 3D/type-40 profile parsing, and 12-character commit pins.
- **Tests/order:** P0 gates scope; P1/Mode 2b precede routing. Host shims and ignored 
