# L4 — Vulkan-first plan v2 (minimal NPU)

**Position:** Make the Radeon 860M do the model work it can do, and make placement follow measured buffer residency. The current 36.7 prompt t/s is not a useful Vulkan ceiling: NVFP4 `.scale` currently sends the largest expert tensors to CPU. Fix and measure that path before building new NPU kernels. Keep NPU work as a tightly bounded experiment only if it beats the best Vulkan/CPU placement end to end.

## Target and constraints

Inkling has 24 physical blocks but 48 execution slots: blocks 6–17 execute three times. Its 15.47 GiB weights cannot all fit under the laptop's 11.38 GiB GTT limit, before KV and scratch. NVFP4 experts are 10.68 GiB and carry a per-expert F32 `.scale`; Vulkan already has NVFP4 matmul kernels but currently rejects scaled matmul. The baseline reports 5.45–5.87 decode t/s and 36.7 prefill t/s at 8.4K, with `-ngl 32` and 6.9 GiB GTT.

Prioritize decode and prompt eval together. Never choose a placement from nominal tensor bytes alone: capture actual Vulkan buffer assignments, GTT peak, host RSS/locked memory, and the 48-slot loop behavior. Keep at least 1 GiB host RAM headroom and stay below 10.5 GiB measured GTT peak as operational margin.

## Decision table (W0 and V1r decide placement)

| Measured result | Placement and action | Expected outcome / go-no-go |
|---|---|---|
| V1r scale path passes correctness and fitting the hot experts stays under 10.5 GiB GTT with KV/scratch | Vulkan0 for `blk.6..17` experts first, plus dense attention/output and `blk.20..23` as capacity allows; CPU_REPACK for cold experts | This is the preferred path. Expected prefill 80–180 t/s and decode 5–9 t/s; validate, since compute and memory contention may lower both. |
| All NVFP4 experts cannot fit, but hot looped set `blk.6..17` fits with headroom | Use `-ot` to place looped NVFP4 experts on Vulkan0; leave `blk.0..5,18..19` on CPU_REPACK. Use `-ngl` to budget KV/state and dense tensors from measured residency, not as a substitute for weight placement | Expected prefill 60–130 t/s, decode 5–8 t/s. Keep only if both improve versus best baseline without paging/OOM. |
| Hot set also fails GTT budget, or `.scale` patch misses parity | Revert Vulkan patch; retain known-good GPU dense/quantized layers, put experts on CPU_REPACK, tune CPU expert count and batching | Expected prefill 35–60 t/s, decode 5–7 t/s. This is fallback; further NPU investigation is justified only by the condition below. |
| Placement reaches GTT/RAM cap or improves prefill while materially regressing decode | Reduce GPU-resident expert set by cold physical block, then reassess looped blocks; lower KV precision only if KV is the measured capacity cause | Do not ship a configuration that OOMs or has a slower combined workload. |

Ranges are planning estimates, not claims of measured speed. Report pp512/2K/8K and tg128 separately, then the actual 8.4K/12K prompt workload. Compare medians over repeated runs at equal power policy and thermal state.

## Work items

### V0 — Establish trustworthy placement baseline (first)

Run `GGML_XDNA_MODE=off` and no-XDNA-library baselines. Capture llama verbose buffer lines, GTT, VRAM, process RSS, locked memory, pp512/2K/8K, tg128. Resolve physical versus virtual block placement and `-ngl` effects. Sweep `-ngl` and `-ot` only after recording exact buffer destinations. Sweep `--n-cpu-moe` only if it changes actual placement.

**Acceptance:** reproducible command log and telemetry; at least three runs/configuration; no OOM, paging, or thermal throttling; identify highest joint prefill/decode result with ≥1 GiB RAM and 0.8 GiB GTT margin.

**Kill:** if telemetry cannot identify per-tensor buffer ownership, no placement tuning or NPU routing proceeds; fix observability first. Expected: baseline anchors remain ~5.5 decode / 36.7 prefill t/s until `.scale` changes placement.

### V1r — Vulkan NVFP4 weight-scale support

Port a minimal correct `MUL_MAT_ID` weight `.scale` path in the Vulkan worktree. It must bind/read `src[3]` for scalar, per-expert, and per-channel scales as supported; preserve negative expert skip semantics; reject unsupported activation scaling; handle views/offsets and both decode and prefill kernels. Do not merely remove the support rejection. Cover the NVFP4 `K=1152` down projection and `K=2304` gate/up shapes. Add tests for n=1/8/9/32, scale views, negative IDs, and fused-op interactions.

**Acceptance:** Vulkan backend tests match CPU reference within established tolerance for these cases; Inkling greedy output/parity and perplexity stay within existing project gates; logs prove scaled NVFP4 expert ops execute on Vulkan; measure peak GTT with KV and scratch.

**Kill:** any silent unscaled route, unsupported graph semantics, parity failure, or GTT excess over 10.5 GiB for chosen placement. Revert patch and use CPU fallback. Expected gain if hot experts move: prefill plausibly 2–4× baseline (70–150 t/s); decode may remain near 5–8 t/s because weights are memory-bound and compete for GTT.

### P2 — Loop-aware weight placement

Tune Vulkan residency in order: `blk.6..17` NVFP4 experts (the 36 repeated passes), dense attention/output, then other experts by measured marginal benefit. Use explicit `-ot` patterns only after verifying the loader maps physical expert tensors as expected. Choose `-ngl` to fit recurrent/KV state and compute buffers. Test `-b`/`-ub` values 512, 1024, 2048; retain the largest that improves prompt throughput while keeping decode, memory, and server responsiveness acceptable.

**Acceptance:** per-tensor placement log; three stable repeats; pp512/2K/8K and tg128; GTT peak ≤10.5 GiB and RAM headroom ≥1 GiB. Select by workload-weighted latency, with 12K prompt + 128-token decode as the primary OpenCode profile.

**Kill:** drop any placement or batch setting that causes copies of multi-GiB experts per forward, paging, memory-margin breach, or >5% decode regression without a compensating target-workload win. Expected result follows V0 decision table.

### P3 — KV precision and cache tuning (only if memory telemetry points here)

Compare q8_0 and q4_0 KV at the actual context lengths; include looped/SWA behavior and global layers. Measure quality and GTT/RAM delta. Tune prompt/slot cache reuse separately from raw throughput so repeated OpenCode system prompts are represented honestly.

**Acceptance:** memory reduction is measured, long-context parity/perplexity stays within project gates, and full workload latency improves or enables the chosen safe Vulkan placement.

**Kill:** reject any KV mode outside quality gates or without material memory/latency improvement. Expected raw t/s: little change unless KV traffic or capacity is the limiting factor; likely 0–15% decode improvement at long context, no guaranteed prefill gain.

### P4 — Cohercer preset and upstreaming

Once placement is chosen, encode it in the Inkling preset with correct llama.cpp worktree/build, mmproj detection, batch/KV defaults, and an estimator based on actual model and state placement. Keep XDNA mode off by default. Upstream V1r as a focused Vulkan change with backend tests and the scale semantic fixes; do not bundle experimental NPU work into it.

**Acceptance:** preset reproduces benchmarked flags and memory estimates within 10%; OpenCode tool task completes; build/test suites and existing Qwen v2 preset remain functional. Vulkan patch has reviewable tests and documented supported scale forms.

**Kill:** no preset default if memory estimates understate measured peak by >10%, if startup selects wrong build, or if end-to-end tool use regresses. Expected performance matches selected P2 configuration.

### NPU — conditional experiment only

No Q8_0 attention offload: it is a small share of bytes, risks CPU fallback at decode and introduces synchronous backend boundaries. No broad NVFP4 offload: XDNA-host pinning and per-expert launch overhead are material risks; the Vulkan route is simpler and already has kernels. No NPU profile/kernel work until placement baselines and V1r are complete.

One experiment remains justified only if all are true: (1) after Vulkan scale support, measured hot looped experts still bottleneck prefill on CPU because they cannot fit in GTT; (2) a bounded `blk.6..17` XDNA-host allocation fits measured RAM and locked-memory limits with ≥1 GiB headroom; (3) real silicon demonstrates scaled NVFP4 T1 `MUL_MAT_ID` at Inkling shapes, including `K=1152`, with correct expert IDs/scales; (4) end-to-end 8K and 12K prefill beats the best Vulkan+CPU_REPACK setup by ≥15% while tg128 is within 3%, no more than 10.5 GiB GTT, and no faults. The comparison must include dispatch/transfer time and equal power. Otherwise stop NPU work.

**NPU experiment acceptance:** parity passes; no hardware faults; memory margins hold during a sustained server run; measured net benefit meets all four gates. **Kill:** any gate fails, especially if launch overhead erases kernel throughput. If it wins, ship only the bounded looped-layer subset; keep decode weights on Vulkan and cold experts pageable CPU.

## Execution order

1. V0 baseline and residency diagnosis.
2. V1r scale support and correctness; rerun V0 measurements.
3. P2 placement and batch sweep; P3 only if indicated by telemetry.
4. Conditional NPU experiment, only if its entry gates are met.
5. P4 preset/upstreaming from the winning measured configuration.

This plan optimizes measured total workload on the actual 24 GiB laptop. The target is not a dispatch counter; it is the fastest stable prefill plus decode configuration within GTT, RAM, parity, and thermal limits.
