# X4 attack on L4 — Vulkan-first, minimal NPU

## Verdicts

| L4 item | Verdict | Attack / evidence |
|---|---|---|
| V0 telemetry-first baseline and placement acceptance | **KEEP** | Essential. Existing `diag_no_xdna_ngl99.log` demonstrates 32K context q8_0 KV is 544 MiB, and its eventual resident model buffers total CPU 10,935 + Vulkan0 4,425 + Vulkan_Host 469 MiB. The early zero lines are not residency evidence. Require per-tensor ownership, locked memory, RSS, power and true high-water GTT. |
| V1r Vulkan scale support | **KEEP, FIX-FIRST** | Correct priority: Vulkan `supports_op` currently rejects `ggml_get_src_scale(op,0)` (`V-vulkan-nvfp4-scale.md`, source cited there). Logs show NVFP4 expert ops CPU while Q5_K blocks 20–23 and Q8 attention can be Vulkan. But V1r acceptance is incomplete: do not treat backend tests plus one greedy response as enough; cover scale stride/view offsets, F32 accumulation/amax semantics, fused op binding, negative IDs and full-model logits/PPL. A successful patch unlocks eligibility; it does not prove the proposed physical block placement or fit. |
| P2 placing blocks 6–17 NVFP4 on Vulkan | **FIX-FIRST** | Arithmetic invalidates any blanket “hot set fits” presumption. At 546 MiB per block (364+182), 12 looped blocks are 6,552 MiB = 6.40 GiB; blocks 0–19 are 10,920 MiB = 10.66 GiB. Against 11,651.58 MiB GTT, hot experts alone leave 5,100 MiB before attention/output, dense tensors, KV/state, graph/scratch and allocation overhead. A 10.5 GiB *peak* cap leaves only 4,583 MiB total for all else. Measured baseline at `-ngl 99` has only 4,425 MiB Vulkan0 model buffer, already showing model placement is not nominal “all weights” arithmetic. Require actual tensor residency and peak telemetry before claiming feasibility. |
| L4 ranges (80–180 / 60–130 prefill; 5–9 / 5–8 decode) | **CUT as estimates; KEEP only as uncommitted hypotheses** | No Inkling measurement supports these numbers. Existing Inkling reference is 36.7 pp8K and 5.45–5.87 decode. NPU Qwen/27B comparisons in obsidian 05/08 use different models/shapes and do not transfer. The 2–4× estimate in V1r is likewise speculative. Publish measured medians/p95 by pp512/2K/8K, 12K prompt and tg128 with equal power/thermal state; never use the ranges as forecast gates. |
| P3 q8/q4 KV | **KEEP, FIX-FIRST** | KV cannot be omitted from fit: observed q8_0 K+V is 544 MiB at ctx 32768 (8 attention layers); charge it once, at its actual device buffer, not on top of every location. q4 changes quality and capacity; only pursue if telemetry says KV is limiting. |
| P4 preset after measured winner | **KEEP** | Correct order. Memory estimator must include model, KV (544 MiB at 32K q8 in observed config), compute/scratch, mmproj if loaded, host RSS and pinned allocations. |
| “No Q8_0 attention offload” | **CUT blanket exclusion; FIX-FIRST experiment** | L3 asks for a bounded Q8_0 experiment, and L2/05 show NPU can help some large spilled-layer workloads while hurting others. Small byte share is not proof that prefill compute share is small. But NPU currently rejects Q8_0, has silicon alignment and F32-accumulation hazards; gate on exact Inkling shapes, parity, power/energy and end-to-end benefit. |
| “No broad NVFP4 offload” | **KEEP** | Correctly rejects pinning all 10.68 GiB. At 22.76 GiB system RAM this competes with OS, CPU-mapped weights and GTT-backed UMA allocations. L3's bounded hot-loop subset is a valid conditional experiment, not a default. |
| NPU only after V1r, with ≥15% prefill and decode within 3% | **FIX-FIRST** | Current NPU mode 2a placement cannot promise Vulkan decode for NPU-owned weights; M=1 falls back to CPU. The strict decode gate appropriately prevents misleading prefill-only wins for interactive service. But L4 omits L3's prefill-only/host-resident case and energy/power criterion. Run both separate prefill-oriented and interactive profiles; report package power/energy/token and GTT freed, with independent gates. A 15% threshold is measurable but must define workload, percentile, repetitions, quality and equal power. |
| V0 kill if telemetry cannot identify per-tensor ownership | **CUT** | This is not a valid project kill criterion: observability is a prerequisite to placement decisions, so inability to observe should block the experiment and trigger instrumentation, not kill placement/NPU investigation. |
| P2/P3 acceptance and kill criteria | **FIX-FIRST** | Mostly measurable (3 repeats, memory margins, 5% decode regression), but “materially”, “acceptable”, “combined workload” and “material memory/latency improvement” lack numeric workload weights and percentiles. Use p50/p95, fixed 12K+128 profile plus pp512/2K/8K/tg128, 3+ runs, and hard RSS/pinned/GTT/no-fault/thermal ceilings. |

## L3 items L4 wrongly cuts or underweights

- **CUT — Q8_0 bounded NPU prefill experiment.** L3 P3/P4 specifically propose a silicon-safe aligned Q8_0 kernel and shape/eligibility restrictions. L4 dismisses attention as “small share of bytes” without measuring compute share. Keep as a later, shape-gated candidate; no claim it will win.
- **CUT — prefill-only host-resident NPU path.** L3 explicitly prioritizes host-resident prefill and allows decode to remain CPU/Vulkan where weights are shared or separately placed. L4's condition that both prefill and tg128 improve and decode stay within 3% rejects a legitimate batch/prefill deployment where decode is not the objective. Keep a separate prefill profile and interactive profile.
- **UNDERWEIGHT — pinned-memory/GTT tradeoff and energy.** NPU-host placement may free constrained GTT even without faster decode; L3 P5 reports power/energy and memory deltas. L4 records RSS/locked RAM and GTT but uses only speed gates. Compare equivalent output quality, total wall time, package energy and GTT headroom.
- **KEEP conditional, do not cut — bounded looped-layer NVFP4.** L3's 6.41 GiB hot-loop subset is not proven feasible, but L4 should retain it as a measured NPU alternative if Vulkan residency is capacity-limited. Account for the fact mode 2a would move those weights off Vulkan and make M=1 decode CPU-bound; Mode 2b/shared-memory is a separate prerequisite for Vulkan decode claims.
- **CUT — Mode 2b/shared weights and overlap as near-term default.** L3 correctly marks it prototype-only with external-memory lifetime/coherency/sync requirements. L4 may defer it, but its plan should preserve this as an option if avoiding duplicate host/GTT copies is needed; current evidence does not establish direct Vulkan/XDNA sharing.

## Corrected memory budget (MiB; binary units)

| Component | Calculation / evidence | Budget |
|---|---|---:|
| Physical GTT ceiling | obsidian 08: 11.38 GiB / 11,651.58 MiB | 11,651.6 |
| L4 operational peak ceiling | 10.5 GiB | 10,752 |
| NVFP4 expert tensors, all blocks 0–19 | 20 × (364+182) MiB | 10,920 (10.66 GiB) |
| NVFP4 experts, hot loop blocks 6–17 | 12 × 546 MiB | 6,552 (6.40 GiB) |
| Remaining GTT at operational ceiling after hot set | 10,752 − 6,552 | 4,200 |
| Remaining to physical ceiling after hot set | 11,651.6 − 6,552 | 5,099.6 |
| Attention Q8_0 weights | stated aggregate in source review/model: 2.9 GiB | 2,970 |
| Hot experts + Q8 attention | 6,552 + 2,970 | 9,522 |
| Headroom under 10.5 GiB cap after those two only | 10,752 − 9,522 | 1,230 |
| Q8_0 KV at ctx 32768 | measured log: K 272 + V 272 MiB | 544 |
| Head + dense non-attention weights | exact total not established in cited L4 evidence; must enumerate GGUF/log per tensor | **unbudgeted** |
| Graph/compute/scratch + allocator fragmentation | log baseline pp512 compute buffers: Vulkan0 264.17 + Vulkan_Host 177.28 MiB; peak varies by workload | ≥441.45 baseline, plus peak graph allocations |

**Finding:** even just hot NVFP4 + 2.9 GiB attention + 32K q8 KV = 10,066 MiB, leaving 686 MiB under L4's 10.5 GiB cap for lm_head, all remaining dense tensors, graph/scratch and fragmentation. Therefore L4's “dense attention/output ... as capacity allows” is not a placement budget and its preferred full hot-set configuration is not established to fit. These are additive only when the tensors/cache actually reside in GTT; CPU/pinned host placement changes the domain, and UMA contention still affects system RAM. The observed baseline model buffers (CPU 10,935.02, Vulkan0 4,425.30, Vulkan_Host 469.31 MiB) plus 544 MiB KV and compute show why report per-domain measured high-water marks rather than sum nominal model file size.

## Evidence anchors

- `bench/inkling/logs/diag_no_xdna_ngl99.log`: `n_ctx=32768`; q8_0 KV K/V 272 MiB each; eventual CPU/Vulkan0/Vulkan_Host model buffers 10,935.02/4,425.30/469.31 MiB; pp512 compute buffer Vulkan0 264.17 MiB and Vulkan_Host 177.28 MiB.
- `bench/inkling/logs/diag_ot_nvfp4_vulkan_sched2.log`: NVFP4 block tensors are 364M and 182M and remain CPU; Q5_K blocks can route Vulkan after placement changes.
- `ggml-xdna/docs/review/L1-luna-factcheck-A.md`, `L2-luna-factcheck-BC.md`, `X1-crosscheck-L1.md`: NPU dtype/scale restrictions, uncertain launch cost, and no direct Vulkan/XDNA shared residency.
- `obsidian-vault/05 - Benchmarks & Test Results.md` and `08 - Model Profile Modes & Combined NPU+iGPU Benchmarks.md`: NPU gains exist for some different-model workloads, while others regress; no Inkling throughput estimate follows from them.
