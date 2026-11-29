# Inkling 2 Mini: placement-first plan v2

Status: execution plan, 2026-11-29. Evidence inputs: v1 and Neon review; A/B/C and A2/B2/C2; L1–L4; X1–X4; `review/LEDGER.md`; `bench/inkling/BASELINE.md`. This plan records disagreements instead of treating disputed proposals as settled.

## Settled facts

- Inkling has 24 physical blocks and 48 logical execution slots: blocks 6–17 run three times. Dimensions include 2304 embedding, 24 Q / 8 KV heads, head dimension 128, SWA 1024 and 128 experts with top-8 routing. Vocab tensor padding and unpadded vocab differ (201024 vs 200058). [v1](inkling2_npu_plan.md), [Neon review](inkling2_npu_plan.REVIEW.md), [LEDGER rows 71–72, 39]
- Historical diagnostics report 5.45–5.87 decode tok/s, 36.7 tok/s at the recorded 8.4K prefill, and about 6.9 GiB GTT. These are not controlled pp512/tg128 comparisons; matched peak RSS/GTT are unavailable. No XDNA T1 dispatch occurs in the inspected diagnostic runs. [BASELINE](../../bench/inkling/BASELINE.md) [BASELINE](../../bench/inkling/BASELINE.md)
- Under the logged Vulkan configuration, NVFP4 expert `MUL_MAT_ID` work is assigned to CPU; Q5_K experts and Q8 attention can run Vulkan. Vulkan previously rejected weight-scale ops; the current T1 path has no `MUL_MAT_ID` bundle route. Grouping already handles expert counts/top-k; the proposal must add execution semantics, not rewrite grouping. [BASELINE](../../bench/inkling/BASELINE.md), [V scale implementation](../../bench/inkling/VULKAN_SCALE.md), [L1](review/L1-luna-factcheck-A.md), [X1](review/X1-crosscheck-L1.md), [X2](review/X2-crosscheck-L2.md)
- Vulkan and XDNA do not share these weights today. Moving a weight to XDNA host memory makes decode fall back to CPU; there is no demonstrated shared-allocation path. NVFP4 scale is weight `src[3]` on `MUL_MAT_ID`; input scale `src[4]` is distinct and unsupported. [LEDGER rows 01–06, 85–89](review/LEDGER.md), [V assessment](review/V-vulkan-nvfp4-scale.md)
- Weight files total roughly 15.46–15.47 GiB; NVFP4 experts 10.68 GiB; host RAM is 24 GiB nominal (22.76 GiB reported usable capacity, not measured free reserve), and GTT ceiling is about 11.38 GiB. These are capacities, not proof of placement feasibility. [LEDGER rows 31–33](review/LEDGER.md) (especially rows 32–33)
- Baseline/model throughput projections and isolated NPU peak numbers do not establish Inkling end-to-end gains. In particular, L4's tok/s ranges remain unmeasured hypotheses. [X3](review/X3-attack-L3.md), [X4](review/X4-attack-L4.md), [L2](review/L2-luna-factcheck-BC.md)

## Memory budget and feasibility

| Resource / candidate allocation | Amount | Interpretation |
|---|---:|---|
| Physical RAM | 24 GiB nominal; 22.76 GiB cited usable | Includes OS, CPU weights, process RSS and any pinned XDNA allocations. Preserve ≥1 GiB measured headroom; do not assume all host weights can be pinned. |
| GTT | ~11.38 GiB = 11,651.6 MiB physical ceiling | Operational cap proposed by L4 is 10.5 GiB = 10,752 MiB, leaving ~0.88 GiB ceiling margin. Validate actual high-water usage. |
| NVFP4 experts, blocks 0–19 | 10,920 MiB (10.66 GiB; rounded source total 10.68 GiB) | Full set leaves only ~732 MiB under operational cap before other resident allocations. |
| Looped NVFP4 experts, blocks 6–17 | 6,552 MiB (6.40 GiB) | Leaves 4,200 MiB under 10.5 GiB operational cap. This remainder must cover whichever attention/output weights, KV, graph/scratch and fragmentation actually land in GTT. |
| Q8 attention | 652.64 MiB (0.6373 GiB) | GGUF tensor total per LEDGER (X6r); 0.645 GiB was a conversion error. The 2.9 GiB figure is all Q8_0 tensors: attention 0.64 + token_embd/output ~0.98 + blk.20-23 ffn_down_exps ~1.34 GiB. |
| q8 KV at context 32K | 544 MiB observed | Charge once to its actual memory domain, not to every candidate allocation. |
| Hot NVFP4 + Q8 attention + 32K q8 KV | ~7,749 MiB | Leaves ~3,003 MiB under the 10.5 GiB cap. X4's 686 MiB remainder assumes 2.9 GiB of Q8 attention (that is all Q8_0: attention + embeddings/lm head + blk.20-23 down experts); attention alone is 652.64 MiB. Recomputing yields ~3,003 MiB after the listed hot experts, attention and KV, before all other tensors/scratch. Neither sum includes all remaining tensors/scratch. |
| Observed cohercer `--n-cpu-moe 14` buffers | CPU 10,935.02 + Vulkan0 4,425.30 + Vulkan_Host 469.31 MiB | Diagnostic buffer totals for this named configuration, not stock Vulkan and not peak RSS/GTT. |

## Ordered work items

Each item has an owner-agnostic scope. Execute in order; items labeled in progress are already underway and should be completed before dependent work.

### P0 — Controlled placement and performance baseline (first)

**Scope:** Measure Vulkan-only (`GGML_XDNA_MODE=off`), no-XDNA-library, and loaded/accel diagnostics. Run `llama-bench` pp512/2K/8K and tg128 with at least three repeats/configuration. Capture verbose tensor/buffer ownership and exact flags. GTT high-water, RSS, locked memory, temperature, total APU package power and paging counters are tooling work items unless an identified collector is available; add and record those collectors before their associated gates can pass. Record collector commands and raw artifacts. Compare `-ngl 99`, relevant `-ot` placements, `-b/-ub` 512 and 2048, and CPU_REPACK/pageable host where available. Explain 48-slot loop placement; do not spend time sweeping `--n-cpu-moe` unless tensor placement changes. Use `bench/inkling/` artifacts and update [BASELINE](../../bench/inkling/BASELINE.md).

**Acceptance:** Reproducible commands/logs and three-run medians (median is the decision statistic); per-tensor destination visible; no OOM/throttling and no paging as established from named OS counters/logs (instrumentation work item); identify best non-NPU prefill and decode configurations separately while preserving ≥1 GiB measured RAM reserve and ≤10.5 GiB GTT peak.

**Kill/hold:** If telemetry cannot establish ownership or high-water memory, hold placement conclusions and add instrumentation. Reject any candidate violating memory reserve; no NPU routing decision until a comparable baseline exists.

**Dependency:** None. Gates all placement and NPU choices.

### P1 — Vulkan NVFP4 `.scale` support (in progress: `vk-nvfp4-scale`)

**Scope:** Implement the weight-scale semantics for NVFP4 `MUL_MAT_ID` `src[3]` in Vulkan. Cover scale layouts actually emitted (per expert), view/offset handling, negative expert IDs, decode and prefill, and K=1152/2304. Explicitly reject unsupported activation-scale `src[4]`; ensure fusion cannot skip or misbind scaling.

**Acceptance:** New coverage to add: backend CPU-reference parity for n=1/8/9/32, scale views/offsets and negative IDs; quality harness/artifact implementing repo G-K3 (mean KLD ≤0.003, dppl ≤+0.3%, top-1 ≥98.5%); backend graph logs/counters proving scaled expert ops execute Vulkan. GTT with KV/scratch requires P0 high-water instrumentation. V1 implementation evidence so far: `test-backend-ops -o MUL_MAT_ID -b Vulkan0` 1264/1264 and `-o MUL_MAT -b Vulkan0` 2709/2709 pass; real-model tok/s and model execution confirmation are pending [VULKAN_SCALE](../../bench/inkling/VULKAN_SCALE.md).

**Kill:** Any wrong-scale route, parity failure, unsupported graph accepted, or selected placement exceeding 10.5 GiB peak GTT. Retain CPU fallback if killed.

**Dependency:** P0 identifies the comparable workload and memory instrumentation; P1 correctness can proceed while P0 captures baselines, but placement claims wait for both.

### P3 — API v3 backend safety (in progress)

**Scope:** Close API v3 buffer/base-access and zero-size allocation hazards; preserve API v2 build. Ensure no spurious XRT BO for zero-size probes and correct multi-buffer behavior above 2 GiB. Guard NVFP4 API-v3-only types.

**Acceptance:** Add named zero-size probe and >2 GiB multi-buffer tests, and run CTest in separate configured v2 and v3 build directories (commands/artifact paths to be recorded). Python memory-limit claim is removed pending evidence for an enforcing repository harness; API safety is a prerequisite, not a performance result.

**Kill:** Any v2 regression, invalid base pointer/assertion, or unintended zero-size device allocation blocks NPU integration.

**Dependency:** Independent safety prerequisite; required before any proposed NPU path.

### W5 — Cohercer Inkling preset (in progress)

**Scope:** Correct build/worktree selection, mmproj detection, model/profile selection, memory estimate based on measured placements (weights, KV, compute, mmproj, host RSS/pinned allocations), and OpenCode harness model entry. Keep defaults tied to measured winner; no default NPU mode absent a qualifying NPU result.

**Acceptance:** Preset reproduces selected P0 flags; estimator compares the same named memory domains against instrumented measured peaks (10% tolerance); Python suite and OpenCode smoke invocation/artifact must be named when wired. Qwen v2 preset identifier and smoke command must be recorded before that sub-gate is considered passable.

**Kill:** Wrong llama.cpp build, estimator error >10%, OOM/margin breach, or tool-use regression blocks shipping preset.

**Dependency:** May implement plumbing now; finalize values only after P0/P1 and any later winning route.

### Gated P2 — Loop-aware Vulkan placement

**Scope:** After P1 and P0, place blocks 6–17 expert tensors on Vulkan only if measured high-water demonstrates fit with other actual allocations. Then tune dense tensors and cold experts by measured marginal benefit; use `-ot` only after confirming physical tensor mapping.

**Acceptance:** Three repeatable pp512/2K/8K and tg128 measurements; per-tensor ownership; ≤10.5 GiB GTT, ≥1 GiB RAM headroom; no repeated multi-GiB expert copies, proven by new copy counters or a named profiler artifact; fixed OpenCode task fixture, three or more runs, median improves by a predeclared threshold without >5% median decode regression.

**Kill:** Any memory breach, paging, repeated large copies, parity issue, or >5% decode regression without target-workload win.

**Dependency:** P0 + passing P1.

### Gated P4 — Conditional bounded NPU feasibility experiment

**Scope:** Only if P0/P1 show hot experts remain CPU-bound because they cannot safely fit GTT, and a bounded XDNA-host subset has measured RAM/locked-memory headroom. First prove one scaled NVFP4 shape on real silicon, including K=1152 and K=2304, exact scale/expert semantics, safe aligned loads, and transfer/dispatch costs. Then only consider T1 `MUL_MAT_ID` execution with per-expert occupancy gating, `src[3]`, -1-row zeroing, explicit fallback counters, and profile prerequisites. No assumption that T1 runlist exists; no Q8_0 kernel in this phase.

**Acceptance:** All proposed silicon coverage and dispatch counters are new tooling/coverage work: use a non-swallowing real-silicon command at K=1152/2304, record T1 dispatch >0, CPU fallback=0 for target op, parity, and transfer/dispatch/kernel latency. Only after Stage A passes, compare 3+ matched runs against best measured P0/P2 route. Interactive profile: fixed 8K/12K prefill median gain ≥15%, tg128 median no worse than 3%, equal total-package power cap (collector is a P0 instrumentation prerequisite), GTT ≤10.5 GiB, RAM headroom ≥1 GiB, no faults. A separately declared batch-prefill profile may apply the ≥15% prefill gate without claiming decode parity.

**Kill:** Any silicon/numerics failure, hidden CPU fallback, insufficient RAM margin, fault/OOM, or failure of the end-to-end speed/decode/power gate ends NPU work for this model. No broad bundle/profile expansion.

**Dependency:** P0, passing P1, P3, and measured NPU-host eligibility. If activated, implement one kernel/shape at a time before T1 MoE routing.

### Gated P5 — Preset finalization and live validation

**Scope:** Finalize W5 from the measured winner; run cohercer serve and a real OpenCode file-read/edit/test task. Record tok/s, dispatch/fallback counters, faults, temperatures, GTT and RAM.

**Acceptance:** Fixed OpenCode task fixture/prompt, harness command and output artifact path are new work to specify; run at least three times and separately report manual task success. Do not treat this smoke test as P4 quantitative validation. Configuration matches measured flags; no faults or memory margin breach; NPU remains off unless P4 passed.

**Kill:** Startup selects wrong build/configuration, tool task fails, or live resource/quality gate regresses; do not ship that preset.

**Dependency:** W5 plumbing plus selected P0/P2 configuration; P4 only if NPU path selected.

## Decision table (V1 and measurements)

| V1 `.scale` result | P0/P2 placement and benchmark result | Action |
|---|---|---|
| Passes correctness | Hot set and required state fit ≤10.5 GiB; RAM reserve holds; measured workload improves | Prefer measured Vulkan placement. Continue W5/P5. Do not infer any tok/s range; publish measured medians. |
| Passes correctness | Fits, but slower/equal to CPU_REPACK | Retain fastest safe CPU_REPACK/Vulkan configuration; no NPU based on speed alone unless capacity pressure has independently measured value. |
| Passes correctness | Does not fit GTT | Reduce Vulkan residency and remeasure; consider bounded P4 only under RAM and silicon gates. |
| Fails correctness | Any | Revert/disable scale route; use CPU fallback for NVFP4. No Vulkan hot-expert assumption; P4 requires a separate explicit case and all gates. |
| P1 passes; P4 clears all applicable gates | NPU experiment clears every P4 gate | Ship only the measured bounded subset; state whether the profile is interactive or batch-prefill; no shared Vulkan/XDNA weight claim. |
| Any | Any placement violates GTT/RAM, quality, or decode constraints | Reject that configuration; reduce residency or retain safe baseline. |

## Remaining disagreements and unknowns

- Vulkan hot-set feasibility: nominal 6,552 MiB experts do not establish fit; X4's 686 MiB remainder uses an inconsistent ~2.9 GiB Q8-attention quantity. Correct tensor accounting gives 652.64 MiB Q8 attention, but leaves other weights and scratch uncounted. Actual per-domain high-water is decisive.
- Placement root cause for the old 36.7 t/s run: `.scale` rejection demonstrably makes NVFP4 CPU-ineligible for Vulkan; 48-slot `-ngl 32` placement also places many logical slots on host. The relative contribution awaits P0/P1 rerun.
- CPU_REPACK vs XDNA_Host for cold experts; exact `-ub` choice (512 vs 2048); whether a bounded NPU subset can beat best Vulkan/CPU; package power/energy instrumentation. All remain measurements, not assumptions.
- Mode 2b shared allocation is cut from this plan: no current platform/import/coherency evidence or bounded need. Reopen only after a concrete capability probe.
- Q8_0 attention offload, Q5_K NPU work, LM head, broad NPU kernels, and broad profile expansion are cut from current scope. Preserve a deferred conditional host-resident batch-prefill NPU profile as a separate use case; it makes no interactive-suitability or decode-parity claim and requires its own quality, memory, power and prefill benefit gates. The current T1 path has no `MUL_MAT_ID` bundle route; no demonstrated runlist-based T1 path. [X2](review/X2-crosscheck-L2.md), [X3](review/X3-attack-L3.md)
- Accuracy gates: use repo G-K3; v1's 63/64 greedy and 0.5% perplexity thresholds are not the controlling criteria. Benchmark directory is `bench/inkling/` for this work; existing `ggml-xdna/benchmarks/` remains the general benchmark home. [LEDGER rows 76, 91](review/LEDGER.md)

## Raw tok/s optimization todo (after a stable measured configuration)

- Measure speculative decoding with the Inkling draft model and any shipped MTP path.
- Tune cold/hot expert placement and caching only against measured decode and prefill.
- Check Vulkan FA/fused ops and tune batch/ubatch with GTT and decode measurements.
- Measure prompt/slot cache reuse for OpenCode's system prompt.
- Compare q8_0/q4_0 KV only if KV traffic/capacity is limiting; preserve quality gates.
- Measure package-power caps and thermals; compare engines only with matched quality/workload.


## Review log

X7 FIX sections checked against the plan, LEDGER, X3/X4 reviews and current benchmark artifacts.

1. Settled facts — **Adjusted**: historical rates are explicitly diagnostics, scope-limited; Vulkan scale now cites implementation evidence and T1 wording is narrowed.
2. Memory — **Applied**: corrected interpretation of X4's 2.9 GiB assumption versus LEDGER row 34; clarified named buffer configuration and capacity wording. Header-only recomputation was not available in the supplied workspace, so retain the ledger range pending a reproducible GGUF header audit.
3. P0 — **Applied**: collectors/counters absent from identified artifacts are explicitly instrumentation work; medians and raw artifacts required.
4. P1 — **Applied**: identifies new quality harness/graph-counter work; records actual Vulkan backend test counts and pending real-model benchmark.
5. P3 API v3 — **Adjusted**: requires separate v2/v3 builds and named safety tests; removed unsupported 250 MiB limit.
6. W5 — **Adjusted**: estimator domains and missing executable smoke/preset identifiers are prerequisites, not existing acceptance evidence.
7. Gated P2 — **Applied**: copy proof requires new counters/profiler; fixes workload repetition/statistic.
8. Gated P4 — **Applied**: staged silicon and end-to-end gates; preserves distinct batch-prefill option without interactive decode claim.
9. Gated P5 — **Applied**: smoke test requires fixed fixture, command and artifact; separated from quantitative P4.
10. Decision table — **Applied**: distinguishes slower/equal fit, capacity failure and passing P1/P4.
11. Remaining unknowns — **Applied**: adds X4's deferred conditional host-resident prefill-only profile; runlist wording cites X3 as well.
