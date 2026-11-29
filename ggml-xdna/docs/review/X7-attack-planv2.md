# X7 adversarial review: inkling2_npu_plan_v2

Review in progress. I am checking cited source text, budget arithmetic, available measurements, and scope/gates against X3/X4.

## Findings by section

### Settled facts — FIX (3 citation/scope corrections)

1. The baseline paragraph cites only `BASELINE.md`, but the exact 5.45–5.87 decode and 36.7 prefill rates are inherited from the historical run cited in the ledger/X3, while BASELINE explicitly says the controlled pp512/tg128 matrix is absent. State explicitly that these are historical diagnostics, not controlled benchmark baselines. Suggested replacement: “Historical diagnostics report 5.45–5.87 decode tok/s, 36.7 tok/s at the recorded 8.4K prefill, and about 6.9 GiB GTT. They are not controlled pp512/tg128 comparisons; matched peak RSS/GTT are unavailable. No XDNA T1 dispatch occurs in the inspected diagnostic run. [BASELINE]”
2. “Vulkan currently rejects weight-scale ops” citation to BASELINE alone does not prove the implementation rule; cite `review/V-vulkan-nvfp4-scale.md` §1/§4 or X1 plus the source path. Also, XDNA “has no T1 MUL_MAT_ID engine” is broader than observed code: precise wording is “the current T1 path has no MUL_MAT_ID bundle route.” Cite X3/X1 source audit.
3. “Weights total roughly 15.46–15.47 GiB” and GTT/host capacity are LEDGER rows 31–33; inline cites row 32 and row 33 explicitly. “22.76 GiB cited usable” is ledger, not a measured free-memory figure; label as reported capacity, not reserve.

The remaining settled facts are broadly supported by the cited review/ledger evidence, with a scope caveat: “No XDNA T1 dispatches occur today” should say “in the inspected Inkling diagnostic,” as BASELINE itself does.

### Memory budget and feasibility — FIX

Arithmetic audit: 20×546=10,920 MiB; 12×546=6,552 MiB; 10,752−6,552=4,200 MiB; 11,651.6−10,752=899.6 MiB (~0.88 GiB); 6,552+(637–645)+544=7,733–7,741 MiB; remaining 3,011–3,019 MiB. Those numbers are internally correct. But “X4's separate 686 MiB figure uses a different Q8 attention accounting (~2.9 GiB)” is factually confused: X4 derives 686 MiB from hot experts + 2.9 GiB attention + 544 MiB KV (10,066 MiB total); it is not a different accounting of Q8 attention tensor bytes. Replace with: “X4's 686 MiB remainder assumes 2.9 GiB of Q8 attention; ledger row 34 gives a conflicting 0.637–0.645 GiB tensor total. Recomputing with that tensor total yields 3,011–3,019 MiB after the listed hot experts, attention and KV, before all other tensors/scratch.”

“Q8 attention ~637–645 MiB” should cite disputed ledger row 34 and preserve it as a range, as done. The row “Observed -ngl 99 model buffers CPU 10,935.02 + Vulkan0 4,425.30 + Vulkan_Host 469.31 MiB” is a specific cohercer configuration from BASELINE, not generic `-ngl 99`; clarify configuration name, since BASELINE distinguishes stock Vulkan (Vulkan0 5,518.80) from cohercer `--n-cpu-moe 14` (4,425.30). The memory table's stated “leaves X for whichever ... actually land in GTT” is right as conditional accounting; do not describe the 544 MiB KV as GTT-resident unless measured there.

### P0 — FIX

Good prerequisite and measurable core throughput matrix. Missing an explicit tool/source for GTT high-water, RSS, locked memory, temperature and *total APU package* power: X3 notes these are not exposed consistently and package power collector is unidentified. Add exact command(s)/files or mark those metrics “instrumentation to add before this acceptance can pass.” Three repeats are a reasonable minimum, but define median as the decision statistic and same power/thermal conditions. “No paging” is not directly testable from llama-bench alone; name OS counters/logs. `-b/-ub`, CPU_REPACK/pageable and multiple placements enlarge a matrix considerably; require artifact per config, and don't call telemetry available merely because requested.

### P1 — FIX

Scope aligns with V and X4; correctness matrix is solid but these acceptance tests do not exist today in `test-backend-ops` (X2 explicitly says expanded Vulkan scale cases are missing). `ggml-xdna stats` cannot prove Vulkan dispatch: require backend graph logs/counters. “model logits/perplexity within repo G-K3 gates” is underspecified; X3 says the repo gate is described but not a turnkey harness here. Name the command/artifact or make adding the quality harness a prerequisite. GTT “with KV/scratch” is measurable only after instrumentation identified in P0. Do not gate correctness implementation on P0; draft appropriately separates correctness from placement claims.

### P3 API v3 — FIX

Risks are evidence-backed (LEDGER rows 85–89), but plan gives no concrete test names/commands for zero-size probes or >2 GiB buffers, and generic “CTest both v2/v3” does not ensure a configured build for each API version. Add the exact targeted tests to implement/run and name the two build dirs/configurations. Python suite’s 250 MiB limit is not evidenced by the requested files; cite the repository harness/config that enforces it or remove the number. Treat P3 as API safety checks before NPU integration, not as a measured performance gate.

### W5 — FIX

Useful work, but acceptance claims “Python suite within 250 MiB” and “OpenCode tool task completes” need executable invocation/artifact names. The 10% estimator comparison requires a defined measured peak and estimator inputs by domain, otherwise two different quantities may be compared. “Qwen v2 preset” is not defined in this review scope. Specify the existing preset identifier and smoke-test command, or remove that acceptance item.

### Gated P2 — FIX

Placement gate is directionally correct. “No copies of multi-GiB experts each forward” is not currently measurable with listed tools; need copy counters/profiling or replace with named profiler/artifact. “selected OpenCode workload improves” has no workload definition or minimum win, and can conflict with “without >5% decode regression”; specify fixed workload, repeated median, and hard win threshold. Vulkan support success plus lower model-buffer bytes does not establish GTT peak: keep measured per-domain high-water requirement.

### Gated P4 — FIX (fair conditional experiment, gate incomplete)

The plan retains the bounded, conditional NVFP4 route and cuts Q8_0, shared allocation and broad profile work; these match the X3/X4 intersection. P4 has concrete Inkling K sizes, quality/resource gates, prefill win (15%), decode limit (3%), power parity and no-silent-failure requirement. However, X3/X4 explicitly warn the silicon harness currently defaults to toy shapes and can swallow failures; “surface failures (no swallowed `|| true`)” helps but does not name harness/command or a testable successful dispatch counter. Also it conflates initial single-shape kernel feasibility with end-to-end routing: define staged gates (first prove one real silicon shape/scale/IDs and report dispatch+transfer latency; only then implement routing; then compare P4 end-to-end against best P0/P2). Gate’s “total package power policy equal” lacks sensor/tool; P0 must identify it or acceptance cannot pass. Existing tools do not implement the proposed tests; mark them as new instrumentation/coverage. Fairness: keep a separate prefill-oriented gate/profile because X4 says a prefill-only use case is valid; current P4 requires tg128 within 3%, which rejects it even when the target is batch prefill. Either explicitly scope P4 to interactive OpenCode only (and then decode gate is appropriate), or add a distinct batch-prefill result with no decode claim. Suggested replacement criteria: “Stage A: non-swallowing real-silicon test at K=1152 and K=2304, verify expected T1 dispatch counter >0 and CPU fallback=0 for the target op, parity G-K3, report transfer/dispatch/kernel time. Stage B only after A passes: 3+ matched runs against best measured P0/P2 route; interactive profile requires 8K and 12K prefill median gain ≥15%, tg128 median no worse than 3%, same total-package power cap, GTT ≤10.5 GiB, RAM headroom ≥1 GiB, no faults. A separately declared batch-prefill profile may use the ≥15% gate without claiming decode parity.”

### Gated P5 — FIX

Similar to W5, names real OpenCode task generically but not exact reproducible harness, prompt/task fixture, counters, or repetition. This is acceptable as a final manual smoke test only if its result is not confused with P4 quantitative validation. Add artifact path and fixed task protocol.

### Decision table — FIX

It has no row for “V1 passes correctness but is slower than CPU experts” except indirectly bundled with “does not improve vs CPU_REPACK”; spell this out. It also lacks a distinct “correctness passes, candidate exceeds GTT” outcome; current second row says hot set does not fit but blends capacity and speed. Recommended rows: (1) correctness pass + faster + fits => adopt measured Vulkan; (2) correctness pass + slower/equal but fits => retain fastest safe CPU_REPACK/Vulkan config; no NPU based on speed alone unless capacity pressure creates an independently measured value; (3) correctness pass + does not fit GTT => reduce Vulkan residency and remeasure, then consider bounded P4 only under RAM and silicon gates; (4) fails correctness => disable route and CPU fallback; (5) any resource/quality/decode violation => reject config. Remove or rewrite current row “Passes correctness | NPU experiment clears every P4 gate” because the V1 result column is not causally relevant to P4 pass (P4 itself requires passing P1, but decision row can say “P1 pass + P4 all gates”).

### Remaining disagreements and unknowns — FIX (one scope omission)

The plan correctly cuts Q8_0 NPU, Mode 2b/shared alloc, Q5_K, LM head, broad kernels/profile expansion, and does not revive the larger scope cut by X3/X4. However, X4 specifically retains the *option* of a prefill-only host-resident NPU profile as a separate conditional use case; this plan currently omits it and P4 requires decode parity. Add that as a deferred/conditional batch-prefill option, with no claim of interactive suitability. Claims about no T1 runlist and no demonstrated runlist-based path should cite X3/X2 or source, not X2 alone unless X2 says so.

## Summary

FIX count: 11 sections (Settled facts, Memory, P0, P1, P3, W5, P2, P4, P5, Decision table, Remaining unknowns). No CUT section required. Core arithmetic mostly holds; major issues are inaccurate 686 MiB narrative, citations/scope and measurement gates that ask for telemetry/tests without naming existing sources or acknowledging new instrumentation, plus the missing prefill-only conditional profile.
