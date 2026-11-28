# Local Admin Agent — Build Plan

Nov 3, 2026 · @Cold Soldier

## Goal and constraints

Build a local "admin" agent that holds all of my work context, makes the routine calls itself, and asks a cloud model only sanitized, generic questions. Nothing raw leaves the laptop.

- **Hardware:** Ryzen AI 7 350 laptop, 24 GB shared RAM, Radeon 860M iGPU (Vulkan), XDNA2 NPU. No V100, no dGPU.
- **OS:** Arch Linux.
- **Runtimes:** llama.cpp on Vulkan for the iGPU; FastFlowLM (FLM) via Lemonade for the NPU. The `ryzenai` hybrid backend is Windows-only.
- **Bottleneck:** memory bandwidth, not compute. Measured \~19 tok/s on a 4B on both NPU and Vulkan.
- **Weight changes:** no training loop. Use forward-pass-only edits (control vectors, baked direction edits) on Vulkan models. NPU models stay stock.
- **Thermals:** cap package power around 25–30 W. Generation speed barely drops when capped.

## Architecture

The brain runs locally and does the work; the NPU handles the always-on small jobs; the cloud only ever sees a sanitized question.

&#91;embedded content: admin agent architecture · 6 parts\]

Every outbound request passes the scrub, the NPU mod and your approval, and only generic advice comes back to the brain.

| Role | Model | Engine | Always on |
| --- | --- | --- | --- |
| Brain: plan, decide, execute | Qwen3.6-35B-A3B @ IQ3 | iGPU (Vulkan, llama.cpp) | yes |
| Mod: flag leaks, light rewrite | LFM2.5-1.2B | NPU (FLM) | yes |
| Embedder for RAG | Embedding-Gemma-300M | NPU (FLM) | yes |
| Advisor for hard reasoning | frontier API model | cloud | on demand |
| Hands | allowlisted tools and scripts | CPU | on demand |

## Memory budget

The brain gets about 17.3 GB once the system is capped at 5 GB and the small NPU models stay resident. Swap absorbs the desktop, never the model.

| Slice | Size (GB) | Where | Notes |
| --- | --- | --- | --- |
| Firmware reserve | \~0.7 | — | set the UMA frame buffer to minimum in BIOS |
| System + desktop | 5.0 | CPU | capped with a systemd slice; zram then a disk swapfile behind it |
| Mod: LFM2.5-1.2B | \~0.7 | NPU (FLM) | always resident |
| Embedder: Embedding-Gemma-300M | \~0.3 | NPU (FLM) | always resident |
| Brain weights | \~13.4–14.8 | iGPU (Vulkan) | see model options below |
| Brain KV cache + compute buffers | \~1.9 | iGPU (Vulkan) | q8 K / q4 V, flash attention on |

Sizing rule for any quant:

```latex
\text{size (GB)} \approx N_{\text{params}}(\text{B}) \times \frac{\text{bits per weight}}{8}
```

| Brain option | Quant | Weights (GB) | Expected speed | Use |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B (hybrid MoE, \~3B active) | IQ3\_XXS / IQ3\_S | \~13.4–15 | \~15–20 tok/s | default brain |
| Qwen3.8-27B (dense) | IQ4\_XS | \~14.8 | \~3 tok/s | slow background planning only |
| Qwen3.8 MoE (not released yet) | \~IQ4 | — | — | swap in when it ships |

## Benchmark log

Paste existing scores into the empty cells; each row feeds a decision gate below. The 4B row is already measured.

| Test | Model | Engine | Prefill (tok/s) | Decode (tok/s) | Peak temp (°C) | Power cap (W) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline decode | Qwen3.5-4B | NPU (FLM) |  | \~19 | \~80 | uncapped |
| Baseline decode | Qwen3.5-4B | Vulkan + CPU |  | \~18–19 | \~80 | uncapped |
| Prefill, 8K prompt | Qwen3.5-4B | NPU (FLM) |  |  |  |  |
| Prefill, 8K prompt | Qwen3.5-4B | Vulkan, -ngl 99 |  |  |  |  |
| Capped run | Qwen3.5-4B | Vulkan, -ngl 99 |  |  |  | 25 |
| Brain | Qwen3.6-35B-A3B IQ3 | Vulkan |  |  |  | 25 |
| Mod | LFM2.5-1.2B | NPU (FLM) |  |  |  |  |

How to measure:

```bash
flm run qwen3.5:4b long_prompt.txt          # toggle /verbose for prefill and decode tok/s
llama-bench -m model.gguf -p 8192 -n 128    # Vulkan prefill and decode
watch -n1 sensors                           # temperature
amdgpu_top                                  # iGPU load, confirms which engine is working
```

**Decision gates**

1. NPU prefill at least 2–3× Vulkan prefill, or clearly cooler at equal speed → the hybrid research track is worth scoping.
2. NPU prefill roughly equal to Vulkan → drop the hybrid track; slot caching covers prefill.
3. Capped decode within \~10% of uncapped → keep the 25 W cap permanently.
4. Brain decode under \~10 tok/s → drop to a smaller quant or a smaller MoE before building agent loops.

## Phased plan

Seven phases, each with an exit test. Don't start a phase until the previous one passes.

**Phase 0 — System setup**

- [ ] BIOS: UMA frame buffer to minimum (512 MB or auto)
- [ ] Kernel cmdline: `ttm.pages_limit=5242880 ttm.page_pool_size=5242880` (\~20 GB GTT); confirm with `vulkaninfo`
- [ ] zram (zstd, ram/4, priority 100) plus an 8 GB disk swapfile at priority 10; `vm.swappiness=180`
- [ ] Cap the desktop: `systemctl set-property user-1000.slice MemoryHigh=4.5G MemoryMax=5G`
- [ ] NPU stack: kernel 7.0+ or `amdxdna-dkms`, memlock unlimited, IOMMU on; `flm validate` passes
- [ ] Power cap with `ryzenadj` around 25 W

* Exit: `flm validate` passes, Vulkan heap shows \~20 GB, desktop stays under 5 GB with a browser open.

**Phase 1 — Benchmarks**

- [ ] Fill every row of the benchmark log
- [ ] Apply decision gates 1–4

* Exit: brain model and quant chosen; hybrid track marked go or drop.

**Phase 2 — Brain and tool calling**

- [ ] Brain as a systemd service: `llama-server --jinja -ngl 99 -fa on -ctk q8_0 -ctv q4_0 --mlock --slot-save-path`; `MemorySwapMax=0`, `OOMScoreAdjust=-900`
- [ ] Pass tools through the OpenAI `tools` field; thinking off for execution steps
- [ ] Try Qwen Code or opencode as the harness before writing a custom loop

* Exit: brain runs `ls`, reads a file and edits a file reliably across 20 attempts.

**Phase 3 — Memory and context**

- [ ] RAG index over repos and notes, embeddings on the NPU (Embedding-Gemma-300M)
- [ ] `project_state.md` as long-term memory; the brain appends durable decisions
- [ ] Stable prompt prefix first (system prompt + state summary) for prompt caching
- [ ] Compaction at \~70% context: summarize, write facts to the state file, reset
- [ ] Truncate or grep build logs and tool output before they enter context
- [ ] Optional: load the project as a \~100K prefix once and save the slot to disk

* Exit: a fresh session answers 10 project questions correctly using retrieval and the state file.

**Phase 4 — Privacy gate (the mod)**

- [ ] Brain writes outbound requests through a JSON schema or GBNF grammar: problem class, abstract setup, question, constraints; no free-text field
- [ ] Deterministic scrub: regex for IPs, paths, emails, hostnames, part numbers; a denylist of project, IP-core, client and repo names
- [ ] Mod (LFM2.5-1.2B on NPU) returns constrained JSON: leaky flag, suspect spans, rewrite
- [ ] Leaky → bounce back to the brain; clean → scrub again → manual approval → cloud
- [ ] Cloud advisor receives only the sanitized question, no project context

* Exit: leak rate and over-clean rate measured on 50 real queries, both acceptable to me.

**Phase 5 — Weight adjustment (forward-pass only)**

- [ ] Write 50–100 contrastive pairs (leaky vs generic) using invented projects, never real data
- [ ] `llama-cvector-generator` on the brain; apply with `--control-vector-scaled`, tune the scale
- [ ] Optional: bake the direction into the GGUF weights
- [ ] Re-run the 50-query eval and compare with Phase 4

* Exit: leak rate drops without the over-clean rate rising.

**Phase 6 — Execution and hardening**

- [ ] Tool allowlist; destructive commands need my approval
- [ ] Log every outbound request locally for audit
- [ ] One week of daily use; note failures in `project_state.md`

* Exit: a week of real work with no leak and no destructive surprise.

## Research track: NPU prefill into llama.cpp

Only start this if decision gate 1 passes. The payoff is faster or cooler prefill on fresh long prompts; slot caching already removes repeated prefill.

Why it isn't available off the shelf: FLM and llama.cpp use different weight formats, kernels and KV layouts, and neither can export or import the other's KV cache. AMD's own NPU+iGPU hybrid exists only in the Windows `ryzenai` backend.

| Step | Difficulty | Work |
| --- | --- | --- |
| 1. llama.cpp accepts an injected KV cache | easy | glue on top of llama.cpp's existing state save/load APIs |
| 2. NPU prefill kernels in IRON / mlir-aie | hard | matmul and attention for one model and quant, tiled on the AIE array, from scratch since FLM kernels are closed |
| 3. Numerical match between steps 1 and 2 | hardest | layer-by-layer tensor comparison until decode output is correct |
| 4. Orchestration and benchmarks | easy | router, timing, temperature logs |

Working mode: Claude writes the code, I run it on the laptop and send back errors and tensor dumps. Estimate: weeks for a prototype on one model, a couple of months to make it solid.

- [ ] Gate 1 result recorded in the benchmark log
- [ ] Pick one small target model with a stable architecture
- [ ] Step 1 prototype: load a saved KV blob back into llama.cpp and get identical output

## Risks and open questions

The biggest risk is a leak through the mod; the deterministic scrub and manual approval are the real defense, not model size.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Mod misses a project-specific name | data leaves the laptop | denylist kept current; scrub runs before and after the mod; I approve every request |
| Over-cleaning | cloud gives generic, useless advice | measure the over-clean rate; re-ask with more abstract detail |
| Brain fails at long agentic loops | tasks stall or go wrong | narrow tools, approval on destructive actions, escalate planning to the cloud |
| Arch `ollama-cuda` or llama.cpp build lacks a backend | silent CPU fallback | check `amdgpu_top` during runs; use `-ngl 99` |
| RAM pressure from desktop plus models | swapping, slow tokens | slice cap, `--mlock`, `MemorySwapMax=0`, watch for double residency (`--no-mmap`) |
| Thermal throttling | lower prefill speed | 25 W cap, cooling stand for long sessions |
| Long-context recall drops in mid/small models | brain misses facts in a 100K prefix | RAG still pulls exact chunks per task |

Open questions:

- [ ] Does FLM accept a fine-tuned or edited Qwen3.5 or LFM checkpoint? Ask in the FastFlowLM GitHub issues or Discord.
- [ ] What is Qwen3.8-Flash-Next's parameter count and active size? If it's a small MoE, it may replace the brain.
- [ ] Which exact names, cores and clients go on the denylist?
- [ ] Is a cloud GPU for one hour acceptable if the training data is entirely synthetic?
