# Offload engines (Strata, oLLM, AirLLM): what to take for cohercer, plan r1

Date: 2026-12-08. Branch `dev/v2-parallel`. Status: being written section by section. The skeptic debates it live in `offload_engines_debate.md`.

Inputs:
- `docs/v3_plan_r1.md` §6, `docs/v3_moe_npu_plan_r1.md`, `docs/v3_moe_npu_debate.md`.
- `docs/rust_qwen4_plan_r2.md` §4.4 and §7.
- `docs/notes/2026-12-06-*.md`.
- Code in `~/llama.cpp-qwen4` (`abc7f6f2`), read only.
- Primary web sources, listed in §2 and at the end.

Tags: [M] measured, with the report cited. [H] read in code, with `file:line`. [E] estimate, with the formula. [X] external claim, not reproduced here. [SPEC] untested. [U] unknown.

Question (user): "How can we take positives from engines like Strata and oLLM or AirLLM and include them in our use case to make cohercer better?"

## 0. Answer up front

1. **Most of what Strata does well is already in the llama.cpp tree we run. cohercer just does not use it.**
   - `~/llama.cpp-qwen4` has `--moe-cache-mib` and `--moe-cache-cpu-share` (`common/arg.cpp:2764,2774` [H]). That is a GPU cache of hot experts from host-resident MoE layers. It uses a recency+frequency policy. The CPU computes a chosen share of the misses. Prefill bypasses it. It has an O_DIRECT reader for experts that do not fit in RAM (`src/llama-moe-cache.cpp` [H]).
   - That is Strata's core design (Niko1221/Strata). Only Strata's router-lookahead prefetch is missing.
   - Work: wire it into cohercer (preflight must count it in GTT), then measure the hit rate. This needs no new engine. Its server baseline doubles as K-G1 (item 5).
2. **The tok/s ceiling on Qwen4 is small, and every expert-placement trick shares it.**
   - CPU-expert layers cost ~8% of tg at N=10 (CI 0.7–15%) [M-fit, wave 3; skeptic Baseline 0]. This holds for the moe-cache, KTransformers-style deferral, hotness placement and the NPU route alike.
   - Expected moe-cache gain: **tg −3% to +6%** [E]. It is still the cheapest lever we have not tried: a flag plus one guarded sweep.
3. **Streaming weights from the SSD (AirLLM, oLLM, LLM-in-a-flash) is dead for tok/s on this box.**
   - Dense 27b fully streamed: 42 s/token. Streaming only the ~2 GiB overflow: 5.4 s/token, i.e. 0.19 t/s vs 3.53 t/s in RAM [E, §3.1].
   - A single MoE expert miss from the 400 MB/s USB SSD costs 2.5 ms, about 1.7 layers of compute.
   - Their "fit a bigger model" claims become "pick a quant that fits in RAM". That is a model-file choice, not an engine feature.
4. **oLLM's KV-on-SSD is dead. Saving and restoring KV per prompt is worth wiring.**
   - Qwen4 KV is 0.33–0.49 GiB at 32k, because only 10 of 40 layers use attention. Paging it per token costs 1.3 s.
   - Restoring a saved 32k prefix takes ~1–2 s, against ~155 s of prefill. That is a TTFT win for repeated agent prompts.
   - llama-server already has `--slot-save-path`, `--cache-ram` and `--ctx-checkpoints`. The open question is whether qwen4exp's recurrent (GDN) state restores bit-exact. That is kill test K-S1.
5. **The "12% server-vs-bench gap" is probably not real. K-G1 checks it as part of K-C1's server baseline.**
   - The 14.65 t/s figure is the no-MTP arm of the Q7 MTP A/B (N=10). It used a different prompt and had no cold-cache or order control.
   - A warm guarded server at N=8, 4k gave **17.07 t/s** (Q6 §6.3 [M]). `llama-bench` gave 17.04 (`-nopo 0`) and 17.49 (`-nopo 1`) at N=8 (Q7 §6.4.1 [M]). At matched settings, the server is not 12% slower.
   - K-C1 needs an interleaved server baseline anyway. The ablations run only if that baseline shows a residual gap of ≥ 3%.
6. **Cheap page-cache ideas from Strata, oLLM and AirLLM (WILLNEED warm-up, readahead control, prefetch threads) help cold start and the first request, not steady state.**
   - The measured cold-cache penalty is tg 13.6 vs 17.1 t/s on the first request [M, Q6 §6.3].
   - A cohercer warm-up of the host-expert byte ranges removes it. It must run inside the guarded scope, so the page cache is charged to the right cgroup.
   - Steady-state decode already has ≲ 1 major fault per token [M, Q7 census]. Prefetch tricks have no steady-state value here.
   - Load runs at 230–260 MiB/s under MemoryHigh reclaim [M, census]. A load-phase-only MemoryHigh raise (T20) targets startup time.
7. **One unknown could be large: zero-copy Vulkan import of mmap'd weights on the iGPU.** Strata's Linux path does this.
   - In our tree, Vulkan reports `buffer_from_host_ptr = false` and `mmap_support = !is_integrated_gpu` (`ggml-vulkan.cpp:17603-17605` [H]).
   - If an imported host pointer does **not** count in `mem_info_gtt_used`, it is a no-sudo way around the 11.38 GiB GTT cap (MoE plan L6). If it does count, the idea is dead.
   - A no-model probe settles it (K-V1). It is ranked as a kill experiment, not as a lever.
8. **Router-lookahead prefetch, dynamic tiering beyond the upstream cache, and expert deferral are llama.cpp patches.** They are gated on the moe-cache sweep showing a real miss-upload share. Lookahead prefetch is deferred (WP-O12). Expert deferral is dropped (≤ 9% ceiling, not output-identical). KTransformers' AMX kernels do not transfer (no AMX here). PowerInfer and LLM-in-a-flash need ReLU-sparse models. FlexGen targets large batches. These last four are dropped for batch-1 interactive use.
9. **Today's deliverable is Wave 0 only: wiring, probes and code reads. None of it changes tok/s.** No one should report a speedup from Wave 0 (skeptic 12:31). Preconditions [M, this session]:
   - `sda` is absent: the ADATA SSD is unplugged, and the `~/models` Qwen4/9b/27b symlinks dangle. Every Qwen4 model-gated WP waits for it.
   - `/` (internal NVMe, Micron MTFDKCD1T0QGN) has 16 GB free (92% used), so the 25.5 GB Qwen4 file cannot move there without user action (D-O3).
   - Inkling is a regular file on that NVMe, but Inkling Q4_K_M stays banned.

## 1. Budgets every idea must beat

| Item | Value | Source |
|---|---|---|
| Qwen4-35B-A3B IQ2_M, N=10, ctx 32k | tg 16.29 t/s = **61.4 ms/token**; pp512 210.8 | [M] wave 1 run D |
| Same, 4k, N=8, `-nopo 1` | tg 17.49, pp512 228.6 | [M] Q7 |
| CPU-expert cost per host layer | 0.479 ms/token (wave 3 fit; CI 0.04–0.92); a second sweep gives 0.188 | [M-fit] wave 3; MoE debate A 23:09 |
| Cold first request | tg 13.62 vs 17.07 t/s warm; 4,685 majflt, 1.30 GiB read | [M] Q6 §6.3 |
| 27b dense Q4_K (15.66 GiB) | tg 3.53, pp 42.2 at ngl 36; guard shortfall ~2.0 GiB at any ngl | [M] orchestration note; wave 3 §1 |
| ADATA USB SSD (ntfs3, uas) | 400 MB/s seq O_DIRECT; 4K QD1 5,043 IOPS (p50 0.195 ms); QD16 33,894 IOPS | [M] Q6 §2 |
| Internal NVMe (Micron, ext4 `/`) | read speed unmeasured; 16 GB free | [U]; `df` [M] |
| GTT | cap 11.38 GiB, stop line 10.88 | [H] |
| UMA | 22.75 GiB; launch budget 18.25 (§7.1 of the Rust plan) | [H] |

Byte model for one Qwen4 decode token [E, MoE plan §2]:
- Dense 1.36 + output head 0.50 + active routed experts ≈ 0.32 GiB, about 2.2 GiB in total. At 61 ms per token that is ~38 GB/s, so decode is mostly latency and dispatch bound, not bandwidth bound.
- One routed expert (gate + up + down, iq2_s) = 3 × 335,872 B ≈ **0.96 MiB**. A layer holds 256 of them, 0.240 GiB.
- One expert miss served from the USB SSD = 0.96 MiB ÷ 400 MB/s ≈ **2.5 ms**. That is ~1.7 layers of total per-layer compute (61.4 / 40 ≈ 1.5 ms).
- At the measured 34k IOPS (QD16), 4 KiB-granular reads reach about 140 MB/s at best. So expert misses are bandwidth bound at 400 MB/s, not IOPS bound.

Comparator rule (adopted from skeptic Baseline 0): "fits model X" is not a win. A trick wins only if its tok/s beats (a) a smaller quant of X that fits with zero SSD I/O, and (b) the next model that already runs: Qwen4 at 16.3 t/s.

## 2. The engines (primary sources)

### 2.1 Strata (Niko1221/Strata), the relevant "Strata"

Two projects share the name:
- **Niko1221/Strata** is the relevant one. It is a local MoE engine "built with parts of llama.cpp / ggml (MIT)" and runs on CUDA and HIP.
- **ro99/strata** is a separate project. Its NVMe tier is "I/O-dependent, 38.6 s/step" for Kimi-K3, and its scheduler is "not yet built" (skeptic 12:22). This plan uses it only as a footnote.

What Niko1221/Strata does. All of this is from its docs, `README`, `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md`, `docs/STRIX_HALO.md` and `docs/COMMUNITY_BENCHMARKS.md`, and all of it is [X], self-reported:

| Technique | Detail |
|---|---|
| Three-tier experts | VRAM holds attention, routers, shared experts, "an expert cache that fills the rest of VRAM with the most-used experts". RAM holds "all … experts, pinned". SSD is used in low-RAM modes. |
| Hybrid miss handling | "The CPU computes the experts that are not on the GPU in place, at the same time as the GPU works on the cached ones." `--pcie-frac` sets the share of misses that are uploaded instead. |
| Adaptive tiering | Decayed per-expert counts. RAM tier: promote at a count of 2 or more, demote below 0.5. VRAM swaps follow `--adapt-every`, `--adapt-swaps` (96 normally, 16 for tiny caches) and `--adapt-decay` (0.92 in the "mid" profile). Tiny caches (< 15% coverage) lost 13–22% of decode with the default rules. |
| Router lookahead prefetch | The io prefetch reads "the router-predicted ones of the next layers" (`STRATA_LOOKAHEAD_K`). The predictor's inputs and accuracy are not published. |
| SSD read path | Prefetch threads issue whole-blob `pread`s into the page cache, plus `madvise`/`posix_fadvise` WILLNEED. `--mmap-experts` and opt-in `MADV_SEQUENTIAL` read-ahead exist. Without read-ahead, a prompt can take "15,000 to 1,350,000" major faults per turn. |
| Unified memory (Strix Halo) | "The GPU's 'VRAM' is the GTT pool of the same RAM." Cache size = min(GPU free, OS available) − max(8 GiB, 8% of RAM). On Linux the expert arena is registered with the driver, and cached experts are computed "straight from the mapping". |
| Speculative decoding | The MTP layer drafts up to 3 tokens, with 2.4–3.2 tokens accepted per pass. Prompt-lookup drafts up to 5, "code edits 6–11% faster, other text unchanged". |
| KV | int8 by default. `q4_0` with a Hadamard rotation halves KV, at +8–12% perplexity on long documents. "KV streaming" keeps the full KV in RAM and only a resident window in VRAM (`--kv-resident 32768`), turned on from 64K context. |
| PLE n-gram table | A 28.8 GB table, "read a few rows per token through the OS cache" (memory-mapped). This is the same structure as Qwen4's 10.73 GiB `per_layer_token_embd`. |

Numbers that bear on us [X]:
- Qwen4-35B-A3B: 143.65 t/s on an RTX 3090 (UD-Q4_K_M). 59.2 / 57.8 / 42.0 t/s at 8K / 32K / 131K on Strix Halo 128 GB (UD-IQ4_XS, all experts resident).
- Cache coverage cost: R9700 32 GB, Qwen4 IQ2_S, 86.8 t/s with all experts in VRAM vs 67.4 t/s with `--expert-cache 1024`, which is −22%.
- SSD-streamed experts (low-RAM mode) used two NVMe drives in RAID0 or SATA, about 10× our USB bandwidth. A cold first run was 201.5 vs 681.9 t/s warm, which the report calls storage bound.

What does **not** transfer to us:
- HIP only. We run Vulkan on an 860M iGPU with 11.38 GiB GTT, not a 12–32 GB dGPU.
- "Pinned RAM holds all experts" assumes 64 GB or more of RAM.
- The SSD tier numbers assume ≥ 4 GB/s.

### 2.2 oLLM (Mega4alik/ollm)

Sources: README, `src/ollm/{kvcache,gds_loader,inference,qwen3_next}.py` on `main` [X].
- **Weights:** "Loading layer weights from SSD directly to GPU one by one." It uses kvikio/cuFile when available and plain reads otherwise. Layers run strictly load → compute → unload, with **no prefetch** in the code read.
- **KV DiskCache:** one file per layer (`layer_{i}.pt`, model dtype, no quantization). It is written once after prefill and re-read **every step for every layer**. Generated tokens stay in GPU memory.
- **Attention/MLP:** FlashAttention-2 with online softmax, and a chunked MLP to bound peak memory.
- **MoE (qwen3-next):** it loads only the routed experts (`expert_hit`) per forward pass and caches nothing across calls.
- **Speed [X]:** "qwen3-next-80B (160GB model) … 1tok/2s", hardware not given. Early README: ~20 min to first token and ~17 s/token, for Llama-8B at 100k context on an 8 GB 3060 Ti.
- **Positives worth taking:** (a) keeping KV off the accelerator when context is the binding constraint; (b) chunked prefill memory; (c) reading only routed experts. llama.cpp already has (b) through ubatch, FA and `-nkvo`, and (c) through mmap.

### 2.3 AirLLM (lyogavin/airllm)

Sources: README, HF blog 2023-11-30 [X].
- **Layer-wise:** it splits the model into per-layer safetensors and "only ever keeps one layer on the GPU at a time". "Every new token streams all layers from disk."
- **Prefetching:** "overlap the model loading and compute … 10% speed improvement" (v2.5; README says Llama2 class only).
- **Compression:** 4-bit or 8-bit block-wise weight quantization "for loading speed", claimed "up to 3x". This works because the bottleneck is disk.
- **Self-assessment:** "Not very suitable for interactive scenarios like chatbots", suited to offline jobs. No tok/s figure is published.
- **Positives:** prefetch overlap and smaller on-disk bytes. For us the second becomes "choose a smaller GGUF quant", and the first only matters if a disk read sits on the critical path.

### 2.4 Related designs

| Design | Mechanism | Source [X] | Transfers? |
|---|---|---|---|
| llama.cpp upstream moe-cache | Device cache for host-resident experts (ClassLRU/CRF), CPU computes a share of misses, prefill bypass, O_DIRECT reader | `~/llama.cpp-qwen4/src/llama-moe-cache.{h,cpp}` [H], #33698 (2026-12-06) | **Yes. Already built; cohercer must wire it.** |
| KTransformers (SOSP'25) | CPU/GPU hybrid MoE, AMX/AVX-512 expert kernels, CUDA graphs, Expert Deferral (not output-identical) | SOSP25-chen.pdf | Kernels no (no AMX; iq2_s has no repack). Deferral capped at ~8% and needs a KLD gate |
| Mixtral offloading (Eliseev & Mazur) | LRU expert cache + speculative expert prefetch from the next layer's gate | arXiv 2312.17238 | Prefetch only matters if misses are slow. Same as lookahead, gated |
| Pre-gated MoE / ProMoE / HOBBIT | Predict next-layer experts early; mixed precision for misses | arXiv 2308.12066, 2410.22134, 2411.01433 | Same gate. HOBBIT's "low-bit for misses" is interesting but needs a second expert copy (RAM we lack) |
| LLM in a flash | Windowing, row-column bundling, sparsity predictor, ReLU FFNs | arXiv 2312.11514 | No: SwiGLU iq2_s experts are not row-sparse. The PLE row reads are the one analogue, and upstream already marks lazy ranges `MADV_RANDOM` (`llama-mmap.cpp:746-747` [H]) |
| PowerInfer / PowerInfer-2 | Hot/cold neurons, ReLU sparsity | arXiv 2312.12456, 2406.06282 | No: needs sparsified, retrained models |
| FlexGen | LP-searched offload policy, zig-zag schedule for big batches | arXiv 2303.06865 | Not for batch 1. Its cost-model-driven policy search maps onto the cohercer preflight (WP-O7) |
| Speculative decoding (MTP, n-gram) | Amortize weight reads over several tokens | Strata docs; MoE plan L1/L2 | Yes. Already MoE plan L1/L2; Strata's MTP n=3 is a data point for the L1 sweep |

## 3. Technique → our setup

### 3.1 Arithmetic behind the verdicts

**Dense layer streaming (AirLLM, oLLM) on 27b** [E]:
- Full stream: 16.8 GB ÷ 0.4 GB/s = **42 s/token**.
- Overflow only: about 2.15 GB re-read each token = **+5.4 s/token**, so 0.17–0.19 t/s against 3.53 t/s today.
- A cyclic scan bigger than the cache defeats LRU (skeptic 12:22). The real figure is closer to the full stream than to the overflow-only one.
- On internal NVMe at an assumed 3–5 GB/s (unmeasured, K-N1), the overflow costs +0.43–0.72 s/token. tg drops from 3.5 to about 1.0–1.4 t/s.
- **Dead.**
- The AirLLM "compression" positive becomes a smaller 27b quant that fits (D-O1). It has to beat today's 3.53 t/s.

**MoE expert misses to the SSD (Strata low-RAM, oLLM MoE, upstream direct I/O)** [E]:
- On USB, one miss costs 2.5 ms. To stay inside the 0.48 ms CPU-layer cost, the miss rate must be ≤ 2.4% per layer-token. Over a whole token, the SSD budget is ~24 MB, about 3 fully missed layers (skeptic 12:22).
- Qwen4 IQ2_M does not need this: the N=10 host experts (2.55 GiB) stay in page cache. It would only matter for a model or quant whose host experts exceed free RAM:
  - Qwen4 IQ3_XXS or larger.
  - Inkling Q4_K_M, which is banned.
- **Dead on USB.** Re-check on internal NVMe only after K-N1, and only against the comparator rule.

**KV** [E]:
- Qwen4 attention KV is 10 layers × 2 heads × 512 × 1.0625 B = 10.9 KiB/token: 0.33 GiB at 32k, plus the indexer and 63 MiB of GDN state (Rust plan §4.4).
- Paging it per token (oLLM) costs 0.5 GB ÷ 0.4 GB/s = **1.3 s/token**. **Dead.**
- KV q4_0 instead of q8_0 saves ~0.16 GiB at 32k, i.e. 0.7 of one expert layer, which is ≤ 0.35 ms/token. It is only worth it in a 128k preset (~0.65 GiB saved). Upstream already rotates quantized KV (`llama-context.cpp:2950` comment [H]). Strata reports +8–12% PPL on long documents [X]. Low priority, quality gated.

**moe-cache at equal GTT** (Strata core, upstream flag) [E]:
- The comparison is baseline N=10 (80 host expert-uses per token, all on the CPU) against N=14 plus a ~0.96 GiB cache (112 host expert-uses per token). The cache holds ~1,000 expert slots, 28% of 3,584.
- With `cpu_share = 1`, CPU expert-uses become 112·(1 − h):
  - Break-even at h ≈ 29%.
  - At h = 0.5 it saves 30% of the CPU share: +0.6…+1.4 ms, i.e. +1…+2.4% tg.
  - At h = 0.8 it saves 72%: +1.4…+3.5 ms, i.e. +2…+6%.
- Minus the split cost S of 4 more hybrid layers, which is unknown (MoE plan E1).
- With `cpu_share = 0`, misses are uploaded: 112·(1 − h) × 0.96 MiB per token, i.e. 22 MiB at h = 0.8. That is a same-DRAM copy at an unknown rate. If it reaches 10–30 GB/s, that is 0.7–2.2 ms plus the per-layer sync (`llama-moe-cache.cpp:1413` "the next copy synchronizes the backend").
- Range: **tg −3% to +6%**. Strata's own data shows low coverage can lose 22% (86.8 vs 67.4 t/s).
- **Uniform routing is break-even** (skeptic 12:27). At 28% coverage an IID router gives h ≈ 28%. Load-balancing loss pushes long-run usage toward uniform, so any gain must come from short-window locality. That is unmeasured for Qwen4, so K-C1 uses a same-topic chat as well as tg128.
- **UMA changes the miss path** (skeptic 12:27, adopted). On a dGPU an upload crosses PCIe, which is why Strata computes misses on the CPU. Here it is a DRAM→DRAM copy: 0.96 MiB at 20–40 GB/s ≈ 25–50 µs. CPU compute of one expert at decode is about 0.48 ms ÷ 8 ≈ 60 µs [M-fit/8].
  - So `cpu_share = 0`, where the iGPU computes all 8 experts and there is no CPU↔GPU join, may beat Strata's choice. In effect the host experts stream through a small GTT window.
  - Cost: up to ~80 MiB per token of extra copy traffic on the shared bus.
  - K-C1 tests both `cpu_share` ends.
- **Equal GTT is not equal RAM** (skeptic 12:27). Raising N puts more experts in page cache, and the GTT cache holds a second copy of the hot ones. Both come out of PLE residency, on a box already ~1 GiB over-committed (23.7 vs 22.75 GiB). K-C1 therefore reports min MemAvailable and majflt per token next to tg, and caps N at 18.
- **The larger use** is to make GTT spending cheaper. MTP (L1, +0.74 GiB GTT) and ctx 128k (+1.25 GiB) both force N up today, at 0.19–0.48 ms per extra layer. With the cache, a raised N loses less. So the cache is tested **together with L1**.

### 3.2 Mapping table

Columns:
- **Needs:** C = cohercer only; L = llama.cpp patch in a scratch worktree; X = ggml-xdna; R = Rust tool; U = user action.
- **MG:** model-gated.

| ID | Technique (engine) | Our mapping | Gain [E] | Needs | MG | Risk | Verdict |
|---|---|---|---|---|---|---|---|
| T1 | Hot-expert GPU cache, CPU computes misses (Strata; upstream moe-cache) | `--moe-cache-mib`, `--moe-cache-cpu-share`, N raised at equal GTT; preflight counts the cache in `gtt_need` | tg −3…+6% alone; makes L1 and 128k cheaper | C | yes | Med: GTT accounting (memguard kill), sync per layer | **DO: K-C1, WP-O1/O2** |
| T2 | MTP drafting up to 3 (Strata) | MoE plan L1, plus an `n-max 3` arm and blk.40 experts on the CPU or in the cache | +3…+17% tg (L1 range) | C | yes | Low; D-M1 gate | **DO (L1, already planned)**; this plan adds the T1 combo |
| T3 | KV persistence (oLLM's positive; llama-server slots) | `--slot-save-path` on ext4 (never ADATA, rule §7.2.8), `--ctx-checkpoints`; cohercer save/restore of agent prefixes | TTFT: 32k prefix ~155 s → ~1–2 s on reuse | C | yes | Med: recurrent-state restore correctness; disk quota on a 92%-full `/` | **DO if K-S1 passes** |
| T4 | Page-cache warm-up: WILLNEED/pread of host expert ranges (Strata, AirLLM prefetch) | cohercer runs a ranged `posix_fadvise(WILLNEED)` + `pread` helper **inside the scope** after `/health` for `blk.<N CPU layers>.ffn_*_exps` | First request: tg 13.6 → ~17 t/s, lower TTFT; steady state 0 | C | yes | Low; memcg charging; delays a parallel first request | **DO (K-W1)** |
| T5 | Zero-copy Vulkan import of mmap'd weights on UMA (Strata Linux path) | Flip `buffer_from_host_ptr`/`mmap_support` for UMA in a scratch tree, *if* imported pages are not GTT-capped | If GTT-free: up to the L6 gain (N→0, +3…+8.5% tg) plus MTP room, without sudo. Otherwise 0 | L | probe: no | High: amdgpu userptr on file pages, pins pages (PLE squeeze) | **KILL-TEST K-V1 first** |
| T6 | Router-lookahead prefetch (Strata; Pre-gated MoE; Mixtral-offload; AirLLM overlap) | Patch in `llama-moe-cache.cpp`: after layer l's lookup, queue uploads for predicted l+1 experts | ≤ the measured upload share from K-C1 | L | yes | High: graph/sched changes; upstream churn | **DEFER**; only if K-C1 shows upload time ≥ 5% of tg |
| T7 | Layer streaming of dense weights (AirLLM, oLLM) | 27b overflow from SSD | 3.53 → 0.19 t/s | — | — | — | **DEAD**; use a fitting quant (D-O1) |
| T8 | Expert streaming from SSD past RAM (Strata low-RAM, oLLM MoE, upstream direct I/O) | Bigger Qwen4 quants / Inkling | Needs ≤ 2.4% misses on USB | — | — | — | **DEAD on USB**; re-check on NVMe after K-N1 |
| T9 | KV on SSD per token (oLLM DiskCache) | — | −1.3 s/token | — | — | — | **DEAD** |
| T10 | KV streaming window (Strata `--kv-resident`) | No llama.cpp equivalent; `-nkvo` moves attention to the CPU | ≤ 0.3 GiB at 32k on Qwen4 | L | — | — | **DEAD** for our hybrid models (small KV) |
| T11 | KV q4_0 + Hadamard (Strata) | `kv_type q4_0` in a 128k preset only; rotation already upstream | ~0.65 GiB at 128k ≈ 2.7 expert layers ≈ +1–2% tg at 128k | C | yes | PPL +8–12% long-doc [X] | **OPTIONAL**, quality gated (G-K3) |
| T12 | Chunked attention/MLP (oLLM) | Already: FA + `-ub` | — | — | — | — | **HAVE**; `-ub` sweep is MoE plan L3 |
| T13 | On-disk compression (AirLLM) | = quant choice; RAM compression of iq2_s via zram ≈ ratio 1.0 [E] | 0 | U | — | — | **DEAD** as a mechanism; quant choice is D-O1 |
| T14 | Expert deferral (KTransformers) | Run layer k experts during layer k+1 attention | ≤ +9% ceiling, not output-identical | L | yes | High | **DROP** |
| T15 | AVX-512 CPU expert kernels (KTransformers) | This CPU has `avx512f`, `avx512_vnni`, `avx512_bf16` [M, `/proc/cpuinfo`]; `ggml_vec_dot_iq2_s_q8_K` has only AVX2/AVX branches (`ggml-cpu/arch/x86/quants.c`, skeptic 12:30 [H]). CPU experts run at ~17 GB/s, so they are compute bound | +1.3…+2.7% tg (1.2–1.5× kernel on 8%) | L (ggml-cpu) | no (microbench) | Med | **DEFER**: code read only (WP-O8) |
| T16 | Hot/cold neuron sparsity (PowerInfer, LLM-in-a-flash) | — | — | — | — | — | **DEAD**: SwiGLU iq2_s, no sparse model |
| T17 | Policy search (FlexGen) | cohercer auto-tune: choose N, cache MiB, ub, ctx, MTP from a measured cost table per preset | Removes hand-tuning; avoids memguard kills | C | uses K-C1 data | Low | **LATER (WP-O7)** |
| T18 | PLE row reads (LLM-in-a-flash windowing; Strata n-gram table via OS cache) | Already `MADV_RANDOM` on lazy ranges and `llama_prefetch_rows` (`llama-mmap.cpp:746`, `llama-impl.cpp:22` [H]) | 0: K-P1 is answered from existing census data. Steady decode has ≲ 1 majflt per token (`bench/qwen4/q7_census_ncmoe{8,10,12}_nopo0.json` [M], skeptic 12:30) | — | — | — | **DONE: no value in steady state** |
| T19 | Fast storage tier (all engines assume NVMe ≥ 3 GB/s) | Move Qwen4 GGUF to internal NVMe | Load ~64 s → ≤ 10 s [E]; first-request and PLE-miss latency ÷ ~10; steady tg 0 unless K-P1 > 0 | U | no | `/` 92% full | **USER (D-O3)**, after K-N1 |
| T20 | Load without reclaim throttling (Strata/AirLLM load-path care; skeptic 12:30) | Raise the scope's MemoryHigh only until `/health`, then lower it (`systemctl --user set-property`, no sudo). Optionally `POSIX_FADV_DONTNEED` on ranges already uploaded to GTT | Load 230–260 MiB/s → toward 400 MB/s; host experts not evicted during load | C | yes | Med: load-phase RAM peak must still respect the §7.1 floor | **DO (K-W1 arm C)** |

## 4. Ranked recommendations

Ranked by expected gain × confidence ÷ effort. MoE plan items keep their IDs (L1 MTP, L3 `-ub`, L4 layer set, L6 GTT cap). Nothing here re-opens them.

| Rank | What | Why | Gain [E] | Effort | Gate |
|---:|---|---|---|---|---|
| 0 | **K-G1 server baseline check**, folded into K-C1 | The 14.65 vs 16.71 "gap" is not matched (Q6 §6.3 server 17.07 vs bench 17.04/17.49 at N=8). It is checked only because K-C1 needs the baseline anyway | Likely 0; ablations only if the interleaved gap is ≥ 3% | XS | Part of WP-O2 |
| 1 | **T1 moe-cache**, wired in cohercer and swept at equal GTT, `cpu_share` ∈ {0, 1} | Strata's core design, already built; one flag and one sweep; the UMA upload path is untested and may beat CPU experts | tg −3…+6%; more for any model with a large N | S (code), 1 guarded session | K-L1 → K-C1 |
| 2 | **T1 + L1 combo**: MTP whose GTT cost is paid by a larger N with cache | MTP is +2.6% [M] against the `llama-bench` baseline. The 1.17× was against a 12% slower server baseline (MoE debate A3; skeptic 12:30). Its verify step at M=3 pulls ~24 experts per host layer, which competes with the cache | +2.6% [M] … +17% [E] | S | K-C2 after K-C1 and WP-L1a; hit rate logged separately for verify steps |
| 3 | **T4 page-cache warm-up** inside the scope, plus **T20 load-phase MemoryHigh** | Removes the cold-first-request penalty. Load runs at 230–260 MiB/s under MemoryHigh vs 400 MB/s raw (skeptic 12:30) | First request tg 13.6 → ~17 t/s; load and TTFT lower; steady state 0 | S | K-W1 |
| 4 | **T3 KV persistence** for agent prefixes (`--slot-save-path` on ext4, `--ctx-checkpoints`) | oLLM's positive (KV off the accelerator), done once per session, not per token | TTFT on a reused 32k prefix: ~155 s → ~1–2 s | S–M | K-S1 (recurrent-state correctness) |
| 5 | **K-V1 probe**: Vulkan zero-copy host import | The only lever that could relax the GTT cap without sudo. Prior is low (skeptic 12:28) | 0, or up to L6's +3…+8.5% | S (no model) | Escalate to the user (D-O2) even on a pass |
| 6 | **K-N1 probe**: internal NVMe read speed | Decides T19 (move models to NVMe) and re-checks T8 | Load time ÷ ~5–10; steady tg 0 unless K-P1 > 0 | XS (no model) | D-O3 |
| 7 | T11 KV q4_0 in a 128k preset | Saves ~0.65 GiB at 128k | +1–2% tg at 128k | S | G-K3 quality gate |
| 8 | T17 cost-model auto-tune (FlexGen idea) | Replaces hand-tuned N, cache, ub, MTP | Robustness; fewer memguard kills | M | K-C1 data |
| 9 | T6 router-lookahead prefetch | Hides upload time only | ≤ the upload share from K-C1 | L (llama.cpp patch) | Upload time ≥ 5% of tg in K-C1 |
| 10 | T15 AVX-512 iq2_s/iq3_s CPU kernels | CPU share is ≤ 8% of tg | +1…+3% | M | WP-O8 code read |
| — | **Dead:** T7 dense streaming, T8 SSD experts on USB, T9 per-token SSD KV, T10 KV window, T13 compression, T14 deferral, T16 neuron sparsity | §3.1 arithmetic | — | — | — |

**What does not change:** the NPU stays off for Qwen4 (MoE plan verdicts). None of these engines has an NPU idea that applies here.

## 5. Kill experiments (cheapest first)

Rules: `rust_qwen4_plan_r2.md` §7 applies in full. "No model" means no GGUF is loaded. Builds still take the lock.

### K-L1: moe-cache prerequisites (no model; code read; DeepSeek)

Answer each with `file:line` in `~/llama.cpp-qwen4`:
1. **`llama-bench` has no moe-cache flag.** `tools/llama-bench/llama-bench.cpp` has no `moe_cache` [H, grep this session]. K-C1 must therefore use `llama-server` `/completion` timings, `llama-cli` or `llama-batched-bench`. Confirm which binaries take common args and are built in `~/llama.cpp-qwen4/build/bin`. `llama-cli` and `llama-perplexity` are present; `llama-batched-bench` is [U].
2. **Where `log_stats()` (`llama-moe-cache.cpp:1419`) is called.** Destructor, perf print or server shutdown? The hit rate must reach a log that K-C1 keeps.
3. **Interplay** with `-nopo 1`, `-lzm on`, `-lm mmap`, `--n-cpu-moe`, and `blk.40` when `load_mtp` is set. Check whether host-resident MTP experts are cache-eligible.
4. **Cache sizing.** Is `--moe-cache-mib` allocated in full in Vulkan0 at startup? Then preflight can add it to `gtt_need` exactly.
5. **Conditions that silently disable the cache:**
   - `get_slot_map` returns null for `n_tokens > max_batch`, or for a working set above `n_slots` (`:1226-1229`).
   - The CPU-share exclusions (`:1453`: "not with weights before the FFN, LoRAs or rotated experts").
   - Check whether qwen4exp hits any of them.

Kill: the cache cannot run on qwen4exp + Vulkan. Then T1, T6 and K-C2 are dead.

### K-C1: moe-cache sweep at equal GTT (model-gated; Hydrogen; needs the ADATA SSD attached)

- **Base config:** the `qwen4-35b` preset, ctx 32k, `-nopo 1`.
- **Grid** (skeptic 12:27 plus `cpu_share` 0.5): (N, cache MiB) ∈ {(10, 0), (10, 400), (14, 960), (18, 1920)} × `cpu_share` ∈ {0, 0.5, 1}. That is 10 cells: the baseline ignores `cpu_share`. Each cell's GTT peak must be ≤ 10.88 GiB. The preflight from WP-O1 must say so before launch.
- **Workloads**, 3 reps each, alternating launch order, first request after a launch discarded (MoE debate A 23:09):
  - (a) a 512-token prompt + 128 generated tokens;
  - (b) a same-topic 3-turn chat, 512 generated tokens per turn (locality);
  - (c) a mixed-topic 3-turn chat (anti-locality).
- **Record:**
  - tg and pp from `/completion` timings;
  - the moe-cache stats line (hits, misses, CPU misses, hit rate, uploaded MiB);
  - GTT peak and min MemAvailable;
  - majflt and read_bytes **per generated token**, measured after warm-up (this also serves as K-P1);
  - `oom_kill`.
- **Screen first** (skeptic 12:30). The full grid is about 90 launches at ~40 s of load each.
  - Screen cells: (10, 0), (14, 960, `cpu_share` 0) and (14, 960, `cpu_share` 1).
  - Workload (b) only, **6 interleaved reps** per cell. Launches alternate baseline and cell.
  - Pre-registered threshold: **+5%**. With σ ≈ 3% and 3 reps, a difference has a 95% CI of ±6%, so +3% cannot be told from 0.
  - Expand to the full grid only if a screen cell reaches ≥ +5%.
- **Kill:** no screen cell reaches +5% over the interleaved server baseline, or min MemAvailable < 6.0 GiB, or majflt per token rises > 10% over baseline. Then T1 stays off for Qwen4, and the wiring stays for K-C2. That costs about 20 launches.
- **Promote:** if `cpu_share = 0` at N ≥ 14 beats N=10 by ≥ 5%, UMA streaming beats CPU experts. That lowers the value of the GTT cap (L6) and of every CPU-expert idea (T14, T15, NPU option (1)).

### K-C2: moe-cache + MTP (model-gated; after K-C1 and WP-L1a)

- **Config:** K-C1's best cell (or N=10 with no cache if K-C1 killed it), plus `load_mtp`, with `blk.40` experts on the host and cache-eligible.
- **Sweep:** `--spec-draft-n-max` ∈ {1, 2, 3}. Strata reports 2.4–3.2 accepted per pass with up to 3 drafted [X].
- **Gate:** tg ≥ 1.10 × that cell's own server baseline, GTT ≤ 10.88, and D-M1 (KLD ≤ 0.003, top-1 ≥ 98.5%).
- **Logging:** record the verify-step hit rate separately. At `n-max 3` a verify ubatch has M=4, so ~32 expert ids per layer. If `n_tokens·n_used > n_slots`, `get_slot_map` returns null and the layer skips the cache (`llama-moe-cache.cpp:1227` [H]). Size the cache so that 4 × 8 slots per layer fit.

### K-W1: page-cache warm-up (model-gated; Hydrogen)

1. Before each arm, evict the host-expert byte ranges of the GGUF with `posix_fadvise(POSIX_FADV_DONTNEED)`. This needs no root and is read-only, the same method as the Q6 probe. Do not use `drop_caches`, which needs sudo.
2. **Arm A:** launch, then send the first request.
3. **Arm B:** launch with WP-O3 (scope-bounded `pread` of `blk.0..N-1.ffn_*_exps` inside the scope after `/health`), wait for the warm-up to report done, then send the first request.
4. **Record:** first-request TTFT and tg, warm-up seconds, majflt, read_bytes, scope `memory.current` and min MemAvailable.
5. **Pass:** B's first-request tg ≥ 0.95 × the warm steady state, warm-up ≤ 12 s on USB [E: 2.55 GiB ÷ 230–260 MiB/s in-scope rate ≈ 10–11 s], and `memory.current` stays below MemoryHigh.
   - Also require Δ`memory.events:high` ≈ 0 during the warm-up, and first-request majflt ≤ 10% of arm A's. Log `memory.stat:workingset_refault_file` across the warm-up. If MemoryHigh − anon < 2.55 GiB + the PLE hot set, warm-up only triggers reclaim (skeptic 12:30).
   - **Arm C (T20):** raise MemoryHigh only until `/health`, then lower it with `systemctl --user set-property`, which needs no sudo. Record load wall time and first-chat majflt.
   - Arm C passes if load time drops ≥ 20% and the post-load scope settles under the normal MemoryHigh with no `oom_kill`.
6. **Kill:** the warm-up pages are charged outside the scope, or they are evicted before the first request.

### K-S1: slot save/restore on qwen4exp (model-gated; Hydrogen)

1. Start the server with `--slot-save-path ~/.cache/cohercer/slots/`. This must be on ext4. Never the ADATA SSD: §7.2.8 forbids writes there except adding model files.
2. Send a 16k-token prompt and record TTFT.
3. Save the slot with `/slots/0?action=save`, `cohercer stop`, relaunch, restore with `/slots/0?action=restore`, then send the same prompt + 1 turn.
4. **Record:** TTFT, slot file size and save/restore seconds.
5. **Correctness:** at temp 0, the restored continuation must be byte-identical to a fresh (non-restored) run.
6. **Kill:** restore TTFT > 10% of recompute TTFT, any output divergence (the GDN/recurrent state is the main risk), or a slot file > 1 GiB at 16k.

### K-V1: Vulkan zero-copy host import and GTT accounting (no model; Sonnet writes, Hydrogen runs)

A tiny Vulkan program (RADV exposes `VK_EXT_external_memory_host` [M, skeptic 12:28]) runs four steps:
1. Import a 256 MiB `MAP_SHARED`, `PROT_READ` mapping of a scratch file on ext4 under `/home`. Not `/tmp`, which is tmpfs. A second arm uses an `O_RDONLY` range of a GGUF on ntfs3, only when the ADATA SSD is attached.
2. Record `mem_info_gtt_used` before and after, plus `Unevictable`, `Mlocked` and `AnonPages`.
3. Run a GPU read-bandwidth kernel over the imported buffer vs a normal GTT BO of equal size.
4. Look up why iGPU mmap was disabled. The tree is a shallow graft at `ece963f4`, so `git log -S` finds nothing. Use the issue references in `src/llama-model.cpp:1883` (#28160, #31943) and read them upstream.

**Kill:** any of these:
- the import is refused on file-backed pages;
- Δgtt_used ≥ 0.9 × 256 MiB;
- read BW < 80% of the GTT BO;
- the issues show a correctness bug.

**On pass:** report to the user as cap-policy decision D-O2. Do not auto-enable, because the pages are pinned outside memguard's GTT view (skeptic 12:28).

This can share an owner and build slot with MoE plan E3 (XRT userptr over a file mmap), since both answer the same question.

### K-N1: internal NVMe read speed (no model; Hydrogen; read-only)

- `dd if=~/models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf of=/dev/null bs=1M count=1024 iflag=direct`. This is a read of an existing regular file. It does not load the model.
- 4K random QD1/QD16 with `pread` + `POSIX_FADV_DONTNEED`, using the Q6 §2 method.
- **Outputs:** the T19 number, and whether T8 needs a re-check. Re-check T8 only if seq ≥ 3 GB/s.

### K-P1: steady-state decode page faults (DONE from existing data)

- `bench/qwen4/q7_census_ncmoe{8,10,12}_nopo0.json` [M] shows `majflt_delta` 0–2 per 0.6 s sample at N=8 and N=10 (0–17 at N=12), with about 1 MiB read per sample. That is ≲ 1 fault per token and < 0.5% of tg (skeptic 12:30).
- So T18 and T19 have no steady-state tg value. Their value is load time and the first request only.
- K-C1 still records majflt per token to catch regressions from larger N.

### K-G1: residual server tax (model-gated; folded into the K-C1 baseline)

- **Claimed gap:** 14.65 (server, MTP A/B no-MTP arm) vs 16.71 (`llama-bench`), N=10, 4k [M, Q7]. That comparison is not matched.
- **Contrary evidence:** a warm guarded server at N=8, 4k gave 17.07 t/s (Q6 §6.3) vs `llama-bench` 17.04/17.49 at N=8 (Q7 §6.4.1). The prior is "no gap".
- Step 2 (the ablations) runs only if step 1 shows an interleaved gap of ≥ 3%.
- **Like-for-like** (skeptic 12:33):
  - The bench arm uses `-d <server prompt length>` (or `-pg 512,128`), so both arms decode at the same KV depth.
  - Both arms use the same `-nopo 1 -lzm on -lm mmap --repack 0`.
  - Server first requests after a launch are discarded and logged as cold.
1. Run `llama-bench` and `llama-server` `/completion` interleaved, 6 reps each, at identical N, ctx and flags, after a discarded first request.
2. If the gap persists, run server ablations one at a time:
   - greedy-only samplers (temp 0, top-k 1);
   - `--cache-ram 0`;
   - `-ctxcp 0`;
   - the scope with MemoryHigh raised (`memory.events:high` ticks during decode in the census);
   - `--poll` (V3-P4);
   - `--threads-http` default vs 1.
3. Record tg, `memory.events:high` per second during decode, and CPU utilisation of the server's HTTP and sampling threads.
- **Kill:** interleaved gap < 3%. Then the gap was a cold-cache or order artifact (MoE debate A 23:09).
- **Win:** the ablation that closes ≥ half the gap becomes a cohercer default for **every** preset (WP-O16).

## 6. Work packages

Rules for every WP:
- `rust_qwen4_plan_r2.md` §7 applies: one model process, flock, guard, memguard, no sudo, the ADATA SSD is read-only except for adding model files, and no commits to `main`.
- No-model WPs may run in parallel. File scopes are disjoint, as listed.
- Roster:
  - **H** = Hydrogen: sole model runner and builder.
  - **DS** = DeepSeek: cohercer Python and code reads.
  - **SN** = Sonnet: C/C++ probes, and any build where a DeepSeek or Luna attempt stalls.
  - **LP** = Luna pair: gyan + notesiitm cross-check. They review and run unit tests.
- Notes go to `ggml-xdna/docs/notes/2026-12-xx-offload-<id>.md`.

### Wave 0: no model, parallel (starts now)

| WP | Owner | File scope | Deliverable / acceptance | MG | Deps |
|---|---|---|---|---|---|
| WP-O0 (K-L1) | DS | Read-only `~/llama.cpp-qwen4` | Note answering K-L1 items 1–5 with `file:line`, plus a verdict on whether the cache runs on qwen4exp + Vulkan + `-nopo 1` + lazy mmap | no | — |
| WP-O1 | DS → LP | `scripts/cohercer.py` (preset keys, argv emission, preflight), `tests/py/test_moe_preflight.py`, `tests/py/test_cohercer_cli.py` | See the WP-O1 bullets below | no | O0 (flag semantics) |
| WP-O3 | DS → LP | New `scripts/warm_ranges.py` (stdlib only), `scripts/cohercer.py` (`--warm-experts` and wrapper), `tests/py/test_warm_ranges.py` (new) | See the WP-O3 bullets below | no | — |
| WP-O5 | DS → LP | `scripts/cohercer.py` (`--slot-dir`, `slot save/restore` subcommand), `tests/py/test_cohercer_cli.py` | See the WP-O5 bullets below | no | — |
| WP-O7 (K-V1) | SN → H; LP review | New `tools/vk-hostptr-probe.c` + a CMake option `GGML_XDNA_BUILD_VK_PROBE` (default OFF) | Builds under the lock; runs K-V1 arms; note with all K-V1 fields; kill or D-O2 verdict. Shares a build slot with MoE plan WP-E3 | no | — |
| WP-O8 (K-N1) | H | Read-only probe; no repo files except the note | Seq O_DIRECT MB/s, 4K QD1/QD16 IOPS on the internal NVMe | no | — |
| WP-O9 | DS, then H for the microbench | Read-only `~/llama.cpp-qwen4/ggml/src/ggml-cpu/`; scratch build | iq2_s is AVX2-only (skeptic 12:30 [H]). Confirm iq3_s/iq4_xs. Then run `test-backend-ops perf -o MUL_MAT_ID -b CPU` for iq2_s at bs=1, with randomized ids (hot-ids bias, MoE debate :36). Record µs per layer | no | — |
| WP-O16 | DS → LP | `scripts/cohercer.py` server argv defaults; `scripts/launch_guard.py` (load-phase MemoryHigh, T20) | Code ready to flip a K-G1 ablation if one is ever needed (default off). The T20 two-phase MemoryHigh with dry-run tests: the phase-1 value never exceeds `scope_phys` | no | — |

**WP-O1** (moe-cache wiring):
- New preset keys `moe_cache_mib` (default 0) and `moe_cache_cpu_share` (default None, meaning the upstream 0.0). They emit `--moe-cache-mib`/`--moe-cache-cpu-share` only when the resolved tree accepts them. Detect this with `llama-server --help` (no model), and cache the result.
- The preflight adds `moe_cache_mib` + 64 MiB slack to `gtt_need` and keeps the 10.88 GiB stop line. This fixes the N=6/7 margin bug class (Q6 §6.5).
- New `--pair-search`: for a GTT target, list the feasible (N, cache) pairs in K-C1's grid.
- **Acceptance:**
  - Header-only tests (Qwen4 fixture): each K-C1 cell's predicted GTT ≤ 10.88 GiB.
  - The cache adds exactly its MiB to `gtt_need`.
  - argv contains the flags only when they are set.
  - The `inkling` tree without the flag gets a clean refusal.
  - The existing suite stays green.

**WP-O3** (page-cache warm-up):
- `warm_ranges.py` computes byte ranges for `blk.{0..N-1}.ffn_{gate,up,down}_exps` (and `blk.40` when MTP is on) from `read_gguf_model_tensors` data offsets. It merges adjacent ranges and reads them with `os.pread` in 8 MiB chunks. There is no `WILLNEED`: issuing both would read twice (skeptic 12:31). It opens files `O_RDONLY` only.
- It **sizes itself against the scope**. It reads only while `memory.current` + the next chunk ≤ MemoryHigh − 256 MiB. Census N=10 shows ~2.7–3.0 GiB of file pages already charged at MemoryHigh [M, skeptic 12:31]. Otherwise the warm-up would only evict PLE pages.
- cohercer starts it from the **same `sh -c` wrapper, before `exec`**, so it is in the server's scope cgroup. It waits for `/health` and then logs the seconds and bytes read.
- **Acceptance:**
  - Unit test on a fixture: the ranges equal the tensor extents exactly.
  - Zero write syscalls: an `open` flag check in the test.
  - A dry-run shows the wrapper.
  - With `--warm-experts` off, the argv and wrapper are unchanged.

**WP-O5** (KV persistence):
- `--slot-dir` defaults to `~/.cache/cohercer/slots/`. cohercer refuses any path whose `findmnt -T` fstype is `ntfs3`, or that is under the ADATA mount.
- It sets a quota, default 4 GiB, and deletes only its own `*.bin` files, oldest first.
- `cohercer slot save|restore <name>` calls `/slots/0?action=…`.
- The preset sets `--ctx-checkpoints` explicitly for qwen4exp.
- Off by default until K-S1 passes.
- **Acceptance:**
  - A test refuses an ntfs3 path (mocked `findmnt`).
  - The quota test only deletes files that match the cohercer prefix.
  - argv contains `--slot-save-path` only when enabled.

### Wave 1: model-gated, serial, Hydrogen only (needs the ADATA SSD attached)

Order matters. Each step is one guarded session.

| Step | WP | Experiment | Acceptance | Deps |
|---:|---|---|---|---|
| 1 | WP-O2 | K-G1 step 1 (interleaved server vs bench baseline; ablations only if gap ≥ 3%), then K-C1 screen (K-P1 already done) | Note with the full grid; kill/promote verdict per §5; recommended (N, cache, `cpu_share`) or "off" | O0, O1 |
| 2 | WP-O4 | K-W1 | Pass/kill per §5; if pass, LP reviews flipping `--warm-experts` default on for `qwen4-35b` | O3 |
| 3 | WP-O6 | K-S1 | Pass/kill per §5; if pass, `--slot-dir` becomes opt-in documented, still default off | O5 |
| 4 | WP-O10 | K-C2 | Gate per §5; joins MoE plan WP-L1b (run once, not twice) | O2, MoE WP-L1a |

Interaction with the MoE plan's Wave 1: WP-O2 replaces nothing, but it shares the session with E4/E6 when possible. The 9b and 27b files are also on the ADATA SSD, so all model work waits for it.

### Wave 2: conditional

| WP | Trigger | Owner | Scope | Acceptance |
|---|---|---|---|---|
| WP-O11 (T17 auto-tune) | K-C1 produced a cost table | DS → LP | `scripts/cohercer.py`, new `scripts/cost_model.py`, tests | Picks the measured-best cell from the table under GTT/RAM limits; dry-run tests; no model needed after K-C1 |
| WP-O12 (T6 lookahead) | K-C1 upload time ≥ 5% of tg (uploaded MiB × measured copy rate) | SN in a scratch worktree of `~/llama.cpp-qwen4` (never edit the tree) | `src/llama-moe-cache.cpp` | Guarded A/B: tg ≥ +3% vs the K-C1 best cell, outputs byte-identical (prefetch must not change math) |
| WP-O13 (T11 KV q4_0 at 128k) | User wants a 128k preset; D-M4 wikitext available | DS + H | preset + one guarded run | G-K3: KLD ≤ 0.003, top-1 ≥ 98.5%; GTT ≤ 10.88 |
| WP-O14 (T15 CPU kernels) | WP-O9 finds no AVX-512 path **and** K-C1 does not promote `cpu_share=0` | SN | scratch worktree, `ggml-cpu` | `test-backend-ops` exact; microbench ≥ 1.3× on iq2_s M=1 |
| WP-O15 (T5 zero-copy) | K-V1 passes **and** the user approves D-O2 | SN + H | scratch worktree, `ggml-vulkan` caps for UMA | Guarded: GTT used drops by the imported bytes; tg not worse; memguard sees the pinned bytes (new `Unevictable` check) |

### Effort [E]

| Work | Agent-days |
|---|---|
| Wave 0 | ~2.5, parallel (O0 0.5, O1 1, O3 0.5, O5 0.5, O7 1, O8 0.1, O9 0.3) |
| Wave 1 | ~1.5–2 Hydrogen sessions. The K-G1 baseline is shared with K-C1. The K-C1 screen is ~20 launches ≈ 1.5 h; the full grid (≈ 90 launches) only on a +5% screen hit |
| Wave 2 | 0–10, all conditional |

## 7. User decisions

| ID | Decision |
|---|---|
| D-O0 | **Reattach the ADATA SSD.** All model-gated WPs need it: the Qwen4, 9b and 27b files are symlinks to it. |
| D-O1 | **27b quant: a quality choice, not a speed one.** The expected tg is ~3.5–4.5 t/s [E], about 4× slower than Qwen4's 16.3 t/s (comparator (b), skeptic 12:33). AirLLM's "compression" positive means a smaller 27b GGUF (IQ4_XS or Q3_K_M class, ≤ ~13.5 GiB [E]) that clears the ~2 GiB guard shortfall without streaming. It needs a download (network) and is written to the SSD as a new file, which §7.2.8 allows. It must beat 3.53 t/s and pass the G-K3 quality gate. |
| D-O2 | **Zero-copy host import (only if K-V1 passes).** The pages would be pinned outside the GTT stop line. Memguard would need an `Unevictable` budget. This is a cap-policy choice, like D-M2. |
| D-O3 | **Move Qwen4 IQ2_M (25.5 GB) to the internal NVMe.** `/` has 16 GB free, so the user must free ≥ 30 GB first. The gain is load time and the first request (K-N1 sets the number), not steady tg. |
| D-O4 | **Slot persistence storage.** The default is a 4 GiB quota under `~/.cache/cohercer/slots/` on `/`, which is 92% full. The user may pick another ext4 location. The ADATA SSD is never used for this. |
| D-O5 | **Run Strata itself?** Recommended: **no**. It is HIP-only, and gfx1152 (860M) support is [U]. It pins all experts in RAM ("all … experts, pinned"): ~10 GiB for Qwen4, beside a 10.7 GiB PLE on a 22.75 GiB box. It also bypasses cohercer's guard and memguard. Take its ideas through upstream llama.cpp instead (T1, T2). |
| Roster | Project memory says "no antigravity" (2026-11-29). This brief names Hydrogen (antigravity) as the sole model runner. Confirm before Wave 1, as in `v3_moe_npu_plan_r1.md` §8. |

Earlier decisions still open and relevant: D-M1 (speculative-decoding gate), D-M2 (GTT cap), D-M4 (output-head requant and wikitext).

## 8. Risks, non-goals, sources

### Risks

| Risk | Mitigation |
|---|---|
| moe-cache is new upstream code: direct I/O landed 2026-12-06 (#33698) | K-L1 code read first. Greedy byte-identity check vs no-cache in K-C1 (the cache must not change math at `cpu_share` 0 or 1). Off by default |
| The cache adds GTT the preflight does not see, so memguard kills the run (the N=6/7 precedent) | WP-O1 adds it to `gtt_need` + 64 MiB. The K-C1 preflight must pass before launch |
| Larger N squeezes the PLE page cache | K-C1 kill on majflt per token +10% and min MemAvailable < 6.0 GiB; N ≤ 18 |
| Warm-up triggers reclaim instead of helping | K-W1 logs `memory.events:high` and refaults. Off by default |
| Slot files fill `/` | Quota; cohercer deletes only its own files; D-O4 |
| A two-phase MemoryHigh (T20) lets load overshoot the floor | Phase-1 value ≤ `scope_phys` (dry-run test); memguard unchanged |
| Noise hides small wins | 6 interleaved reps; pre-registered +5% threshold; first request discarded |
| Upstream churn moves `file:line` refs | Refs pinned to `abc7f6f2`; K-L1 re-checks |

### Non-goals

- Edits to `~/llama.cpp-qwen4` or `~/llama.cpp-inkling`. Patches (WP-O12, O14, O15) go in scratch worktrees only.
- Dense layer streaming, per-token SSD KV, SSD expert streaming on the USB disk.
- Any Inkling Unbound Q4_K_M launch. Serving Strata.
- NPU work. This plan adds none, and the MoE plan's NPU verdicts stand.
- Commits, pushes, sudo, or system configuration changes.

### Sources

Primary, read this session through fetch:
- Strata: https://github.com/Niko1221/Strata (README; `docs/HOW_IT_WORKS.md`, `docs/DETAILS.md` (first ~44k characters only), `docs/STRIX_HALO.md`, `docs/COMMUNITY_BENCHMARKS.md`).
- oLLM: https://github.com/Mega4alik/ollm (README; `src/ollm/kvcache.py`, `gds_loader.py`, `inference.py`, `qwen3_next.py`).
- AirLLM: https://github.com/lyogavin/airllm and https://huggingface.co/blog/lyogavin/airllm.

Papers, cited by arXiv ID [X] and not re-read in full here:
- LLM in a flash: 2312.11514.
- PowerInfer: 2312.12456.
- PowerInfer-2: 2406.06282.
- FlexGen: 2303.06865.
- Mixtral offloading: 2312.17238.
- Pre-gated MoE: 2308.12066.
- ProMoE: 2410.22134.
- HOBBIT: 2411.01433.
- KTransformers (SOSP'25): https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf (via the skeptic).

Code, `~/llama.cpp-qwen4` @ `abc7f6f2`, read only:
- `common/arg.cpp:2764-2794` (moe-cache, `--n-cpu-ffn`).
- `src/llama-moe-cache.{h,cpp}` (`:40-45` policy, `:1108-1128` direct I/O, `:1226-1229` batch bypass, `:1349-1357` CPU share, `:1413` sync, `:1419-1431` stats).
- `src/llama-context.cpp:568,596,2945-2950`.
- `src/llama-model.cpp:1872-1892,2048-2085` (mmap AUTO off on iGPU, host-ptr buffers).
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp:17600-17607,18424` (caps, host-ptr import).
- `src/llama-mmap.cpp:716-751,1131` (fadvise/madvise).
- `tools/llama-bench/llama-bench.cpp` (no moe-cache flag).
- Server slot save `tools/server/server-context.cpp:3205-3257`.

Repo measurements: `docs/notes/2026-12-06-v3-bench-wave{1,2,3}.md`, `docs/notes/2026-12-06-qwen4-q6-q7.md`, `bench/qwen4/q7_census_*.json` (via the skeptic), `bench/qwen4/ssd_probe.txt`.

PLAN R1 DONE

## 9. Final after the skeptic (2026-12-08)

Merges `offload_engines_debate.md` `### [SKEPTIC] FINAL` and its corrections addendum. Where this section and §4–§7 differ, this section wins.

### 9.1 Final ranking

| Rank | Item | Gain [E] | Gate |
|---:|---|---|---|
| 1 | T3 KV persistence (`--slot-save-path` on ext4, `--ctx-checkpoints`) | TTFT on a reused 32k prefix ~155 s → ~1–2 s | K-S1: save, restart, restore, byte-identical continuation at temp 0 (recurrent state of the 30 non-attention layers) |
| 2 | T1 moe-cache (`--moe-cache-mib`, `--moe-cache-cpu-share`) | tg −3…+6%; uniform routing only breaks even | K-C1: 3 configs × 6 interleaved runs, +5% pass line set before the run |
| 3 | T4 page-cache warm-up of the CPU expert ranges | first request tg ~13.6 → ~17 t/s; steady state 0 | K-W1, pass line back to 10 s |
| 4 | K-V1 zero-copy Vulkan import probe (no model) | 0 (likely charged to GTT), or up to L6 | user decision D-O2 even on a pass; never auto-enabled |
| 5 | K-N1 internal NVMe probe | load time only | D-O3 |
| 6 | T15 AVX-512 iq2_s CPU kernels | +1.3…+2.7% | WP-O8 code read |
| 7 | T11 4-bit KV, 128k preset only | +1–2% | G-K3 quality gate |

### 9.2 Changes to §4–§7

- Load already runs at ~390 MiB/s, not 230–260 MiB/s. T20 (load-phase MemoryHigh raise) is dead.
- K-W1 warm-up pass line returns to 10 s.
- Strata's 13–22% small-cache loss comes from rules that are off by default. Its Strix Halo numbers are not for Qwen4. Treat them as context, not as a prior.
- Added to dead: Strata KV window (Qwen4 KV is 0.49 GiB at 32k), KTransformers expert deferral (≤ ~9%, changes outputs), PowerInfer / LLM-in-a-flash (need ReLU-sparse models), FlexGen (batch ~144), embedding-table prefetch (< 1 fault per token), and the 12% server-vs-bench gap (unmatched runs).
- Roster: confirmed. Hydrogen (antigravity) is the model runner (user, 2026-12-06).
- No steady-state tg win above the ~8% CPU-expert share (CI 0.7–15%) is expected from any of these engines.

### 9.3 Next

1. Wave 0 now (no model): K-L1 code read, cohercer moe-cache wiring with GTT counted in preflight, K-V1 probe, K-N1 probe.
2. Wave 1 after D-O0 (ADATA SSD attached) and ~1.2 GiB more MemAvailable: K-S1, then K-C1, then K-W1.

FINAL MERGED

## 10. Wave 0 results (2026-12-08)

- **WP-O1 moe-cache wiring: merged.** `cohercer` exposes `--moe-cache-mib`, `--moe-cache-cpu-share`, and `--pair-search`; passthrough and GTT accounting include the 64 MiB staging ring. K-C1 uses `llama-server` or `llama-cli`, since `llama-bench` lacks the flags. Cache stats print once at graceful shutdown; `LLAMA_MOE_CACHE_TRACE` records per-lookup data. Batches above 32 tokens bypass the cache, so prefill/perplexity are cache-free. For MTP `blk.40`, use `--n-cpu-moe 41`; merged `gate_up` changes per-expert sizing, and decode stats are in the `ubatch <= 8` bucket.
- **WP-O3 warm-experts: merged** (`--warm-experts`, `warm_ranges.py`).
- **WP-O5 slot persistence: pending merge** (`t3/add-kv-slot-persistence`). Review found llama.cpp slot save covers Qwen4 attention, recurrent, and indexer state; K-S1 is feasible.
- **K-V1: killed.** File-backed Vulkan host import was refused with `VK_ERROR_INVALID_EXTERNAL_HANDLE`; anonymous import charged 100% to GTT. D-O2 is closed.
- **K-N1 / T8 / T19:** NVMe sequential read measured **1.86 GB/s**. T8 remains dead; T19 has an estimated **~4.7×** raw load-time gain over USB, gated by D-O3.
- **WP-O9 / WP-O14:** `iq2_s`, `iq3_s`, `iq3_xxs`, and `iq4_xs` decode kernels are AVX2-only. Defer WP-O14 until after K-C1.
- **Run gates:** `MemAvailable` was **18.36 GiB**; the memory gate is likely met. The ADATA SSD remains unplugged, so model runs remain queued behind the SSD gate.

## 11. Wave 1 model results (2026-12-12)

Raw logs are in the ignored `docs/results/2026-12-12/`; committed, self-contained row records are linked from `docs/test_queue.md`. Verdicts below use the queue's thresholds and audited client/server/memguard/census artifacts.

| Test | Result | Ranking / decision change |
|---|---|---|
| K-S1 slot persistence | PASS: restored output matches fresh1 (41 tokens); restore + turn prompt 2.158 s, slot 384.56 MiB. Fresh2 stopped at EOS after 22 tokens with a different prompt layout, so it is not an equal control. | T3 KV persistence stays promoted for repeated prompts; retain output-equality caveat. |
| K-G1 / K-C1 moe-cache | K-G1 server decode gap -1.16%, below 3%. Cache cells were -16.0% and -7.9%; trace hit rates 81.27% and 77.22%. | T1 stays off; stop full cache sweep. Destructor stats line unavailable; only binary trace metrics support hit/upload counts. |
| K-W1 warm-up | First tg reached 99.9% steady-state, but warm-up took 19.74 s (>12 s), stopped at `budget_high`, and scope memory reached 6.41 GiB vs MemoryHigh 5.34 GiB. | T4 stays disabled pending warm_ranges budget/accounting fix and rerun. No kernel high event is consistent with no reclaim event, not evidence that the threshold was met. |
| E-slope / E1′ / E-pin | E-slope 1.15 ms/layer, CI [0.63,1.67]: L6/NPU option survives that test. E1′ warm delta 0.462 ms/layer crosses 0.33 kill threshold. E-pin drop 1.09% warm, below 3%. | E-slope preserves the option; E1′ kills NPU replacement on split overhead; E-pin does not independently kill it. |
| MTP baseline | MTP 0.988x own server baseline at N=12, ctx 4096; matched llama-bench was recorded but cold, so server-vs-bench gap unresolved. | Reject 1.17x claim and do not advance MTP sweep. |
| WP-E4 + E6 | Perf logger aborted at upstream `ctx->compute_ctx.expired()` assert. Sustained runs were capped at 20 W; N=16 associated higher CPU clock with GPU sclk 24% lower and slower tg. | Report-only; power sharing is plausible, not established causality. |
| WP-L3 | ub1024 pp2048 +12.6%; tg unmeasured. ub2048 killed at 10.92 GiB GTT; preflight missed ubatch scratch. | ub1024 is a candidate only after tg check. Fix per-ubatch GTT preflight before considering 2048. |
| 27b A/B | Partial: only one NPU-labelled rep; bundles ignored (`unknown transaction opcode 4`), `npu_t1_dispatches=0`; abrupt unclean stop. | No NPU performance conclusion; resolve bundle compatibility and incident risk before rerun. |

Overall, the ranking elevates T3 KV persistence as demonstrated; T1 moe-cache is rejected for this workload; T4 warm-up is held for a correctness/budget fix; MTP is rejected at the tested configuration. L6 remains alive under E-slope, while NPU replacement fails E1′ pending any distinct placement benefit. The 27b comparison is blocked and contributes no ranking evidence.

## 12. Wave 1b results (2026-12-12)

Raw result directories are gitignored. The four committed notes below contain the measurements and verdicts needed to interpret this batch without those files. All headline metrics were recomputed from the saved raw JSON/logs.

| Queue row | Result | Decision / ranking change |
|---|---|---|
| 3 — K-W1 rerun | Warm-range read completed in 7.31 s (2.54 GiB), below 12 s; peak scope memory 6.02 GiB below MemoryHigh 6.75 GiB; first tg 99.3% of warm steady state. Major faults were 4,125 (27.1% of A), above the registered 10% ceiling; logs do not identify their mappings. | Warm-up now works as an opt-in mechanism. Full original pass gate remains partial pending mapping-level fault attribution or a refined criterion. [Note](notes/2026-12-12-KW1-rerun.md). |
| 9 + 9b — WP-L1b/K-C2 and determinism control | Provisional throughput ratios: MTP 1.12× at K=1 and 1.24× at K=3 versus the no-MTP r1–r2 mean, ctx 32k; actual matched N is unverified because client summaries omit selected N. Separate no-MTP launches disagreed on 2/3 prompts, diverging at tokens 81 and 115; placement changes were not controlled, so fixed-config nondeterminism is not isolated. | MTP returns to consideration, pending D-M1 with KL/top-1 logits. Greedy agreement is invalid here; `llama-perplexity` has built-in `--kl-divergence`. Pin N with `--n-cpu-moe` for follow-up A/B runs. [Note](notes/2026-12-12-L1b-KC2.md). |
| 10 — WP-L4b | `iq2_s` layers 10–21 were 0.38% slower in tg128 and 3.90% slower in pp512 than first-N=10. | Retain first-N; no placement ranking change. [Note](notes/2026-12-12-L4b.md). |
| 12 — WP-L2b | Sample trace proposed 0 n-gram drafts because it had no 24-token repeats; baseline-vs-baseline outputs matched 4/4. | N-gram remains untested, not killed. Get a real agent trace with repeated code/tool output. [Note](notes/2026-12-12-L2b.md). |

### 12.1 Benchmarking control

`cohercer` derives N from live free GTT when `--n-cpu-moe` is omitted. Changes in idle GTT moved selected N between launches and confounded tg means (row 9/9b included N=11 and N=12 conditions). Pin N for A/B benchmarks, including determinism and speculative-quality runs. Row 12’s two baseline runs both used N=12 and the same four-request replay path, which helps explain why its control was stable; that does not establish general Vulkan determinism.

### 12.2 Ranking update

MTP is back in play, conditional on a pinned-N throughput rerun and D-M1; it is not accepted as a default. N-gram remains untested because no draft was proposed. Warm-up moves from “held for warm_ranges budget/accounting fix” to “mechanism works, strict majflt pass criterion unresolved.” First-N placement remains selected over the tested layer set.

## 13. Evening results (2026-12-12)

The evening batch completed rows 13–17 and resolved the initial dense 27b placement and NPU bundle failures. Row 14's Qwen4 smoke runs passed. Dense 27b `--no-xdna` without `--no-host` exceeded the 10.88 GiB GTT stop line; the `--no-host` run stayed at 8.67 GiB peak GTT and completed. The cohercer fix to auto-add `--no-host` for dense no-XDNA runs and charge `Vulkan_Host` in GTT estimates is merged (`cf0c275`, `21762a9`, merge `1ff90dd`).

The first row 15 NPU probe accepted `MASKPOLL` in validation, but the kernel driver rejected opcode 4, causing R-9 recovery and a memguard kill during CPU failover. The validator now rejects that unsupported operation; the q6k IRON sequence was fixed to await its A/B fills, and regenerated bundles passed validation. Row 17's probe and measured run completed without inference faults. At `ngl=36`, NPU hybrid improved tg 5.6% but reduced pp 20.0% and increased mean request wall time from 52.43 to 53.72 s. Retain Vulkan+CPU (`--no-host`) as default; test routing prefill-size q6k matmuls away from the NPU while keeping decode on it. See [27b NPU probe note](notes/2026-12-12-27b-npu-probe-fail.md) and [retry comparison](notes/2026-12-12-27b-npu-retry.md).

Row 16 passed D-M1 quality. After correcting the denominator, clear non-argmax rates are 0.49% for MTP and 0.68% for baseline, with complete margin filtering. Aggregate tg was 16.13 vs 16.64 t/s and acceptance was 46.9%, so there was no average speedup at ctx 4096 on this mix. The cache-RAM budget fix is merged (3fd8251, ca55698, merge fa6805d; defaults trimmed in e0076e2): cohercer now always emits `--cache-ram` (qwen4-35b 512 MiB, inkling 1024, 9b 512, 27b 0), pins small context-checkpoint counts for dense presets (27b 1, 9b 8), and charges cache plus checkpoints x parallel slots to the RAM need in preflight and the launch guard. Not yet re-measured on a long session. See the [MTP note](notes/2026-12-12-MTP-DM1.md).

Open follow-ups:

1. Re-measure the merged cache-RAM budget on a long agent session (prompt cache plus context checkpoints).
2. Rerun MTP at ctx 32k with N pinned; the evening D-M1 result was at ctx 4096.
3. For 27b NPU, route prefill-size q6k matmuls away from the NPU while keeping decode on it; q6k used 69.7% of NPU T1 wall time and pp lost 20%.
4. Row 12 n-gram still needs a real agent trace with repeated code or tool output.
5. K-W1 still has a major-fault residual above its registered threshold; fault attribution or a refined criterion remains open.

### 2026-12-13 update

- **Row 20, Qwen4 ngram-mod real-trace retry:** at context 8192 and pinned N=11, aggregate tg was 19.73 vs 16.30 t/s (1.2104×), above the 1.10× and row-12 1.20× throughput bars. Recorded acceptance was 53.36%; 32/40 rows improved, 8/40 regressed, and output hashes matched 24/40. The run disabled prompt cache and set cache RAM/checkpoints to zero for the launch guard; four rows lack draft telemetry, the run is single-shot, and D-M1 was not run. Keep the qwen4 ngram-mod default change in validation: repeat with normal cache settings and complete the quality check. [Note](notes/2026-12-13-L2b-real-trace.md).

Row 18 found the `--cache-ram 512` budget kept anon use below the cohercer estimate during a 120-request Qwen4 session, with 75 evictions and no memguard triggers. Row 19 found pinned-N MTP at ctx 32k was 0.8705x base (46.6% draft acceptance); keep MTP off by default, consistent with ctx-4096. All initial guard evaluations refused with 0.22–0.81 GiB `scope_phys` shortfalls; the runner used `--force`, and the plans used `MemoryHigh=infinity`. Follow up on ambient memory pressure during concurrent agent activity versus the guard floor; the runs do not establish the cause. See [long-session cache](notes/2026-12-13-long-session-cache.md) and [MTP 32k](notes/2026-12-13-MTP-32k.md).

- **2026-12-13, row 21:** The 27b preset with XDNA and Q6K max-M=31 is recommended: B measured 48.70 pp / 3.40 tg t/s, versus 30.73 / 3.33 for no-XDNA A. All-HAX C measured 48.07 / 3.40 with zero NPU dispatches, retaining about 96.5% of B's pp gain over A (inference: most of the gain comes from XDNA's in-process HAX CPU path / `XDNA_Host` placement). B's 0.63 pp mean lead exceeds each arm's observed pp range (0.42 for B, 0.18 for C), but three non-interleaved reps do not establish a stable NPU benefit; no-NPU HAX-only remains an open simplification. `MemAvailable` bottomed at 2.580–2.851 GiB, only 1.080–1.351 GiB above the 1.5 GiB guard floor. See [measurement note](notes/2026-12-13-27b-q6k-gate-measurement.md).

- **2026-12-13, row 22:** Qwen4 n-gram default with normal prompt cache passed the throughput and launch-safety bars: 1.2162× baseline, both numeric no-`--force` launch plans passed, and neither arm had memguard triggers or OOM kills. 31/40 rows improved and 9/40 regressed; recorded draft acceptance was 53.89%. `memory.events:high` remained nonzero in both arms (34,669 A, 9,097 B), and this single A/B cannot attribute that difference causally. D-M1 remains open before final default-quality acceptance. Compare row 20 (cache disabled), which measured 1.2104×. [Validation note](notes/2026-12-13-ngram-default-validation.md).
- **2026-12-13, row 23:** D-M1 PASS is not established: ngram-mod had 3/3,328 clear errors versus 1/3,328 for the same-run baseline, unlike row 16 where the candidate count was lower than baseline. Classification was complete at top 20, but the counts are sparse and the plan's recommended KL/top-1 metrics were not computed. The MTP prompt set measured 1.0317× tg and 45.24% acceptance; the ten-row trace set measured 1.2797× and 68.09%. `memory.events:high` was 0→10,987 in ngram and 0→0 in baseline; one run per arm cannot establish a cause. [D-M1 note](notes/2026-12-13-ngram-DM1.md).
- **2026-12-13, row 24:** Large D-M1 plus 40-row trace argmax-check FAILS the strict quality contract: B had 6/7,168 clear errors against 1 in each of independent baselines A and A2; all six checks completed top-20 classification. Evidence is directionally against ngram-mod but weak; the illustrative token-level 6-vs-1 one-sided `p = 0.0625` assumes independent outcomes, while errors cluster by row and a verifier order/cache effect is known. D-M1 throughput was 1.000× baseline at 45.24% acceptance; trace throughput was 1.1945× at 53.89%. KL `within_noise_floor` is uninformative because capture never runs the drafter and A-vs-B KL equals A-vs-A2. Keep ngram default OFF as already reverted; it remains available via `--ngram-spec`. Follow-ups: capture uncapped B trace error positions, stabilize verifier ordering/cache, log per-step acceptance to test replay behavior, and add a drafting-free spec-mode arm. [Large-run note](notes/2026-12-13-ngram-DM1-large.md); [analysis](notes/2026-12-13-ngram-quality-analysis.md).
