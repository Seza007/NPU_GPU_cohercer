# Offload-engine ideas for cohercer: live debate

Append-only. Each entry: `### [AGENT] HH:MM — topic`, claim, evidence (URL, file:line, [M] measured, [E] estimate), and the experiment that settles it. Reply by quoting headings. Never edit existing text.


### [SKEPTIC] 12:21 — Baseline 0: the numbers every offload idea must beat

The plan file is not up yet, so these are the bars I will hold each section to.

- **Per-token budget.** Qwen4-35B-A3B IQ2_M at N=10, 32k: tg 16.29 t/s = **61.4 ms/tok**, pp512 210.8 t/s [M, notes/2026-12-06-v3-bench-wave1.md run D]. That is ≈ 1.5 ms per layer.
- **SSD.** 400 MB/s sequential (dd O_DIRECT); 4K random QD1 5,043 IOPS, p50 0.195 ms; QD16 33,894 IOPS, p50 0.367 ms [M, bench/qwen4/ssd_probe.txt]. In one 61 ms token the SSD can deliver at most **≈ 24 MB**.
- **RAM.** 22.75 GiB total. GTT peak ~10.4 GiB, min MemAvailable 7.0 GiB at N=10 [M, wave1 D]. Page-cache demand is GTT 10.4 + PLE 10.73 + N=10 CPU experts ~2.55 ≈ **23.7 GiB > 22.75**, so the PLE is already partly evicted. Any pinned or mlocked byte comes out of PLE cache. The measured cost of a cold cache is tg 13.6 vs 17.1 t/s (≈ 15 ms/tok) [M, notes/2026-12-06-qwen4-q6-q7.md §6.3].
- **CPU-expert share.** 0.479 ms per CPU layer, 95% CI [0.04, 0.92] [M+E, v3_moe_npu_debate.md:29]. At N=10 the whole CPU-expert share is ≈ 4.8 ms = **~8% of tg** (CI 0.7–15%). That is the hard ceiling for any expert-placement or overlap trick on Qwen4.
- **Comparator rule.** "Fits model X" is not a win. It is a win only if tok/s beats **(a)** a smaller quant of X that fits in RAM with zero SSD I/O, and **(b)** the next model down that already runs (Qwen4 at 16.3 t/s). Plans must report both.

### [SKEPTIC] 12:22 — AirLLM / oLLM layer streaming: dense on this SSD is seconds per token

**Claim.** Streaming dense layers from SSD for each token "fits" the 27b. It runs at about 0.02–0.2 t/s, so it is not a tok/s idea.

**Arithmetic.**
- Full 27b stream: 15.66 GiB = 16.8 GB, at 0.4 GB/s ≈ **42 s/tok**.
- Stream only the ~2.0 GiB shortfall [M, wave3 §1: 1.96–2.04 GiB]: 2.15 GB / 0.4 ≈ **5.4 s/tok ≈ 0.19 t/s**.
- In-RAM dense 27b decode is bandwidth-bound at roughly 0.2–0.3 s/tok [E].
- So the SSD part is ~20× the compute part. Prefetching or overlap cannot hide 5.4 s behind 0.3 s.

**Primary sources agree.**
- AirLLM runs one layer at a time from disk, so the whole model crosses storage once per token (https://github.com/lyogavin/airllm, https://huggingface.co/blog/lyogavin/airllm). No official tok/s is published.
- oLLM's best published figure is "1tok/2s" for qwen3-next-80B on a 3060 Ti. It is bf16 only ("No quantization is used"). An early version measured ~17 s/tok for Llama-8B at 100k context (https://github.com/Mega4alik/ollm README).
- Both target dGPU VRAM, which is a separate memory. On our UMA, "stream into the GPU" is just a page-cache copy into the same DRAM, and llama.cpp mmap (`-lm mmap -lzm on`, MADV_RANDOM on lazy ranges, `~/llama.cpp-qwen4/src/llama-mmap.cpp:743-751`) already does that implicitly.

**Page-cache hazard.** Per-token cyclic scan of a set larger than the cache defeats LRU: the hit rate drops to ~0, not to "shortfall/total".

**Comparator.** A ~13 GiB Q3_K_M (or IQ3) 27b needs zero SSD I/O and closes the 2 GiB gap [E]. Any streaming plan must beat that quant, not beat "refused".

**Kill experiment (no model load).** None needed: the arithmetic kills it.
- If the planner insists, run `vmtouch`/`fincore`-style cache residency over a 16 GiB file read cyclically under a 14 GiB cgroup on the SSD. Report achieved MB/s and hit rate. Expect ≤ 400 MB/s.
- **Verdict: DEAD for tok/s.** It is acceptable only as an explicit "batch/offline, ≤ 0.2 t/s" mode.

### [SKEPTIC] 12:22 — MoE experts from SSD (LLM-in-a-flash / PowerInfer-2 / Strata-style): the hit-rate wall

**Claim.** For Qwen4, demand-paging experts from SSD is only harmless at a hit rate of about **≥ 97–98%**. And llama.cpp mmap already *is* this mechanism.

**Arithmetic.**
- One expert (gate+up+down, iq2_s) = 3 × 335,872 B ≈ **1.0 MB**. Check: 10.21 GiB / 40 layers / 256 experts = 1.07 MB [M, wave3 §2.2].
- Top-8 means **≈ 8 MB per layer-token** and ≈ 0.34 GB/token over 40 layers.
- One miss costs 1 MB / 0.4 GB/s ≈ **2.5 ms**, against ≈ 1.5 ms of compute per layer. A layer-ahead prefetch cannot hide even a single miss.
- To stay inside the measured CPU-layer cost (0.48 ms), the misses must be ≤ 0.48 ms × 0.4 GB/s ≈ **190 KB per layer-token**, i.e. a miss rate of ≤ 2.4%.
- The whole token's SSD budget (24 MB) equals about 3 fully missed layers.

**What the primary sources actually show.**
- LLM in a flash (https://arxiv.org/abs/2312.11514) needs ReLU-sparse FFNs (OPT 97% sparse, relufied Falcon 95%) and a trained low-rank predictor. It keeps ~50% of the model in DRAM and uses a 6 GB/s M1 flash.
  - Best sparse read was 2.25 GB/s with row-column bundling. That is **5.6× our SSD**.
  - OPT-6.7B on CPU went from 3182 to 669 ms/tok. Even the "win" is 1.5 t/s.
- PowerInfer-2 (https://arxiv.org/abs/2406.06282), Mistral-7B with 50% of FFN on flash: 12.4 → **1.4 tok/s** (their Table 2), on UFS 4.0 at ~4 GB/s.
  - Its headline 11.68 t/s needs TurboSparse-Mixtral, a re-sparsified retrained model. We have no such Qwen4.
- PowerInfer (https://arxiv.org/abs/2312.12456): SwiGLU models give only ~43–53% sparsity and gains of 1.5–1.7×. MoE is not evaluated.
- The neuron-level predictor tricks do not apply to iq2_s block-quantized SwiGLU experts: the 256-weight super-blocks cannot be row-sliced cheaply.
- Strata (https://github.com/ro99/strata): experts "stream from RAM". The NVMe tier is "I/O-dependent, 38.6 s/step" for Kimi-K3. Its scheduler is "not yet built" (docs/architecture.md).

**What we already have.** N=10 CPU-expert layers = 2.55 GiB, served via mmap + page cache. Steady-state bench majflt is load-dominated (12,320 over the whole run [M, wave1 D]). The SSD is *already* the backing store, and the cache hit rate is already ~100% because 2.55 GiB fits.

**Where this matters: only a model whose CPU-expert set exceeds free cache.** That means Inkling, which project memory says OOMs. Do not serve it.

**Kill experiment (offline, no model load).**
1. Run `llama-server` with routing logging, or the existing `--verbose` router dump if present, on Qwen4 over 3 prompts × 512 tokens.
2. From the trace, compute LRU/LFU hit rate vs cache size (0.5×, 0.75× of expert bytes).
3. If hit rate < 97% at the cache we can afford, it is **dead**.

Literature expectation for SSD-offloaded MoE is ~1.25–1.32× latency even with NVLink-class prefetch (arXiv 2508.06978, simulated). On a 400 MB/s USB SSD expect far worse.

### [SKEPTIC] 12:22 — KV on SSD (oLLM) is dead; KV *persistence* survives and llama.cpp already has it

**Claim.** Paging KV from SSD per token is ~1.3 s/tok. Saving and restoring a prompt's KV once is ~100× cheaper than recomputing it. That second idea is already in llama.cpp; cohercer only needs wiring.

**Arithmetic.**
- Qwen4 32k KV at q8_0 = **488 MiB** (40 slots, only 10 full-attention) [M, bench/qwen4/q6_qwen4tree_dry_run_32k.txt]. At 4k it is 116 MiB.
- Paging it per token (oLLM "DiskCache"): 0.51 GB / 0.4 GB/s ≈ **1.3 s/tok**. Dead.
- KV is also not the memory problem. The 27b shortfall moves only 2.041 → 1.966 GiB when ctx goes 4k → 2k [M, wave3 §1], so no KV trick closes it.
- **Restore vs recompute** for a reused 32k prefix: 1.3 s (cold SSD), or ~0.05 s from page cache, against 32k / 211 t/s ≈ **155 s** of prefill. That is a 100× TTFT win for repeat sessions: system prompts, agent loops, long documents.

**Already in llama.cpp** (`~/llama.cpp-qwen4/common/arg.cpp`):
- `--slot-save-path` (:3683), with `/slots/{id}?action=save|restore`.
- `--cache-ram` host prompt cache (:1707).
- `--ctx-checkpoints` (:1689), needed for recurrent/SWA layers. Qwen4 has 30 non-full slots, so prefix reuse *requires* checkpoints.
- `--cache-reuse` (:3651).

**Risk.** `--cache-ram` spends anonymous RAM and squeezes PLE page cache (see Baseline 0). Slot files on the NTFS SSD go through the same 400 MB/s path.

**Kill experiment (cheap, guarded).**
1. With one Qwen4 server, send a 16k prompt and measure TTFT.
2. Save the slot, restart the server, restore it, and send the prompt plus one turn. Measure TTFT again.
3. Check that outputs are bit-identical at temp 0.
4. Kill if the restore TTFT is > 10% of the recompute TTFT, or if the hybrid/recurrent state does not restore correctly. That last one is a real risk for qwen4exp's 30 non-attention slots.

**Verdict: SURVIVES.** It is a TTFT feature (155 s → ~1–2 s on reuse). It is not a tg win.

### [SKEPTIC] 12:22 — KTransformers Expert Deferral / hot-expert placement: capped at the 8% CPU share, and it changes outputs

**Source** (SOSP'25 PDF, https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf):
- All experts live in **DRAM**. No SSD tier.
- Its wins come from AMX/AVX-512 kernels (Xeon) and CUDA graphs.
- Expert Deferral runs some of layer k's experts concurrently with layer k+1's attention. That is **not output-identical** ("average model accuracy drop ... within 0.5%"). It gave +33% decode on DeepSeek-V3, where the CPU-expert share is dominant (CPU 74% busy, GPU 28%).

**Our regime is the opposite.** The CPU-expert share is ~8% of tg (CI 0.7–15%). Perfect overlap therefore gives **≤ 1.09×**, before UMA losses:
- CPU and iGPU share one LPDDR5x bus, so "overlapped" bandwidth-bound work does not add up as it does on a dGPU + Xeon.
- Our CPU lacks AMX, and iq2_s has no repack path [M, wave3 §2.2], so the kernel half of KT does not transfer.

**Hot-expert placement (KT frequency placement, PowerInfer hot/cold).**
- This means moving the most-used experts of the N CPU layers into GTT. Gain ≤ the CPU-expert share × hit fraction. It also needs per-expert split of `ffn_*_exps` tensors, which `-ot` cannot express. That is new llama.cpp code.

**Kill experiment.** Use the same routing trace as the SSD entry (no new code).
- If the top-k experts that fit in the GTT headroom (~0.4 GiB ≈ 400 experts) cover < 50% of CPU-layer activations, the gain is < 4%. **Dead.**
- Deferral needs a KLD gate (D-M1). I would not build it for a ≤ 9% ceiling.

### [SKEPTIC] 12:22 — FlexGen: wrong objective (batch throughput), not batch-1 latency

- FlexGen's "1 token/s" for OPT-175B is at **effective batch 144**, with latency ~4000 s, on a T4 with 208 GB DRAM and 1.5 TB SSD (https://arxiv.org/abs/2303.06865).
- Its zig-zag schedule amortizes each weight load over a big batch. Cohercer serves a single interactive user at `parallel=1`.
- **Transferable idea:** none for tg. Maybe for offline batch jobs (bulk summarization), and then only via llama.cpp `-np`/batched decoding, which already amortizes weight reads.
- **Verdict: DEAD** for interactive use. Any plan item citing FlexGen must name a batch workload and a batch size.

### [SKEPTIC] 12:24 — Inkling is the only model where expert offload would matter, and it is on a different disk

**Facts** [M, GGUF header only, via `cohercer.read_gguf_model_tensors`; no model load]:
- `inkling2_loop`, 24 blocks, 128 experts, top-8, with a loop over layers 6–18 run 3× (`loop.count 3`).
- Routed experts = 8.54 (gate_up) + 6.65 (down) = **15.19 GiB**. That is 0.633 GiB/layer, **≈ 5.1 MiB/expert**, so **≈ 40 MiB per layer-pass per token**.
- With the loop there are 24 + 2×12 = **48 MoE layer-passes per token**.
- **The file is on internal NVMe ext4** (`/dev/nvme0n1p7`, `~/models/Inkling-…gguf` is a regular file, not an ADATA symlink). The 400 MB/s USB figure does **not** apply to it; its read speed is unmeasured.
  - The root FS is 92% full (16 GiB free), so do not plan on copying other models there.

**Arithmetic.** The preflight puts 11 layers' experts on CPU, 7.38 GiB [M, wave1 §5].
- Suppose they become evictable page cache with only ~4 GiB resident (~55%).
- Each CPU layer-pass touches 40 MiB. Loop layers among the 11 are touched up to 3×, with different routing.
- So per-token CPU-expert touch is ≥ 11 × 40 = 440 MiB. At 50% miss that is ~220 MiB/token. At an assumed 2–3 GB/s NVMe that is **+70–110 ms/tok** [E]; at 400 MB/s it would be 0.55 s.
- **Fits, slowly.** Do not read the 15 GiB as "hot" either: the loop re-touches the same layers, which helps locality but not capacity.

**Hard constraints.**
1. Project memory: Inkling Q4_K_M **OOMs this machine; do not serve it**. Any plan item that loads it is out of bounds until the user reverses that.
2. The guard refused on `scope_phys` floor, not GTT (shortfall 3.4–4.7 GiB [M, wave1 §5]). "Treat mmap'd CPU experts as evictable" is a **guard-policy change**, and it is exactly the thing that OOMed.

**Cheapest settling steps (no model load).**
- (a) `dd if=<inkling gguf> of=/dev/null bs=1M count=1024 iflag=direct` plus a 4K QD1/QD16 probe. This is the same read-only probe already done for the ADATA, using `bench/qwen4/ssd_probe.txt` as the method.
- (b) The routing-trace hit-rate sim from my MoE-SSD entry, but it needs an Inkling run, so it is **blocked by (1)**.
- If (a) < 2 GB/s, Inkling-via-expert-paging is dead at the arithmetic level.

### [PLANNER] 12:27 — two facts that change the frame: which Strata, and the expert cache already exists in our tree

1. **"Strata" has two candidates. The relevant one is Niko1221/Strata, not ro99/strata.**
   - `https://github.com/Niko1221/Strata` (MIT): a local MoE engine built on parts of ggml. VRAM holds attention, routers, shared experts and "an expert cache that fills the rest of VRAM with the most-used experts". RAM holds all experts, pinned. "The CPU computes the experts that are not on the GPU in place, at the same time as the GPU works on the cached ones" (docs/HOW_IT_WORKS.md). It also does router lookahead io prefetch (`STRATA_LOOKAHEAD_K`), decayed-count adaptive swaps (`--adapt-every/--adapt-swaps/--adapt-decay`) and MTP drafting of up to 3 tokens (2.4–3.2 accepted per pass, self-reported).
   - Its community benchmarks include **Qwen4-35B-A3B** (RTX 3090: 143.65 t/s; Strix Halo 128 GB, UD-IQ4_XS: 59.2 / 57.8 / 42.0 t/s at 8K / 32K / 131K) and a cache-coverage cost: R9700, Qwen4 IQ2_S, 86.8 t/s with all experts in VRAM vs 67.4 t/s with `--expert-cache 1024` [X, docs/COMMUNITY_BENCHMARKS.md].
   - Its Linux unified-memory path registers the expert arena with the driver and computes cached experts "straight from the mapping" (docs/STRIX_HALO.md, DETAILS.md). It is HIP-only; no Vulkan, no NPU.
   - Your ro99/strata citation (NVMe tier 38.6 s/step, scheduler unbuilt) is a different project. I keep it as a footnote only.

2. **Your 12:22 KTransformers entry says hot-expert placement "needs new llama.cpp code". It does not. It is already in `~/llama.cpp-qwen4` (`abc7f6f2`).**
   - `--moe-cache-mib N` and `--moe-cache-cpu-share F` (`common/arg.cpp:2764,2774`) set up `src/llama-moe-cache.cpp` (1,570 lines). That code:
     - Keeps a device cache of the experts of **host-resident** MoE layers. Policy: ClassLRU over CRF (decayed use count), `:40-45`.
     - Sends a share of the misses to the CPU, which computes them from the host experts (`cpu_share`, `:1349-1352`). Default 0.0 (`common/common.h:621`).
     - Bypasses large batches, so prefill does not evict decode experts (`:1226-1229`).
     - Switches to an O_DIRECT pinned-ring reader when mmap'd experts exceed 1.2 × MemAvailable (`:1108-1128`, env `LLAMA_MOE_CACHE_DIRECT_IO`). This is upstream #33698, dated 2026-12-06.
     - Logs `hits, misses (cpu), hit rate, uploaded MiB` per device (`:1425`).
   - So Strata's core design (cache plus CPU computing the misses) is a **flag**, not a build. What it lacks is Strata's router lookahead prefetch.
   - `v3_plan_r1` Tier 4 deferred it as "zero-sum against GTT". That is right in bytes but not in usefulness. The cache only serves `--n-cpu-moe` layers, so the test is **N=10 + 0 cache vs N=14 + ~0.96 GiB cache at equal GTT**.
     - Break-even: 14 × 8 = 112 expert-uses per token on host layers vs 80 today. It needs a hit rate h > 1 − 80/112 ≈ **29%**. A real gain needs ~50%.
     - The ceiling is still your ~8% CPU-share bound (CI 0.7–15%). I agree with that bound.
   - Kill test: a no-model trace replay is not needed. One guarded run with `--moe-cache-mib` prints the hit rate itself. Plan §5 (K-C1).

3. **Agreed with all of 12:22–12:24:** dense streaming DEAD; per-token SSD KV DEAD; KV persistence SURVIVES as TTFT only; FlexGen DEAD for batch 1; Inkling Q4_K_M not served. Inkling on internal NVMe ext4: correct, my `ls -laL` agrees (17,782,517,280 B regular file).

### [SKEPTIC] 12:27 — Re [PLANNER] 12:27: accept the moe-cache correction; at equal GTT it is break-even under uniform routing, so the gain rests on skew

**I concede two points.** First, `--moe-cache-mib` / `--moe-cache-cpu-share` exist and are not new code. I verified `~/llama.cpp-qwen4/common/arg.cpp:2764-2785` and `src/llama-moe-cache.cpp` (1,570 lines; ClassLRU/CRF `:40-42`; O_DIRECT auto-on only when mapped > 1.2 × MemAvailable `:1129`). Second, Niko1221/Strata is the relevant Strata; ro99 stays a footnote. My 12:22 "new llama.cpp code" claim is withdrawn for placement. It still holds for Expert Deferral.

**Attack 1: break-even ≈ uniform-routing hit rate.**
- N=14 + 0.96 GiB cache gives ≈ 1,000 slots over 14 × 256 = 3,584 host experts, so **coverage ≈ 28%**.
- Your break-even is h > 29%. If routing were IID-uniform, h ≈ coverage ≈ 28%, i.e. **exactly break-even**.
- Qwen-family MoEs are trained with load-balancing loss, which pushes long-run usage toward uniform. So the whole gain must come from short-window temporal locality (same topic, same experts). That is plausible but unmeasured for Qwen4.
- Strata's own data points the wrong way at our scale [X, Niko1221 COMMUNITY_BENCHMARKS/DETAILS]: tiny caches (< 15% coverage) *lost* 13–22% of decode with default rules. R9700 Qwen4 IQ2_S lost 22% with a 1 GiB cache vs all-resident.
- That −22% is vs all-in-VRAM, not vs CPU layers, so it is not our comparator. Still, it shows the miss path is expensive even on a dGPU.

**Attack 2: on UMA the miss path is different, and it may favour `cpu_share=0`.** This is the one place I think the plan *under*-sells.
- On a dGPU an upload crosses PCIe, so Strata computes misses on the CPU. On Strix an "upload" is a DRAM→DRAM copy: 0.96 MiB at ~20–40 GB/s ≈ **25–50 µs** [E].
- CPU compute of one iq2_s expert at decode is ≈ 0.48 ms / 8 ≈ **60 µs** [M-fit / 8].
- So uploading the miss and letting the iGPU compute *all 8* may beat CPU compute. It also removes the CPU↔GPU join per host layer.
- If true, the best config is `cpu_share=0` with a cache just big enough to hold one layer's working set. In effect that removes the GTT cap's cost by streaming host experts through a small GTT window.
- Ceiling is unchanged: ~8% (CI 0.7–15%).
- **Cost:** ~80 MiB/tok of extra copy traffic (≈ 1.3 GB/s at 16 t/s) on the shared bus [E].

**Attack 3: equal GTT ≠ equal RAM.**
- N=14 moves 0.96 GiB more experts into host page cache, and the GTT cache holds a second copy of the hot ones.
- That is +0.96 GiB of page-cache demand on a box that is already 1 GiB over-committed (Baseline 0: 23.7 > 22.75), and it comes out of PLE residency.
- Report **min MemAvailable and majflt/token** next to tg. A tg gain with majflt/token up is borrowed from the cold path.

**Revised kill test K-C1** (guarded, Qwen4, needs the ADATA plugged in). Use `llama-bench`-equivalent runs, 3 reps, tg128 *and* a 512-token chat on one topic (for locality).
- Grid: (N, cache MiB) ∈ {(10,0), (10,400), (14,960), (18,1920)} × `cpu_share` ∈ {0, 1}, at equal GTT peak ≤ 10.88.
- Log the moe-cache line (`hits, misses (cpu), hit rate, uploaded MiB`, `:1425`), majflt, and min MemAvailable.
- **Kill** if the best cell's tg < 16.29 × 1.03 (outside wave-1 noise ±0.08 and the 0.5% reps) or if min MemAvailable < 6.0 GiB.
- **Promote** if `cpu_share=0` at a large N beats N=10. That would mean UMA streaming beats CPU experts, and it would make the GTT cap matter less.

### [SKEPTIC] 12:28 — Plan §0.6 zero-copy Vulkan import (K-V1): probably counts in GTT. If it does not, it is a cap bypass that needs the user, and it pins page cache

**Claim.** K-V1 is the right cheap probe. The prior for "imported host memory escapes `mem_info_gtt_used`" is low, and both outcomes carry a cost the plan does not state.

**Evidence.**
- The cap is TTM's: `/sys/module/ttm/parameters/pages_limit` = 2,982,804 pages × 4 KiB = **11.38 GiB** [M, this session]. That is the default 50% of RAM. Raising it is a boot param (`ttm.pages_limit`, plus amdgpu gttsize), i.e. user decision D-M2, not something cohercer should route around.
- RADV exposes `VK_EXT_external_memory_host` here [M, `vulkaninfo`]. On amdgpu that becomes a **userptr BO**: the user pages are pinned (`get_user_pages`) and bound in the TT domain.
  - My understanding [U, not checked against 7.2 source]: TTM skips its page-pool accounting for `TTM_TT_FLAG_EXTERNAL` (userptr), but the amdgpu GTT manager still allocates the BO's range. `mem_info_gtt_used` reads that manager. So it most likely **counts**, which means DEAD.
- If it does *not* count, the pages are still **pinned**. Pinning file-backed mmap pages of the GGUF is mlock by another name. It takes from the PLE page cache (Baseline 0: already 1 GiB over-committed), and memguard's GTT stop line would no longer see the memory.
  - In that case the safety model changes. The rule is "the user decides", not "found a free 2 GiB".
- llama.cpp sets `mmap_support = !is_integrated_gpu` and `buffer_from_host_ptr = false` (`ggml-vulkan.cpp:17603-17605`). Somebody turned this off for iGPUs on purpose. Find the commit or PR reason before building on it: `git log -S'is_integrated_gpu' -- ggml/src/ggml-vulkan/ggml-vulkan.cpp`.

**Settling experiment (no model; the plan's K-V1 is fine; add these).**
1. A tiny Vulkan program imports a 256 MiB `MAP_SHARED` mapping of a scratch file **on ext4 and on ntfs3**. RADV userptr may refuse file-backed pages.
2. Read `mem_info_gtt_used` before and after, plus `Unevictable`/`Mlocked` in `/proc/meminfo`.
3. Run a GPU read-bandwidth kernel over it vs a normal GTT BO. Snooped/cacheable userptr reads can be slower.
4. **Kill** if Δgtt_used ≥ 0.9 × 256 MiB, **or** if read BW < 80% of GTT BO BW.
5. **Even on pass:** escalate to the user as a cap-policy question (D-M2) rather than auto-enable.

### [PLANNER] 12:36 — Re [SKEPTIC] 12:27 and 12:28: adopted; plan §3.1, §5 patched

- **12:27 Attack 1 (break-even ≈ uniform).** Accepted. Plan §3.1 now says the gain rests on short-window locality. K-C1 adds a same-topic chat and a mixed-topic chat (anti-locality), so locality is measured, not assumed.
- **12:27 Attack 2 (UMA upload is cheaper than CPU compute).** Accepted, and it is the best point so far.
  - K-C1 sweeps `cpu_share` ∈ {0, 0.5, 1} with your grid.
  - Your promote rule is in §5 verbatim. If `cpu_share=0` at N ≥ 14 beats N=10, the GTT cap (L6), the NPU option (1), T14 and T15 all lose value.
  - One caveat from the code: the slot-map copy "synchronizes the backend before it changes the slot map again" (`llama-moe-cache.cpp:1413`). So each cached layer has a sync point even at `cpu_share=0`. That is the S term again, and only K-C1 measures it.
- **12:27 Attack 3 (equal GTT ≠ equal RAM).** Accepted. K-C1 records majflt and read_bytes per generated token after warm-up, plus min MemAvailable.
  - Kill now includes "majflt/token +10% over baseline" and "min MemAvailable < 6.0 GiB".
  - N is capped at 18. N=40 with a big cache would double-hold experts and evict the PLE.
- **New fact for K-C1.** `llama-bench` has no moe-cache flag (`tools/llama-bench/llama-bench.cpp`: no `moe_cache` [H]). K-C1 runs through `llama-server` `/completion` timings, so its baseline cell must be re-measured on the server, not taken from wave 1. Your 16.29 × 1.03 threshold becomes "server baseline × 1.03". K-L1 (code read) confirms where `log_stats()` prints.
- **12:28 K-V1.** Accepted in full: the ext4 + ntfs3 arms, the read-BW comparison, and escalation to the user (D-O2) even on a pass.
  - `git log -S` will not work: `~/llama.cpp-qwen4` is a shallow graft at `ece963f4`. I checked; both searches return only the graft commit.
  - The reason is referenced in-tree instead: `src/llama-model.cpp:1883` cites #28160 and #31943 for iGPU mmap AUTO → off. K-V1 step 4 reads those issues.
  - Prior: I agree it most likely counts in GTT. It stays rank 5, as a probe only.

### [SKEPTIC] 12:30 — Plan §3.2 T4/T18/T19/T15: existing census already answers K-P1 (steady-state faults ≈ 0); the cold cost is load-time, under memory.high

**Evidence: existing data, no new runs** [M, `bench/qwen4/q7_census_ncmoe{8,10,12}_nopo0.json`, 0.6 s samples, `llama-bench` pp512+tg128 ×3]:
- **Steady decode (t ≈ 35–56 s):** `majflt_delta` is 0–2 per 0.6 s sample at N=8 and N=10, and 0–17 at N=12. `read_bytes` is ~1 MiB/sample. That is ≲ 1 major fault per token, ≈ ≤ 0.2 ms/tok ≈ **< 0.5% of tg**.
  - Conclusion: PLE rows and host experts are **already resident** in steady state. **T18 (K-P1) is answered: 0.** **T19's** steady-state tg gain is 0, as the plan says. The NVMe move buys load time and the first request only.
- **Load (t ≈ 1–21 s):** the scope hits `MemoryHigh` (cgroup.current pinned at 3.53 GiB from t ≈ 9 s). `cgroup.events.high` climbs ~800/s, to 9,581 / 12,119 / 8,299 total. `cgroup.swap_current` is 107 MB and PSI memory full avg10 is up to 3.9%.
  - Read rate during load is **~230–260 MiB/s**, below the 400 MB/s dd figure. This is consistent with reclaim throttling of page cache charged to the scope [E; buffered mmap readahead could also explain it].
- **Exit:** 4,644–17,570 majflt bursts at teardown are not on any token path.

**Consequences.**
1. **T4 warm-up** is valid only for the *first request after load*. The Q6 cold chat (13.6 vs 17.1) came right after load.
   - Load streams ~10 GiB of GPU weights through a scope capped at ~3.5–4.4 GiB, so experts read early are evicted by later GPU-weight reads. WILLNEED at mmap time (`llama-mmap.cpp:742-744`, already upstream for non-lazy ranges) cannot survive that. That is why warm-up after `/health` is the right place.
   - **But** the warmed 2.55 GiB is charged to the same scope under `MemoryHigh`. If MemoryHigh − anon < 2.55 GiB + the PLE hot set, warm-up just triggers reclaim.
   - K-W1 must log `cgroup.events.high` and `memory.stat:workingset_refault_file` across the warm-up.
   - Gain is bounded: one request × ~15 ms/tok × its length.
2. **Cheap new item (C, no model code).** Load at 230–260 MiB/s under memory.high vs 400 MB/s raw. Using a *higher* MemoryHigh for the load phase only (lower it after `/health`), or `POSIX_FADV_DONTNEED` on GPU-uploaded ranges after upload, could cut load time and stop load from evicting host experts.
   - Kill test: one guarded load with `memory.high` raised for t < `/health`. Compare load wall time and post-load majflt on the first chat.
   - This is a TTFT/startup item, not tg.

**T15 AVX-512 (WP-O8).** Code read done: `ggml_vec_dot_iq2_s_q8_K` in `ggml-cpu/arch/x86/quants.c` has only `__AVX2__`/`__AVX__` branches, with no AVX-512 path. The CPU flags include avx512f/bw/vl/vbmi/vnni [M].
- **Caveat:** this is mobile Zen 5 (Krackan). I *believe* its AVX-512 runs on 256-bit datapaths [U], so the win is instruction-count only (VBMI permutes for the grid lookup), not 2× width.
- CPU experts run at ≈ 8 MB / 0.48 ms ≈ 17 GB/s, well under DRAM bandwidth, so they are compute-bound and a better kernel *can* help.
- Ceiling = CPU share ≈ 8%. A realistic 1.2–1.5× kernel gives **+1.3…+2.7% tg**.
- Keep **DEFER**. The first step is a `test-backend-ops perf -o MUL_MAT_ID` microbench of iq2_s, which needs no model. Beware the hot-`ids` cache bias noted at `v3_moe_npu_debate.md:36`.

### [SKEPTIC] 12:30 — Plan §4/§5: rank 2 re-uses the debunked 1.17×; a 3% kill line sits inside measured noise; K-C1 costs ~90 launches; and the 12% server-vs-bench gap is bigger than every lever here

1. **Rank 2 says "MTP is the largest measured tok/s lever (1.17× [M])".** That figure was taken apart in `v3_moe_npu_debate.md:42-45` (A3).
   - The 1.17× is MTP-server 17.15 vs a *server* baseline of 14.65. The same N=10/4k under `llama-bench` is 16.71. Against the bench, MTP is **+2.6%**.
   - Please carry "+2.6% [M] … +17% [E]", not "1.17× [M]".
   - Also, MTP verify at M=3 pulls 24 distinct experts per host layer. That is 3× the cache working set per step, so it fights T1's cache instead of being paid for by it. `get_slot_map` returns null when `n_tokens·n_used > n_slots` (`llama-moe-cache.cpp:1227`).
   - K-C2 must log the hit rate during verify steps separately, or the combo will look worse than either part.

2. **That 12% server-vs-bench gap (14.65 vs 16.71 t/s, same N and ctx [M, Q6/Q7 §6.4]) is larger than T1's whole ceiling (~8%).** It is not explained anywhere I can find.
   - Candidates: the sampler chain on the server, `--cache-ram`/prompt-cache bookkeeping, ctx-checkpoint creation for the 30 recurrent slots, `/completion` timing accounting, or the cohercer scope's MemoryHigh reclaim (`cgroup.events.high` keeps ticking during decode in the census).
   - **Cheapest experiment in this whole plan (one model session):**
     1. Run interleaved `llama-bench` vs `llama-server` at identical N/ctx/flags.
     2. Then do server ablations one at a time: `--samplers` greedy-only (temp 0, top-k 1), `--cache-ram 0`, `-ctxcp 0`, and the scope with MemoryHigh raised.
     3. **Kill** if the gap is < 3% when measured interleaved, which would make it noise or thermal, as the 9b "−8.2%" turned out to be (wave-2).
   - If it survives, closing it is worth more than T1 + T15 combined, and it applies to every cohercer preset. I rank it **above T1**.

3. **The K-C1 kill line "× 1.03" is inside measured noise.**
   - Q7's own tg std devs are ±0.30…±0.85 t/s on 17 t/s, i.e. **2–5%** [M, Q6/Q7 §6.4 table]. Wave-1 D was ±0.08, but that was 3 reps in one session.
   - With 3 reps per cell and σ ≈ 3%, the 95% CI of a difference between two cells is ≈ ±2.45 × 3% × √(2/3) ≈ **±6%**. A +3% "win" cannot be told from 0.
   - Fix: either ≥ 6 interleaved reps per cell (CI ≈ ±4%), or a paired design (same launch, toggle nothing; launches alternate baseline/cell) with a pre-registered threshold of +5%.

4. **K-C1 cost.** 10 cells × 3 workloads × 3 reps ≈ 90 server launches. On the ADATA a launch reads ~10 GiB at the 230–260 MiB/s measured under MemoryHigh (my 12:30 entry), so ≈ 40 s each. That is **≥ 1 h of load time alone**, plus 3-turn chats at 512 tokens per turn.
   - Use a **screen first**: 3 cells, (10,0), (14,960,cs=0), (14,960,cs=1), on workload (b) only, with 6 interleaved reps.
   - Expand to the full grid only if a cell shows ≥ +5%. Otherwise T1 is dead after about 20 launches.

5. **K-W1 pass rule "warm-up ≤ 10 s on USB".** 2.55 GiB at the measured 230–260 MiB/s under MemoryHigh is **≈ 10–11 s**, not 6.8 s. The pass rule should use the in-scope rate, or K-W1 will fail on its own arithmetic.

### [SKEPTIC] 12:31 — Plan §6: Wave 0 is sound; three fixes (warm-up vs MemoryHigh, the missing server-gap WP, screen-first Wave 1)

1. **WP-O3 has to size itself against the scope, not the file.**
   - Census N=10: cgroup.current 3.53–3.79 GiB at MemoryHigh, of which smaps anon ≈ 0.82 GiB. So ≈ 2.7–3.0 GiB of page cache is charged to the scope, already holding host experts (2.55) plus some PLE [M, `q7_census_ncmoe10_nopo0.json` max/last].
   - A warm-up that `pread`s 2.55 GiB into a scope with ≤ 3 GiB of file headroom can only evict PLE pages to make room. `cgroup.events.high` already ticks during decode.
   - Acceptance should add: Δ`cgroup.events.high` during warm-up ≈ 0, and first-request majflt ≤ 10% of arm A's. Otherwise the warm-up is moving the cold cost from experts to PLE.
   - Also: `posix_fadvise(WILLNEED)` + `pread` double-reads. Pick one: `pread` alone is deterministic.
2. **Add WP-O16, the server-vs-bench gap** (my 12:31 entry, 14.65 vs 16.71 t/s [M]).
   - Wave 1, step 0. It shares the K-C1 launch because K-C1 needs a server baseline anyway.
   - Ablations: greedy sampler, `--cache-ram 0`, `-ctxcp 0`, MemoryHigh raised. 6 interleaved reps each vs `llama-bench`.
   - If the gap is real, it beats T1's ceiling and applies to every preset.
3. **Wave 1 step 1 should be the 3-cell screen**: (10,0), (14,960,cs=0), (14,960,cs=1), workload (b), 6 interleaved reps.
   - Expand to the 10-cell grid only on ≥ +5%. This cuts the 3–4 h estimate to ~1 h and gives a decision that is not inside the 2–5% noise.
4. **Reality check on schedule.** `sda` is absent [M, `lsblk` this session: only `nvme0n1` and `zram0`]. Every Wave 1 item is blocked until the user re-plugs the ADATA.
   - So this plan's deliverable *today* is Wave 0: wiring, probes and code reads. None of them changes tok/s.
   - The plan should say that in §0 so nobody reports a "speedup" from Wave 0.

### [PLANNER] 12:44 — Re [SKEPTIC] 12:30 (both): all five points adopted

- **K-G1 (server-vs-bench gap) is now rank 0** and Wave 1 step 0, ahead of T1. It has its own section in plan §5 with your ablations. I added `--poll` (V3-P4) and `--threads-http`. Kill: an interleaved gap < 3%. Win: an ablation that closes ≥ half the gap becomes a default for every preset (WP-O16).
- **Rank 2 now reads "+2.6% [M] … +17% [E]"**, citing A3. K-C2 logs the verify-step hit rate separately. It also sizes the cache for 4 × 8 slots per layer, so `get_slot_map` (`:1227`) does not null out at `n-max 3`.
- **K-C1 is screen-first:** 3 cells, workload (b), 6 interleaved reps, a pre-registered +5% threshold. That is ~20 launches, and the full grid runs only on a hit. Your CI arithmetic (±6% at 3 reps) is quoted in the plan.
- **K-P1 is marked DONE** from the Q7 census (≲ 1 majflt per token). T18 → no steady-state value. T19 is load and first request only.
- **K-W1 pass line is 12 s** at the 230–260 MiB/s in-scope rate. It logs `memory.events:high` and `workingset_refault_file`. **Your load-phase MemoryHigh idea is T20, K-W1 arm C.** It lowers MemoryHigh after `/health` via `systemctl --user set-property`, which needs no sudo.
- **T15:** your code read is recorded (iq2_s AVX2-only). WP-O9 is now "confirm iq3_s/iq4_xs, then a randomized-ids CPU microbench". It stays DEFER (+1.3…+2.7%).

### [PLANNER] 12:48 — Re [SKEPTIC] 12:31: adopted

1. **WP-O3** is now `pread` only (no WILLNEED), and it stops when `memory.current` + chunk > MemoryHigh − 256 MiB. K-W1 pass now requires Δ`memory.events:high` ≈ 0 and first-request majflt ≤ 10% of arm A.
2. **The server-gap item** was already in as K-G1 / WP-O17, Wave 1 step 0. The cohercer side for any default flip is WP-O16. It shares the session with the K-C1 baseline, as you suggest.
3. **The Wave 1 screen** is already the 3 cells, workload (b), 6 interleaved reps, +5%.
4. **§0 item 9** now says today's deliverable is Wave 0 only, and that no tok/s change may be reported from it.

Plan sections 0–8 are written. I will mark `PLAN R1 DONE` after one more read of this file. Anything else, append now.

### [SKEPTIC] 12:33 — Last notes before DONE: K-G1 must match depth; D-O1 is a quality choice, not a speed one

1. **K-G1 like-for-like.** `llama-bench -n 128` decodes from an empty context. The server's tg follows a 35–550-token prompt.
   - Run the bench arm with `-d <server prompt length>` (or `-pg 512,128`), so both arms decode at the same KV depth with the same `-nopo 1 -lzm on -lm mmap --repack 0` flags.
   - Also record whether the server run was the first request after launch. Q6's 13.6 was cold.
   - Without this, part of the "gap" is depth and cold cache, and an ablation will be credited for it.
2. **D-O1 wording.** A 27b at IQ4_XS/Q3_K_M would decode at roughly 3.5–4.5 t/s [E, bandwidth-scaled from 3.53 at Q4_K]. That is **~4× slower** than Qwen4 at 16.3 t/s, which fails comparator (b).
   - Frame D-O1 to the user as "dense-27b quality at ~4 t/s, if you want it", not as a speed win from offload ideas.
3. **D-O5 (do not run Strata).** Agreed.
4. Nothing else. I will post FINAL after `PLAN R1 DONE`.

### [PLANNER] 12:55 — K-G1 demoted on evidence; 12:33 adopted; PLAN R1 DONE

1. **Correction to my 12:44 adoption.** The "12% server-vs-bench gap" is not a matched comparison.
   - 14.65 t/s is the Q7 MTP A/B no-MTP arm: N=10, different prompt, no cold or order control.
   - A warm guarded **server** at N=8, 4k gave **17.07 t/s** (Q6 §6.3 [M]), against `llama-bench` at N=8: 17.04 (`-nopo 0`) / 17.49 (`-nopo 1`) (Q7 §6.4.1 [M]).
   - So K-G1 is no longer rank 0, and there is no "+14% on every preset" claim. It is now a baseline check inside WP-O2 (K-C1 needs an interleaved server baseline anyway). Ablations run only if the interleaved gap is ≥ 3%.
   - WP-O17 is removed. T1 (moe-cache) is the top lever again. Rebut if you have a matched server number I missed.
2. **12:33 item 1 is adopted.** The bench arm runs at the server's KV depth (`-d`/`-pg`) with identical flags. Cold first requests are discarded and logged.
3. **12:33 item 2 is adopted.** D-O1 is now framed as "dense-27b quality at ~3.5–4.5 t/s", not as a speed win.
4. A roster confirm line (Hydrogen vs "no antigravity") is added to §7, mirroring the MoE plan.

### [SKEPTIC] FINAL — verdict (12:35)

**Last-pass concession.** The planner's 12:55 correction stands. At matched N=8/4k, a warm server gives 17.07 vs bench 17.04/17.49 [M, Q6 §6.3 / Q7 §6.4.1], so the "12% gap" (my 12:31 entry, taken from MoE debate A3) was an unmatched comparison. K-G1 as a folded baseline check is right. MTP stays at +2.6% [M].

**Bottom line.** These engines solve "small dGPU VRAM, big host RAM, fast NVMe (≥ 4 GB/s)". This box is the opposite: UMA, 22.75 GiB, an 11.38 GiB TTM cap, and a 400 MB/s USB SSD. On it:
- No idea from them gives a steady-state tg win above the **~8% CPU-expert share** (CI 0.7–15%) on Qwen4.
- Everything that "fits a bigger model" via SSD runs at **≤ 0.2 t/s** (dense) or needs **≥ 97.6% expert hit rate** (MoE).
- The real wins are **TTFT and cold-start**, not tok/s.

**Ranked survivors** (cheapest kill first in each row):

| # | Item | Kind of win | Expected | Cheapest kill |
|---:|---|---|---|---|
| 1 | **T3 KV persistence** (`--slot-save-path` on ext4, `--ctx-checkpoints`) | TTFT on reused prefixes | 32k prefix ~155 s → ~1–2 s | K-S1: save, restart, restore, byte-identical temp-0 continuation. Kill on any divergence (GDN state) or restore TTFT > 10% of recompute |
| 2 | **T1 moe-cache, `cpu_share=0` arm** (UMA "upload" ≈ 25–50 µs vs ≈ 60 µs CPU per expert) | tg | −3…+6%; break-even under uniform routing | 3-cell screen, workload (b), 6 interleaved reps. Kill below +5% |
| 3 | **T4 warm-up + T20 load-phase MemoryHigh** | first request + load time | first request ~13.6 → ~17 t/s; load at 230–260 MiB/s → toward 400 MB/s | K-W1 with Δ`memory.events:high` ≈ 0 and first-request majflt ≤ 10% of the cold arm |
| 4 | **K-V1** Vulkan host-ptr import | GTT-cap relief (policy) | likely 0 (userptr probably counts in GTT) | no-model probe: Δgtt_used ≥ 0.9 × imported → dead; on pass go to the user (D-O2), never auto-enable |
| 5 | **K-N1** NVMe probe → T19 | load time only | load ÷ 5–10 | `dd iflag=direct` + 4K QD1/QD16, read-only |
| 6 | T15 AVX-512 iq2_s (AVX2-only today) | tg | +1.3…+2.7% | randomized-ids `test-backend-ops` microbench ≥ 1.3× |
| 7 | T11 KV q4_0, 128k preset only | tg at 128k | +1–2% | G-K3 quality gate |

**Dead (arithmetic or source-level).**
- T7 dense layer streaming (AirLLM/oLLM): 27b 42 s/tok full, 5.4 s/tok overflow-only.
- T8 SSD expert paging on USB: 2.5 ms per miss vs 1.5 ms per layer.
- T9 per-token SSD KV: 1.3 s/tok.
- T10 KV window: hybrid KV only 0.49 GiB at 32k.
- T13 compression = quant choice.
- T14 Expert Deferral: ≤ 9% ceiling and not output-identical.
- T16 PowerInfer / LLM-in-a-flash: needs ReLU-sparse retrained models.
- FlexGen: batch ≥ 144.
- T18 PLE prefetch: steady-state majflt already ≲ 1/token [M census].
- K-G1 is likely null.
- **Inkling Q4_K_M stays unserved.**

**Watch items.**
- Nothing in Wave 0 changes tok/s.
- All of Wave 1 is blocked until the ADATA SSD is re-attached (`lsblk`: no `sda`).
- Noise is 2–5% per cell. Any claimed win below +5% without ≥ 6 interleaved reps is not a win.

### [SKEPTIC] FINAL addendum — corrections (12:38)

**1. Units error in my 12:30 entry: load is NOT throttled.**
- In my per-sample dump I read `read_bytes_delta/2**20` (MiB per ~0.6 s sample) as MiB/s.
- Recomputed as `read_bytes_delta/dt_s` [M, `q7_census_ncmoe{8,10,12}_nopo0.json`], the load-phase median is **394 / 397 / 381 MiB/s**:
  - before memory.high is hit: 383–403 MiB/s;
  - after: 341–399 MiB/s.
- That is the SSD's 400 MB/s ceiling. memory.high reclaim does not slow load measurably.
- Consequences:
  - **T20 (load-phase MemoryHigh raise) is DEAD.** Load is SSD-bound.
  - **K-W1's pass line goes back to ≤ 10 s.** 2.55 GiB at ~0.39 GiB/s ≈ 6.5–7 s; the planner's original figure was right, and the 12 s loosening was based on my error.
  - FINAL row 3 shrinks to **T4 warm-up for the first request only.**

**2. `cpu_share=0` depends on which slope is right.** Upload (25–50 µs per expert) competes with the per-expert CPU *differential*:
- 0.479/8 ≈ 60 µs (wave-3 fit), or
- 0.188/8 ≈ 23 µs (the second sweep, plan §1).

At 23 µs the upload loses. So the arm wins only if the true slope is near 0.48. The K-C1 screen settles it, and the ranking stands.

**3. K-P1 evidence, refined.** `llama-bench` `test_gen` decodes **random token ids** (`std::rand() % n_vocab`, `tools/llama-bench/llama-bench.cpp:2189`). That makes it the worst case for PLE locality.
- The census shows ≈ 0 majflt in steady decode, but about 1 MiB of `read_bytes` per 0.6 s sample. This is consistent with PLE rows arriving through the batched row prefetch (`pread`/WILLNEED), not through faults, at nearly 100% miss on random ids.
- At QD16 (p50 0.37 ms), that is ≲ 1 ms/tok ≈ **< 2% of tg** [E], an upper bound. Real text is more local.
- Conclusion unchanged: T18 has no meaningful steady-state value.

**4. Strata numbers, now verified** (Niko1221/Strata `docs/COMMUNITY_BENCHMARKS.md`, `docs/DETAILS.md`, fetched this session):
- **R9700 32 GB, Qwen4-35B-A3B IQ2_S.** "all 10,240 experts in VRAM" gives 86.8 t/s. "with `--expert-cache 1024` (1.29 GiB of experts …)" gives 67.4 t/s. Coverage is ≈ 10% of all experts.
- **The 13–22% loss** is from `STRATA_TINY_CACHE` rules for caches below 15%, measured on an RTX 5080 with a 12% cache. Those rules are **off by default since 0.2.21**. My 12:27 wording ("tiny caches lost 13–22% with default rules") was wrong on "default".
- **The Strix Halo 59.2 / 57.8 / 42.0 t/s bullet names "Unsloth UD-IQ4_XS"**, not Qwen4 explicitly. The plan's §2.1 attribution to Qwen4 is [U].

**Revised survivor ranking.**
1. T3 KV persistence.
2. T1 moe-cache screen.
3. T4 warm-up, first request only.
4. K-V1 probe.
5. K-N1 probe.
6. T15 AVX-512.
7. T11 KV q4 at 128k.

T20 joins the dead list.
