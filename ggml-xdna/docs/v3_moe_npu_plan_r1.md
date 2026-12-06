# v3 MoE + NPU plan, round 1

Date: 2026-12-06. Branch `dev/v2-parallel`, after release v2.0.0. Status: draft for the Gemini Neon critique. Nothing in this plan has been built or run.

Inputs:
- `docs/v3_plan_r1.md`, including the §6 addendum.
- `docs/notes/2026-12-06-v3-bench-wave{1,2,3}.md`.
- `docs/notes/2026-12-06-qwen4-q6-q7.md`.
- `docs/notes/2026-12-06-v3-research-{backend,orchestration}.md`.
- `docs/rust_qwen4_plan_r2.md` §4 and §7.
- The AIE2P silicon/toolchain memory note.

Tags (same as `v3_plan_r1`):
- **[M]** measured; the report is cited.
- **[H]** read in code or a header, with `file:line`.
- **[E]** estimate; the formula is given.
- **[SPEC]** hypothesis, untested.
- **[X]** external figure, not reproduced in this repo.

Goal (user): get the most end-to-end tok/s and hardware use on MoE models. The main target is Qwen4-35B-A3B IQ2_M; Inkling-2-Mini is secondary. Building NPU dequant kernels is allowed.

## 0. Answer up front

1. **The NPU cannot free GTT.** Experts served by the NPU stay in host RAM. The CPU already serves host-resident experts. So the NPU can only *replace the CPU* on the `--n-cpu-moe` layers.
2. **That replacement has a small ceiling.** At N=10 the CPU-expert layers cost 4.79 ms of 61.1 ms per decoded token [E, from the wave-3 fit]. An NPU as fast as Vulkan would give **+8.5% tg at most**. A realistic NPU gives **−5% to +4% tg** [E]. In prefill it would be slower than the CPU, because each expert sees about 16 rows.
3. **Do not build the NPU MoE route yet.** Run kill experiments E1–E3 first (no model load, about 2–3 agent-days). Build the route only if all three pass, and then only for decode.
4. **Spending GTT does not need the NPU.** Each extra host layer already costs only 0.48 ms/token on the CPU [M-fit]. Freed GTT buys quality (bigger quant) or features (MTP, context), not speed. Bigger quants are limited by total RAM and PLE thrash, not by GTT.
5. **The tok/s levers that do pay are not NPU levers:**
   - MTP with its experts kept off GTT: 1.17× tg measured [M].
   - Raising the GTT cap, which allows N=0: +8.5% tg [E]. This is a user decision; it needs sudo.
   - ngram speculation for agent traffic [SPEC].
   - A `-ub` sweep for long prompts [SPEC].
   - Requantizing the q8_0 output head: +2–5.5% tg [E]. This is a user decision, and it may not be feasible (§5 L7).
   The plan runs these in parallel with the NPU kill experiments.
6. **Drop options (3) and (4):**
   - (3) GPU+NPU concurrent prefill: ≤ +3% pp even if perfect [E], and it needs the unbuilt Vulkan co-engine.
   - (4) Draft model on the NPU: it loses to the existing MTP head and has no draft model with a compatible vocab.
7. **Option (5), the memory path, enables (1) and gives no speedup by itself.** Probe E3 decides it. It costs one small C++ tool.

## 1. Measured baseline

Reference configuration: Qwen4-35B-A3B IQ2_M, `~/llama.cpp-qwen4` (`abc7f6f2`), XDNA off, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -t 8 -C 0xff --cpu-strict 1 -lm mmap -lzm on --repack 0 -nopo 1`.

| Config | pp512 t/s | tg128 t/s | GTT peak GiB | Source |
|---|---:|---:|---:|---|
| ctx 32k, N=10 | 210.84 ± 7.13 | 16.29 ± 0.08 | 10.40 | wave 1, run D [M] |
| sweep, N=8 | 185.01 ± 33.50 | 16.57 ± 0.03 | 10.84 (a warm re-run hit 10.90 and was killed) | wave 3 [M] |
| sweep, N=10 | 219.16 ± 7.99 | 16.33 ± 0.21 | 10.46 | wave 3 [M] |
| sweep, N=12 | 217.88 ± 0.26 | 16.32 ± 0.10 | 9.84 | wave 3 [M] |
| sweep, N=16 | 194.46 ± 18.45 | 15.56 ± 0.22 | 8.95 | wave 3 [M] |
| ctx 4k, N=8, `-nopo 1` | 228.57 ± 2.26 | 17.49 ± 0.54 | 10.76 | Q7 [M] |
| ctx 4k, N=8, `-nopo 0` | 197.35 ± 19.49 | 17.04 ± 0.74 | 10.74 | Q7 [M] |
| ctx 4k, N=10, server, no MTP / MTP `n-max 2` | — | 14.65 / 17.15 (1.17×, 60.5% accept) | 9.96 / 10.70 | Q7 [M] |

Notes on the numbers:
- Spread on tg is ±0.1–0.7 t/s. Differences under ~0.5 t/s are noise.
- The decode fit is `tg_ms = 56.27 + 0.479·N` [M-fit over N ∈ {8, 10, 12, 16}].
- The prefill slope (2.5 ms/layer, upper bound 27.7 ms/layer) comes from rows with up to ±33 t/s noise. Treat it as **[E]**, not [M].
- The Q7 server tg (14.65) is lower than the `llama-bench` tg (16.3–17.5). Compare MTP only against its own server baseline.
- 9b dense, for scale: NPU hybrid pp512 85.5 vs Vulkan 215.8 (2.5× slower) [M, wave 1]. CPU co-exec forced on gives −12% pp [M, wave 2].
- Hardware [H]: AIE2P `npu2` has 8 columns × 4 core rows. Each core tile has 64 KiB data memory and 16 KiB program memory, and each MemTile has 512 KiB (`AIETargetModel.h:893-894,972,1226-1270` in the ironenv). Krackan 1 may fuse off columns; the live count is [U] (check with `xrt-smi`).

## 2. Header facts (E0, done in this round; header parse only)

Source: `cohercer.read_gguf_model_tensors` on the IQ2_M file [H].

Expert shapes are the same in every layer:
- 256 experts, 8 used per token.
- `ffn_gate_exps` and `ffn_up_exps`: K=2048, N=512.
- `ffn_down_exps`: K=512, N=2048.
- **K ≤ 4096 everywhere, so the plugin's K>4096 rejection does not bite on Qwen4.**

Quant type per layer:

| Layers | gate | up | down | GiB/layer |
|---|---|---|---|---:|
| 0–3, 7 | iq2_s | iq3_s | iq3_s | 0.295 |
| 4–6, 8, 9 | iq2_s | iq3_s | iq2_s | 0.268 |
| 10–30, 32–34, 36–38 | iq2_s | iq2_s | iq2_s | 0.240 |
| 31, 35 | iq2_s | iq2_s | iq3_s | 0.268 |
| 39 | iq3_s | iq4_xs | iq4_xs | 0.373 |
| 40 (MTP) | q4_0 | q4_0 | q4_0 | 0.422 |

Consequences:
- **`--n-cpu-moe N` takes layers 0…N−1.** At N=10 those are the iq3_s-heavy layers, so an NPU route would need *both* iq2_s and iq3_s kernels.
- Placing a pure-iq2_s layer set instead (for example layers 10–21, with `-ot`) needs only **one** kernel type. It frees 0.240 GiB per layer instead of 0.268–0.295, so about 12 layers free what 10 free today. WP-L4 measures this trade.
- Block sizes [H, `ggml-common.h`]: `block_iq2_s` 82 B per 256 weights (2.5625 bpw), `block_iq3_s` 110 B (3.4375 bpw), `block_iq4_xs` 136 B (4.25 bpw).
- Codebooks [H, `ggml-common.h:758,1052,1120`]:
  - `iq2s_grid` is 1024 × u64 = 8 KiB.
  - `iq3s_grid` is 512 × u32 = 2 KiB.
  - `kvalues_iq4nl` is 16 B.
  - All three fit in one tile's 64 KiB data memory, at 16% of it.

Non-expert tensors that matter for decode bandwidth [H]:
- `output.weight` q8_0: 0.503 GiB, read on every token.
- `token_embd` q8_0: 0.503 GiB, get_rows only.
- The "dense 1.36 GiB" of `rust_qwen4_plan_r2.md` §4.4 already includes `hc_*` q8_0 (0.33 GiB), the shared experts (0.13 GiB) and the attention/GDN k-quants (~0.7 GiB).
- PLE iq4_nl: 10.73 GiB, file-backed and sparse.
- Bytes read per decoded token [E]: dense 1.36 + output 0.50 + active routed experts 0.32 (8/256 × 10.1) ≈ **2.2 GiB**. At 61 ms/token that is ~38 GB/s, well below the ~120 GB/s LPDDR5X peak. **Qwen4 decode is mostly latency/dispatch-bound, not bandwidth-bound.**

## 3. Ceiling math (read this before the options)

### 3.1 Decode

- **Ceiling.** At N=10 the CPU-minus-Vulkan cost is 10 × 0.479 = 4.79 ms/token [M-fit].
  - An NPU at exact Vulkan parity removes it: 61.06 → 56.27 ms = **16.4 → 17.8 t/s (+8.5%)**.
  - N=0 gives the same number, because N=0 means "all experts on Vulkan" (§5, L6).
- **Break-even.** The NPU's per-layer time must be ≤ the CPU's per-layer time, which is `0.479 ms + Vulkan expert time per layer` (unknown, < 0.48 ms) [E]. E1 measures both terms.
- **Work per layer at decode** [E]:
  - 3 MUL_MAT_ID ops (gate, up, down), each with 8 experts at M=1.
  - Weights read: iq2_s layer 8 × 3 × 4096 blocks × 82 B = **7.7 MiB**; layers 0–3 = **9.4 MiB**.
- **Dispatch budget** [E, latencies are [X]]:
  - Today's MoE exec loops serially per expert (`xdna-exec.cpp:3573` "MoE has no T1 bundle path"; serial run/wait per group [H]). That is 24 runs per layer.
  - At the external single-run latency of 92 µs [X], 24 runs = 2.2 ms/layer, which is **4.6× the whole CPU differential**.
  - At the external runlist rate of 34–52 µs/run [X], it is 0.8–1.25 ms. That still loses.
  - **The route only works with ≤ 2–3 NPU runs per layer.** That means gate+up fused into one run, down in a second, and the 8 expert offsets resolved per dispatch (patched descriptors or on-device indirection).
- **Splits.** An NPU layer pays the same ggml split boundary that a CPU layer pays: router ids and activations cross backends. If the split costs most of the 0.479 ms, the NPU cannot win at any kernel speed. E1 measures this.

### 3.2 Prefill

- At pp512, 512 × 8 / 256 = **16 rows per expert** on average. That is below the plugin's `M ≥ 32` gate (`xdna_common.hpp:45` [H]).
- FLOPs per layer: 4096 rows × 3 × 2 × 1,048,576 = **25.8 GFLOP** [E].
- Measured NPU throughput on small N/K shapes:
  - 0.08–0.17 TFLOPS (backend note §4 [M]).
  - Current kernels overall: 0.04–0.1 TFLOPS (silicon memory note [M]).
  - At these rates one layer takes **150–320 ms on the NPU**. The CPU's upper-bound differential is 27.7 ms/layer [E]. The NPU would lose prefill by 5–10×.
- **Design rule:** any NPU MoE route is decode-only. Prefill-sized MUL_MAT_ID stays on the CPU, through the plugin's in-backend CPU fallback (`hax_cpu_backend`, `xdna-exec.cpp:1777-1780` [H]).

### 3.3 GTT

- NPU-served experts are host RAM, so they free 0 GiB of GTT compared with CPU-served experts.
- Total UMA, not GTT, bounds the quant [H: `rust_qwen4_plan_r2.md` §4.4]:
  - IQ2_M non-PLE is 13.03 GiB; IQ3_XXS is 15.25 GiB, which leaves < 0.8 GiB for the PLE cache. That is gate D3.
  - Q3_K_M and larger do not fit.

## 4. Hard constraints any NPU MoE design must meet

| # | Constraint | Source | Consequence |
|---|---|---|---|
| C1 | A hw_context switch costs about 2.5 ms | silicon memory note [M] | Gate/up and down, and every quant type used, must live in **one xclbin**, or in resident contexts whose alternation E2 proves cheap. Otherwise decode dies. |
| C2 | Program memory is 16 KiB per core; each compute tile has only 2 S2MM channels | memory note [M], `AIETargetModel.h:894` [H] | The codebook cannot be a third input stream. It is a static table in tile data memory (8–10 KiB of 64 KiB). The dequant code must fit next to the matvec code. |
| C3 | AIE has no fast vector gather | [H, aie_api] | iq2_s/iq3_s lookups are scalar. Each iq2_s lookup yields 8 weights. At 25.2 M weights per layer and a 0.2 ms budget, that is ~3.9 G weights/s/tile over 32 tiles, about 0.3 lookups per cycle per tile at ~1.5 GHz [E]. This is borderline. Microbench E7 settles it. |
| C4 | Silicon pitfalls: unaligned loads, RNE, u8 `bit_and`, stale IRON cache | memory note [M] | Every kernel is silicon-tested against the ggml CPU dequant, bit-exact on dequant and NMSE-bounded on the dot product. |
| C5 | Pinned RAM | `xdna-buffer.cpp:312-371` [H] | Routing is dynamic, so all 256 experts of an NPU layer must be NPU-visible. That is 0.24–0.30 GiB per layer, about 2.8 GiB at N=10. It moves from evictable page cache to pinned memory. The §7.1 `anon_need`/`xdna_host_pinned` term and the preflight must change in the same WP. |
| C6 | Repacking costs RAM | block sizes, §2 | A lossless iq2_s→int8 repack is ~8.25 bpw, 3.2× the bytes: about 9 GiB pinned at N=10. **Dead.** A lossy int4 repack needs a perplexity gate, and no local wikitext exists (Q7 [M]). Decode straight from iq2_s/iq3_s. |
| C7 | ABI lock | `CMakeLists.txt:22` [H] allows only `ece963f41b0b` and `115deee8` | Qwen4 runs on `abc7f6f2`. The plugin must be rebuilt against that tree, with CTests passing, before any in-graph Qwen4 NPU run (WP-N1). |
| C8 | Memory rule §7.2.6 forbids `GGML_XDNA_CLAIM_MUL_MAT_ID=1` on Qwen4 runs | `rust_qwen4_plan_r2.md` §7.2 [H] | The NPU route needs a new, narrower opt-in: claim only for expert tensors placed in the XDNA buffer by `-ot`. It also needs a rule amendment, which is a user decision (D-M3). |
| C9 | The NPU and the iGPU share LPDDR5X and package power | orchestration note §1 [E], §2 above | Qwen4 decode moves ~2.2 GiB/token at ~38 GB/s effective, so it is mostly latency/dispatch-bound. The NPU adds no bandwidth. It can only remove CPU latency and CPU power, and it adds its own launch latency. |

## 5. Options, ranked

Expected gain is end-to-end, compared with the §1 reference (N=10, ctx 32k).

| Rank | ID | Option | Expected gain | Effort | Risk | Gated by |
|---:|---|---|---|---|---|---|
| 1 | L1 | MTP head with its q4_0 experts on the CPU (`-ot 'blk\.40\.ffn_.*_exps=CPU'`) | tg +10–17% (1.17× [M] at 4k) | S | Low; greedy divergence | D-M1 gate choice |
| 2 | L6 | Raise the GTT cap so N=0 fits | tg +8.5% [E], pp +0–10% [E] | S (user) | Med: desktop OOM | D-M2, needs sudo/kernel parameter |
| 3 | L2 | ngram self-speculation (`--spec-default`) for agent surfaces | tg 0 to +50% on repetitive traffic [SPEC] | S | Low | agent-trace replay |
| 4 | L3 | `-ub`/`-b` sweep for long prompts (pp2048/pp8192) | pp +0–30% on long prompts [SPEC] | S | Low; compute buffer GTT | none |
| 5 | L7 | Requantize `output.weight` q8_0 → q6_K (or q4_K) | tg +2–2.5% (q6_K) / +4–5.5% (q4_K) [E] | S–M | Med: quality; may be infeasible | E4 share, quantize feasibility, D-M4, PPL data |
| 6 | L4 | Pick CPU layers by `-ot` (pure iq2_s set) instead of first-N | tg ±3% [SPEC]; halves NPU kernel scope | S | Low | none |
| 7 | (1) | NPU replaces CPU for host-resident expert layers, decode only | tg −5% to +4% [E]; ceiling +8.5% | XL | High | E1, E2, E3, E7 |
| 8 | (5) | NPU memory path over mmap pages | 0 (enabler) | S probe / M impl | Med | E3 |
| 9 | (2) | Use NPU-served experts to free GTT for bigger quants / ctx | 0 tok/s from the NPU (the CPU already does it); quant changes **cost** tg | — | — | D3 |
| 10 | (3) | GPU+NPU concurrent expert-parallel prefill | ≤ +3% pp [E] | XL | High | dropped |
| 11 | (4) | Draft model on the NPU | negative [E] | L | — | dropped |

### L1: MTP without the GTT penalty

- Q7 measured MTP `n-max 2` at 1.17× tg, with +0.74 GiB GTT and divergent greedy output [M].
- The `blk.40` experts are q4_0, 0.422 GiB [H §2]. Moving them to the CPU cuts the GTT cost to ~0.32 GiB [E]. The draft head runs once per drafted token, so CPU expert time on one layer costs ≈ 0.48 ms per draft step [E].
- **Divergence check (cheap):** run ngram spec on the same prompt.
  - If it also diverges, the cause is batched-verify numerics: M>1 kernels differ from M=1. That is not a bug.
  - Then the byte-identical gate is the wrong gate. Use the WP-31 rule instead: mean KLD ≤ 0.003, top-1 ≥ 98.5% (`v2_parallel_cohercer_plan_r2.md`). This is user decision D-M1.
- Sweep `--spec-draft-n-max` ∈ {1, 2, 3}.

### L6: GTT cap

- 11.38 GiB is half of RAM, the amdgpu default.
- A kernel boot parameter can raise it. Candidates are `ttm.pages_limit` and `amdgpu.gttsize`. The user must check which one Linux 7.2.14 honours for amdgpu GTT; this plan does not assert one. It needs a reboot and root, which we may not use.
- **If** the cap is raised by ~3 GiB, N=0 fits at 32k. Total UMA is unchanged (GTT is not memcg-charged [M, Q6]), so the §7.1 guard formula still holds. Only `GTT_MAX` in `xdna-memguard`/cohercer moves.
- This is the largest no-code lever. It is a user decision; we only measure before and after.

### L7: output head

- 248,320 × 2048 q8_0 = 0.503 GiB, read on every token. That is ~23% of the ~2.2 GiB read per token (§2).
- Decode as a whole is not bandwidth-bound (C9), but one large GEMV probably runs near bandwidth. So the gain is `t_output × (1 − bpw_new / 8.5)`, where `t_output` comes from E4.
  - At 70–100 GB/s, `t_output` ≈ 5.4–7.7 ms [E].
  - q6_K (6.56 bpw) saves ≈ 1.2–1.8 ms → **+2–2.5% tg**.
  - q4_K (4.5 bpw) saves ≈ 2.5–3.6 ms → **+4–5.5% tg**, with a larger quality cost.
- **Feasibility [U]:** `llama-quantize` must change only `output.weight` and copy every other tensor byte-for-byte.
  - The tree has `--output-tensor-type` and a `COPY` ftype (`tools/quantize/quantize.cpp:75,629` [H]). But `only_copy` short-circuits the per-tensor decision (`src/llama-quant.cpp:289` [H]), so COPY + output override may silently ignore the override.
  - Requantizing every tensor from IQ2_M (dequantize then requantize) is lossy and not acceptable.
  - DeepSeek checks the code path (no run). If no byte-identical path exists, L7 needs the BF16 source (~70 GB download) and is **effectively dead**.
- It needs a new GGUF written to the SSD (adding a model file is allowed by §7.2.8) and a perplexity dataset. Both are user decision D-M4.

### Option (1): NPU replaces CPU on expert layers

- Shape: decode-only MUL_MAT_ID on the NPU for expert tensors placed in an XDNA buffer by `-ot`.
  - One run for gate+up, one for down.
  - Expert offsets are patched per dispatch from the live ids (the T2 patch machinery exists: `xdna_patch_sequence_addresses`, backend note §3 [H]).
  - Prefill falls back to the in-backend CPU path.
- Gain range [E]:
  - Best case: NPU layer time ≈ Vulkan's → +8.5% at N=10, more at larger N.
  - Likely case: 2 runs × (launch 35–90 µs [X] + 8–10 MiB DMA at an unknown G-BW + scalar dequant) ≈ 0.25–0.6 ms/layer, against a CPU layer of ~0.5–0.9 ms [E]. Result: −5% to +4%.
- **Scheduler and buffer design (checked in code, no run):**
  - `XDNA_Host` reports `is_host = true` (`src/xdna-buffer.cpp:234-237` [H]).
  - ggml-cpu accepts any host buffer type (`ggml-cpu.cpp:580-581` in the qwen4 tree [H]).
  - So when the XDNA backend declines a MUL_MAT_ID (M > 8, prefill), the scheduler can run it on the CPU backend reading the `XDNA_Host` weights **in place**, with no copy.
  - `-nopo 1` must stay on. Otherwise `offload_op` (batch ≥ 32) can pull those weights to Vulkan0 every ubatch (`src/ggml-xdna.cpp:1450` comment [H]).
  - The `-ot` target buffer name is `XDNA_Host` (`src/xdna-buffer.cpp:214-216` [H]). N1 verifies that the name resolves in the qwen4 tree, using `--list-devices` and a dry-run argv parse.
  - Fallback if E4/N5 show the CPU path does not take the op in place: N3 claims MUL_MAT_ID for every M and routes M > 8 internally to `hax_cpu_backend`.
- Secondary benefit [SPEC]: CPU work heats the shared package. The only evidence is the 9b-npu runs in wave 2, where CPU clocks fell from ~4.2 to ~2.7 GHz and `acpitz` rose from 48 to 63 °C [M]. That is package thermal pressure in general, not CPU-expert work. E6 tests whether CPU expert work lowers GPU clocks on long Qwen4 generations.

### Option (2): GTT spending

- Not an NPU option. The CPU already serves extra host layers at 0.48 ms/token each [M-fit]. Linear extrapolation gives N=16 → 15.6 t/s [M] and N=20 → ~15.0 [E].
- What freed GTT can buy:
  - MTP (L1). This is the only purchase that raises tok/s.
  - ctx 128k (+~1.25 GiB [E], about −4% tg).
  - IQ3_XXS: a quality gain at about −7% tg [E]. It is bound by total UMA and the D3 PLE gate, not by GTT.

### Option (3): concurrent prefill

- Gain ≤ (expert share of prefill FLOPs ≈ 35% [E: 1.0 B of ~3 B active params]) × f/(1+f), where f = NPU/Vulkan throughput on expert shapes ≈ 0.1 [E]. That is ≈ 3%, before sync costs.
- It needs our own co-exec engine with a Vulkan side (WP-10/11, unbuilt), because ggml runs splits in sequence.
- **Dropped.** Optional probe E5 records shared-bandwidth interference for the record.

### Option (4): NPU draft model

- No local draft model shares Qwen4's 248,320-token vocab [H: `~/models`].
- A 0.5B dense draft has ~24 layers × ~7 matmuls ≈ 170 NPU dispatches per drafted token. At 35–92 µs [X] that is 6–15 ms of launch alone, while MTP drafts on the GPU for ~1 layer's cost.
- **Dropped.**

### Option (5): memory path

There are three outcomes. E3 picks one:

| Path | Mechanism | RAM effect |
|---|---|---|
| M-a | `xrt::ext::bo` userptr over the read-only file mmap | Zero copy. Pins page-cache pages (unevictable, same bytes). |
| M-b | Plugin buffer: `-ot` places the experts in the XDNA buffer type; the loader copies them into userptr anon memory | Pinned anon. The page cache stays evictable. Transient 2× during load. This is the existing Mode 2a path (`rust_qwen4_plan_r2.md` F2 [H]). |
| M-c | Per-dispatch staging copy | 7.7–9.4 MiB memcpy per layer per token ≈ 0.4 ms [E]. **Dead:** it eats the whole margin. |

Kernel risk for M-a [SPEC]: a long-term pin of a `MAP_PRIVATE` file page may (i) work read-only, (ii) trigger copy-on-write into anon memory (doubling RAM), or (iii) be refused. Only silicon tells.

### Inkling-2-Mini (secondary)

- Unbound v3.1 Q4_K_M is never served (§7.2.7; needs ~20.3 GiB MemAvailable [M, wave 1]). This plan adds **no** model-gated Inkling WP.
- If the user picks a K-quant Inkling file that fits, its experts would use the *existing* Q4_K/Q6_K NPU kernels. That makes it the cheapest real NPU MoE demo. The same dispatch math (§3.1) applies.
- The v3.1 IQ3_M file (13.26 GB) fits but uses IQ3 types, which hits the same kernel problem as Qwen4.
- Quant choice is user decision D-M5.

## 6. Kill experiments (run first; cheapest first)

Each experiment states the number that kills an idea. "No model" means no GGUF is loaded. Builds still take the lock (§7.2.3).

### E0: header table (done, §2)

Result: two kernel types are needed for first-N placement, one for an iq2_s-only layer set. K ≤ 2048.

### E1: CPU vs Vulkan MUL_MAT_ID microbench (no model; build)

- **Owner:** Hydrogen builds and runs; DeepSeek writes the case patch.
- **How:**
  - Make a scratch `git worktree` of `~/llama.cpp-qwen4` at `abc7f6f2`, outside the repo. Never edit `~/llama.cpp-qwen4`.
  - Configure with `-DLLAMA_BUILD_TESTS=ON -DGGML_VULKAN=ON -DGGML_NATIVE=ON`.
  - In `make_test_cases_perf()`, add `test_mul_mat_id(type, F32, 256, 8, false, m, bs, k)` for (m, k) ∈ {(512, 2048), (2048, 512)}, type ∈ {iq2_s, iq3_s, iq4_xs}, bs ∈ {1, 8, 16, 32, 64, 128, 512}. First check whether the existing perf loop (≈ `test-backend-ops.cpp:16052+385`) already includes the IQ types.
  - Run `test-backend-ops perf -o MUL_MAT_ID -b CPU`, then the same with `-b Vulkan0`. Match cohercer's 8 threads on CPUs 0–7. First check `test-backend-ops --help` for a thread option. If there is none, pin with `taskset -c 0-7` and record the CPU backend's default thread count.
  - Memory: ≤ 0.1 GiB of weights per case.
- **Outputs:**
  - `cpu_layer_us(bs)` = Σ of 3 ops; `vk_layer_us(bs)` likewise.
  - `split_us ≈ 479 − (cpu_layer_us(1) − vk_layer_us(1))`.
- **Kill K1:** `cpu_layer_us(1) − vk_layer_us(1) < 150 µs`. Then ≥ 70% of the per-layer differential is split overhead, which the NPU also pays. The ceiling for (1) drops below +2.5% → **stop option (1)**.
- **Kill K1b (prefill):** confirms §3.2. If the CPU at bs=16 per expert beats E2's NPU proxy by > 2×, the route stays decode-only. This is expected.

### E2: NPU latency, bandwidth and proxy throughput (no model; IRON build + silicon)

- **Owner:** Hydrogen builds and runs; Sonnet adjusts the IRON generator if needed.
- **How:**
  - `tools/xdna-probe.cpp` already has G-LAT (empty txn), G-BW and G-SYNC [H: `:365`, `:1032-1137`].
  - Measure:
    1. Single-run latency.
    2. `runlist` of 2 and of 8.
    3. Shim DMA read bandwidth at 8 MiB.
    4. The cost of alternating `run()` between two resident hw_contexts (constraint C1).
  - **Do not use the existing GEMMs as a decode proxy.** They pad M to their tile (m_tile 512 in the 9b T1 bundles [M, wave 2]; M_tile 128 in `xgemm_q4k_q6k.py` per the B2 review [H]). At M=1 that is 128–512× the needed MAC work, so they would falsely kill the route.
  - Decode floor instead: `floor_us = 2 × launch_M + bytes_layer / GBW_M`, with `bytes_layer` = 7.7 MiB (iq2_s layer) or 9.4 MiB (layers 0–3), and `launch_M`, `GBW_M` measured above. This is optimistic: it ignores dequant (E7 supplies that).
  - Optional pessimistic decode proxy, labelled as such: the q4_k GEMM at N = 8 × 512 × 2 = 8192 (fused gate+up for 8 experts), K = 2048, minimum M.
  - Prefill proxy (for K1b only): the q4_k GEMM at N=512/K=2048 and N=2048/K=512, M ∈ {16, 32, 64}, cols ∈ {1, 2, 4, 8}. q4_k dequant is cheaper than iq2_s, so this is optimistic for prefill.
- **Kill K2:** `floor_us ≥ 0.8 × cpu_layer_us(1)` from E1. Even a free dequant then cannot beat the CPU by a useful margin → **stop option (1)** before any iq2 kernel is written.
- **Kill K2b:** context alternation ≥ 200 µs per switch, and no single xclbin can hold both shapes → stop (1).
- These numbers replace the [X] figures (92 µs, 34–52 µs) with [M] in the repo.

### E3: userptr over a read-only file mmap (no model; small C++ build)

- **Owner:** Sonnet writes; Hydrogen builds and runs; a Luna pair reviews.
- **How:**
  - Add a `--mode file-userptr <path> [--offset O --len L]` to `xdna-probe`. It opens the file `O_RDONLY`, does `mmap(PROT_READ, MAP_PRIVATE)`, imports with `xrt::ext::bo`, then does one G-BW style run.
  - **Arm A (control):** a 256 MiB file on ext4 under `/home`. `/tmp` and the session scratchpad are **tmpfs** (shmem pages, not file pages) and must not be used; verify with `findmnt -T <dir>`.
  - **Arm B (production page type):** a 256 MiB range of the Qwen4 GGUF on the ntfs3 SSD, opened `O_RDONLY` (precedent: the Q6 `pread` probe on the same file). An `O_RDONLY` fd cannot write the file; any copy-on-write lands in anon memory and shows in `AnonPages`. This is a read-only probe, not a model load. Long-term-pin behaviour can differ by filesystem, which is why arm B exists.
- **Record:**
  - Import ok/error.
  - `Unevictable`/`Mlocked` delta.
  - `AnonPages` delta. A rise means COW.
  - Cached page count before/after `drop` of the BO.
  - First-run vs steady-state submit time (the amdgpu re-fault precedent: `v2_parallel_cohercer_plan_r2.md:34`).
- **Decision:** M-a if arm B's import works with no anon growth and steady submit ≈ G-LAT. Otherwise M-b. M-c is never used.

### E4: in-graph profile at N=10 (model-gated)

- **Owner:** Hydrogen. One guarded launch, §7 rules.
- **How:**
  - `GGML_VK_PERF_LOGGER=1` (`ggml-vulkan.cpp:6309` [H]) on `llama-bench -p 512 -n 128 -r 1`, N=10, ctx 32k.
  - `GGML_SCHED_DEBUG=2` once, to count splits per token.
  - Use the logger for **relative** shares only: it adds syncs.
- **Outputs:**
  - Per-op share of GPU time: output matmul, MUL_MAT_ID per type, GDN, attention, hc.
  - Split count per token.
  - Cross-check of E1's `vk_layer_us(1)`.
- **Feeds:** L7 (output share) and K1 (split count × E1 `split_us` ≈ 4.79 ms?).

### E6: sustained power/clock (model-gated; folds into the E4 launch)

- **How:** a 1024-token generation at N=10 and at N=16. Sample `/sys/class/drm/card*/device/gpu_metrics` (or `pp_dpm_sclk`), CPU MHz and `acpitz` at 2 Hz. No root needed; confirm the files are readable first.
- **Question:** does CPU expert work lower GPU sclk or tg over time?
- **Kill:** if GPU clocks and tg/token are flat across the run, drop the [SPEC] power argument for (1).

### E7: iq2_s dequant-matvec microkernel, one tile (no model; only if E1, E2 and E3 pass)

- **Owner:** Sonnet writes; Hydrogen builds and runs on silicon; a Luna pair reviews.
- **How:** 1 tile, `iq2s_grid` as a static 8 KiB table, M=1 dot over K=2048. Measure weights/s/tile, bit-exact dequant vs `dequantize_row_iq2_s`, and NMSE of the dot.
- **Kill K7:** projected 32-tile (or live column count) layer time ≥ `cpu_layer_us(1) − 2 × launch` → stop (1).

### E5 (optional, record only): interference

- An NPU qgemm loop (xrt_harness, no model) runs during a Vulkan 9b pp512 run.
- If pp drops > 5%, this confirms dropping (3).
- Run it only if Hydrogen has slack.

## 7. Work packages

Rules for every WP:
- §7 of `rust_qwen4_plan_r2.md` applies in full: one model process, flock, guard, memguard, no sudo, and the SSD is read-only except for adding files.
- No WP commits to `main`.
- "No model" WPs may run in parallel. File scopes are disjoint.

### Wave 0: no model, parallel (starts now)

| WP | Owner | Scope | Deliverable / acceptance | Deps |
|---|---|---|---|---|
| WP-E1a | DeepSeek | Patch file under `bench/v3/moe/e1/tbo_cases.patch` + `bench/v3/moe/e1/run_e1.sh` (no edit to `~/llama.cpp-qwen4`) | The patch applies cleanly to an `abc7f6f2` worktree. The script prints CSV `type,m,k,bs,backend,us` | — |
| WP-E1b | Hydrogen | Scratch worktree + build + run | `bench/v3/moe/e1/results.csv`; K1 verdict in `docs/notes/…-moe-e1.md` | E1a |
| WP-E2 | Hydrogen (+ Sonnet if the generator needs changes) | `kernels/iron/xgemm_q4k_q6k.py` args only; `tools/xdna-probe.cpp` read-only | `bench/v3/moe/e2/*.json`; G-LAT/runlist/G-BW/context-switch [M]; K2 verdict | — |
| WP-E3 | Sonnet → Hydrogen | `tools/xdna-probe.cpp` (new mode) | Mode runs; report has all fields from §6 E3; M-a/M-b decision. Luna pair review of the probe | — |
| WP-N1 | Hydrogen | `CMakeLists.txt:22` (add `abc7f6f2`) + new build dir `build-q4/` | Configures against `~/llama.cpp-qwen4`; **all CTests pass**; the plugin loads in `llama-server --list-devices` (no model); `-ot 'x=XDNA_Host'` resolves to a buffer type in the argv parser (no model) | — |
| WP-L7a | DeepSeek | Read-only: `~/llama.cpp-qwen4/tools/quantize/quantize.cpp`, `src/llama-quant.cpp` | Note stating whether any flag combination rewrites only `output.weight` and copies all other tensors byte-for-byte, with `file:line`. No run | — |
| WP-L4a | DeepSeek | `scripts/cohercer.py` preflight: accept an explicit expert-layer set (emits `-ot` regex) besides N | Header-only unit test: the layer set 10–21 gives GTT need ≤ the N=10 value. The `-ot` regex matches exactly those tensors. Dry-run argv test | — |
| WP-L1a | DeepSeek | `scripts/cohercer.py`: `mtp_experts_cpu` preset key → `--nextn`, `-ot 'blk\.40\.ffn_.*_exps=CPU'`, `--spec-type draft-mtp --spec-draft-n-max K`; preflight counts `blk.40` non-expert bytes in GTT and expert bytes as file-backed | Dry-run test: GTT need increase ≤ 0.35 GiB vs no-MTP. Existing tests green | — |
| WP-L2a | DeepSeek | `bench/v3/moe/agent_trace/` replay script (deterministic, recorded prompts, `temp 0`) | Replays N requests against `llama-server`, reports tg/accept-rate | — |

Luna pairs review E3, N1, L1a and L4a (gyan + notesiitm cross-check).

### Wave 1: model-gated, serial, Hydrogen only

Order matters. Each step is one guarded run.

1. **WP-E4+E6:** profile + power at N=10 (§6). Output: `docs/notes/…-moe-e4.md`.
2. **WP-L1b:** MTP A/B on the server at ctx 32k. No-MTP vs MTP with CPU `blk.40` experts, `n-max` 1/2/3. Run ngram spec on the same prompts for the divergence check. Acceptance: tg ≥ 1.10× its own server baseline, GTT peak ≤ 10.88, plus the D-M1 gate.
3. **WP-L4b:** first-N=10 vs iq2_s layer set (equal GTT), tg128/pp512 × 3 reps. Keep the one that is ≥ 2% better; otherwise keep first-N.
4. **WP-L3:** `-ub` ∈ {512, 1024, 2048} at pp2048 and pp8192. N comes from the preflight for each `-ub`. Acceptance: report only; a new default needs ≥ +10% pp at pp2048 and tg not worse than −2%.
5. **WP-L2b:** ngram `--spec-default` on the agent trace. Default only if tg ≥ 1.2× and the D-M1 gate holds.

### Wave 2: NPU route; starts only if K1, K2, K2b and E3 pass

| WP | Owner | Scope | Acceptance | Deps |
|---|---|---|---|---|
| WP-E7 | Sonnet → Hydrogen | `kernels/aie2p/deq_iq2s.cc` (new), `kernels/iron/xgemv_iq.py` (new) | K7 passes; dequant bit-exact vs `dequantize_row_iq2_s` on 10⁴ random blocks; dot NMSE ≤ 1e-5 vs the f32 reference | E1–E3 |
| WP-N2 | Sonnet | Extend to the full decode kernel: gate+up fused run, down run, **one xclbin** with both shapes; iq3_s only if L4b chose first-N | Silicon: exact on 256-expert random tensors at M ∈ {1..8}; `hw_faults` 0; layer time ≤ 0.8 × `cpu_layer_us(1)` | E7, L4b |
| WP-N3 | Sonnet | `src/xdna-exec.cpp` (`execute_mul_mat_id_locked`), `src/ggml-xdna.cpp` (`supports_op` / new `GGML_XDNA_MOE_DECODE=1`, claim only iq2_s/iq3_s expert tensors in the XDNA buffer, M ≤ 8), `src/xdna-stage.cpp` (id grouping reuse) | CTests + new `test_moe_decode.cpp` vs the CPU reference (ids incl. −1 and out of range, via the existing `XdnaCpuIdPatcher` [H]); prefill rows take the CPU path (counter); ≤ 2 runs/layer (counter) | N1, N2 |
| WP-N4 | DeepSeek | `scripts/cohercer.py`, `launch_guard.py`: `-ot …=XDNA` emission for the layer set; `xdna_host_pinned` = all experts of the NPU layers; §7.2.6 exception for the new env only | Dry-run tests; a scope refusal triggers when pinned bytes break the floor | N3, D-M3 |
| WP-N5 | Hydrogen | Guarded A/B: same layer set, CPU vs NPU. tg128, sustained tg1024, pp512; KLD vs CPU on 64 prompts; `Unevictable` delta | **Ship only if** tg ≥ +3%, pp ≥ −2%, KLD ≤ 0.003, top-1 ≥ 98.5%, `hw_faults` 0. Otherwise the code stays off by default and the result is recorded | N4 |

Luna pairs review every Wave 2 WP before Hydrogen builds it.

### Dependency sketch

```
E1a → E1b ┐
E2 ───────┼→ gate K1/K2/K2b ┐
E3 ───────┘                 ├→ E7 → N2 → N3 → N4 → N5
N1 ─────────────────────────┘          (N2 also needs L4b)
L1a → L1b;  L4a → L4b;  L2a → L2b;  E4+E6 first in Wave 1
```

### Effort (agent-days, [E])

| Work | Effort |
|---|---|
| Wave 0 | ~3 (parallel; Hydrogen-serial on builds: E1b, E2, N1, E3 build ≈ 1.5) |
| Wave 1 | ~2 for Hydrogen |
| Wave 2 | ~10–15, mostly Sonnet kernel and exec work |

## 8. User decisions

| ID | Decision |
|---|---|
| D-M1 | Gate for speculative decoding (MTP, ngram): **KLD ≤ 0.003 + top-1 ≥ 98.5% (WP-31 rule; recommended)**, or byte-identical greedy, which MTP already fails. |
| D-M2 | Raise the GTT cap via a kernel parameter (user applies; needs root and a reboot). If yes, we re-run the §1 sweep with N down to 0 and update `GTT_MAX` in cohercer and memguard. |
| D-M3 | Allow a narrow exception to §7.2.6 for `GGML_XDNA_MOE_DECODE=1` on layer-set experts (Wave 2 only, pinned RAM ~2.4–2.8 GiB). |
| D-M4 | Write a requantized IQ2_M with a q6_K (or q4_K) output head to the SSD (adding a file only), and fetch wikitext-2 (~1 MB, network) for a perplexity gate. |
| D-M5 | Inkling: pick a K-quant file that fits (it reuses existing NPU kernels), or keep Inkling out of scope. Unbound v3.1 Q4_K_M stays banned. |
| Roster | The memory note says "no antigravity" (2026-11-29). This brief names Gemini Hydrogen as the sole runner. Confirm, as in `rust_qwen4_plan_r2.md` §10. |

## 9. Risks

| Risk | Mitigation |
|---|---|
| E1 microbench differs from in-graph behaviour (cache state, threads) | Cross-check with E4 Vulkan timings; K1 uses a margin (150 µs, not 0) |
| External latency figures are wrong in either direction | E2 replaces them with [M] before any decision |
| Pinned 2.4–2.8 GiB pushes the desktop into reclaim | N4 accounts for it in `anon_need`; guard refuses; memguard stops at 1.0 GiB |
| MTP + raised GTT cap pushes total UMA past the floor | Preflight with `load_mtp=True`; §7.1 formula unchanged |
| Requantized output head hurts quality | PPL gate (D-M4); q6_K first |
| Kernel works on the host shim but fails on silicon | C4: silicon test is the acceptance, never the shim |
| The ABI bump (N1) breaks API v3 tests | N1 is its own WP with CTests as acceptance; no other WP depends on it before Wave 2 |

## 10. Non-goals

- Edits to `~/llama.cpp-qwen4` or `~/llama.cpp-inkling` source. E1 uses a scratch worktree.
- NPU prefill for MoE.
- A Vulkan co-engine.
- An NPU draft model.
- Lossless int8 expert repack (C6).
- Any Inkling Unbound Q4_K_M launch.
- Commits, pushes, or system configuration changes. L6 is applied by the user, not by us.

PLAN R1 DONE
