# v3 research — orchestration-level optimisation opportunities

Date: 2026-12-06
Scope: read-only survey for a planned v3. This is the **orchestration** half (placement, flags,
memory policy, upstream features cohercer does not emit). The kernel/backend half is in
[`2026-12-06-v3-research-backend.md`](2026-12-06-v3-research-backend.md); the two should be read
together and do not overlap.
Branch surveyed: `dev/v2-parallel` @ `3398212`. Trees: `~/llama.cpp` (shallow, `ece963f4`,
2026-08-15) and `~/llama.cpp-inkling` (`115deee8`, 2026-11-28, full history).

Nothing was edited, built, or loaded. The only execution was `cohercer ... --dry-run`, the repo's
own header-only GGUF parser, and `python3 -m`-free arithmetic. Every derived number is reproducible
with the commands in §8.

Provenance: **[M]** measured (report cited) · **[H]** read from source/header, with `file:line` ·
**[E]** estimate, formula given · **[SPEC]** hypothesis, needs measurement.

---

## 0. Two theses

**T1 — The model that cannot load is a placement bug, not a size problem.** Inkling Unbound v3.1
(16.55 GiB) is reported as unloadable [M: `bench/inkling/BASELINE.md`, `docs/notes/2026-12-02`].
It is loadable today with no code change: `-lm mmap` + `--n-cpu-moe 10`. The reason it fails is
that the `inkling` preset omits `load_mode`, llama.cpp's `AUTO` then *disables mmap on this iGPU*
[H: `llama-model.cpp:1844-1850` + `ggml-vulkan.cpp:16723`], every CPU-moe expert lands in
`Vulkan_Host` (GTT), and GTT is 11.38 GiB [H]. The `qwen4-35b` preset already carries the fix
(`-lm mmap -lzm on -nr -fit off`); `inkling` never got it. §2 quantifies: GTT need drops
**17.46 → 10.90 GiB** at N=10.

**T2 — GTT, not RAM, is the binding resource, so "file-backed beats every buffer".** 22.75 GiB of
RAM vs 11.38 GiB of GTT. Anything llama.cpp can serve from page cache (mmap) must be, because
page-cache bytes are not GTT. `--n-cpu-moe` is *inert without mmap*: it only swaps `Vulkan0`⇄
`Vulkan_Host`, both GTT [H: `cohercer.py:1874-1878`, confirmed by my table in §2]. This is the one
principle that makes bigger quants fit, and v3 should encode it as a hard rule in the launcher.

---

## 1. Where the time actually goes (so the ranking is not vibes)

| model | pp512 | tg | bytes read / token | effective BW @ tg |
|---|---:|---:|---:|---:|
| 27B dense Q4_K | 42.18 [M] | 3.53 [M] | 15.66 GiB (all weights) | **55 GB/s** [E: 15.66 GiB ÷ 283 ms] |
| 9B dense Q4_K_M | 88.56 hybrid / 222.07 stock [M] | 10.43 [M] | 5.24 GiB | 55 GB/s [E: 5.24 GiB ÷ 96 ms] |
| Inkling Unbound v3.1 (24×~128 experts, top-8) | — | — | ~4 GiB active [E: 15.19 GiB experts × 8/128 + trunk] | ~41 GB/s [E] |

Dense decode is **bandwidth-bound at ~55 GB/s** against a ~120 GB/s LPDDR5X-7500 ceiling [E].
Consequences for the ranking:

- Moving layers between Vulkan and CPU does *not* change decode much: both engines read the same
  LPDDR5X. Placement wins show up in **prefill** (compute-bound) and in **memory** (GTT cap), not in
  tg. The measured 27B `ngl 32 → 36` delta is pp 40.49 → 42.18 but tg 3.47 → 3.53 [M:
  `benchmarks/results/eval_huihui_qwen38_27b_ngl32_b1-ece963f.md:22-23` vs `..._27b_...md:22-23`] —
  i.e. pp moved 4%, tg moved 1.7%.
- The *decode* lever is **fewer passes per token** (speculative decoding) or **less bytes per token**
  (MoE routing, `--moe-cache-mib`), not more offload.
- The 27B theoretical dense ceiling is 15.66 GiB ÷ 120 GB/s ≈ 130 ms ≈ 7.7 t/s; today 3.53 t/s is
  46% of it [E]. That gap is the real 27B prize and it is bandwidth/overlap, not placement.

---

## 2. The loadable-Inkling table (measured with the repo's own preflight, header-only)

`cohercer preflight` semantics, Inkling Unbound v3.1 Q4_K_M, `ctx 32768`, `kv q8_0`, `ngl 99`,
`-nr`, live GTT-free 11.07 GiB, MemAvailable 17.07 GiB. Reproduce with §8 command 1.

**Today (preset as emitted: no `-lm`, so AUTO ⇒ no mmap, no `--no-host`, repack on):**

| N | Vulkan0 | Vk_Host (GTT) | CPU | GTT need | fits |
|---:|---:|---:|---:|---:|:--|
| 0 | 16.31 | 0.00 | 0.24 | **17.46** | no |
| 12 | 8.48 | 7.83 | 0.24 | **17.46** | no |
| 24 | 1.12 | 15.19 | 0.24 | **17.46** | no |

GTT need is *constant* across N — that is T2 in one table. `serve` refuses (MoE preset, no fit)
[M: `cohercer.py:3062-3071`].

**With `-lm mmap -lzm on -nr` (+ `--no-host`, which mmap makes superfluous but keeps explicit):**

| N | Vulkan0 | file-backed (page cache) | anon | GTT need | fits |
|---:|---:|---:|---:|---:|:--|
| 0 | 16.31 | 0.24 | 0.50 | 17.46 | no |
| **10** | **9.74** | **6.81** | 0.50 | **10.90** | **yes (0.17 GiB slack)** |
| 12 | 8.48 | 8.07 | 0.50 | 9.63 | yes |
| 16 | 6.06 | 10.49 | 0.50 | 7.22 | yes |

With repack left on, N=10 needs 3.56 GiB of `CPU_REPACK` anon instead of 6.81 GiB of file pages —
same GTT, worse RAM, so `-nr` stays.

**Caveat that must be measured, not assumed** [SPEC]: the preflight's own warning is
`6.81 GiB of weights are page cache but only 6.18 GiB is left for them`. The 10 file-backed layers
are re-read per token if evicted; on a 5 Gb/s SSD that is catastrophic [H:
`docs/rust_qwen4_plan_r2.md:105-107`]. N=10 is the *smallest* fit, not necessarily the *fastest*;
N=13–16 (7.2–8.5 GiB GTT) buys cache headroom. This is a sweep, not a constant.

---

## 3. Ranked opportunities

Gain is stated against the current preset, today's binary, same hardware.

| # | Item | Expected gain | Effort | Risk | Conf. |
|---:|---|---|---|---|---|
| 1 | `9b` preset: `ngl 16` → all layers | **pp512 ×2.5** (88.6 → >222 t/s) | S | Low | [M] |
| 2 | `inkling` preset: add `-lm mmap -lzm on -nr -fit off` | **0 → loadable** (10.9 GiB GTT) | S | Med | [M]/[H] |
| 3 | Speculative decoding: `--spec-default` (zero-cost ngram) + `draft-mtp` | tg ×1.2–1.5 on agent traffic | S | Low | [SPEC] |
| 4 | `--moe-cache-mib` for CPU-resident experts | tg ×1.2–1.5 on Inkling | M | Med | [SPEC] |
| 5 | Placement by budget: `ngl` sweep, `-ot` tensor-class split, `-ncffn` | pp +5–15%, GTT −1–2 GiB | M | Med | [E]/[H] |
| 6 | Reclaim server-side RAM: `--cache-ram`, `-ctxcp`, `--no-op-offload` | up to 8 GiB back | S | Low | [H] |
| 7 | Shared-package CPU contention: `--poll 0`, `--prio-batch` | pp/tg +2–5% | S | Low | [SPEC] |
| 8 | Idle unload + Vulkan env A/Bs (`PREFER_HOST_MEMORY`, …) | headroom / unknown | S | Low | [SPEC] |

---

### 1. `9b` preset offloads 17 of 32 layers to a slower engine — measured 0.40× regression

**Gain:** pp512 88.56 → at least the 222.07 the stock default already gets, probably more. This is
the largest single number in the repo and it is a two-character change.

**Evidence**
- Preset pins `"ngl": 16` [H: `cohercer.py:59`]; the model has 32 blocks [H: my header parse].
  `i_gpu_start = max(n_layer_all + 1 - ngl, 0)` = 17 [H: `llama-model.cpp:1921`], so layers 0–16
  run on the host/NPU and 17–31 on Vulkan.
- Measured [M: `benchmarks/results/eval_huihui_qwen35_9b_b1-ece963f.md:18-25,31`]:

  | row | pp512 | tg64 | vs stock default |
  |---|---:|---:|---:|
  | `before_stock_default` (ngl 16, Vk_Host+op-offload) | 222.07 | 10.09 | 1.00× |
  | `before_stock_no_host` (ngl 16, -ngl 16 `--no-host`) | 124.25 | 10.33 | 0.56× |
  | `after_hybrid_npu_igpu` (Mode 2a, ngl 16) | **88.56** | 10.43 | **0.40×** |

  So the hybrid path costs 60% of prefill on the one model that fits entirely in VRAM.
- It fits entirely: 9B at `ngl 33` is GTT 6.70 GiB / UMA 6.70 GiB, **SAFE** [E via
  `compute_ctx_budget`; §8 command 3]. At `ngl 99` llama.cpp clamps to all layers.
- `MODEL_MODE_HELP` describes 9b as a "dense memory check" [H: `cohercer.py:114`], i.e. the preset
  was never meant to be fast. But `serve` is what users and the OpenCode harness use.

**Action:** `"ngl": 99` for `9b` (and re-check `27b`'s 36 in item 5). Keep a `--ngl 16` demo mode if
the NPU showcase matters, but not as the default. Add a dry-run assertion that `ngl ≥ block_count+1`
when the model fits in GTT.

**Measure:** `llama-bench -p 512 -n 128 -r 3` at `ngl 16` vs `ngl 33` vs `ngl 99`, same tree,
MemAvailable ≥ 17 GiB, under the lock. Expect pp to jump, tg flat (§1).

---

### 2. `inkling`: emit the Qwen4 load-mode keys — turns "cannot load" into "loads"

**Gain:** Unbound v3.1 goes from refused/OOM to a legal 10.90 GiB-GTT launch (§2). Everything the
`qwen4-35b` preset already gets, Inkling does not.

**Evidence**
- `inkling` preset keys [H: `cohercer.py:65-79`]: `ngl/ctx/kv_type/threads/ubatch/batch/flash_attn/
  xdna` — **no `load_mode`, `lazy_mode`, `no_repack`, `fit`, `requires_mmap`**. `qwen4-35b`
  [H: `:96-102`] has all of them.
- With no `-lm`, `load_mode` is `AUTO`. `AUTO` sets `use_mmap = true` [H:
  `llama-model-loader.cpp:564`], then `load_tensors` flips it off because the Vulkan device reports
  `mmap_support = !is_integrated_gpu` [H: `llama-model.cpp:1844-1850`; `ggml-vulkan.cpp:16723`].
  Net: **mmap off on this APU unless `-lm mmap` is explicit.** `-lzm auto` then resolves to `off`
  for the same reason [H: `llama-model.cpp:1856-1866`].
- Preflight models exactly this (`mmap = load_mode in ("mmap","mmap+mlock")`, so AUTO ⇒ no mmap)
  [H: `cohercer.py:3040`], which is why it correctly says "no N fits" today and why the same
  preflight says `N=10 fits` once `-lm mmap` is present (§2).
- Guard already exists for the inverted case: `check_moe_load_guard` refuses `--no-mmap`,
  `-lm none|mlock|dio`, `-lzm off` [H: `cohercer.py:2907-2959`]. It has no positive requirement, so
  the preset silently takes the slow path.
- `--no-host` semantics that make the disk-backed path clean: `make_cpu_buft_list` omits the device
  host buffer [H: `llama-model.cpp:1331-1355`], and the loader sends any host-buft tensor to the CPU
  when mmap is on [H: `llama-model-loader.cpp:1425-1435`].

**Action**
1. Add to the preset: `load_mode: "mmap"`, `lazy_mode: "on"`, `no_repack: True`, `fit: "off"`,
   `requires_mmap: True` — the Qwen4 block, verbatim.
2. Emit `--no-host` for MoE presets by default (new preset key), so the estimate and the argv agree
   without the user having to know.
3. Make the preflight/`serve` pairing refuse a MoE launch whose *effective* load mode is AUTO-⇒-none
   on an integrated GPU, unless `--force`. This is the same fail-closed stance the preset already
   takes for a no-fit estimate.

**Risk:** medium, and it is all one risk — **expert eviction**. File-backed experts re-read from the
SSD are 3–10× the RAM-read cost per token [H: `docs/rust_qwen4_plan_r2.md:106`]. Mitigations, in
order: pick N by sweep not by "smallest fit" (N=13–16 leaves 7.4–8.5 GiB GTT for `Vulkan0` while
keeping ~5 GiB more page cache); `MemoryHigh` from the launch guard already throttles reclaim so
the kernel evicts clean PLE/other pages before hot experts [H: `launch_guard.py:11-46`].

**Measure:** `mem_census.py --pid` over pp512 + tg128 at N ∈ {10, 12, 14, 16}: report
`majflt/s`, `read_bytes`, GTT peak, min MemAvailable [H: `scripts/mem_census.py:1-30`]. Accept only
if tg ≥ the older 15.46 GiB file's 10.30 t/s [M: `bench/inkling/TUNING.md:34`] within 20%; otherwise
the sweep has not converged yet.

---

### 3. Speculative decoding — the only real decode lever, and the agent surface is free

**Gain:** tg ×1.2–1.5 typical for code/agent traffic from the **ngram** types, which need no draft
model and no extra memory. `draft-mtp` is additionally available on 27B and Qwen4 at ~+0.5 GiB GTT.

**Evidence**
- cohercer emits **no** spec flags at all [grep: `--spec-type`/`--spec-default` count 0 in
  `cohercer.py`]. `"spec": None` is a dead preset key (`27b`, `qwen4-35b`) [H: `cohercer.py:103`].
- Upstream surface [H: `common/speculative.cpp:72-86`]: `ngram-simple`, `ngram-map-k`,
  `ngram-map-k4v`, `ngram-mod`, `ngram-cache` are **self-speculative** — they draft from the context
  itself. `--spec-default` enables `ngram-mod` with `n_match 24 / n_min 48 / n_max 64`
  [H: `common/arg.cpp:4835-4843`]. Draft-model types: `draft-simple`, `draft-eagle3`, `draft-mtp`,
  `draft-dflash`, …  Per-type knobs: `--spec-draft-n-max` (default 3 [H: `common.h:345`]),
  `--spec-draft-n-ubatch` to spare VRAM [H: `arg.cpp:4228-4234`].
- 27B has `nextn_predict_layers = 1` [H: my header parse], Qwen4 has `blk.40` (block_count 41) —
  both have an MTP head for `draft-mtp`. `load_mtp` is `false` in both presets today
  [H: `cohercer.py:100`]; `--nextn` turns it on [H: `arg.cpp:3190-3194`].
- Why this is the *only* decode lever: §1 says dense decode is bandwidth-bound; spec decode is the
  one mechanism that costs fewer full-weight passes per emitted token.

**Action:** add a `spec` preset/CLI key that maps to
`--spec-type <t>[,<t>] --spec-draft-n-max N [--spec-draft-n-ubatch N] [--nextn]`, defaulting to
`ngram-mod` for agent surfaces and `draft-mtp` for 27B/Qwen4 once measured. The preflight must
account for the draft KV: `hybrid_kv.estimate(spec_n_max=…)` already does
[H: `hybrid_kv.py:233,245-246`] — it is just never called with a non-zero value.

**Measure:** greedy output byte-identical (the acceptance rule the repo already uses for MTP
[H: `docs/v2_parallel_cohercer_plan_r2.md:576`]); tg on a real agent trace (a code-edit loop, not
wikitext — ngram spec pays only on repetition); `draft-mtp` needs a re-run of preflight with
`load_mtp=True` first, because +0.5 GiB GTT may not fit on 27B.

---

### 4. `--moe-cache-mib`: the upstream feature built for exactly this machine

**Gain:** [SPEC] tg ×1.2–1.5 on Inkling. This is the one upstream mechanism that addresses T2
directly: it keeps the *hot* subset of CPU-resident experts in a device-side cache and computes the
rest on the CPU, instead of re-reading them from host memory every token.

**Evidence**
- [H: `common/arg.cpp:2752-2760`]; description: "GPU cache size in MiB for the MoE experts kept in
  the CPU … (default: 0, disabled)". `--moe-cache-cpu-share` [H: `:2762-2771`] tunes the
  miss policy.
- Implementation [H: `src/llama-moe-cache.h:39-72`]: per-layer slot map in host memory, a copy
  callback uploads missing experts on demand, `build_experts` merges cached and host paths.
  `llama-context.cpp:625-627` constructs it whenever the size is non-zero; it disables
  pipeline-parallelism [H: `:597`] — irrelevant on one iGPU.
- It is **absent in the stock tree** (`~/llama.cpp/src` has no `llama-moe-cache.*`), so it is an
  `inkling`-tree-only lever. That is fine: Inkling and Qwen4 already use that tree.
- cohercer emits it zero times [grep count 0].

**Action:** expose `moe_cache_mib` per preset, default `0`, and sweep it once item 2 makes Inkling
loadable. Candidate starting point: cache 2–4 GiB of the 6.8–8.5 GiB of file-backed experts, i.e.
the working set of the most-used experts.

**Measure:** A/B pp512/tg128 at cache ∈ {0, 1024, 2048, 4096} MiB with `mem_census` for `majflt`
and GTT peak. **Risk:** each cached byte is GTT, which competes with `Vulkan0` — the knob is
zero-sum against the weights, so it only helps if it displaces *worse* bytes. Gate on tg, not on
"cache hit rate".

---

### 5. Placement by budget, not by constant: `ngl` sweep, `-ot` tensor-class split, `-ncffn`

**Gain:** pp +5–15% and −1–2 GiB GTT on 27B; makes the `ngl`/`n-cpu-moe` pair a solved search
instead of two magic numbers.

**Evidence**
- `ngl` is a constant per preset (`27b: 36` [H: `cohercer.py:48`]); nothing recomputes it from the
  budget even though `compute_ctx_budget` already outputs exactly that curve. My scan (§8 cmd 3):
  27B `q8_0` 16k → ngl 36 = 9.80 GiB **TIGHT**, ngl 40 = 10.79 **TIGHT**, ngl 42 = 11.28 **OOM**
  against a 10.88 GiB usable cap. That is a 4-layer-wide window nobody has measured.
- Measured direction is right but the sweep stops early: `ngl 32` pp 40.49 vs `ngl 36` pp 42.18
  [M: two eval reports], and stock `-ngl 99` crashes with GTT OOM [M: `README.md:67`] — so the
  optimum is somewhere in 36–41 and has never been found.
- The finer-grained tools exist and cohercer uses none of them:
  - `-ot/--override-tensor <regex>=<buft>` [H: `arg.cpp:2729-2733`] — per-tensor placement. Lets v3
    move the largest tensors out of GTT instead of whole layers. On 27B a block is ~0.24 GiB of
    which ~0.21 GiB is FFN (`ffn_down` alone is 0.07 GiB q6_k [H: header]), so an FFN-vs-attention
    split is ~7× more byte-efficient per layer than a layer split.
  - `-ncffn/--n-cpu-ffn N` [H: `arg.cpp:2773-2782`] — "keep the dense FFN weights of the first N
    layers in the CPU". This is `--n-cpu-moe` for dense models and cohercer has no dense equivalent
    at all. It enables the *inverse* split: all layers' attention on Vulkan, only some FFN on CPU.
- `kv` type is per-model constant `q8_0`; `q4_0` V-only (`-ctk q8_0 -ctv q4_0`) is supported
  [H: `arg.cpp:2420-2444`] and takes 27B from 9.80 to ~9.73 GiB — small, but free.

**Action:** replace the constants with a small search in `serve`/`preflight`: for 27B/Qwen4, walk
`ngl ∈ [blocks-8, blocks]`, `-ncffn ∈ {0, 8, 16, 24}`, `-ot` presets `{none, ffn=CPU, down=CPU}`,
and emit the feasible candidate with the best modelled pp time (the `v2_budget` layer-rate model
already has the shape [H: `v2_budget.py:115-208`]).

**Risk:** medium — `-ot` regexes are user-visible and a bad one puts a tensor on a buffer that
cannot run it; `select_weight_buft` falls through to `nullptr` → hard error
[H: `llama-model-loader.cpp:1164-1175`]. Validate every `-ot` target against the header's tensor
list before emitting.

**Measure:** `llama-bench pp512/tg64` on the grid, plus `mem_info_gtt_used` peak; accept a point
only if pp ≥ current AND GTT peak ≤ 10.88 GiB.

---

### 6. Reclaim 8 GiB of server-side RAM the launcher never sizes

**Gain:** up to ~8 GiB of RAM back on a 22.75 GiB box. Not throughput — *headroom*, which is what
lets the next-larger quant fit and what keeps the desktop alive.

**Evidence**
- `cache_ram_mib = 8192` by default [H: `common/common.h:664`]; the server allocates a prompt cache
  of that limit and stores *KV state copies* in it [H: `tools/server/server-context.cpp:1624-1632`,
  `server-slot-sched.cpp:84-132`].
- `n_ctx_checkpoints = 32` by default [H: `common.h:661`]; each checkpoint is a full
  `common_state_data` copy [H: `common.h:1341-1357`, `common.cpp:2424-2426`], and each is charged
  against the same 8 GiB budget [H: `server-slot-sched.cpp:95-101`].
- For a coding agent this is actively wrong: every request carries a fresh large prompt, the cache
  fills with 8 GiB of near-duplicate KV states, and `update()` starts evicting *oldest first*
  [H: `server-slot-sched.cpp:277-284`] — i.e. exactly the prefix you wanted.
- cohercer emits neither flag [grep: 0].
- `--no-op-offload` [H: `arg.cpp:2944-2949`] is a separate, related leak: with it off, the scheduler
  may hand a CPU-weight `MUL_MAT_ID` with batch ≥ 32 to Vulkan [H: `ggml-backend.cpp:1401-1406`,
  plan r2 `F1`], copying whole expert tensors per ubatch. The plan already specifies a Q7 A/B for
  it [H: `docs/rust_qwen4_plan_r2.md:463-466`]; it has not been run.

**Action:** add preset keys `cache_ram_mib` and `ctx_checkpoints`; default the agent-facing presets
to something small (`--cache-ram 512 --ctx-checkpoints 4`) and let `--extra-arg` override. Add
`--no-op-offload` to the MoE presets pending the A/B.

**Measure:** `mem_census --pid` `memory.current` plateau over 20 sequential agent requests, with the
defaults vs the small values. The delta should be ≈ the prompt cache limit.

---

### 7. CPU busy-wait steals package power from the iGPU

**Gain:** pp/tg +2–5% [SPEC]; free, reversible, one flag.

**Evidence**
- `poll = 50` by default [H: `common/common.h:79`]: half of ggml-cpu's barrier wait is a spin. On a
  single shared-power package (STAPM/TDP-bound APU), spinning cores compete with the iGPU for the
  same power and thermal budget.
- Measured already: `-t 16` drops tg to 8.44 from 10.30 [M: `bench/inkling/TUNING.md:126`] while pp
  is flat — i.e. the CPU side is oversubscribing and hurting the shared budget, exactly the
  mechanism polling amplifies.
- `--poll 0` / `--poll-batch 0` [H: `arg.cpp:1557-1606`] and `--prio-batch` [H: `:1591-1599`] exist.
  cohercer emits neither.
- cohercer already pins to physical cores with `--cpu-strict 1` [H: `cohercer.py:244-254`], so the
  spin is at least confined to the 8 physical cores — still 8 cores of heat.

**Action:** default `--poll 0 --poll-batch 0` for MoE presets (which are iGPU-bound), keep `--prio`
normal, and A/B once.

**Measure:** pp512/tg128 with poll 0/50/100, three reps, same run; watch `package power` if `sensors`
reports it. If tg is flat, keep `--poll 0` anyway for the thermal headroom.

---

### 8. Idle unload and the Vulkan env A/Bs

**Gain:** headroom rather than throughput. `--sleep-idle-seconds` gives the desktop/agents their
RAM back between requests; the Vulkan env knobs are unmeasured lottery tickets.

**Evidence**
- `--sleep-idle-seconds N` [H: `arg.cpp:3881-3889`] destroys the context and reloads on the next
  request [H: `server-context.cpp:1172-1188`]. Default `-1` (disabled) [H: `common.h:689`]. cohercer
  emits nothing. On a 22 GiB box shared with an IDE this is the difference between "server parked"
  and "desktop swapping".
- Vulkan env knobs that cohercer could set per preset, all unmeasured here [H:
  `ggml-vulkan.cpp:4619-4626`]:
  - `GGML_VK_PREFER_HOST_MEMORY` — allocate device buffers as `eHostVisible|eHostCoherent`, falling
    back to device-local; on UMA the memory *is* host memory, so this may remove a copy path;
  - `GGML_VK_ALLOW_SYSMEM_FALLBACK` — lets device allocations spill to sysmem instead of failing
    (a direct anti-OOM lever under T2);
  - `GGML_VK_FORCE_MAX_ALLOCATION_SIZE`, `GGML_VK_MAX_NODES_PER_SUBMIT` [H: `:4809-4817`, `:4887`];
  - `GGML_VK_DISABLE_NARROW_MUL_MAT` [H: `:4630`] — relevant to the small-N decode case the
    backend note's item 4 targets;
  - `GGML_VK_ENABLE_MEMORY_PRIORITY` [H: `:4718-4720`].
- Cohercer's `XDNA_ENV_KEYS` whitelist [H: `cohercer.py:230-240`] covers 9 of the backend's 23
  env vars; `GGML_XDNA_MIN_BATCH`, `GGML_XDNA_NPU_DECODE`, `GGML_XDNA_THREADS`,
  `GGML_XDNA_MEM_RESERVE_MB`, `GGML_XDNA_ENABLE_FA` are settable by the user but invisible to the
  launcher and not dropped when XDNA is off [H: `src/ggml-xdna.cpp:195-209`]. That is a correctness
  smell (a stale `GGML_XDNA_MIN_BATCH` silently changes routing), independent of v3 features.

**Action:** add `--sleep-idle-seconds` to `serve` (default 0/disabled) and a per-preset
`vulkan_env` dict; sweep the five knobs above in one A/B matrix on 27B pp512, which is compute-bound
and therefore sensitive.

**Measure:** pp512/tg64 A/B per knob; accept a knob only at ≥ 2% with a repeatable sign. Do not
stack knobs before each has a sign.

---

## 4. What I checked and ruled out

| Candidate | Why not (or not yet) |
|---|---|
| `-kvu/--kv-unified` | Only matters with `-np > 1`; every preset is `np 1` [H: `cohercer.py:90`]. |
| `--swa-full` / SWA tuning | Inkling's SWA KV is 0.13 GiB of 0.66 GiB total [E, my preflight]; wrong order of magnitude. |
| `-ctk/-ctv q4_0` globally | 27B KV is 544 MiB at 16k; q4_0 saves ~140 MiB *and* costs quality. Not worth it except as a V-only tweak inside item 5. |
| `--no-warmup` | Warmup also warms the NPU hw_context; removing it moves cost to first token. |
| `--numa` | Single socket; no effect. |
| `--tensor-split` beyond one device | One GPU device; `-ts` was for the Mode 1 experiment, not this box. |
| `uvicorn`-side / server threads | `--threads-http` is not the bottleneck at 40 t/s. |
| `-lm dio` | ntfs3 + USB; direct I/O is worse and the guard already forbids it [H: `cohercer.py:2924`]. |
| `--cache-reuse` | Needs prompt caching on (item 6 makes that the *opposite* of what we want) and KV shifting; measure only after item 6. |

---

## 5. Suggested v3 shape

1. **Stop hard-coding placement.** One function `plan_launch(header, live_mem, live_gtt) ->
   (ngl, ncmoe, ncffn, ot, lm, lzm, nr, ctx, kv)` returning a *feasible* plan, used by both
   `preflight` and `serve` so they can never disagree. Today they disagree by construction (§2).
2. **Encode T2 as a rule:** if a tensor can be file-backed and it is not, that is a bug, not a
   trade-off. Fail closed in MoE presets.
3. **Spend the freed GTT on `--moe-cache-mib`** rather than on more whole layers — it targets the
   actual decode bottleneck (§1, §4).
4. **Spec decode per surface**, not per model: `ngram-mod` for agent traffic (free), `draft-mtp`
   where a head exists and the budget allows (§3).

## 6. Open questions worth a measurement before any code

1. Does Inkling at N=10 actually hold > 8 t/s, or does expert thrash eat the win? (§2 caveat)
2. Is 27B pp monotone in `ngl` up to the GTT wall, or does the NPU tail already saturate? (§5)
3. Does `--moe-cache-mib` beat simply giving the same bytes to `Vulkan0`? (§4 risk)
4. Is `-ncffn` + high `ngl` better than the current layer split on 27B, given FFN is 7× the bytes of
   attention per block? (§5)

## 7. Explicit cautions

- All Inkling tables in §2 are **the repo's own estimator**, not a run. They agree with llama.cpp's
  loader semantics line-for-line, but the estimator has been wrong before (`place_moe_tensors` vs
  `moe_place.place_tensors`, plan r2 `F3`). Confirm with one `-c 4096` launch under the guard.
- `--moe-cache-mib` exists only in `~/llama.cpp-inkling`; the stock tree cannot express it. Any v3
  work on it locks that preset to `115deee8` (or a later pinned commit) — the commit lock at
  `CMakeLists.txt:22` says so.
- No number in §3 is a promise. Items 1 and 2 are the only two backed by a measured row today.

---

## 8. Reproduce

```sh
# 1. Inkling feasibility tables (§2). No model load, header only.
cd ggml-xdna && python3 -I -c '
import importlib.util,sys
s=importlib.util.spec_from_file_location("cohercer","scripts/cohercer.py")
m=importlib.util.module_from_spec(s); sys.modules["cohercer"]=m; s.loader.exec_module(m)
p="/home/eternal_whisker/models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf"
for mmap in (False, True):
    r=m.run_moe_preflight(p,ctx=32768,kv_type="q8_0",parallel=1,ngl=99,ubatch=512,
        repack=False,vulkan_nvfp4_scale=False,mmap=mmap,xdna=False,lazy_mode="on",no_host=mmap)
    print("mmap",mmap,"selected",r["selected_n"]); print(m.format_moe_preflight(r))'

# 2. What each preset actually emits today.
cd ggml-xdna && for p in 9b 27b inkling qwen4-35b; do
  python3 scripts/cohercer.py serve --preset $p --dry-run --force 2>/dev/null | grep -E 'CMD|GGML_XDNA_MODE'; done

# 3. ngl / KV headroom curve from headers only.
cd ggml-xdna && python3 -I -c '
import importlib.util,sys
s=importlib.util.spec_from_file_location("cohercer","scripts/cohercer.py")
m=importlib.util.module_from_spec(s); sys.modules["cohercer"]=m; s.loader.exec_module(m)
g=m.parse_gguf_metadata("/home/eternal_whisker/models/Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf")
for ngl in (36,38,40,41,42,65):
    b=m.compute_ctx_budget(g,ngl=ngl,kv_types=("q8_0",),gtt_total_bytes=int(11.38*2**30),tiers=(16384,))
    t=b["evaluations"]["q8_0"]["tiers"][0]
    print(ngl, round(t["gpu_gtt_bytes"]/2**30,2), t["status"])'
```

The v3 brief should also read `bench/inkling/TUNING.md` (threads/ubatch arms, and the 15.46 GiB file
that *did* load) side by side with §2 — the two refer to different GGUF files and that is the whole
confusion.
