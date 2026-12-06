# v3 backend research — ranked optimization opportunities

Date: 2026-12-06
Scope: read-only survey of the current `dev/v2-parallel` backend for a planned v3.
Branch/HEAD surveyed: `dev/v2-parallel` @ `3398212`.
No source was modified, nothing was built, no model was loaded, no benchmark was run by this
research. Every number below is either (a) quoted from an existing benchmark report in
`benchmarks/results/`, or (b) flagged `[SPEC]` = reasoned speculation that still needs a
measurement.

Primary quantitative anchor:

| model | `npu_t1_us` | `npu_t1_kernel_us` | non-kernel share | dispatches / slices |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | 2,242,921 | 1,478,553 | **34.1%** | 384 / 420 |
| Qwen3.8-27B | 12,215,009 | 9,033,527 | **26.0%** | 471 / 471 |

Source: `benchmarks/results/eval_qwen25_1.5b_b1-ece963f.md:48-52`,
`benchmarks/results/eval_huihui_qwen38_27b_b1-ece963f.md:39-43`.

That is the budget to attack: roughly a quarter to a third of measured NPU wall time is *not*
kernel time. The items below are ordered by expected end-to-end payoff per unit of effort and
confidence, not by how interesting they are.

Legend: gain = expected effect on NPU wall time / prefill throughput; effort = S/M/L; risk =
chance of correctness or stability regression; `[H]` = directly readable in code/report,
`[SPEC]` = hypothesis only.

---

## Ranked summary

| # | Item | Expected gain | Effort | Risk | Confidence |
| ---: | --- | --- | --- | --- | --- |
| 1 | Batch/pipeline T1 M-slices into runlists instead of one sync run per slice | High (up to ~20% of NPU wall) | L | Med | High |
| 2 | Guarantee zero-copy weights; remove per-shape weight re-staging/duplication | High on 27B, memory + copy | M | Med | High |
| 3 | Cache patched + validated T2 instruction streams per (shape, ring slot) | Med (host CPU per dispatch) | S | Low | High |
| 4 | Stop routing overhead-dominated small-N matmuls to the NPU (or fuse them) | Med–High on pp512/tg | S–M | Low | Med-High |
| 5 | Decide MoE: drop the accidental `MUL_MAT_ID` claim now; add a real MoE route later | Memory win now; route later | S (drop) / L (route) | Low / Med | High |
| 6 | Fix T1 hw_context thrash (LRU cap 14 + full `t1_evict_all` on eviction) | Med on many-shape models | M | Med | Med |
| 7 | Batch dispatches across xclbin buckets, not only within one | Med on mixed-shape graphs | M | Med | Med |
| 8 | Remove per-eval bundle rescan and whole-buffer dirty sync | Low–Med, cheap | S | Low | High |
| 9 | Async overlap: double-buffer A/C, and a Vulkan co-engine | High potential | L | High | Low (`[SPEC]`) |
| 10 | Add Q8_0 (and Q4_0) T1 bundles + routing | Coverage; unknown | M | Med | Low (`[SPEC]`) |

---

## 1. Batch/pipeline T1 M-slices into runlists instead of one sync run per slice

**Gain:** High. The measured non-kernel fraction (34% / 26%) is exactly the cost this removes.
The T1 path issues *one* `xrt::run` for *one* M-slice, starts it, blocks in `wait2()`, then syncs C
and unstages before the next slice `[H]`. Every slice therefore pays launch + wait + sync +
unstage serially, and the NPU idles between slices.

**Evidence**
- T1 loop and per-slice serial work: `src/xdna-exec.cpp:2149-2205` — `active_run.start()` then
  `active_run.wait2(...)` inside `for (m_off ...)`, with `bo_a.sync(TO_DEVICE)` immediately before
  and `bo_c.sync(FROM_DEVICE)` + `xdna_unstage_output_f32_subrange` immediately after `[H]`.
- Only the T2 batch path uses `xrt::runlist`, and only at `n_runs >= 2` `[H]`
  (`src/xdna-exec.cpp:3152`, `:3266-3282`).
- `t1_tiling_cost` already models a per-run overhead (`XDNA_T1_RUN_COST_ROWS`) and chooses the
  cheapest tile `[H]` (`src/xdna-exec.cpp:747-751`) — i.e. the code knows slices are expensive but
  does not batch them.
- Qwen2.5-1.5B does 420 slices for 384 dispatches, so a meaningful number of dispatches are already
  multi-slice `[H]` (`eval_qwen25_1.5b...md:48-49`), and the model still loses 34% `[H]`.

**Concrete actions**
- Give each M-slice its own A/C BO from a ring (they already exist as `XdnaAStageSlot` / stage ring)
  so slices are independent, then submit all slices of one dispatch as a single `xrt::runlist`
  (`rl.add(run)` … `rl.execute()` … `rl.wait()`), mirroring the T2 path.
- Alternatively double-buffer: stage slice *n+1* while slice *n* is in flight. This requires
  decoupling the current "sync C then unstage" from "start next", which today is strictly serial
  `[H]`.
- The run objects must outlive the BO views they reference; T2 already solves this with
  `active_runs` `[H]` (`src/xdna-exec.cpp:3269-3285`). Reuse that pattern.

**How to measure**
- A/B on the existing eval harness: `npu_t1_us` vs `npu_t1_kernel_us` (gap should shrink),
  plus `effective_wall_tflops`.
- Watch `npu_t1_slices` (must stay constant) and per-dispatch wall in the shape table.
- Sanity: `hw_faults == 0`, bit-identical outputs vs CPU reference, `cpu_fallbacks` unchanged.

**Risk / caveats**
- Runlist completion ordering vs `bo_c` sync: C must not be read until that run has completed. A
  single `rl.wait()` for all slices is simplest; per-slice C consumption then moves after the wait.
- `[SPEC]` The external figures "92.3 µs single launch vs 33.6–51.6 µs batched"
  (`docs/review/LEDGER.md` rows 09-11, `docs/review/B2-defender-rebuttal.md`) are **not verified by
  this repo**; do not quote them as measured here. The in-repo gap (`npu_t1_us - kernel_us`) is the
  trustworthy target.

---

## 2. Guarantee zero-copy weights; remove per-shape weight re-staging/duplication

**Gain:** High on the 27B run and any large-weight model. When the zero-copy fast path is not taken,
the backend copies the entire `N×K` weight slice into a staging BO and syncs it *per batch slice*
`[H]`. That is both host CPU time and a duplicate copy of possibly hundreds of MiB, and it collides
with the measured 6.8 GiB `XDNA_Host` unevictable footprint `[H]`.

**Evidence**
- Zero-copy only when: weight is in an XDNA host BO, rows are contiguous, and the byte offset is
  64B aligned `[H]` (`src/xdna-exec.cpp:2126-2132`).
- Otherwise `stage_b()` copies the whole `N×K` region (row-by-row if strided), zero-fills, and
  `bo_b.sync(TO_DEVICE, b_span, 0)` `[H]` (`src/xdna-exec.cpp:2099-2120`).
- A single failed sub-BO view latches `t1_no_zero_copy = true` globally, permanently disabling the
  fast path for the process `[H]` (`src/xdna-exec.cpp:2132-2140`, `:2171-2186`).
- 27B hybrid run pinned **6801.40 MiB** `XDNA_Host` unevictable `[H]`
  (`eval_huihui_qwen38_27b...md:68`).
- Docs state dense host layers are pinned by design via the zero-copy sub-BO path `[H]`
  (`docs/rust_qwen4_plan_r2.md:88`, citing `src/xdna-exec.cpp:1934-1949,2244-2250`).

**Concrete actions**
- Audit why the latch trips on real models: log the rejected offset/alignment; make the sub-BO
  offset alignment explicit in the buffer layout so `w_off % 64 == 0` always holds.
- Make the fallback per-tensor or per-shape, not a process-global latch, so one bad tensor does not
  de-optimize every later matmul.
- If a copy is unavoidable, copy once per weight (not per batch slice) and cache the staged BO keyed
  by `(weight ptr, N, K)`, the way the A/C ring is reused.
- Verify `weights_dirty` is cleared after the first sync so steady-state dispatches do not re-flush.

**How to measure**
- Instrument/log `t1_no_zero_copy` and staged-byte counts; today the latch is silent.
- Compare shape-table wall TFLOPS for shapes whose weights are aligned vs not; a staged shape should
  be visibly slower per FLOP.
- Memory: `XDNA_Host` unevictable delta in the eval report `[H]` (`eval_huihui_qwen38_27b...md:66-68`).
- Correctness: exact-output comparison against current build (staging must not change numerics).

---

## 3. Cache patched + validated T2 instruction streams per (shape, ring slot)

**Gain:** Medium, but very cheap. Today every T2 dispatch re-copies the 4 KB+ stream words, patches
all address words, and runs the *full* BD validator *again*, even though only three BO addresses
change per dispatch and the geometry was already validated at prep time.

**Evidence**
- Sequence is built/validated once at prep: `src/xdna-exec.cpp:3060-3066` `[H]`.
- At dispatch time the stream is re-patched (`xdna_patch_sequence_addresses`), re-validated
  (`xdna_validate_inst_stream`), then `memcpy`'d into `slot.ptr_inst` and synced
  `[H]` (`src/xdna-exec.cpp:3226-3243`).
- The T1 path already caches `.insts.bin` per bundle/slot via `slot.last_t1_insts_path`
  `[H]` (`src/xdna-exec.cpp:3241`), showing the intended fast path exists only for T1.

**Concrete actions**
- Precompute the patched stream once per `(sequence, a_slot, b_ptr, c_slot)` triple and cache it in
  the slot; invalidate only when a BO address changes.
- Keep one validation at prep/compile time; at dispatch, either skip re-validation (addresses are
  structural) or validate only on first use of a slot/address combination.
- Store `n_inst_words` alongside the cached stream to skip recomputation.

**How to measure**
- Instrument host time in the dispatch loop (excluding `rl.wait`) — it should drop per dispatch.
- A/B `npu_t1_us - kernel_us` on a T2-enabled build (`GGML_XDNA_ALLOW_T2=1`) since T2 is opt-in.
- Assert `cpu_fallbacks_other` stays 0 and `hw_faults` stays 0.

**Risk:** Low. The main hazard is a stale cache if a BO is reallocated (e.g. `XdnaAStageSlot::ensure`
grows `[H]` at `src/xdna-exec.cpp:825-840`), so the cache key must include the BO address, not just
the shape.

---

## 4. Stop routing overhead-dominated small-N matmuls to the NPU (or fuse them)

**Gain:** Medium–High on prefill/token-gen mixes. Small-N shapes are dominated by fixed overhead and
achieve a fraction of the large-N throughput `[H]`. Sending them to the NPU burns dispatch overhead
for almost no FLOPs, and can be slower than CPU/Vulkan.

**Evidence** (Qwen2.5-1.5B per-shape wall TFLOPS, `eval_qwen25_1.5b...md:62-66`):

| shape | wall TFLOPS |
| --- | ---: |
| `q4k_n8960_k1536` | 1.6750 |
| `q4k_n1536_k8960` | 1.3255 |
| `q4k_n1536_k1536` | 0.4924 |
| `q4k_n256_k1536` | 0.1661 |
| `q6k_n256_k1536` | 0.0780 |

27B `q4k_n1024_k5120` is 0.9280 vs 2.69 for `q4k_n17408_k5120` `[H]`
(`eval_huihui_qwen38_27b...md:50-56`). Routing threshold is `XDNA_DEFAULT_MIN_BATCH = 32` `[H]`
(`src/xdna_common.hpp:45`) and applies to all shapes regardless of N `[H]`
(`src/ggml-xdna.cpp:1300-1305`). Placement regression on pp512 is already visible: 0.40–0.42x vs
Vulkan default `[H]` (`eval_qwen25_1.5b...md:31`, `eval_huihui_qwen35_9b...md:31`).

**Concrete actions**
- Add an N-aware cost gate: estimate `2·M·N·K` vs a dispatch+staging fixed cost and only claim when
  the NPU is predicted to win. The building blocks already exist (`t1_tiling_cost`,
  `compute_timeout_from_flops`) `[H]`.
- Consider fusing the small-N projections that occur together (QKV / gate+up) into one larger
  batched matmul so N is not tiny, instead of routing each separately.
- Or explicitly prefer Vulkan/CPU for `N < ~512` when that backend is present.

**How to measure**
- `llama-bench pp512` / `tg64` before vs after with the same placement; the 27B and 9B eval reports
  already contain the harness rows to diff `[H]`.
- Per-shape wall TFLOPS table: the small-N rows should either disappear from NPU dispatch or improve.
- Guard against over-routing: the large-N rows must not regress.

**Risk:** Low–Medium: a wrong gate sends work to a slower backend. Gate on measured per-shape TFLOPS,
not just N.

---

## 5. Decide MoE: drop the accidental `MUL_MAT_ID` claim now; add a real MoE route later

**Gain:** Today, a memory win (un-pin expert pages) and zero throughput loss, because there are
**zero** NPU dispatches for `MUL_MAT_ID` by default. A real MoE route is a larger, separate project.

**Evidence**
- `claim_mul_mat_id` defaults to `false`; ACCEL `supports_op` returns false for `MUL_MAT_ID`
  `[H]` (`src/xdna_common.hpp:88`, `src/ggml-xdna.cpp:1293`).
- Docs confirm ACCEL historically claimed `MUL_MAT_ID`, turning evictable mmap expert pages into
  pinned anon RAM while making 0 dispatches `[H]` (`docs/rust_qwen4_plan_r2.md:42,79-85`).
- MoE exec path exists but is gated: no T1 bundle, requires `allow_t2`, rejects `K > 4096`, and does
  per-expert serial build/validate/run/wait with M padded to 64 `[H]`
  (`src/xdna-exec.cpp:3449-3451`, `:3482`, `:3525-3636`).

**Concrete actions (two independent tracks)**
- *Now (S):* keep the claim off by default (already done) and make the pinning consequence explicit
  in the launcher/preflight so MoE experts stay file-backed. This is a memory-footprint win, not a
  speed win.
- *Later (L):* build a real MoE route: T1 bundles for expert shapes, one runlist across an expert's
  token groups, M=32 padding (not 64) when the group is small, and reuse the zero-copy weight view
  per expert. Only worth it when measured expert rows per group are large enough to beat CPU.

**How to measure**
- Memory: `XDNA_Host` unevictable delta and `MemAvailable` in the MoE eval `[H]`.
- Throughput: pp/tg on an MoE model; track `npu_t1_dispatches` (should be 0 today) and any CPU
  fallback counters.
- `[SPEC]` Any claim about MoE NPU speedup is unmeasured; do not put a number on it until a bundle
  exists.

---

## 6. Fix T1 hw_context thrash (LRU cap 14 + full `t1_evict_all` on eviction)

**Gain:** Medium on models with many shapes/tiles. Each `(shape, m_tile)` is its own xclbin /
hw_context, and registration is expensive `[H]`. When the LRU hits the cap, the code evicts *all*
contexts, forcing re-registration of everything on the next forward pass.

**Evidence**
- Cap is 14 contexts `[H]` (`src/xdna-exec.cpp:606-613`).
- On cap exhaustion or context failure, `t1_evict_all()` drops every context `[H]`
  (`src/xdna-exec.cpp:1318-1373`), not just the LRU victim.
- Registration path: `register_xclbin` + `xrt::hw_context` construction `[H]`
  (`src/xdna-exec.cpp:1434-1439`); plan documents ~180 ms per new tile `[H]`
  (`docs/v2_parallel_cohercer_plan_r2.md:539`).
- Bundle inventory: 8 shapes for 9B, 11 for 27B, plus SSM `N=32/48` `[H]`
  (`src/xdna-exec.cpp:607-608`) — close to the cap even before tile variants.

**Concrete actions**
- Evict only the LRU victim, not all contexts, and prefer keeping the shapes used by the current
  graph resident.
- Pin the "hot set" for the active profile so a forward pass cannot rotate contexts mid-graph.
- Where possible, share a single xclbin across compatible m_tiles (same kernel, different M) rather
  than one context per tile.

**How to measure**
- Add a counter for `t1_evict_all` invocations and for `register_xclbin` calls per evaluation;
  both should drop to ~0 in steady state.
- First-token / first-pp latency and `effective_wall_tflops` on the 27B run.
- Confirm `hw_faults == 0` after the change.

**Risk:** Medium — hw_context lifetime interacts with fault recovery and `xrt::run` objects
(`t1_evict_all` is called on fault paths `[H]`); keep the "no run outlives the call" invariant.

---

## 7. Batch dispatches across xclbin buckets, not only within one

**Gain:** Medium on graphs with mixed shapes (different N/K/xclbin). Today work is bucketed by
xclbin path and each bucket is submitted and waited separately, so a graph alternating shapes
serializes NPU submissions even though they are independent.

**Evidence**
- Buckets are keyed only by `xclbin_path` `[H]` (`src/xdna-exec.cpp:3084-3091`).
- Each bucket builds its own runlist and waits `[H]` (`src/xdna-exec.cpp:3152`, `:3266-3282`).
- `runlist` requires one hw_context, hence the per-bucket split `[H]`.

**Concrete actions**
- Submit all buckets' runlists before waiting, so the device queue stays full; wait per-runlist only
  when a dependent tensor must be consumed.
- Or order buckets so independent submissions are adjacent and overlap launch latency.
- Keep the existing dependency checks (`node_depends_on_pending_batch`) so correctness is preserved
  `[H]` (`src/ggml-xdna.cpp:850-860`).

**How to measure**
- Count `runlist_batches` and bucket count per graph eval; wall time between first submit and last
  wait should shrink on mixed-shape models.
- `npu_t1_us - kernel_us` on models with heterogeneous shapes.

**Risk:** Medium — cross-bucket overlap must not violate data dependencies or the fault-recovery
teardown assumptions.

---

## 8. Remove per-eval bundle rescan and whole-buffer dirty sync

**Gain:** Low–Medium, but very cheap and safe. Two avoidable per-evaluation costs remain.

**Evidence**
- The graph-time shape gate calls `t1_scan_bundles`, which stats the filesystem on every graph
  evaluation for geometry outside the default tile, while dispatch uses the cached `t1_index` `[H]`
  (`src/xdna-exec.cpp:1395` per `docs/review/X9-review-P3c.md:7`; `t1_scan_bundles` at
  `src/xdna-exec.cpp:680-698`).
- Buffer dirty handling flushes the entire mapped buffer once `[H]`
  (`src/xdna-buffer.cpp:521-570`); any `set`/`memset`/`cpy` re-dirties `[H]`
  (`src/xdna-buffer.cpp:111-187`).
- `skip_weight_sync` exists to bypass when the userptr is coherent `[H]` (`src/xdna_common.hpp:125`).

**Concrete actions**
- Cache the positive/negative bundle answer for the gate for the process lifetime (the negative
  cache already has a TTL `[H]`; positive should be permanent until config changes).
- Track dirty *ranges*, or at minimum clear `weights_dirty` after the first sync and assert it is
  not re-set in steady state.
- Enable `skip_weight_sync` when the backend can prove coherence.

**How to measure**
- Syscall/stat counts per eval (strace or a counter around `t1_scan_bundles`).
- Time in `xdna_sync_buffer_if_dirty`; should be ~0 in steady state.
- Correctness: output equality across repeated evals.

**Risk:** Low, provided the negative-cache TTL and dirty accounting are honored.

---

## 9. Async overlap: double-buffer A/C, and a Vulkan co-engine

**Gain:** High potential, especially prefill, but unproven in this repo. The v2 co-execution framework
already runs CPU work concurrently with NPU work, but the Vulkan co-engine is still missing, and the
T1 path does not overlap host staging/unstaging with device execution.

**Evidence**
- v2 co-exec exists with a CPU engine `[H]` (`src/v2/xdna-coengine-cpu.cpp`,
  `src/ggml-xdna.cpp:762-800`); the Vulkan co-engine is listed as remaining work `[H]`
  (`docs/notes/2026-12-02-v2-coexec-session.md:22`).
- Planner uses a fixed per-co-task overhead and picks min makespan `[H]`
  (`docs/v2_parallel_cohercer_plan_r2.md:190,204`).
- T1 staging/unstaging is serial with the run (see item 1) `[H]`.

**Concrete actions**
- Double-buffer the A/C ring so slice *n+1* staging and slice *n* unstaging overlap the device run.
- Implement the Vulkan co-engine so large matmuls can split NPU/Vulkan; gate on measured makespan
  with the existing planner.
- Measure real `co_task_overhead_ns` instead of the 50 µs fixed estimate `[H]`.

**How to measure**
- End-to-end pp/tg with coexec on vs off; planner's predicted vs actual makespan.
- Per-backend busy time and NPU kernel-wait idle time.

**Risk:** High — split correctness, synchronization, and the documented 1.05x gate
(`docs/notes/2026-12-02-v2-coexec-session.md:22`). `[SPEC]` the upside is real but unmeasured here.

---

## 10. Add Q8_0 (and Q4_0) T1 bundles + routing

**Gain:** Coverage, not a guaranteed speedup. Q8_0 output/shared-expert layers are currently
rejected, so they never reach the NPU even though T2 dequant kernels exist.

**Evidence**
- `t1_dtype_tag` only maps `q4k/q5k/q6k/bf16/f16` `[H]` (`src/xdna-exec.cpp:633-642`).
- `is_npu_supported_weight_dtype` rejects `Q8_0`/`NVFP4` `[H]` (`src/ggml-xdna.cpp:1132-1134`).
- T2 sequence tables *do* list `q8_0`/`q4_0` `[H]` (`src/xdna-seq.cpp:208-213`), and kernels exist
  (`kernels/aie2p/deq_q80_q40.cc`).
- Docs note Q8_0 is rejected for the shared expert/output `[H]` (`docs/rust_qwen4_plan_r2.md:211`).

**Concrete actions**
- Build `q8_0`/`q4_0` T1 bundles for the profile shapes, extend `t1_dtype_tag`, and relax
  `is_npu_supported_weight_dtype` only where a bundle exists.
- Validate numerics against llama.cpp dequant before enabling.

**How to measure**
- New shape keys appear in the NPU dispatch table; per-shape TFLOPS vs the CPU/Vulkan baseline.
- Guard: do not claim q8_0 if its per-shape TFLOPS is below the backend it displaces.

**Risk:** Medium — wrong dequant = silent accuracy loss; must be gated on reference comparison.

---

## Cross-cutting measurement checklist

Use these before/after every item; another agent is benchmarking, so prefer reading report JSON over
re-running heavy jobs.

1. `GGML_XDNA_STATS_OUT=<path>` → `npu_t1_us`, `npu_t1_kernel_us`, `npu_t1_dispatches`,
   `npu_t1_slices`, `effective_wall_tflops`, `cpu_fallbacks_*`, `hw_faults`
   (`src/xdna-exec.cpp` stats writer; report fields as in the eval `.md` files).
2. Per-shape table: wall µs and wall TFLOPS per `(quant,N,K)` — the small-N rows are the canary.
3. Memory: `XDNA_Host` unevictable delta, `GTT` peak, `MemAvailable` drop
   (`eval_huihui_qwen38_27b...md:66-68`).
4. `llama-bench pp512` / `tg64` with identical backend placement; diff against the "before" rows in
   `benchmarks/results/eval_*.md`.
5. Correctness: bitwise/exact output vs CPU reference for each changed path; `hw_faults == 0`,
   `cpu_fallbacks` not increasing unexpectedly.

## Explicit non-findings / cautions

- The "92.3 µs launch vs 33.6–51.6 µs batched" figures are external and **unverified** in this repo
  (`docs/review/LEDGER.md` rows 09-11, `docs/review/B2-defender-rebuttal.md`). Do not treat them as
  measured here.
- No source changes, builds, model loads, or benchmark runs were performed for this note. Any gain
  figure above is either a measured delta from an existing report or marked `[SPEC]`.
- Items 1, 2, and 4 together address the bulk of the measured 26–34% non-kernel overhead and the
  small-N throughput collapse; items 3, 6, 7, 8 are cheap follow-ups; 5, 9, 10 are strategic.
