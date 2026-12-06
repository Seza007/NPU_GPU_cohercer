# v3 plan r1: what to change on current hardware

Date: 2026-12-06. Inputs:

- Benchmark: `docs/notes/2026-12-06-bench-v1-vs-v2.md` (commit 01f85a3).
- Backend research: `docs/notes/2026-12-06-v3-research-backend.md`.
- Orchestration research: `docs/notes/2026-12-06-v3-research-orchestration.md`.

Tags: [M] measured, [H] read in code, [E] estimate, [SPEC] untested.

## 0. Answer up front

1. **v2 does not beat v1 yet.**
   - 9b: pp512 87.2 → 88.2 t/s, tg128 10.59 → 10.65 t/s. That is noise.
   - `COEXEC=cpu` ran 0 co-tasks, because no split table was given [M].
   - Output is byte-identical to v1 [M].
2. **The hybrid NPU path is slower than plain Vulkan on 9b.**
   - 9b pp512: 88.56 t/s (hybrid, ngl 16) vs 222.07 t/s (stock Vulkan default) [M: `benchmarks/results/eval_huihui_qwen35_9b_b1-ece963f.md`].
   - tg is about equal (10.4 vs 10.1).
   - So v3 must treat the NPU as a selective accelerator, not as the default home for layers.
3. **The biggest wins are cheap preset and placement fixes, not new kernels.** Kernel and dispatch work comes second. It is gated on per-shape numbers.

## 1. Measured facts that drive the plan

| # | Fact | Source |
|---|---|---|
| F1 | `q5k_n8192_k4096` takes 13.8% of NPU dispatches but about 64% of NPU wall time (9.2 of 14.5 s) | bench [M] |
| F2 | Staging, sync and unstage take 12–14% of NPU wall time on 9b; older reports show 26–34% | bench [M], backend note §1 |
| F3 | 28.8% of 9b mat-muls fall back to CPU: 104 have no bundle, 48 for other reasons | bench [M] |
| F4 | `q6k_m512_n4096_k12288` and `q6k_m512_n1024_k4096` `.insts.bin` fail to load: `unknown transaction opcode 4 at word 2129` | bench [M] |
| F5 | Small-N shapes reach 0.08–0.17 TFLOPS vs 1.7 for large N; the routing gate checks only `M ≥ 32` | backend note §4 [M]/[H] |
| F6 | T1 hw_context LRU cap is 14, and `t1_evict_all()` drops every context on overflow | backend note §6 [H] |
| F7 | Inkling preset has no `load_mode`. On this iGPU, AUTO disables mmap, so experts land in GTT. With `-lm mmap -lzm on -nr`, preflight says N=10 fits in 10.90 GiB GTT | orch note T1 [H]/[E] |
| F8 | 27b did not get a run: 17.1 GiB MemAvailable < 18.66 GiB gate | bench [M] |
| F9 | cohercer passes no speculative-decoding flags | orch note §3 [H] |

## 2. Work packages

Same rules as `rust_qwen4_plan_r2.md` §7: one model process at a time, guarded launch, no sudo, SSD read-only.

### Tier 1: presets and placement (S effort, biggest measured gain)

| WP | Change | Accept |
|---|---|---|
| V3-P1 | Add a `9b` fast path: `ngl 99`, plain Vulkan (`xdna` off). Keep the current hybrid as `9b-npu`. Add a dry-run assertion that `ngl ≥ block_count+1` when the model fits in GTT | pp512 ≥ 200 t/s, tg not worse, under guard [M] |
| V3-P2 | `inkling`: add `load_mode mmap`, `lazy_mode on`, `no_repack`, `fit off` (same block as `qwen4-35b`) | header-only preflight fits; one guarded `-c 4096` launch has min MemAvailable ≥ 1 GiB; then sweep `--n-cpu-moe` 10–16 |
| V3-P3 | 27b placement sweep: `ngl` 36–41 and `-ot` FFN-class split vs layer split. Requires closing apps to reach the 18.66 GiB gate | table of pp/tg/GTT; new default only if it is better and inside the gate |
| V3-P4 | Server RAM: set `--cache-ram` and `-ctxcp` explicitly per preset; A/B `--poll 0` | MemAvailable gain [M]; tg within ±2% or better |
| V3-P5 | Speculative decoding: A/B `--spec-default` on all presets; `draft-mtp` on 27b and Qwen4 (nextn=1) | default only if tg ≥ 1.2× and greedy output is identical |

### Tier 2: NPU routing (route only where the NPU wins)

| WP | Change | Accept |
|---|---|---|
| V3-R1 | Per-shape routing table. The plugin emits per-shape wall TFLOPS (stats JSON already has it). A script turns it into an allow-list; `supports_op` consults it (env path, off by default) | 9b pp512 with allow-list ≥ max(hybrid, Vulkan-only) |
| V3-R2 | N-aware gate: refuse NPU for small N (start at N < 1024), measured per quant | small-N shapes leave NPU; pp512 not worse |
| V3-R3 | Fix the two q6k `.insts.bin` (opcode 4 at word 2129); regenerate with the current toolchain | both load; per-shape exact vs CPU reference |
| V3-R4 | Generate a split table with `v2_split_table.py` and re-bench `COEXEC=cpu` | co_tasks > 0; pp512 gain recorded (plan r2 predicted 1.05–1.15×) |

### Tier 3: dispatch overhead (M–L effort)

| WP | Change | Accept |
|---|---|---|
| V3-D1 | `q5k_n8192_k4096` kernel: profile tile choice; compare against the q4k n8192 path | that shape's wall TFLOPS ≥ 2× today |
| V3-D2 | T1 M-slices on `xrt::runlist` with double-buffered A/C (today `start→wait2` serial per slice, `xdna-exec.cpp:2149`) | `npu_t1_us − kernel_us` −50%; `hw_faults` 0 |
| V3-D3 | Zero-copy latch: make `t1_no_zero_copy` per-tensor, not global (`xdna-exec.cpp:2135`); log why it fails | zero re-stage of weights in steady state |
| V3-D4 | LRU: evict one context, not all (`xdna-exec.cpp:1318`); raise the cap only if the driver allows | `register_xclbin` count per forward = 0 after warm-up |
| V3-D5 | Cache patched and validated T2 streams per (shape, slot); stop the per-eval bundle rescan | host dispatch time −; stat calls per eval ≈ 0 |

### Tier 4: deferred

- MoE NPU route (`MUL_MAT_ID`): no T1 bundle, `K > 4096` rejected, experts run serially. Claim stays off (WP-M1).
- Vulkan co-engine (WP-10/11).
- Q8_0/Q4_0 T1 bundles.
- `--moe-cache-mib`: zero-sum against GTT, measure after V3-P2.

## 3. Order

1. **Wave A (parallel, no model):** V3-P1, V3-P2, V3-P4 preset code; V3-R2 gate code; V3-R3 bundle regen; V3-D4; V3-D5. File-disjoint owners.
2. **Wave B (serial, one model runner):**
   1. 9b fast path.
   2. 9b NPU allow-list.
   3. Inkling guarded launch and N sweep.
   4. Spec-decode A/B.
   5. 27b sweep, only when the gate holds.
   6. Qwen4 Q6/Q7 when its download is verified.
3. **Wave C:** V3-R1, V3-R4, V3-D1, V3-D2, V3-D3, each driven by the Wave B per-shape stats.

## 4. Risks

- 9b fast path drops the NPU entirely for that preset. This is right for speed. Power/thermals are a separate question and are unmeasured.
- Inkling mmap: experts can be evicted and re-read from disk. tg may collapse. The N sweep must record `majflt` and `read_bytes`.
- The 26–34% overhead figure comes from older reports. Today's 9b run shows 12–14%. D2's gain may be smaller than hoped.
- The estimator has been wrong before (`place_moe_tensors` vs `moe_place`). Every fit claim needs one guarded launch.

## 5. Non-goals

- No rewrite of llama.cpp scheduling.
- No push to `main` without approval.
- No Inkling Q4_K_M launch without the V3-P2 preset and the guard.

## 6. Addendum after waves 1–2 (2026-12-06)

Measured ([M], `docs/notes/2026-12-06-v3-bench-wave1.md`, `-wave2.md`):

- 9b plain Vulkan (new `9b` preset): pp512 215.8, tg128 11.65. Hybrid `9b-npu`: pp512 87.1, tg128 9.9. No regression vs v1 when run back to back (the earlier −8% was thermal).
- V3-D4/D5: no effect on 9b. 9b uses only T1 (t2 counters 0) and 6 xclbins (no LRU pressure). Still unverified on a T2 or >14-shape workload.
- V3-R2 (`GGML_XDNA_MIN_N`): no effect on 9b. No dispatched shape has N < 1024. Default stays off.
- V3-R4 CPU co-exec: the planner correctly refuses (CPU 133–224 µs/row vs NPU 82 µs/row). Forced split: pp512 −12%. CPU co-exec is a dead end on this CPU.
- Qwen4-35B IQ2_M at 32k, N=10, `--no-op-offload`: pp512 210.8, tg128 16.29, GTT peak 10.50 GiB.
- Inkling Unbound Q4_K_M: the guard refuses (needs about 20.3 GiB MemAvailable). It does not fit this box safely.

### Pivot

The NPU cannot beat Vulkan on work that fits in GTT. It is 2.5× slower at dense prefill. v3 uses the NPU only where the alternative is the **CPU**:

1. **27b overflow layers** (layers that do not fit GTT run on NPU instead of CPU). This needs the decisive A/B: 27b NPU hybrid vs 27b Vulkan+CPU, same `ngl`. Blocked on about 18.7 GiB free memory.
2. **MoE CPU experts** (`--n-cpu-moe` layers). Today these run on CPU. The NPU route needs (a) a `MUL_MAT_ID` T1 path and (b) NPU kernels for the expert quant types. Qwen4 IQ2_M experts are IQ2/IQ3 types, which have no NPU dequant today, so this is large work. Measure CPU expert time share first (`GGML_SCHED`/perf) before building.
3. **Kernel work (V3-D1/D2)** only if (1) shows the NPU beating CPU by a margin that kernel gains would widen.

Dropped: V3-R4 CPU co-exec as a speed feature (kept as code, off by default).
