# Model test queue

## Ready?

- [x] ADATA SSD attached and mounted **read-only** (2026-12-12, `udisksctl mount -b /dev/sda2 -o ro`): `lsblk` shows `sda`; `readlink -e ~/models/{Qwen4-35B-A3B-IQ2_M.gguf,Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf}` resolves.
- [x] Memory gate likely met: `MemAvailable` was **18.49 GiB** on 2026-12-12 (18.36 GiB on 2026-12-08); required headroom is ~1.2 GiB for Qwen4 or ~2.0 GiB for 27b (27b target ≈18.7 GiB).
- [x] Idle baseline GTT is **≤0.5 GiB** (0.32 GiB on 2026-12-12).
- [ ] Each launch passes strict preflight; only one model process runs at a time.

Model runs unblocked 2026-12-12. Models load from the USB ADATA SSD (NTFS, ro), not NVMe: cold-load, majflt and read_bytes numbers reflect that. Status below tracks code readiness. Owner for every model run: **Hydrogen**.

## Guard used by every command

Use the limits emitted by `cohercer.py --dry-run` for that exact model/config. Hold the lock for the whole run; run `mem_census.py` against the scope cgroup throughout. Stop on `MemAvailable < 1 GiB`, GTT `> 10.88 GiB`, or any `oom_kill`; do not retry a killed run.

```bash
flock /tmp/inkling-model.lock systemd-run --user --scope --quiet \
  -p MemoryHigh=<dry-run-bytes> -p MemoryMax=<dry-run-bytes> \
  -p MemorySwapMax=2147483648 -p OOMPolicy=kill \
  -- sh -c 'echo 1000 > /proc/self/oom_score_adj && exec "$@"' sh \
  /home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/tools/memguard/target/x86_64-unknown-linux-musl/release/xdna-memguard \
  --interval-ms 100 --sample-every-n 5 --min-mem-avail-bytes 1073741824 \
  --max-gtt-bytes 11682311045 --log <memguard.jsonl> -- <test command>
# In parallel for the lifetime of that scope:
python3 ggml-xdna/scripts/mem_census.py --pid <model-pid> --cgroup <scope-cgroup> \
  --interval 0.5 --out <census.json>
```

## Queue

Status is `queued` when no code WP blocks the command and `blocked-on-code` otherwise. Execution order is the row order; combined runs noted below count once.

1. **K-S1 — Qwen4 slot save/restore** — Purpose: verify persisted KV and recurrent state restores correctly. **Prereqs:** WP-O5 slot persistence pending merge; review found Qwen4 attention, recurrent, and indexer state covered. **Memory:** Qwen4 gate (+~1.2 GiB headroom); ctx 16k. **Command:** guarded `cohercer.py serve --preset qwen4-35b --ctx 16384 --slot-dir ~/.cache/cohercer/slots/`; issue 16k prompt, save `/slots/0`, stop/restart, restore, continue at temp 0, and compare with a fresh continuation. **Record:** TTFT, slot size, save/restore seconds, outputs. **Pass/kill:** byte-identical continuation; kill if restore TTFT >10% of recompute or slot >1 GiB. **Status:** queued (WP-O5 merged). Run fresh-vs-fresh temp-0 first; if two fresh runs differ on Vulkan, judge restore-vs-fresh by the same measure.

2. **K-G1 + K-C1 — server baseline and moe-cache screen** — Purpose: check the residual server tax and whether equal-GTT moe-cache helps. **Prereqs:** WP-O1 moe-cache wiring/GTT accounting merged; K-L1 code read. **Memory:** Qwen4 gate (+~1.2 GiB); ctx 32k; every cell GTT ≤10.88 GiB; keep ≥6 GiB MemAvailable per K-C1. **Command:** guarded Qwen4 `llama-server` at ctx 32768, `-nopo 1`, baseline and screen cells `(N,cache MiB,cpu_share)=(10,0,—),(14,960,0),(14,960,1)`; set `LLAMA_MOE_CACHE_TRACE=$HOME/.cache/cohercer/kc1-<cell>.mct` for cache cells (ext4), interleave six reps on same-topic 3-turn chat, discard first request. Use `/completion` for timing; cache is bypassed for ubatches >32, so prefill/pp is cache-free. After each cache cell, stop the server gracefully and capture stderr for the one destructor stats line. `llama-bench` lacks moe-cache flags and is not valid for K-C1. **Record:** tg, trace-derived decode hit rate, destructor stats, loaded/uploaded MiB, GTT peak, min MemAvailable, majflt/read_bytes per token, oom_kill. **Pass/kill:** expand K-C1 full grid only if a screen cell reaches +5%; kill cache promotion if none reaches +5%, min MemAvailable <6 GiB, or majflt/token rises >10%. **Status:** queued (WP-O1 merged; SSD/memory gates only; memory likely met).

3. **K-W1 — Qwen4 expert page-cache warm-up** — Purpose: reduce cold first-request penalty. **Prereqs:** WP-O3 warm-up merged. **Memory:** Qwen4 gate (+~1.2 GiB); scope must retain warm-up pages under MemoryHigh. **Command:** guarded Qwen4 server A/B; evict expert ranges with read-only `POSIX_FADV_DONTNEED`; A launches cold, B runs `cohercer.py serve --preset qwen4-35b --warm-experts` and waits for `/health` plus warm-up completion before first request. **Record:** first TTFT/tg, warm-up seconds, majflt, read_bytes, memory.current, MemoryHigh events/refaults, min MemAvailable. **Pass/kill:** pass if B first tg ≥95% of warm steady-state, warm-up ≤12 s, under MemoryHigh, near-zero `memory.events:high`, and first-request majflt ≤10% of A; kill if pages are charged outside scope or evicted before request. **Status:** queued (WP-O3 merged; SSD/memory gates only; memory likely met).

4. **E-slope — CPU-expert cost slope** — Purpose: measure the N=8→24 decode slope and settle the CPU-layer benefit. **Prereqs:** none beyond runner and memory guard. **Memory:** Qwen4 gate (+~1.2 GiB); use N=24 cgroup limits. **Command:** guarded `llama-bench -ncmoe 8,10,12,14,16,20,24 -n 128 -p 0 -r 5`. **Record:** per-N tg, fit slope and 95% CI, GTT, min MemAvailable, census. **Pass/kill:** kill L6 and NPU replacement option if upper 95% bound is <0.30 ms/layer. **Status:** queued.

5. **E1′ — in-graph split cost** — Purpose: measure backend split overhead with negligible CPU FLOPs. **Prereqs:** E-slope; Qwen4 `-ot` placement path. **Memory:** Qwen4 gate (+~1.2 GiB), N=10, ctx 32k. **Command:** guarded N=10 `llama-bench -n 128 -p 0 -r 5` baseline, then `GGML_SCHED_DEBUG=2 llama-bench -ot 'blk\.(1[0-9])\.ffn_gate_inp_shexp\.weight=CPU' -n 128 -p 0 -r 5`. **Record:** tg delta/layer, scheduler backend and split counts, GTT, min MemAvailable. **Pass/kill:** kill NPU replacement if Δtg/10 ≥0.33 ms. **Status:** queued.

6. **E-pin — page-cache cost of pinned RAM** — Purpose: test whether 2.8 GiB extra resident memory hurts Qwen4 decode. **Prereqs:** E1′; helper process that touches 2.8 GiB anon in its own guarded scope. **Memory:** Qwen4 gate (+~1.2 GiB) plus helper's 2.8 GiB; run baseline and helper arms separately. **Command:** guarded N=10 `llama-bench -n 128 -p 0 -r 5`, first without helper, then with the separate-scope 2.8 GiB touched-anon helper. **Record:** tg, majflt, read_bytes, min MemAvailable and GTT. **Pass/kill:** kill NPU replacement if tg drops ≥3%. **Status:** queued.

7. **MTP interleaved baseline — 3 prompts** — Purpose: separate MTP benefit from the server-vs-bench baseline gap before wiring MTP. **Prereqs:** Qwen4 server supports current MTP flags. **Memory:** Qwen4 gate (+~1.2 GiB), ctx 4k, N=10. **Command:** guarded server no-MTP/MTP interleaved 3 reps each on the same 3 prompts; use identical sampling and record a matched `llama-bench` baseline. **Record:** per-prompt tg, accept rate, cold/warm status, server-vs-bench gap and reason for any gap. **Pass/kill:** reject the claimed 1.17× if the matched baseline gap closes; proceed to MTP sweep only if it reaches ≥1.10× its own server baseline and passes D-M1 (KLD ≤0.003, top-1 ≥98.5%). **Status:** queued.

8. **WP-E4 + E6 — MoE graph profile and sustained clocks** — Purpose: attribute N=10 time and check clock/power drift. **Prereqs:** E-slope and E1′; WP-E4+E6 instrumentation ready. **Memory:** Qwen4 gate (+~1.2 GiB), N=10. **Command:** one guarded `GGML_VK_PERF_LOGGER=1 llama-bench -ncmoe 10 -p 512 -n 128 -r 1`; run `GGML_SCHED_DEBUG=2` once and include 1024-token generation. **Record:** per-op GPU time share, splits/token, CPU/GPU clocks, power, temperature, tg and GTT. **Pass/kill:** report only; drop the power argument if clocks and tg/token stay flat. **Status:** queued (measurement only; clocks/power sampled from sysfs/hwmon during the run).

9. **WP-L1b + K-C2 — MTP/cache sweep** — Purpose: measure MTP with host MTP experts and cache, including verify-step cache behavior. **Prereqs:** WP-O1 merged, WP-L1a MTP wiring, K-C1 screen complete; run once for both plans. **Memory:** Qwen4 gate (+~1.2 GiB), ctx 32k, GTT ≤10.88 GiB. **Command:** guarded `llama-server` using K-C1 best cell (or N=10/cache 0 after kill), set `--n-cpu-moe 41` to place `blk.40` on host, set `LLAMA_MOE_CACHE_TRACE=$HOME/.cache/cohercer/kc2-<cell>.mct` (ext4); interleave no-MTP/MTP and `--spec-draft-n-max 1,2,3` on same prompts. Stop gracefully after each cache cell for its destructor stats line. **Record:** tg, KLD/top-1, acceptance, trace-derived verify-step cache hits, destructor stats, GTT, census, min MemAvailable. **Pass/kill:** tg ≥1.10× own server baseline, GTT ≤10.88 GiB, KLD ≤0.003 and top-1 ≥98.5%; otherwise no MTP default. **Status:** blocked-on-code (WP-L1a; WP-O1 merged).

10. **WP-L4b — MoE placement A/B** — Purpose: compare first-N CPU expert layers with an equal-GTT iq2_s layer set. **Prereqs:** Qwen4 `-ot` layer-set preset and preflight. **Memory:** Qwen4 gate (+~1.2 GiB); match GTT exactly. **Command:** guarded `llama-bench -p 512 -n 128 -r 3` for first-N=10 and iq2_s layer set, same ctx/flags, interleaved. **Record:** tg128, pp512, GTT and census. **Pass/kill:** select layer set only if ≥2% faster; otherwise retain first-N. **Status:** blocked-on-code (WP-L4a).

11. **WP-L3 — MoE ubatch sweep** — Purpose: measure prefill at larger ubatch. **Prereqs:** per-`-ub` preflight and runnable 32k Qwen4 config. **Memory:** Qwen4 gate (+~1.2 GiB); N chosen by preflight for each ubatch. **Command:** guarded `llama-bench -p 2048,8192 -n 0 -ub 512,1024,2048 -r 3`. **Record:** pp2048/pp8192, tg, selected N, GTT and census. **Pass/kill:** new default only if pp2048 improves ≥10% and tg is no worse than −2%; otherwise report only. **Status:** queued.

12. **WP-L2b — n-gram speculative decode** — Purpose: measure ngram decode on the recorded agent trace and account for verify tax. **Prereqs:** WP-L2a deterministic trace runner. **Memory:** Qwen4 gate (+~1.2 GiB), ctx 32k. **Command:** guarded agent-trace replay, baseline vs `--spec-default`, additionally `--spec-draft-n-max 4,8,16`, interleaved. **Record:** tg, draft length, accepted length, cycle wall time, greedy/KLD quality, GTT and census. **Pass/kill:** default only if tg ≥1.2× baseline and D-M1 passes; otherwise leave off. **Status:** blocked-on-code (WP-L2a).

13. **27b — NPU-hybrid vs Vulkan+CPU A/B** — Purpose: decide whether overflow layers improve over CPU at identical placement. **Prereqs:** WP-V3 27b `--no-xdna` serve support and preflight support; 27b strict gate passes. **Memory:** 27b gate, about +2.0 GiB over current MemAvailable; target ≈18.7 GiB; ctx 4096 initially; same `ngl` in both arms. **Command:** guarded `python3 ggml-xdna/scripts/cohercer.py serve --preset 27b --ctx 4096 --ngl <same> --strict-preflight` and matching run with `--no-xdna`; interleave `/completion` samples after discarding each first request. **Record:** pp/tg, per-backend layers, GTT, min MemAvailable, census and hardware faults. **Pass/kill:** use NPU hybrid only if it beats Vulkan+CPU at the same ngl without guard breach or hardware fault; otherwise retain Vulkan+CPU. **Status:** queued (`--no-xdna` for 27b merged 2026-12-08; blocked only on SSD/memory).
