# Row 18: Qwen4 long-session prompt cache (`--cache-ram 512`)

## Verdict: **512 MiB cache budget kept memory bounded in this session**

Qwen4-35B ran at `ctx=4096`, pinned `N=11`, with `--cache-ram 512` for 120 sequential requests over 891.16 s. The workload alternated 40 rounds of two growing multiturn conversations, 40 unrelated prompts, and 40 revisits. The server exited cleanly; memguard recorded **0 triggers** and `oom_kill=0`.

The cohercer plan charged **3,190,816,768 B (2.972 GiB)** of anon need: 512 MiB prompt cache + 32 context checkpoints (**2,117,074,944 B; 63.1 MiB each**) + the 0.50 GiB RAM margin. Peak `smaps.anon_bytes` was **2,534,305,792 B (2.360 GiB)**, **0.612 GiB below** that estimate. Peak `smaps.heap_bytes` was 150,257,664 B (0.140 GiB); the sum of those two separately reported peaks is 2.500 GiB, still below the 2.972 GiB estimate (this sum is not asserted to be a simultaneous sample). Peak resident `smaps_rollup.Anonymous` was 743,116,800 B (0.692 GiB), with 73,158,656 B (69.8 MiB) peak swap. These are distinct virtual-size and resident measurements.

Other run telemetry: peak GTT **10,290,884,608 B (9.584 GiB)** versus the 10.880 GiB limit; minimum `MemAvailable` **7,950,323,712 B (7.404 GiB)** in memguard (mem_census minimum 7.672 GiB); peak RSS **4.329 GiB**; peak cgroup current **9.563 GiB**. Memguard collected 1,776 samples, census 413, and smaps rollup 415.

**Inference from this run:** the memory budget held the prompt cache bounded over this approximately 14.9-minute, single-slot session. Stderr contained **75** oldest-entry eviction warnings, and observed `smaps.anon_bytes` stayed below the cohercer estimate. Cache hits had mean TTFT **1,183.03 ms** (25 requests; p50 952.84 ms, p95 2,014.44 ms), versus **3,920.95 ms** on 95 misses (p50 2,495.18 ms, p95 10,245.20 ms). The cap limited retention: only 25/120 requests hit. Long conversation prefixes were evicted after unrelated entries accumulated; 20/40 multiturn requests hit, 0/40 unrelated requests hit, and 5/40 revisits hit. This single test does not establish cache-hit rates for other session mixes or durations.

## Launch guard and open follow-up

The initial cohercer launch-guard evaluation refused the launch, reporting a `scope_phys` shortfall of 0.487 GiB. The runner proceeded using the forced plan (`--force`). The forced plan's systemd scope had `MemoryHigh=infinity` (with `MemoryMax=19,595,788,288 B`); therefore the runtime observation is not evidence that a finite `MemoryHigh` was enforced. Example refusal, verbatim:

> error: Launch guard refused (qwen4-35b): scope_phys 7.041 GiB (7560236544 bytes) is below the required floor 7.528 GiB (8082751488 bytes): shortfall 0.487 GiB (522514944 bytes). Free MemAvailable or move bytes out of GTT/CPU residency before launching.

Open follow-up: investigate why the ambient `scope_phys` estimate missed the guard floor during concurrent desktop/agent activity. The artifacts do not establish whether concurrent agent processes, the guard floor, or another factor explains the shortfall; do not treat the successful forced run as resolving that question.

## Cache-hit/miss TTFT

| Cache outcome | Requests | Mean TTFT (ms) | p50 (ms) | p95 (ms) | Min–max (ms) |
|---|---:|---:|---:|---:|---:|
| Hit (`cache_n > 0`) | 25 | 1,183.03 | 952.84 | 2,014.44 | 813.46–2,112.47 |
| Miss (`cache_n == 0`) | 95 | 3,920.95 | 2,495.18 | 10,245.20 | 715.00–13,536.45 |

## Artifacts and accounting

Raw artifacts are gitignored under `docs/results/2026-12-13/18-long-session-cache/`. The measurements above are recorded in `summary.json`, `requests.jsonl`, `run18_memguard.jsonl`, `run18_census.json`, `run18_smaps_rollup.jsonl`, `run18_plan.json`, `cache_log_lines.txt`, `run18_dry_run_initial.txt`, `run18_dry_run_force.txt`, and the server/driver logs. The distinction between `smaps.anon_bytes` and resident rollup `Anonymous` is intentional; do not substitute one for the other.
