# Row 22: Qwen4 n-gram default validation with normal cache settings

## Verdict: **Throughput and launch-safety bars pass; quality/default acceptance remains pending D-M1**

Arm B (the qwen4-35b n-gram default) reached **19.768 t/s** versus **16.254 t/s** for Arm A, a **1.2162×** aggregate decode ratio. This clears the registered **1.10×** throughput bar and row 12's **1.20×** target. Both launch guards passed without `--force`; both runs completed with no memguard triggers or OOM kills. These results validate throughput and bounded execution with normal cache settings in this single run. They do not establish output quality: greedy hashes matched on 27/40 rows, and D-M1 was not run. Keep final default promotion conditional on D-M1.

## Setup and launch plans

Both arms used Qwen4-35B at context 8,192 with `N=11`, 40 trace rows, 128 predicted tokens per row, `top_k=1`, `cache_prompt=true`, and a 16-token warmup. Both used the normal `--cache-ram 512` and `--ctx-checkpoints 8` settings. Arm A passed `--no-ngram-spec`; Arm B used the qwen4-35b n-gram default (`ngram-mod`, n-match 24, n-min 48, n-max 64). Neither command used `--force`.

| Launch-plan metric | Arm A (`--no-ngram-spec`) | Arm B (default n-gram) |
|---|---:|---:|
| Dry-run / launch guard | Passed; `forced=false` | Passed; `forced=false` |
| Launch `MemoryHigh` | 7,498,284,544 B (6.983 GiB) | 7,249,157,632 B (6.751 GiB) |
| Launch `MemoryMax` | 8,572,026,368 B (7.983 GiB) | 8,322,899,456 B (7.751 GiB) |
| `MemorySwapMax` / OOM policy | 2,147,483,648 B / `kill` | 2,147,483,648 B / `kill` |
| `--cache-ram` / checkpoints | 512 MiB / 8 | 512 MiB / 8 |

The initial Arm B dry-run reported `ngram_spec.charged_bytes=83,680,768`; its at-launch dry-run and `B_default_meta.json` report **82,935,808 B**, a reduction of **744,960 B** (about **0.71 MiB**). The at-launch plan also has `gtt_need_bytes=10,938,470,912`, down from 11,052,920,832 B in the initial dry-run. This is consistent with the review fix dropping the per-checkpoint recurrent-depth term. Arm A launched before commit `97ef4e5`; it had n-gram disabled, so the correction did not affect its plan. Arm B's recorded launch plan reflects the corrected estimate, and the server argv is identical either way. However, commit `97ef4e5` is timestamped at 02:38:05, after Arm B's replay finished at 02:37:34; the metadata does not record a source revision. The artifacts therefore establish the corrected estimate in the launch plan, but not which source revision was running. Commit `97ef4e5` also rejects ngram+MTP passthrough. The cohercer change has since been merged as `6419227`.

The dry-run guard's own `MemoryHigh`/`MemoryMax` plan changed between initial and at-launch evaluation as live scope capacity changed; the table records the values actually used to launch each arm. Both used the same external memguard stop limits: `MemAvailable` 1,610,612,736 B (1.5 GiB) and GTT 11,682,311,045 B (10.88 GiB).

## Throughput, drafts, and latency

| Metric | Arm A | Arm B | B vs A |
|---|---:|---:|---:|
| Requests / generated tokens | 40 / 5,120 | 40 / 5,120 | — |
| Decode throughput | 16.254 t/s | 19.768 t/s | **1.2162×** (+21.62%) |
| Aggregate decode time | 312,530.137 ms | 256,983.459 ms | −55.547 s |
| Replay wall time | 1,153.97 s | 1,095.88 s | −58.10 s |
| Mean TTFT | 20,991.428 ms | 20,928.383 ms | −63.045 ms |
| Median TTFT | 20,893.020 ms | 20,876.071 ms | −16.949 ms |
| Draft proposals / accepted | 0 / 0 | 3,728 / 2,009 | 53.89% recorded acceptance |

Arm B improved throughput on **31/40 rows (77.5%)**, regressed on **9/40 (22.5%)**, and tied on none. Eight rows were at least 1.5× faster; seven were 1.2–1.5×; sixteen were 1.0–1.2×. Six rows regressed by more than 5%, and three by up to 5%. The per-row ratio ranged from 0.8530× to 4.5831× (median 1.1649×). No draft telemetry was recorded for zero-based rows **0, 8, 23, 24, 27, and 28**; the 53.89% acceptance rate is over recorded proposals, not all rows. Greedy output hashes matched on **27/40** rows; this is not a D-M1 result.

## Memory, guard events, and prompt-cache behavior

| Telemetry | Arm A | Arm B |
|---|---:|---:|
| Peak GTT | 10,391,851,008 B (9.678 GiB) | 10,459,328,512 B (9.741 GiB) |
| Minimum `MemAvailable` | 9,412,255,744 B (8.766 GiB) | 9,519,448,064 B (8.866 GiB) |
| Peak `smaps.anon_bytes` | 2,562,555,904 B (2.387 GiB) | 2,645,499,904 B (2.464 GiB) |
| Peak `smaps.rss_bytes` | 8,109,481,984 B (7.553 GiB) | 8,229,654,528 B (7.664 GiB) |
| Peak cgroup current | 7,499,284,480 B (6.984 GiB) | 7,249,608,704 B (6.752 GiB) |
| `memory.events:high` before replay | **11,922** | **0** |
| `memory.events:high` after replay | **34,669** | **9,097** |
| Census maximum `memory.events:high` | 34,669 | 9,103 |
| Memguard triggers / `oom_kill` | 0 / 0 | 0 / 0 |
| Server return code | 0 | 0 |
| Prompt-cache eviction lines | 38 | 38 |

Both arms had nonzero `memory.events:high` counts under their finite numeric limits. Arm A accumulated 11,922 before replay began, then reached 34,669; Arm B began replay at zero and reached 9,097 (census maximum 9,103). The difference is an observation from one run per arm and does not establish that n-gram speculation causally reduces throttling. Each server logged the same 38 prompt-cache evictions: one warmup entry and 37 trace entries. Peak GTT remained below the 10.88 GiB memguard ceiling and minimum available memory stayed above the 1.5 GiB stop threshold.

The readonly ADATA mount was unchanged before and after both arms. `amdxdna.*Failed` remained 172→172 in each arm. No NPU arm ran.

## Comparison with row 20 (prompt cache off)

Row 20 measured 1.2104× (19.73 vs 16.30 t/s) with `cache_prompt=false`, `--cache-ram 0`, and `--ctx-checkpoints 0`. This normal-cache run measured 1.2162×, a similar single-run throughput ratio, with `cache_prompt=true`, 512 MiB cache RAM, and eight checkpoints. Recorded draft acceptance was also similar: 53.89% here versus 53.36% in row 20, though row 20 had telemetry on only 36 rows. The current run had 27/40 greedy hash matches versus 24/40 in row 20; neither hash comparison is a quality gate. Memory peaks differ under the distinct cache and checkpoint settings, so these two runs do not isolate the cache configuration's causal effect. Row 20 also remains a single run without D-M1.

Raw, gitignored artifacts are in `docs/results/2026-12-13/22-ngram-default-validation/`. This note uses aggregate values and zero-based row indices only; it omits prompt and output contents.
