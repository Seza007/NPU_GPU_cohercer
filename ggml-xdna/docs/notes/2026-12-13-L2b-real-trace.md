# Row 20: Qwen4 n-gram-mod on a real agent trace

## Verdict: **Throughput passes the 1.10× bar; default promotion still needs validation**

With `N=11` pinned, n-gram-mod reached **19.73 t/s** versus **16.30 t/s** for baseline, a **1.2104×** aggregate ratio. This clears both the 1.10× bar and row 12's 1.20× throughput threshold. Draft acceptance was **53.36%** (2,082 / 3,902 recorded proposals). The throughput result supports the qwen4 default change now in progress, but this single run is not enough to validate production behavior: prompt caching was disabled, four rows lack draft telemetry, and temperature-0 outputs diverged on 16/40 rows. Run the validation with normal cache settings before promoting the default.

## Setup and aggregate results

Both arms used Qwen4-35B at context 8,192, pinned `N=11`, 40 replay rows, `n_predict=128`, temperature 0, and `cache_prompt=false`. The baseline used no speculative decoder; the other arm used `ngram-mod` with n-match 24, n-min 48, and n-max 64. Both launch commands set `--cache-ram 0 --ctx-checkpoints 0` to pass the launch guard. This is **not** the production cache configuration. Each arm generated 5,120 tokens across the 40 rows.

| Metric | Baseline | n-gram-mod |
|---|---:|---:|
| Aggregate decode throughput | 16.30 t/s | 19.73 t/s |
| Recorded proposed / accepted drafts | 0 / 0 | 3,902 / 2,082 |
| Draft acceptance | — | 53.36% |
| Mean TTFT | 20.592 s | 20.979 s |
| Median TTFT | 20.684 s | 20.864 s |
| Replay wall time | 1,135.638 s | 1,096.965 s |

The row ratios were 32 helps, 8 hurts, and 0 ties. Their minimum was 0.7906×, p25 1.0178×, median 1.1826×, p75 1.467×, and maximum 2.565×. The four rows with no recorded draft telemetry are artifact indices **0, 8, 27, and 28** (zero-based). The aggregate marks the n-gram-mod arm incomplete because those rows lack `draft_n` and `draft_n_accepted`; the generated-token count is still 5,120. Thus, the 3,902 proposal total and acceptance rate describe recorded proposal telemetry, with those four rows missing.

Greedy output hashes matched baseline on 24/40 rows; 16/40 differed. This is a divergence signal, not a quality pass. No D-M1 quality evaluation was run.

## Memory and launch guard

| Telemetry | Baseline | n-gram-mod |
|---|---:|---:|
| Peak GTT | 9.547 GiB | 9.671 GiB |
| Minimum `MemAvailable` | 7.814 GiB | 9.347 GiB |
| Peak `smaps.anon_bytes` | 1.782 GiB | 1.843 GiB |
| Peak cgroup current | 6.052 GiB | 6.981 GiB |
| `memory.events:high` count | 39,230 | 28,011 |
| Memguard triggers / OOM kills | 0 / 0 | 0 / 0 |

Both GTT peaks stayed below the 10.88 GiB memguard limit. Memguard's minimum `MemAvailable` stop threshold was 1.50 GiB, well below both observed minima. The XDNA fault counters did not change during either arm. The launch guard used different scope memory limits for the arms (MemoryHigh 6,497,967,616 B baseline and 7,494,778,368 B n-gram-mod); the measured run is bounded by those emitted plans and does not establish memory behavior with production cache settings.

## Comparison with row 12 and limitations

The earlier 2026-12-12 row 12 used a four-request synthetic sample trace and proposed zero drafts, so it could not measure n-gram acceptance or cost. Its baseline control matched 4/4 outputs at pinned `N=12`. This real-trace run at `N=11` recorded drafts on 36 rows and gives a meaningful throughput signal, but its 24/40 hash matches also show that greedy equality cannot be assumed across the arms.

This is one run on one user's sessions. Prompt caching was disabled, the n-gram-mod arm is missing draft telemetry on four rows, and output divergence has not been evaluated with D-M1. The cohercer change to enable ngram-mod by default for qwen4 is in progress; validate it in a repeat run with normal cache settings and the required quality check before relying on this result for production behavior.

Raw, gitignored artifacts: `docs/results/2026-12-13/20-L2b-real-trace/`. Aggregate throughput, row distribution, TTFT, output-hash matches, memory peaks, guard limits, and telemetry status above were checked against the replay JSON, comparison summary, metadata, census, and memguard JSONL.
