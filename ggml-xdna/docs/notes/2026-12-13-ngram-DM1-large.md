# Row 24: Large Qwen4 ngram-mod D-M1 and trace quality

Raw results are gitignored under `docs/results/2026-12-13/24-ngram-DM1-large/`. This note records only aggregate values and synthetic row indices; it contains no private trace prompt or output text.

## Setup and completion

Three arms used the Qwen4-35B model at context 8192 with pinned `--n-cpu-moe 11`, prompt cache 512 MiB, and eight context checkpoints: B enabled `ngram-mod` (`n-match 24`, `n-min 48`, `n-max 64`); A and A2 were independent baseline runs with ngram disabled. Each arm generated 8 D-M1 prompts × 256 tokens and 40 private trace rows × 128 tokens (7,168 tokens per arm). Generated tokens were teacher-forced on fresh baseline verifier instances in two phases (`A_verify`, then `A_verify_resume`) with `compare_logprobs.py argmax-check --n-probs 20`; all six checks have complete margin filtering and zero outside-top-20 tokens.

The initial verification stopped when the user paused the run and the SSD was unmounted. A2 trace verification resumed after the SSD was remounted read-only. The resumed verifier used commit `7f78936` with ngram off and an identical baseline `llama_argv` to the first verifier. It checked all 40 × 128 trace tokens and exited cleanly. No NPU arms ran.

## Teacher-forced quality

Clear means a non-argmax token with `margin > 0.5`. The contract requires B's clear-error rate to be no worse than baseline A, with `margin_filter_complete = true`.

| Set | Arm | Tokens checked | Non-argmax | Clear | Clear rate | Filter complete |
|---|---|---:|---:|---:|---:|---|
| D-M1 (8 × 256) | B ngram | 2,048 | 12 | 2 | 0.0977% | yes |
| D-M1 (8 × 256) | A baseline | 2,048 | 9 | 1 | 0.0488% | yes |
| D-M1 (8 × 256) | A2 baseline repeat | 2,048 | 8 | 1 | 0.0488% | yes |
| Trace (40 × 128) | B ngram | 5,120 | 17 | 4 | 0.0781% | yes |
| Trace (40 × 128) | A baseline | 5,120 | 2 | 0 | 0.0000% | yes |
| Trace (40 × 128) | A2 baseline repeat | 5,120 | 0 | 0 | 0.0000% | yes |
| Combined | B ngram | 7,168 | 29 | 6 | 0.0837% | yes |
| Combined | A baseline | 7,168 | 11 | 1 | 0.0140% | yes |
| Combined | A2 baseline repeat | 7,168 | 8 | 1 | 0.0140% | yes |

**Strict contract: FAIL.** B exceeds A on D-M1, trace, and combined. B also lies above the A-to-A2 clear-rate range on both component sets and combined. For the combined clear counts, the illustrative token-level exact binomial calculation (6 vs 1) gives `p = 0.0625` one-sided (0.125 two-sided) under an independence assumption. Clear errors cluster by row, and the checker has an observed order/cache effect on identical token sequences, so this p-value is not a calibrated significance test; see the [quality analysis](2026-12-13-ngram-quality-analysis.md). The full 29 vs 11 non-argmax difference is directionally consistent but token events cluster by diverging row and are not independent.

## KL capture and speculative decoding

| Set | Positions | Pair | Top-1 disagreement | Mean KL | P95 KL | `within_noise_floor` |
|---|---:|---|---:|---:|---:|---|
| D-M1 | 2,048 | A vs A2 floor | 7/2,048 (0.3418%) | 0.002601 | 0.005570 | floor |
| D-M1 | 2,048 | A vs B | 7/2,048 (0.3418%) | 0.002601 | 0.005570 | true |
| Trace | 1,280 | A vs A2 floor | 0/1,280 | 0 | 0 | floor |
| Trace | 1,280 | A vs B | 0/1,280 | 0 | 0 | true |

The capture contract says `n_predict=1` teacher-forcing never runs the drafter. Here A-vs-B KL equals A-vs-A2 exactly on both sets, so `within_noise_floor = true` measures forward-pass distribution drift and is uninformative about speculative decoding correctness.

## Throughput and acceptance

Decode throughput uses `(predicted_n - 1) / predicted_ms`, aggregated over requests. These are single-run measurements.

The D-M1 generation JSONL files are retained and provide the timing and acceptance values above. Private trace generation/timing files were deleted; the trace throughput and acceptance values are reported from `result.md` and cannot be independently recomputed from the retained raw artifacts.

| Set | B tg | A tg | A2 tg | B/A | B accepted / proposed | Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| D-M1 (8 prompts) | 16.533 t/s | 16.535 t/s | 16.056 t/s | 0.9999× | 195 / 431 | 45.24% |
| Trace (40 rows) | 19.336 t/s | 16.187 t/s | 15.882 t/s | 1.1945× | 2,009 / 3,728 | 53.89% |

The D-M1 aggregate is effectively even; the trace aggregate favors B, though row-level results vary. Throughput does not override the failed quality gate.

## Guard and resource telemetry

| Metric | A baseline | B ngram | A2 baseline | A verify resume |
|---|---:|---:|---:|---:|
| Server exit / memguard triggers | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Peak GTT | 9.679 GiB | 9.742 GiB | 9.680 GiB | 9.772 GiB |
| Minimum MemAvailable | 8.737 GiB | 8.658 GiB | 8.855 GiB | 8.191 GiB |
| Peak cgroup current | 6.789 GiB | 7.064 GiB | 7.063 GiB | 6.262 GiB |
| Peak smaps anon | 2.696 GiB | 2.773 GiB | 2.925 GiB | 2.259 GiB |
| `memory.events:high` before stop | 0 | 48,518 | 12,049 | 29,337 (start 8,919; +20,418) |
| `memory.events:oom` / `oom_kill` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| XDNA faults | 172 → 172 | 172 → 172 | 172 → 172 | 172 → 172 |

All launch plans had `guard.forced = false`; the SSD mount stayed read-only across each completed phase. A was clean; B and A2 accumulated `memory.events:high`, as did the resumed verification. One run per arm does not establish a cause. The first verifier was interrupted by SIGTERM during trace-A2; the resumed phase completed successfully. No OOM, memguard trigger, or XDNA fault increase was recorded.

## Decision and follow-ups

The evidence is directionally against ngram-mod but weak: the illustrative token-level 6 vs 1 clear-error calculation gives one-sided `p = 0.0625` under an independence assumption, which is not justified given row clustering and verifier order/cache sensitivity. It neither establishes a defect nor satisfies the strict contract. The default stays **OFF** (already reverted at `7f78936`); ngram-mod remains opt-in with `--ngram-spec`.

Follow-ups from the [quality analysis](2026-12-13-ngram-quality-analysis.md): recover uncapped positions for the two B trace clear errors; fix verifier order/cache effects with interleaved passes or cleared/restarted cache; collect per-step acceptance under `LLAMA_TRACE=1` to test the partial-accept replay hypothesis; and add a drafting-free spec-mode arm to separate spec-mode numerics from accepted-draft effects.
