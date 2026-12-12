# 27b Q6K max-M gate measurement (2026-12-13)

## Verdict

**Recommended 27b mode: the cohercer `27b` preset with XDNA enabled (arm B), using `GGML_XDNA_T1_MAX_M_Q6K=31`.** On this run it raised prefill from 30.73 to 48.70 t/s versus arm A, while generation was 3.40 versus 3.33 t/s. The gate was observed: arm B had 471 NPU T1 dispatches, 90 `cpu_fallbacks_other`, no Q6K shapes in the NPU stats, and zero hardware faults.

There is an open simplification question: arm C, which gates both Q6K and Q4K and uses HAX CPU for all such work, reached 48.07 pp / 3.40 tg with no NPU dispatches. It may be possible to use a no-NPU HAX-only mode at nearly equal speed; this three-rep run does not settle whether its small pp deficit is robust.

## Setup and measurements

The three arms used the same 27b model, 476-token prompt, `ctx=4096`, `ngl=36`, `ub=512`, one parallel slot, `n_predict=128`, and temperature 0. Each arm had one discarded warmup and three measured requests.

| Arm | Routing | pp reps (t/s) | pp mean (range) | tg reps (t/s) | tg mean | Min `MemAvailable` | Peak anon | NPU dispatches |
|---|---|---|---:|---|---:|---:|---:|---:|
| A | `--no-xdna`, Vulkan0 + CPU (`--no-host`) | 31.02, 30.51, 30.66 | 30.73 (0.51) | 3.31, 3.34, 3.35 | 3.33 | 2.580 GiB | 9.074 GiB | — |
| B | XDNA enabled; Q6K M>31 gated to HAX CPU; Q4K remains eligible for NPU | 48.44, 48.79, 48.86 | 48.70 (0.42) | 3.39, 3.40, 3.40 | 3.40 | 2.697 GiB | 4.404 GiB | 471 |
| C | XDNA enabled; Q6K and Q4K M>31 gated to HAX CPU | 48.14, 48.10, 47.96 | 48.07 (0.18) | 3.40, 3.40, 3.40 | 3.40 | 2.851 GiB | 4.404 GiB | 0 |

The `MemAvailable` floor for the guard was 1.5 GiB. These minima cleared it by only 1.08–1.35 GiB, so memory headroom was tight. All three arms had zero memguard triggers and zero OOM kills. Peak GTT was 8.883 GiB for A and 9.513 GiB for B/C.

| Arm | TTFT reps (ms) | Mean TTFT (ms) |
|---|---|---:|
| A | 15346.05, 15603.24, 15528.03 | 15492.44 |
| B | 9828.00, 9758.53, 9744.47 | 9777.00 |
| C | 9891.34, 9898.09, 9925.72 | 9905.05 |

## Interpretation (inference)

B gained 17.97 pp over A. C gained 17.34 pp over A while making zero NPU dispatches: about **96.5% of B's pp improvement over A** was also present in C. B and C differ by 0.63 pp, or 1.31% of C's mean, and their tg means are equal at the reported precision. This supports the inference that nearly all of the large A-to-B prefill gain comes from the XDNA plugin's in-process HAX CPU path and `XDNA_Host` placement, rather than NPU computation.

B's three pp values span 0.42 t/s (sample SD 0.22); C's span 0.18 t/s (sample SD 0.09). The ranges do not overlap: B's lowest rep (48.44) is 0.30 t/s above C's highest (48.14). The 0.63 t/s difference between means exceeds either observed within-arm range, but the arms were not interleaved and have only three reps each; this is not enough to establish that the 1.3% difference is a stable causal NPU benefit. A matched interleaved repeat would resolve that question.

Output SHA-256 was stable across all A reps (`fd16b53f…f8b4`) and all B reps (`1adecfcb…ab1d7`). C differed on each rep (`cf8d497b…6436`, `ec826390…82dec`, `a66f3a60…2ef53`). These hashes record output variation; they do not by themselves establish a quality difference.

## Artifact cross-check

Means and per-rep timings above were recomputed from each `arm*_client.json` `measured[].timings` entry. Memory minima and peak anon came from `memguard_summary` and `census_summary`. Arm B and C routing counts were checked against their XDNA stats JSONs: B has 471 dispatches, 138 no-bundle fallbacks, 90 other fallbacks, and zero faults; C has zero dispatches, 699 other fallbacks, and zero faults. B's seven `per_shape` entries are all Q4K; C's `per_shape` is empty. The copied `result.md` agrees with these fields and the calculated means; no material discrepancy was found.

Raw artifacts: `docs/results/2026-12-13/21-27b-q6k-gate/` in the benchmark worktree; the run summary is also copied to the main checkout at `docs/results/2026-12-13/21-27b-q6k-gate/result.md`.
