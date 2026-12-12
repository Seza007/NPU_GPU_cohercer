# Row 7: MTP interleaved baseline — 3 prompts (`ctx = 4096`, `N = 12`)

## Verdict: **KILL / REJECT (0.988× server baseline; does not reach ≥ 1.10×)**

- **MTP vs own server baseline (`no_mtp`):**
  - Overall mean across 3 prompts: `no_mtp = 13.98 t/s` vs `mtp = 13.81 t/s` (**0.988×**, **-1.2%**).
  - Per-prompt ratio: `p1_code` **0.978×** (52.0% accept), `p2_sys` **0.907×** (45.9% accept), `p3_math` **1.077×** (59.6% accept).
  - None of the 3 prompts or the overall mean reached the **≥ 1.10×** threshold; reject the claimed 1.17× and do not proceed to MTP sweep.
- **Server-vs-bench note:** In this run, `llama-bench -r 1` (`7.65 t/s`) had no warmup and ran cold from USB SSD (`[8.99, 6.94, 7.02]`), whereas warm `llama-bench` at `N=12` in Row 4 (`E-slope` reps 2–5) was `16.01 t/s`. On `llama-server` (warm after discarded 1st request), `no_mtp` at `N=12, ctx=4096` was `13.98 t/s` (server-vs-warm-bench gap `-12.7%` at `N=12, ctx=4096`; note `K-G1` at `N=11, ctx=32768` showed `-1.16%`).
- **Preflight note:** With `--spec-type draft-mtp`, `cohercer.py` preflight added `blk.40` + `10.0 MiB` KV to `Vulkan0`, rejecting `N=10` (short `0.25 GiB` of `10.60 GiB` free GTT) without `--force` and selecting **`N=12`** (`10.36 GiB` GTT need). Both server arms and `llama-bench` were matched at `N=12`.
- **Memory & GTT:** `no_mtp` peak GTT `9.39 GiB`, min `MemAvailable` `10.03 GiB`; `mtp` peak GTT `10.13 GiB` (≤ 10.88 GiB), min `MemAvailable` `9.32 GiB`, `oom_kill = 0`.

## Environment & Commands

- **Storage:** USB ADATA SC610 SSD (`/dev/sda2`, `ntfs3`, `ro`).
- **Scope limits (`ctx=4096, N=12`):** `MemoryHigh=7897230848`, `MemoryMax=8970972672` (`no_mtp`); `MemoryHigh=7392909824`, `MemoryMax=8466651648` (`mtp`), `MemorySwapMax=2147483648`, `OOMPolicy=kill`.
- **Interleaving:** 3 rounds of (`llama-bench -ncmoe 12 -n 128 -p 0 -r 1`, `llama-server` `no_mtp`, `llama-server` `--spec-type draft-mtp`), discarding 1st warmup request on each server launch. Both server arms used `-dev Vulkan0 -ngl 99 -c 4096 -fa on -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -np 1 -t 8 -C 0xff --cpu-strict 1 --n-cpu-moe 12`; sampling: `temperature=0.0, top_k=1, seed=42, n_predict=128`.

## Recorded Metrics

| Arm / Prompt | Rep 1 (t/s) | Rep 2 (t/s) | Rep 3 (t/s) | Mean (t/s) | vs `no_mtp` | Draft accept rate (mean len) |
|---|---:|---:|---:|---:|---:|---:|
| `llama-bench` (`N=12, -r 1` cold) | 8.99 | 6.94 | 7.02 | 7.65 | — | — |
| `no_mtp` / `p1_code` | 13.87 | 13.68 | 13.83 | 13.79 | — | — |
| `no_mtp` / `p2_sys` | 13.70 | 14.09 | 14.27 | 14.02 | — | — |
| `no_mtp` / `p3_math` | 14.00 | 14.18 | 14.22 | 14.14 | — | — |
| `no_mtp` **overall** | — | — | — | **13.98** | — | — |
| `mtp` / `p1_code` | 13.20 | 13.64 | 13.61 | 13.48 | 0.978× (-2.2%) | 52.0% (77/148, 2.54) |
| `mtp` / `p2_sys` | 12.61 | 12.83 | 12.72 | 12.72 | 0.907× (-9.3%) | 45.9% (73/159, 2.38) |
| `mtp` / `p3_math` | 15.24 | 15.27 | 15.19 | 15.23 | 1.077× (+7.7%) | 59.6% (81/136, 2.76) |
| `mtp` **overall** | — | — | — | **13.81** | **0.988× (-1.2%)** | — |

## Raw-artifact audit

Audit: measured MTP ratio 0.988x at N=12, ctx=4096. N=10 was rejected by strict preflight because draft-MTP adds blk.40 and 10 MiB KV; N=12 is a safe matched setting for both server arms. Reject remains sound: target is >=1.10x and no prompt reached it. A llama-bench run was recorded at N=12, but it was cold and unmatched in thermal/cache state (7.65 t/s; reps 8.99,6.94,7.02); it is not a valid warm matched baseline. Warm E-slope bench at N=12, ctx 32k is not matched to ctx 4096. Server-vs-bench comparison therefore remains unresolved.

Cross-check (notesiitm, 2026-12-12): Corrected scope limits to the saved run plans; headline figures and verdict agree with available raw artifacts and queue thresholds.
