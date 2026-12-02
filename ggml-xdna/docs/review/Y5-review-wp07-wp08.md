# Y5 review: WP-07 and WP-08

**Verdict: PASS-WITH-FIXES**

Reviewed the WP-07 budget/Amdahl model and WP-08 split-table generator, tests, and JSON fixtures against `docs/v2_parallel_cohercer_plan_r2.md` sections 3.1, 3.4, 4, and 5, plus the C++ loader and stats dtype tag implementation.

## Findings and fixes

- `fits()` previously accepted negative or non-finite resource values. These could produce meaningless budgets; it now rejects them with `ValueError`. Added regression coverage for a negative byte count, NaN/Inf inputs, and a negative margin.
- Split-table output dtype spellings match `SplitTable::load_tsv`: stats tags `q4k`, `q5k`, `q6k`, `bf16`, and `f16` map to `q4_K`, `q5_K`, `q6_K`, `bf16`, and `f16`, respectively. Output rates are positive decimal values; parsing rejects NaN/Inf and non-positive rates. Duplicate co-rate/table keys use last-wins semantics.
- `choose_ngl_replica()` calculates `est_speedup` against the fastest replica-free configuration that fits. This is the relevant baseline for the plan's 1.05 go/no-go threshold.

## Independent arithmetic

- 27B RAM ceiling: `22.75 - 15.65 - 1.65 - 3.5 - 1.0 = 0.95 GiB` for R.
- With Vulkan preallocation and activations: `0.95 - 0.20 - 0.07 = 0.68 GiB`.
- Inkling estimate: `11.9 + 6.85 + 3.5 + 1.0 = 23.25 GiB`, 0.50 GiB over the 22.75 GiB pool.
- README Amdahl point: `(36/3.36 + 29/2.37) / (36/3.36 + (29/2.37)*0.8) = 1.1194`, approximately 1.12.

## Verification

`python3 -m unittest discover -s ggml-xdna/tests/py` passed: 340 tests, 2 skipped.

No unfinished checks.
