# WP-W1 Review (L1)

**Verdict: FAIL**

## Finding

- **[P2] Preset preferred filename does not match §4.7.** `ggml-xdna/scripts/cohercer.py:82` prefers `Qwen4-35B-A3B-IQ3_XXS.gguf`, while §4.7 explicitly specifies `Qwen4-35B-A3B-IQ2_M.gguf`. The glob is appropriately broad and tests demonstrate IQ3_XXS selection preference, but the preset contract itself differs. Change the preferred filename or document why the plan should change.

## Checks

- Preset values otherwise match §4.7: XDNA off, Inkling tree, 99 GPU layers, context 32768 and forced ceiling 131072, parallel 1, q8_0 KV, ubatch 512, batch 2048, flash attention on, MoE, mmap/lazy on/no repack/fit off, MTP and mmproj disabled, threads and affinity auto, and expected alias.
- Rule 6 implementation checks separate and `=` argv forms for forbidden load/lazy modes, plus the two required environment variables. The implementation also checks mmap/mlock/DIO and XDNA claim environment overrides. No bypass found in the inspected path.
- MoE no-fit refusal unless `--force` is present in the serve path; focused tests cover both presets.
- Dense guard refusal policy is conditional on MoE preset or `--guard-strict`; 27b/9b therefore warn on gate misses by default. Existing Inkling tuning tests were updated for the guard prefix and fit/env changes. Legacy functions are still present.
- Requested full suite: `python3 -W error::ResourceWarning -m unittest discover -s tests/py -t .` from `ggml-xdna/` passed: 478 tests, 2 skipped.
- Mutation check was attempted on a temporary copy, changing the lazy-mode `off` condition. The test harness rewrite pointed at the wrong module path (`/tmp/scripts/cohercer.py`) and errored during setup, so this does **not** establish mutation sensitivity. Mutation check remains unverified.
