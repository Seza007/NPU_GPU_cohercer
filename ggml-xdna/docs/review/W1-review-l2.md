# WP-W1 independent review (L2)

**Verdict: FAIL**

Reviewed the uncommitted WP-W1 changes against `docs/rust_qwen4_plan_r2.md` §4.7, §5 WP-W1, and §7. I inspected the launcher, placement/KV modules, dry-run tests, and header fixtures. No GGUF weights were loaded; the Qwen4 fixture tests consume JSON header/tensor metadata only. No build or source/test edits were made.

## Findings

1. **[P1] Calibration mode bypasses the mandatory MoE live-memory refusal.** `scripts/cohercer.py:3345-3346` chooses `calibration_limits` before evaluating `scope_limits`, so `--guard-calibrate` skips the §7.1 `scope_phys` floor and live gate. A user can therefore run an Inkling or Qwen4 preset with the calibration option even when its preflight/scope need does not fit; the resulting calibration scope is explicitly only bounded by UMA and is not a fit check. This is inconsistent with the stated WP-W1 refusal rule for MoE presets (`rust_qwen4_plan_r2.md:409`) and leaves a direct route to the prior OOM class. Keep calibration launches separately gated or refuse calibration for MoE presets unless the ordinary live gate also passes.

2. **[P2] Unreadable MoE metadata degrades to launch instead of refusal for presets.** `scripts/cohercer.py:3048-3050` catches a `GgufMetadataError`, prints that preflight was skipped, and returns `(args.n_cpu_moe, None)` at `3051-3052`. For an Inkling/Qwen4 preset, this leaves no placement estimate; execution proceeds into guard calculation, where `_moe_guard_needs` falls back to zero needs when there is no report (`scripts/cohercer.py:3174-3196`). The live gate can then pass with an effectively empty memory floor, and the model is launched. The preset safety contract should fail closed when its required preflight cannot be computed, except for an explicit `--force` override.

## Checks and limits

- `launch_guard.scope_limits` uses byte-valued arguments and subtracts GTT from both UMA and live `MemAvailable` (`scripts/launch_guard.py:146-201`); its floor and `MemoryHigh`/`MemoryMax` arithmetic match the documented §7.1 policy.
- The reviewed `compute_moe_preflight` calls `moe_place.place_tensors` and `hybrid_kv.estimate` with keyword arguments, totals byte fields, and selects the first fitting `n_cpu_moe` row (`scripts/cohercer.py:1717-1846`). No wrong positional argument order or GiB/byte conversion defect was evident in these paths.
- The `systemd-run` command builder keeps fallback behavior explicit and labels the unscoped fallback (`scripts/launch_guard.py:277-355`).
- Dry-run contract tests cover Inkling and Qwen4 plan construction, guard prefix, preset flags, and environment (`tests/py/test_inkling_tuning.py`, `tests/py/test_cohercer_cli.py`). I did not execute tests in this review.
