# X14 review: D2d

## Findings

### MINOR — agreement test depends on scheduler timing

**File:** `ggml-xdna/tests/test_api_v3_hardening.cpp:1023-1033`

The test intends the final execute lookup to happen after the gate negative expires but before the execute negative expires. It uses two fixed 1000 ms sleeps around work that itself takes time. If the process is descheduled for more than roughly 500 ms after the execute negative is recorded, that negative expires too; the new stale-negative path then finds the bundle, so the old bug would also pass. Conversely, sufficiently long delay before the initial execute can blur the intended ordering. This makes test 8 potentially miss the regression on a loaded CI host.

**Suggested fix:** control the negative timestamps with a test seam or inject a clock/TTL so the test can deterministically place the two entries on opposite sides of expiry. If that is impractical, widen the timing window substantially and assert the execute negative is still fresh immediately before the final execute (with enough margin for test overhead).

## Review checks

- The gate cache and execute index use the same `t1_index_key` helper with `(cache_dir, profile_dir, profile, fast_math, dtype, N, K)`. The execute rescan therefore targets the gate's key; length-prefixed fields prevent delimiter collisions.
- Lock order is consistent: graph batch execution holds `impl_->mu` while shape gating may take `t1_gate_mu`; the execute path also takes `t1_gate_mu` under `impl_->mu`. Gate callers do not take `impl_->mu`, and the filesystem scan runs after releasing `t1_gate_mu`. No reverse nesting or self-deadlock path was found.
- Concurrent gate scans preserve an already cached positive when a concurrent negative scan completes. With zero TTL, negatives are not cached. TTL parsing handles overflow via `ERANGE`, defaults invalid/negative values to 10 seconds, and caps values at one hour.
- Test 8 exercises the claimed stale-negative disagreement by placing a gate negative before an execute negative, installing a bundle, then checking gate acceptance and execute fallback-counter stability. Its intended scenario is sound, subject to the timing finding above. The delimiter collision test also constructs distinct config tuples that collided under the prior pipe-joined key.

## Verdict

**PASS-WITH-FIXES**

## Resolution (orchestrator, 2026-11-29)

MINOR fixed in `tests/test_api_v3_hardening.cpp` test 8: TTL 6000 ms, sleeps 3000 ms + 3500 ms. The gate negative is then always >= 6500 ms old (sleeps only overrun), so the gate side cannot miss. The execute negative is ~3500 ms old, 2500 ms inside TTL; a steady-clock check now fails the test ("timing window held") if that window is missed, so the old bug can no longer pass silently. Rebuilt `build` and `build-v3`, 0 warnings; `test_api_v3_hardening` 175/175 (build) and 207/207 (build-v3) PASS.
