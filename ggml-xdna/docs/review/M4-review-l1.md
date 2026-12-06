# WP-M4 Review — L1

**Verdict: FAIL**

## Findings

- `scope_limits` implements the §7.1 `scope_phys` and floor calculations, reports refusal shortfall in bytes and GiB, and applies the `+ gtt_need` shift to both limits when `gtt_charged=True`. Calibration limits set `MemoryHigh=infinity` (via `None`), `MemoryMax=uma_budget`, and default `MemorySwapMax=2 GiB`.
- Launcher uses the requested `systemd-run --user --scope --quiet` wrapper and `exec "$@"`; arguments remain separate argv elements. The fallback carries an explicit reason. Import-time code is declarations only.
- **Edge case:** With a positive margin and zero anon/hot floor, `scope_phys < margin` can pass the floor check, then `memory_high_bytes` is clamped to 0 while `memory_max_bytes` is less than the margin. The checklist explicitly calls out this case; consider refusing such a scope or otherwise defining the behavior. Existing test covers equality (`scope_phys == margin`) only.

## Test results

- `python3 -W error::ResourceWarning -m unittest discover -s ggml-xdna/tests/py -t ggml-xdna -p 'test_launch_guard.py'` — **PASS**, 32 tests, 0.012 s.
- `(ulimit -v 256000 && python3 -m unittest discover -s ggml-xdna/tests/py -t ggml-xdna -p 'test_launch_guard.py')` — **PASS**, 32 tests, 0.012 s.

## Resolution (orchestrator)

- Verified that `scope_phys < margin` already fails `scope_phys < anon + hot + margin` for non-negative `anon`, `hot`, and added an explicit refusal when `memory_max <= 0` or `scope_phys <= margin` (for positive `margin`) so `launch_guard.scope_limits` never emits `MemoryHigh=0` or `MemoryMax=0`.
- Updated `test_launch_guard.py` (`test_scope_phys_below_or_equal_margin_refused`) to verify both `scope_phys < margin` and `scope_phys == margin` return `ScopeRefusal`.
