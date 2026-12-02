# Y7 review: WP-03 and WP-06

## Verdict: PASS

Reviewed WP-03 (planner and split table) and WP-06 (v2 environment config and weak factory defaults) against sections 2, 3, and 5 of `docs/v2_parallel_cohercer_plan_r2.md` and the contracts in `src/v2/xdna-coexec.hpp`.

### Findings

No blocking defects found in the reviewed implementation. The planner is deterministic, accounts for all-NPU/node-level/M-split alternatives, applies the documented alignment and minimum co-row constraints, and keeps ineligible or unknown-rate nodes on the NPU path. Split table input validation rejects malformed dimensions/rates and unknown ggml dtype names; duplicate keys use the last value. Config parsing applies the documented defaults and clamps and emits a single invalid-mode warning per call. Weak factory defaults are confined to `xdna-v2-config.cpp`; both configurations link successfully with the existing CPU co-engine implementation.

### Verification

- `build-v2-api2`: build succeeded; CTest **14/14 passed**.
- `build-v2-api3`: build succeeded; CTest **14/14 passed**.
- Mutation check: temporarily inverted the M-split alignment assertion; `test_v2_plan` failed on that assertion (1/91), then the original source was restored and the test passed (91/91).
- No model loads or GPU/NPU runs performed.
- No implementation changes were needed. Other pre-existing modified files in the checkout were left untouched.

Unfinished checks: none.
