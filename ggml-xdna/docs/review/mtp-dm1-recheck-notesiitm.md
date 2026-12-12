# Recheck: MTP D-M1 log-probability comparison

Reviewed commits: `865f1eb`, `70f11aa`, `427d7c5`

Verdict: **Fix first** before using the documented pass criterion as the D-M1 gate.

## Findings

### [P2] Update the stale margin-filter contract

The code fix correctly uses `top1_logprob - min(returned_logprobs)` as a lower bound on an omitted token's margin. An omitted token is counted in the `margin > 0.5` subset when that lower bound is strictly greater than `0.5`; otherwise it increments `outside_top_n_unclassified`, and `margin_filter_complete` becomes false. The bound direction is correct because an omitted token's log-probability cannot exceed the lowest returned log-probability.

The module docstring still says every outside-top-N token is excluded from the filtered subset. It also says to pass based on the filtered rate without requiring `margin_filter_complete`. When the filter is incomplete, the reported rate omits unknown tokens and cannot safely establish that criterion. Update the contract to describe lower-bound classification and require a complete margin filter before interpreting the rate as a pass.

## Edge cases and regression check

- A one-item returned list is handled: `min(top)` is defined, and its item supplies the bound.
- A generated token equal to top-1 is found in the returned mapping, so it uses the exact zero margin and is not counted as non-argmax.
- Tied returned probabilities use the same strict `> 0.5` threshold. An omitted token whose lower bound is exactly `0.5` remains unclassified, as required.
- The requested command `python3 -m unittest tests.py.test_mtp_dm1_compare` passed: 29 tests.

No implementation regression was found in this recheck.
