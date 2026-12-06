# V3-P1/P2 Independent Review (L2)

## Verdict: PASS

No blocking correctness or test-quality findings in the reviewed Python changes and READMEs.

## Review notes

- The changed MoE selection assertions are supported by formula checks and fit-boundary assertions, not only fixed outputs. For example, `test_moe_preflight.py` checks the explicit 1 GiB margin and that the chosen Qwen4 row fits while the immediately smaller N does not (`ggml-xdna/tests/py/test_moe_preflight.py:925-945,966-978`). The synthetic selection test also checks its computed GTT need against the reported margin (`:305-315,326-336`).
- `dense_offload_warning` reads `<architecture>.block_count`, uses `block_count + 1` as the all-layer `ngl`, and delegates the fit calculation to `compute_ctx_budget`, which accounts for recurrent state and full-attention layers (`ggml-xdna/scripts/cohercer.py:3236-3274,1287-1330`). The dry-run fixture exercises a hybrid architecture with `full_attention_interval=4` (`ggml-xdna/tests/py/test_cohercer_cli.py:925-970`). I found no block-count error for hybrid/SSM metadata.
- The 1 GiB compute margin is consumed by MoE preflight only; dense context budgeting uses its independent overhead and GPU guard (`ggml-xdna/scripts/cohercer.py:237-242,1855,1265-1330`). This does not silently change the 27b or 9b dense estimates. The 27b preset remains at `ngl=36`, ctx 16384, and XDNA's previous default behavior (`:43-52,704-708`); the full Python suite passes.
- Repository search found no `9b` preset consumer in `bench/inkling/harness/` or its `matrix.json`. The existing `9b` CLI name remains valid, but its behavior intentionally changes from hybrid (`ngl=16`, XDNA enabled) to plain Vulkan (`ngl=99`); the old behavior is now `9b-npu` (`cohercer.py:54-79`, `README.md:25-26`, `ggml-xdna/README.md:13-14`). This is a documented behavior change, so existing user scripts that expect NPU dispatches from `--preset 9b` must switch to `--preset 9b-npu`. In-repository profile-based evaluation scripts remain profile-based and are unaffected.
- The README performance figures for 9b match the stated Qwen3.5 benchmark figures in the V3 plan and research notes. The Qwen4 README describes the qwen4-tree routing and fallback added here; the routing test covers both tree selection and fallback (`test_cohercer_cli.py:1016-1053`).

## Validation

- `python3 -m unittest discover -s ggml-xdna/tests/py -p 'test_*.py' -v` — **492 passed, 2 skipped**.
- No model was loaded. No C++ source was reviewed.
