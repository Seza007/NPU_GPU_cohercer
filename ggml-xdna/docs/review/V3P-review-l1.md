# V3-P review (L1)

**Verdict: FAIL**

## Finding

- **[P2] Qwen4 fallback notice is omitted from JSON preflight output** — `ggml-xdna/scripts/cohercer.py:3152-3153,3192-3193`. `cmd_preflight` collects `toolchain_notices` from `select_serve_toolchain`, but the `--json` branch prints only `report`. When `~/llama.cpp-qwen4/build/bin/llama-server` is missing and the Qwen4 preset falls back to `~/llama.cpp-inkling`, `preflight --preset qwen4-35b --json` silently probes the fallback tree, contrary to the requested fallback-with-notice behavior. Include the notices in the JSON report (or otherwise expose the selected tree and fallback) and cover that CLI path in a test.

## Reviewed safety points

- `9b` resolves to `ngl=99`, `xdna=false`; the serve command creates no XDNA environment and removes inherited XDNA keys from the child. `9b-npu` retains `ngl=16`, `xdna=true`.
- Inkling uses `mmap`, lazy mode on, no repack, and fit off. Its preflight refuses no-fit launches; the launch guard computes `min(UMA−GTT, MemAvailable−GTT−margin)` and refuses when that cannot cover anonymous memory, hot file-backed weights, and margin, matching §7.1. `--force` remains the explicit bypass.
- The Qwen4 preset routes to `~/llama.cpp-qwen4`, falls back to Inkling with a notice on the serve path, and adds `--no-op-offload`. That flag is present in both local API v3 trees (`llama.cpp-qwen4/common/arg.cpp:2956-2959` and `llama.cpp-inkling/common/arg.cpp:2944-2947`).
- The Qwen4 measured GTT overshoot justifies the 1 GiB MoE compute margin; the new `MIN_N_*` and stream-cache environment keys are included in the inherited-key filtering.

## Verification

- Ran `cd ggml-xdna && python3 -W error::ResourceWarning -m unittest discover -s tests/py -t .`: **492 tests passed, 2 skipped**. The skips are Inkling model-file-dependent checks because the model file is not local.
- `git diff --check`: clean.
- No model was loaded; the review only inspected code, tests, documentation, and the two llama.cpp argument parsers.
