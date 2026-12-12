# Recheck: dense Vulkan `--no-host` placement

**Commits reviewed:** `cf0c275`, `54cee1c`, `21762a9`  
**Verdict:** **Merge** — the P1 environment parsing issue is fixed at all three decision points, and the requested CLI test suite passes.

## Findings

### [P1 — fixed] False `LLAMA_ARG_NO_HOST` values no longer suppress the CLI flag

`_llama_env_truthy` now matches `common_arg_utils::is_truthy` in `~/llama.cpp-qwen4/common/arg.cpp`: only exact, case-sensitive `on`, `enabled`, `true`, or `1` values are truthy. The helper is used at all three `LLAMA_ARG_NO_HOST` decision points in `scripts/cohercer.py`: deciding whether `build_serve_command` must append `--no-host`, determining `no_host` in `_resolve_serve_cpu_moe`, and determining `user_no_host` for serve placement and preflight.

In upstream `arg.cpp`, `--no-host` is a void option and its environment handler runs only when `is_truthy(value)` succeeds. Environment options are processed before CLI arguments. Therefore a falsey env value such as `LLAMA_ARG_NO_HOST=0` leaves the setting off, while an explicit CLI `--no-host` still enables it. The cohercer now appends that CLI option for its dense no-XDNA default when the env value is falsey, so its estimate and llama-server placement agree.

Regression coverage checks `0`, `false`, `off`, `disabled`, `TRUE`, and a whitespace-prefixed value, confirms the flag is emitted exactly once, and checks that `--allow-vulkan-host` keeps the opt-out behavior even with a falsey env value. The existing truthy env and explicit passthrough cases remain covered.

## Review checks

- `rg -n 'LLAMA_ARG_NO_HOST' scripts/cohercer.py` shows the helper definition and the three uses described above; no remaining non-empty-string truth check remains.
- `python3 -m unittest tests.py.test_cohercer_cli`: **65 tests passed**.
- Dense Vulkan_Host accounting remains wired into both serve preflight and launch guard; the budget test confirms CPU-listed weights move into GTT for Vulkan_Host while total modeled physical demand remains unchanged.
- Dense no-XDNA defaults, XDNA-on routing, explicit Vulkan_Host opt-out, and no-duplicate passthrough flag behavior have dry-run coverage. No llama-server or model was started.

### [P2 — separate follow-up] Default toolchain pairing note remains outside this fix

The earlier review noted that the `27b` preset can discover the default `ggml-xdna/build/libggml-xdna.so` independently from the default llama-server, which may pair incompatible builds on this machine. These commits do not change toolchain selection. This does not affect the LLAMA_ARG_NO_HOST fix or its dry-run tests, but the pairing should be tracked and resolved separately before relying on that default runtime pairing.
