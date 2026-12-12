# Review: dense Vulkan `--no-host` placement

**Commit:** `cf0c275`  
**Verdict:** **Fix first** — one environment-override case can silently disable the automatic `--no-host` flag while the preflight assumes it is active.

## Findings

### [P1] Treat false `LLAMA_ARG_NO_HOST` values as false

`serve` currently treats every non-empty `LLAMA_ARG_NO_HOST` value as enabled when setting `user_no_host`, and `build_serve_command` treats every non-empty value as proof that llama-server will receive the setting. llama.cpp parses this option as a boolean and accepts false values such as `0`, `false`, and `off`.

For a dense no-XDNA preset with `LLAMA_ARG_NO_HOST=0`, `auto_no_host` becomes true, so the plan reports `no_host=true` and `vulkan_host=false`; however, `build_serve_command` suppresses the CLI flag because the environment variable is non-empty. llama-server then uses its default `Vulkan_Host` placement while the GTT preflight and launch guard budget the CPU-side weights as anonymous RAM. That can recreate the measured GTT overrun that this change is meant to prevent.

Parse this environment setting with llama.cpp's boolean semantics (or otherwise distinguish enabled from explicitly disabled) before deciding whether the CLI flag is redundant and before selecting the memory-placement estimate. Add a regression for `LLAMA_ARG_NO_HOST=0` alongside the existing `=1` case.

## Review checks

- `python3 -m unittest tests.py.test_cohercer_cli` in `ggml-xdna`: **64 tests passed**.
- For the D3 plan artifact, launch-guard estimates are `gtt_need_bytes=10,280,885,945` and `anon_need_bytes=7,776,314,983` (about 9.58 GiB + 7.24 GiB). Together they account for about 16.82 GiB of modeled physical-memory use, consistent with the measured MemAvailable drop from 18.959 GiB before launch to 2.136 GiB at minimum. The no-host CPU-side weights are included in anonymous need because `_dense_guard_needs` computes total modeled memory minus GTT need. This is a useful fit to the measured run; the guard estimates a required headroom, not an exact future MemAvailable trace.
- The `compute_ctx_budget` Vulkan_Host switch charges the full GGUF weight size to GTT; without it, the GPU-offloaded weights remain in GTT and the remaining weights land in the derived anonymous-RAM need. `uma_total_bytes` remains the combined footprint, so the live dense preflight still checks total physical demand.
- Normal XDNA-on routing keeps `dense_vulkan_host=false`, does not auto-append `--no-host`, and preserves the prior XDNA command/environment path. Presets marked MoE do not enter the auto-append branch; the MoE preflight logic is otherwise unchanged.
- Passthrough `--no-host` detection and dry-run JSON fields (`no_host`, `vulkan_host`, and guard needs) are covered by tests. The new tests do not cover false-valued `LLAMA_ARG_NO_HOST`.

## Separate toolchain note

The `27b` preset has no `llama_tree`, so `select_serve_toolchain` falls through to `discover_backend_so`'s default `ggml-xdna/build/libggml-xdna.so`; llama-server discovery independently prefers `~/llama.cpp/build/bin`. That explains the stale December 8 plugin paired with `~/llama.cpp` instead of `build-v3`. A fix should give `27b` an explicit compatible toolchain selection (or make the API-v3 default pairing explicit), selecting the matching llama.cpp tree and `ggml-xdna/build-v3` plugin together while retaining the documented environment overrides. Add a selector test for the resulting pair.
