# Toolchain review: `1ba02ec`

**Verdict: Merge.** No code findings.

## Checks

- **[PASS] Preset routing:** With the main checkout as `repo_root`, `27b` and `9b-npu` with XDNA enabled resolve to `~/llama.cpp-inkling/build/bin/llama-server` and `ggml-xdna/build-v3/libggml-xdna.so`. `27b` with XDNA disabled and `9b` resolve to `~/llama.cpp/build/bin/llama-server` and `ggml-xdna/build/libggml-xdna.so`. `inkling` resolves to its existing Inkling/build-v3 pair; `qwen4-35b` resolves to its qwen4/build-v3 pair.
- **[PASS] Overrides and fallback:** The added unit coverage exercises both environment overrides, the no-XDNA path, and the missing-build-v3 fallback notice. The resolver keeps the requested environment paths and falls back to the default tree/plugin when the Inkling v3 pair is unavailable.
- **[PASS] Preflight/serve selection:** Both call `select_serve_toolchain` with `load_xdna`; preflight computes the effective XDNA setting from `--no-xdna` and the preset, while serve passes its effective tuning value.
- **[PASS] ABI pair:** `ldd` on the main checkout's build-v3 plugin resolves `libggml.so.1`, `libggml-base.so.1`, `libggml-cpu.so.1`, and `libggml-vulkan.so.1` from `~/llama.cpp-inkling/build/bin`. `ldd` on the Inkling server resolves the same `.so.1` family from that directory.
- **[PASS] 27b flags:** The emitted 27b dry-run flags are supported by Inkling `llama-server --help`, including `-fa on`, `--jinja`, `--webui`, and `--reasoning-format deepseek`. `--no-host` is also listed in help and is appended conditionally by cohercer.
- **[PASS] Unit tests:** `python3 -m unittest tests.py.test_cohercer_cli tests.py.test_moe_preflight` passed (182 tests, 2 skipped).

## Environment note

The requested dry run used the isolated worktree's script. `get_repo_root()` derives the root from that script path, and this worktree does not contain `ggml-xdna/build-v3/libggml-xdna.so`; the run therefore printed the expected fallback notice and selected the default tree/plugin. Re-running the resolver with the main checkout as `repo_root` produced the intended Inkling/build-v3 pair. This is a worktree artifact, not a defect in the reviewed change.
