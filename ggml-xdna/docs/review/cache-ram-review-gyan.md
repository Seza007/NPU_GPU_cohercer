# Review: prompt-cache and checkpoint RAM budget

**Commit:** `3fd82516a31679a7c87b7c27d6de59d9f8f58923`

**Verdict: Fix first.** The default one-slot presets and the cache cap are directionally sound, and the requested tests pass. The checkpoint budget undercounts when the server has multiple slots, so the preflight and launch guard can approve launches whose actual checkpoint allocation is substantially larger than reported.

## Findings

### P2 — Checkpoint budget ignores `--parallel`

`--ctx-checkpoints` is a maximum **per slot** in both inspected llama.cpp trees (`common/common.h`, `tools/server/server-context.cpp`). The new dense budget computes `count × one checkpoint` in `ctx_checkpoint_budget`; the MoE report does the same in `compute_moe_preflight`. Neither multiplies by the configured parallel slot count. Since `--parallel` is user configurable and defaults to 1, a recurrent/SWA model with `--parallel 4` can retain up to four times the checkpoint memory charged to the guard. This makes the safety estimate non-conservative for multi-slot launches.

**Fix:** multiply the per-slot checkpoint allowance by `parallel` in both dense and MoE budget paths, and report the per-slot count separately from the total count. Add a test showing the estimate scales with parallel slots.

### P2 — Source-tree probe can mistake a stale binary for a capable build

`detect_cache_ram_flag` walks up from the selected executable and returns the source declaration as proof of support whenever it finds `common/arg.cpp`. It does not check the selected binary’s `--help` output or embedded option string in that case. A checkout updated to support `--cache-ram` while retaining an older `build/bin/llama-server` will therefore make cohercer emit an unsupported option and fail at launch. The binary scan is only used when no source file is found.

**Fix:** validate the executable itself when source is found (for example, inspect `--help` or the binary string), or fall back to an executable-level check when source and binary disagree. Add a test for a supporting source tree paired with a binary that lacks the flag.

## Source checks

- In both `~/llama.cpp-qwen4` and `~/llama.cpp-inkling`, `--cache-ram` is measured in MiB. `0` disables the prompt cache; `-1` means no limit. `server_prompt_cache` applies the limit to the aggregate prompt-cache store, including saved state and checkpoint payloads in cached entries; this is not a per-entry allowance.
- Active slot checkpoints are held outside that store. Prompt-cache entries hold `shared_ptr`s to the same checkpoint objects, so a checkpoint referenced by both is not a second physical copy. The new independent checkpoint charge is therefore correct for slot-held checkpoint memory; the cache cap separately bounds cached prompt entries. Rejecting `-1` is a deliberate safe failure because it cannot be charged as a finite RAM allowance.
- `PARTIAL_ONLY` serialization writes recurrent state and PLE history, and SWA-window K/V where applicable; ordinary full-attention K/V and the qwen4exp full-attention indexer cache are skipped. Full-attention models without recurrent or SWA state do not create these checkpoints. Reducing the 27b preset to two checkpoints reduces the number of recurrent-state reuse anchors available for long prompts; I found no workload result here that quantifies the impact.
- The repository’s Qwen4-35B GGUF header fixture produces **63.09375 MiB** per checkpoint with `estimate_checkpoint` (30 recurrent layers and PLE history), matching the stated ~63.1 MiB. I found no Qwen3.8-27B GGUF header in the workspace, so I could not independently verify its stated 149.6 MiB estimate.
- The launch guard and preflight include cache and checkpoint bytes in both dense and MoE paths for the default single-slot case. Passthrough cache/checkpoint flags and env values suppress duplicate argv emission; preset cache values are emitted once. `--cache-ram -1` is rejected before launch rather than allowed through unbudgeted.

## Verification

Ran from `ggml-xdna/`:

```text
python3 -m unittest tests.py.test_prompt_cache_budget tests.py.test_slots tests.py.test_cohercer_cli tests.py.test_moe_preflight
Ran 244 tests in 4.733s
OK (skipped=2)
```
