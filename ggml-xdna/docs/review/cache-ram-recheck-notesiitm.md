# Cache RAM recheck

**Verdict: MERGE**

Rechecked commits `3fd8251`, `ee6db6c`, and `ca55698` in the `t3/budget-llama-prompt-cache` worktree.

## Findings

- **P2 — Fixed: context checkpoint budget scales with slots.** `compute_moe_preflight` multiplies per-slot checkpoint bytes by `parallel`. Its serve preflight caller passes the effective parallel count, including a `-np`/`--parallel` passthrough override; the preflight command passes `args.parallel`. Pair search also forwards the placement settings, including parallel. Dense serve resolves the effective slot count before `ctx_checkpoint_budget` and charges the resulting bytes in the dense guard path.
- **P2 — Fixed: cache RAM capability checks the selected build.** When a nearby source tree advertises `--cache-ram`, detection additionally scans the selected server executable for the flag, avoiding trust in a newer source tree paired with a stale binary. All requested binaries detected support: `~/llama.cpp-qwen4/build/bin/llama-server`, `~/llama.cpp-inkling/build/bin/llama-server`, and `~/llama.cpp/build/bin/llama-server`.
- **P3 — No code regression found in the requested checks.** The requested unittest command ran 246 tests successfully (2 skipped).

## Dry-run checks

Both dry runs reported the expected host cache and checkpoint budgets. `qwen4-35b` reported cache **1024 MiB** and **32 checkpoints/slot × 1 slot × 63.1 MiB = 1.97 GiB**, for 2.97 GiB total host cache/checkpoint RAM. Its command uses `MemoryHigh=infinity` (not numeric). The command exited 1 because the live launch guard found scope physical memory 0.306 GiB below its required floor; no server was started.

The `27b --no-xdna` dry run reported cache **0 MiB** and **2 checkpoints/slot × 1 slot × 149.6 MiB = 0.29 GiB**. Its command also uses `MemoryHigh=infinity` (not numeric). It exited 0 and reported a non-strict launch-guard warning of 0.229 GiB below the gate.

No remaining P2 finding was identified. Merge is appropriate.
