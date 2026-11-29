# Inkling C2 test-matrix harness

Runnable harness for the **Definitive Test Matrix** in
[`ggml-xdna/docs/review/C2-redteam-rebuttal.md`](../../../ggml-xdna/docs/review/C2-redteam-rebuttal.md#4-definitive-test-matrix),
scoped by [`ggml-xdna/docs/inkling2_npu_plan_v2.md`](../../../ggml-xdna/docs/inkling2_npu_plan_v2.md).
Review that drove this version: [`X10-review.md`](X10-review.md).

Each row is one named check in [`matrix.json`](matrix.json) with its commands,
pass criteria and whether it loads the 16 GB model. Python is standard library
only. Temporary work goes to `/tmp/inkling-matrix-*`; nothing else is written.

## Files

| File | Purpose |
|---|---|
| `run_matrix.sh` | Entry point; execs `matrix_runner.py` |
| `matrix.json` | Matrix rows, commands, pass gates, deferred markers |
| `matrix_runner.py` | Selection, dry-run, locks, guard wrapping, execution, summary |
| `harness_guarded_run.sh` | Memory guard: checks MemAvailable, then execs the command |
| `harness_common.py` | Memory helpers, model lock, subprocess and diff helpers |
| `check_greedy_match.py` | Transcript comparison of two `llama-cli` runs (text match, not token-ID match) |
| `mem_collect.py` | W0 collector: 3+ repeats per config, peak GTT/RSS/VmLck, idle baseline, vmstat gates, median t/s |
| `check_perplexity.py` | `quality` (KLD / dPPL / top-1, plan G-K3) and `ppl` gates |
| `check_placement.py` | Checks scheduler placement of every expected expert `MUL_MAT_ID` kind of every GGUF layer from a `GGML_SCHED_DEBUG=2` log; requires the completion marker |
| `check_preflight.py` | Validates `cohercer preflight --json` output |
| `check_reports.py` | W8 stock/e2e/soak report gate (fails closed) |
| `tests/test_*.py` | Self-tests for every helper and for matrix.json integrity |
| `fixtures/ppl_2k.txt` | ~2K-token deterministic PPL fixture |

## Usage

```bash
cd bench/inkling/harness

./run_matrix.sh --list                      # every row, with status
./run_matrix.sh --dry-run                   # print commands, run nothing
./run_matrix.sh --only W3                   # one item or id prefix
./run_matrix.sh --skip-model                # every row that does not load the model
./run_matrix.sh --only V1-placement --verbose
./run_matrix.sh --json-out /tmp/inkling-matrix.json

python3 -m unittest discover -s tests       # helper self-tests
```

## Statuses

* `PASS` - every command's exit code was accepted and every pass pattern held.
* `FAIL` - a command exit code was not accepted, a required pattern was missing,
  a forbidden pattern matched, or a compare gate failed. Failing commands carry
  an `output_tail` in the `--json-out` file.
* `SKIP` - a precondition was not met: model file missing, `--skip-model`, a
  required binary missing (for example `llama-perplexity`), or a memory guard
  refusal (exit 77). A skip is not a pass.
* `DEFERRED` - the row is marked `"status": "deferred"` with a `reason` in
  `matrix.json`. It is never run and never counts as a failure.

Exit code: `0` when there are no failures (skips allowed), `1` on any failure,
`1` on any skip with `--strict-skips`, `2` on usage errors.

## Memory and lock rules

Model rows (`"requires_model": true`) run every process as:

```
flock -w 7200 /tmp/inkling-model.lock  harness_guarded_run.sh 17 -- <cmd>
```

`MemAvailable` is read by the guard script **after** the lock is held, right
before the process starts. A reading taken before a lock wait can be stale, so
it is never used. Compare helpers repeat the check before each model run.
Helpers run directly also take the lock and check memory after taking it.

**The guard is cooperative.** It samples `MemAvailable` once and reserves
nothing. The model lock only serialises harness processes, so a desktop app or
another program can allocate memory between the check and the model's first
allocation. Pressure during a run is measured by `mem_collect.py` (W0) instead.
Hard assurance would require a reservation or a recheck in the model launcher.

Commands with `"min_mem_available_gib"` get the same guard without a lock
(`test_hax_routing` uses 3.5 GiB; below that it is a SKIP).

## Compare gates

* **`V1-transcript-match`**: greedy 64-token decode on a fixed prompt, stock
  `~/llama.cpp-inkling` vs patched `~/llama.cpp-vkscale`, `require_exact`.
  This is a **transcript match** (exact detokenised text). llama-cli prints
  detokenised text only, so token-ID equality is **not** measured and is not
  claimed. Empty output fails.
* **`V1-real-quality`**: `llama-perplexity` on `fixtures/ppl_2k.txt`. Gates:
  mean KLD <= 0.003, PPL(Q)/PPL(base)-1 <= +0.3 %, top-1 ("Same top p") >= 98.5 %.
  Output is parsed strictly (one match, finite, in range). Missing binary = SKIP.
* **`V1-placement`**: runs the patched `llama-cli` with `GGML_SCHED_DEBUG=2
  --verbose`, appends `HARNESS_RUN_COMPLETE rc=<n>` after the process exits, then
  `check_placement.py --gguf <model>` derives the expected (layer, expert kind)
  inventory from the GGUF tensor names `blk.<L>.ffn_{gate_up,gate,up,down}_exps.weight`.
  Every expected kind of every layer must have a `MUL_MAT_ID` node on `Vulkan0`.
  A missing layer or kind, a missing marker, or `rc != 0` fails (partial log).
  It does not check scale values or numerical output; V0 and V1-transcript-match do.
  The stock build fails this check: its blk.0-19 expert nodes are on CPU
  (`logs/diag_sched2_ngl99.log`).
* **`cohercer-preflight`**: `./cohercer preflight --model <gguf> --json` (header
  only, no model load). Exit 0 or 2 is accepted; the JSON must parse, carry
  `cohercer/moe-preflight/v2`, have the required keys, and the exit code must
  match `fits`.

## W0 memory and throughput gates

`W0-baseline-mem` runs four configurations (Vulkan off, CPU only, no XDNA
library, `-ot` CPU offload). Each is run with `mem_collect.py --repeats 3`,
which starts three separate `llama-bench` processes. Each repeat records:

* an **idle baseline** just before the run: MemAvailable, Mlocked, amdgpu GTT bytes,
  `/proc/vmstat` counters;
* **peaks during the run**: GTT bytes (sampled every 50 ms), minimum MemAvailable,
  VmLck and VmRSS of the child (sampled); `ru_maxrss` from `wait4` (kernel peak RSS);
* `/proc/vmstat` deltas for `pswpin`, `pswpout`, `pgmajfault`, `oom_kill`.

The decision value is the **median** of the three repeats for each test. Gates
per repeat: exit 0, every expected test present, min MemAvailable >= 1 GiB,
peak GTT <= 10.5 GiB, and zero deltas for `pswpin`, `pswpout`, `oom_kill`.
`pgmajfault` is recorded but not gated, because the model is mmap-loaded and
major faults are expected during load.

Fail-closed: `mem_collect.py` refuses fewer than 3 repeats. A missing GTT counter
(`GTT_USED unavailable`), an ambiguous GTT glob, an unreadable `oom_kill`, or any
sampler error fails the row. The row also fails on the text `GTT_USED unavailable`.
Per-tensor placement is not measured by W0; it is covered by `V1-placement`.

## Deferred rows

| id | Why |
|---|---|
| `W1-q80-t1` | Plan v2 section 4 cuts Q8_0 NPU T1 kernel work from current scope. |
| `W2-nvfp4-t1` | NPU T1 NVFP4 kernel/dispatch is not a current acceptance row. Vulkan `.scale` correctness is V0/V1. |
| `W7-live-run` | NPU `accel` arms are gated by plan v2 P4. |
| `W8-speed-gate` | Hybrid NPU+Vulkan speed gate is gated by P4. The non-NPU stock baseline is not represented as its own row yet. |

## Adding a check

Add an object to `checks` in `matrix.json`. Commands accept `argv` or `shell`,
plus `label`, `cwd`, `env`, `unset_env`, `timeout_sec`, `accept_rc`,
`min_mem_available_gib` and `allow_fail`. Pass criteria accept `exit_zero`,
`all`, `none` and `at_least`. Never add `|| true` to a command: a grep that
finds nothing must fail the row.

Placeholders: `{REPO}`, `{HARNESS}`, `{XDNA}`, `{XDNA_BUILD}`, `{XDNA_BUILD_V3}`,
`{MODEL}`, `{INKLING_BIN}`, `{VKSCALE_BIN}`, `{STOCK_BIN}`, `{LLAMA_PPL}`,
`{VKSCALE_PPL}`, `{PY}`, `{WORK}`.
