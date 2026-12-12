# Launch-guard refusals on qwen4-35b (runs 18, 19, 20)

## Verdict

The guard arithmetic is implemented as the §7.1 formula says; it is not an off-by-one accounting bug. The refusals were real *against the budget cohercer charged*, and that budget was too pessimistic in one place we control: the qwen4 preset charged **32 context checkpoints (1.97 GiB, worst case)**. Runs 18, 19 and 20 all hit that, and every runner then used `--force`, which silently dropped to `MemoryHigh=infinity` (a second bug, fixed below).

## Why ~18.5 GiB MemAvailable gives only ~7 GiB `scope_phys`

`scripts/launch_guard.py::scope_limits`:

```
scope_phys = min(uma_budget - gtt_need, MemAvailable - gtt_need - margin)
floor      = anon_need + hot_cpu_file + margin
refuse if scope_phys < floor
```

Run 18 (ctx 4096, N=11, `run18_plan.json` / `run18_dry_run_initial.txt`), live MemAvailable 18.18 GiB:

| term | GiB | source |
|---|---:|---|
| MemAvailable (live) | 18.18 | `/proc/meminfo` at launch |
| − `gtt_need` | 10.135 | weights on Vulkan0 + KV + 1 GiB compute margin (observed peak GTT 9.584) |
| − `margin` | 1.000 | `GUARD_MARGIN_BYTES` |
| = `scope_phys` | **7.041** | printed in the refusal |
| `anon_need` | 2.972 | cache-ram 0.50 + 32 ckpt x 63.1 MiB = 1.972 + `MOE_RAM_MARGIN` 0.50 |
| `hot_cpu_file` | 3.556 | N=11 CPU experts, mmap'd |
| `margin` (again) | 1.000 | floor term |
| = floor | **7.528** | printed in the refusal |

So: GTT pages are pinned system RAM and come off MemAvailable (10.1 GiB of the 18.2). What is left for the cgroup scope is 18.18 − 10.13 − 1.0 = 7.04 GiB. The floor then demands anon + hot + a *second* 1 GiB margin (and `anon_need` carries its own 0.5 GiB). Net requirement: `MemAvailable >= gtt + anon + hot + 2.5 GiB of margins`.

Reproduced with the checked-in code at 18.18 GiB (real GGUF header, `--dry-run`): ctx 4096 refused 0.483 GiB short, ctx 8192 0.535 GiB, ctx 32768 0.846 GiB. At ctx 8192 the default needed ~18.7 GiB MemAvailable; the machine (22.8 GiB total, desktop + agents resident) sat at 18.2-18.5. Run 19's MTP case is the same arithmetic one step worse (`uma 18.25 − gtt 10.615 = 7.635 < floor 7.972`, MemAvailable irrelevant).

### What the telemetry says about the charge

Run 18 observed peak anonymous memory far under the charge: resident `Anonymous` 0.692 GiB, virtual `smaps.anon` 2.360 GiB, against the 2.972 GiB `anon_need`. Minimum MemAvailable was 7.404 GiB, i.e. the run consumed ~10.8 GiB of the 18.18 (GTT 9.58 + anon + small), well inside the budget. Checkpoints are only created as prompts arrive, so charging all 32 at worst case is the shrinkable part.

### Why raising `--n-cpu-moe` does not help

Each extra N moves ~0.24 GiB of experts from `gtt_need` to `hot_cpu_file`; their sum is constant, and `scope_phys` rises by the same amount the floor does. The MoE preflight's `fits` test (`gtt + anon − MemAvailable`) ignores `hot_cpu_file` and both guard margins, so it can select an N that the guard then refuses. That mismatch is deliberate (the preflight is a placement estimate); the refusal text now says so.

## Changes

1. **qwen4 preset `ctx_checkpoints` 32 → 8** (0.49 GiB charged, saves 1.48 GiB). It differs from the upstream default, so cohercer always emits `--ctx-checkpoints 8` and the server keeps exactly what the guard charged. With the preset default (8 checkpoints, qwen4 n-gram speculation on, `--n-cpu-moe 11`, real header and tree) at 18.18 and 18.51 GiB, ctx 4096/8192/32768 all pass without `--force`: scope_phys 6.58-7.27 GiB against a floor of 6.13 GiB (anon 1.58 + hot 3.56 + margin 1.0), i.e. +0.44 to +1.13 GiB of slack (tightest: ctx 32768 at 18.18 GiB). Cost: fewer prefix-reuse points for hybrid-recurrent revisits (run 18 `c_revisit` only hit where a checkpoint existed). Not re-measured. On a machine with free RAM pass `--extra-arg=--ctx-checkpoints=32`.
2. **Refusal text names the components and the knob.** It prints MemAvailable, GTT need, scope_phys, and the floor split into `--cache-ram`, `N ctx-checkpoints x slots x each`, speculation, RAM margin, KV/other, hot CPU file and margin, then `shrink --extra-arg=--ctx-checkpoints=K (frees X) and/or --cache-ram M`, `or free X of MemAvailable`, and states that raising `--n-cpu-moe` does not help. The suggested checkpoint count is computed from the shortfall and is tested to launch.
3. **`--force` no longer yields `MemoryHigh=infinity`.** `launch_guard.forced_limits` returns numeric limits with the same meaning as a passing scope (non-GTT bytes only): `MemoryMax = max(scope_phys, floor)` where `scope_phys = min(uma - gtt, MemAvailable - gtt - margin)` (`uma - gtt` when MemAvailable is unreadable), `MemoryHigh = MemoryMax - margin`, both `+ gtt_need` when GTT is charged. When the gate passes it equals `scope_limits`; when it failed the scope is raised to the floor, so a forced run is bounded at ~7-8 GiB, not ~17 GiB. The plan JSON `guard` block gains `forced`, `forced_shortfall_bytes`, `memory_high_unbounded` (`forced` is also true for a non-strict dense launch that missed the gate without `--force`); stderr and `notices` carry a `warning: launch guard gate missed ... launching anyway with numeric limits MemoryHigh=... MemoryMax=...` line. `--guard-calibrate` remains the only route to `MemoryHigh=infinity`, and now prints a warning saying so.

   Before: forced plans in runs 18/19 carried `MemoryHigh=infinity MemoryMax=19595788288` whatever MemAvailable was, so the runs say nothing about a finite `MemoryHigh`.

## Caveat from run 20

Run 20 ran inside a numeric scope (`MemoryHigh` 6.50/7.49 GB, floor-sized) and recorded `cg_events_high` 39,230 and 28,011 with 0 OOM kills. A `MemoryHigh` at the floor does get hit (page cache for the CPU experts is reclaimed and re-read); that is the guard working as designed, but a scope sized exactly at the floor is not free. More headroom (free MemAvailable) lowers it.

## Tests

`tests/py/test_launch_guard.py::TestForcedLimits`; in `tests/py/test_cohercer_cli.py`: default checkpoints fit at 18.18/18.51 GiB, the 32-checkpoint refusal names components and its suggested count launches, `--force` stays numeric and warns (also with unreadable MemAvailable), `--guard-calibrate` stays unbounded but warns. `tests/py/test_slots.py` updated for the preset value.
