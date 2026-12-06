# WP-M2 re-review: staging BO accounting (gated)

**Verdict: PASS**

Reviewed against `docs/rust_qwen4_plan_r2.md` §5 WP-M2 (lines 312–323) and Decision D7(a). The audit was limited to the requested `git diff -- ggml-xdna/src/xdna-exec.cpp` and `tests/v2/test_staging_stats.cpp`. No source or test files were edited.

## Findings

- **Allocation/replacement safety:** `XdnaAStageSlot::ensure` constructs a local BO, accounts the new allocation, maps under `try/catch`, rolls the count back if mapping throws, and only then moves the new BO and updates pointer/capacity/group. See `src/xdna-exec.cpp:820-842`. The prior BO and metadata remain untouched until map succeeds. `XdnaStageRing::ensure` follows the same sequence for `bo_inst`, `bo_a`, `bo_b`, and `bo_c` at lines 911–1005. For `bo_inst`, cacheable construction falls back to host-only at lines 914–919; `last_t1_insts_path` clears only after successful mapping and replacement at line 936. Old capacity is subtracted after replacement in every branch. Therefore `alloc_sz == old_cap` on a memory-group change still adds before subtracting and records the overlap peak.
- **Accounting model:** `xdna_staging_replace` adds new bytes and updates peak before subtracting old bytes with a zero clamp (`src/xdna-exec.cpp:181-194`), matching the ensure paths’ transient overlap semantics.
- **Gating and compatibility:** the diff keeps staging JSON fields opt-in under v2 co-execution or the staging environment flag, and retains the default v1.0.3 JSON layout (`src/xdna-exec.cpp:331-360`). The C++ test checks byte-for-byte captured v1.0.3 output, `GGML_XDNA_STATS_STAGING=1`, v2 reporting, same-capacity `replace(16384, 16384)` (`now == 16384`, `peak >= 32768`), add/sub rollback, and the 250 MiB `VmPeak` ceiling (`tests/v2/test_staging_stats.cpp:144-162, 173-249, 251-320`). The test uses no XRT device or model.
- **Export surface:** `nm -D ... | grep -i staging` returned no matches for all four shared libraries.

## Verification outputs

Commands were run serially under `flock /tmp/ggml-xdna-build.lock` for each build directory. For each, `cmake --build <dir> -j 4` succeeded and `ctest --test-dir <dir> --output-on-failure` reported **100% tests passed (17/17)**, including `test_staging_stats`.

| Build directory | CTest | `test_staging_stats` direct output | Dynamic staging symbols |
|---|---:|---|---|
| `build` | 17/17 passed | `VmPeak=67.2 MiB, VmHWM=13.9 MiB`; `34 checks, 0 failures` | none |
| `build-v3` | 17/17 passed | `VmPeak=58.7 MiB, VmHWM=14.2 MiB`; `34 checks, 0 failures` | none |
| `build-v2-api2` | 17/17 passed | `VmPeak=67.2 MiB, VmHWM=13.9 MiB`; `34 checks, 0 failures` | none |
| `build-v2-api3` | 17/17 passed | `VmPeak=58.7 MiB, VmHWM=14.2 MiB`; `34 checks, 0 failures` | none |

Python checks from the `ggml-xdna` directory:

- `python3 -W error::ResourceWarning -m unittest discover -s tests/py -t . -p 'test_profiles_and_eval.py'` — **Ran 18 tests ... OK**.
- `python3 -W error::ResourceWarning -m unittest discover -s tests/py -t . -p 'test_v2_split_table.py'` — **Ran 39 tests ... OK**.

No blocking findings.
