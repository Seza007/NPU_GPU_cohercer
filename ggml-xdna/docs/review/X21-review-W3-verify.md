# X21 Review: W3 verification (`W3-verify.md`) and V1d count discrepancy

**Reviewer:** X21 sub-agent (read-only; no builds, no model runs, no edits outside this file)
**Scope:** `ggml-xdna/docs/review/W3-verify.md` claims A1-A7; `bench/inkling/harness/matrix.json` W3 rows; `ggml-xdna/tests/test_hax_routing.cpp` diff; `bench/inkling/logs/w3/*.log`; `bench/inkling/logs/v1d/*.log`; `bench/inkling/VULKAN_SCALE.md` `## V1d`; `obsidian-vault/09 - Inkling 2 Mini Bring-up.md`.

**Verdict: PASS-WITH-FIXES**

The W3 counts, RESULT lines, regex matches, CMake gating and stray-file status all check out. The `--probe-neg-ids` change fixes the fork-after-threads deadlock, but its classifier still counts an unrelated crash as `KNOWN-BUG`, so the W3 stock row can pass on the wrong failure. The V1d numbers differ because two different runs are cited, and the repo copy of the fusion log is truncated.

---

## A. W3-verify.md

### What checks out

| Claim | Evidence | Result |
|---|---|---|
| `ctest` 6/6 on both builds, 9.61 s / 9.59 s | `logs/w3/ctest_v2.log`, `ctest_v3.log` | Confirmed |
| `test_hax_routing` 253 checks (stock) / 262 checks (v3), `RESULT: PASS` in both | `logs/w3/test_hax_routing_v2.log`, `_v3.log` | Confirmed |
| `XDNA_TEST_CPU_ACCEPTS_NEG_IDS` only in `build-v3` | `ggml-xdna/build-v3/CMakeFiles/test_hax_routing.dir/flags.make` contains it; `ggml-xdna/build/` contains no match. Source gate `ggml-xdna/tests/CMakeLists.txt:50` | Confirmed |
| CMake detection is sound | `grep "i02 == -1"` matches the inkling tree (`ggml-cpu.c:1801`, `repack.cpp:4858`) and does not match stock `llama.cpp`. Detection cannot misfire on current trees | Confirmed |
| Binaries rebuilt after the source edit | `test_hax_routing.cpp` 18:36:58; `build/test_hax_routing` 18:37:09; `build-v3/test_hax_routing` 18:37:11; logs 18:37 | Confirmed |
| No `ggml-xdna/src/` change | `git status` shows only `matrix.json`, `test_hax_routing.cpp`, and the new review doc | Confirmed |
| All 11 stock-row `all` regexes match the raw v2 log; all 10 v3-row `all` regexes match the v3 log; v3 `none` regex is clear | Applied with python `re.search(..., re.MULTILINE)` to the log files (see table in section A2) | Confirmed |

### A1. Probe classifier counts an unrelated crash as `KNOWN-BUG` (important)

`probe_neg_ids()` at `ggml-xdna/tests/test_hax_routing.cpp:1535-1543` maps the child outcome as follows:

- Any non-`WIFEXITED` status (any signal) → `kAborted` (line 1536).
- Any exit code other than 0, 10, 11, 127 → `kAborted` through `default:` (line 1543).

The caller at `test_hax_routing.cpp:1963-1970` then prints `[test] MUL_MAT_ID neg-ids-stock-cpu: KNOWN-BUG (aborts in CPU fallback)` for both `kAborted` and `kSilentlyWrong`.

Failure scenario: the child crashes with SIGSEGV, or `assert`s, in `moe_build()` (`test_hax_routing.cpp:1186`) or in fixture setup before `moe_compute()` is reached. The parent maps that to `kAborted` and prints `KNOWN-BUG`. The stock row `W3-expert-route` (`matrix.json:312`) requires that exact line in `all`, so the row passes. A real regression, or an OOM kill (SIGKILL), would therefore be reported as the known bug.

This is the failure class the review brief asks to exclude. The new code does not exclude it.

Also, the child's stderr goes to `/dev/null` (`test_hax_routing.cpp:1493`). The parent has no way to tell which of the above happened. The `WTERMSIG`/exit code is not printed. The stock log therefore cannot show which path produced its `KNOWN-BUG` line.

**Fix:**
1. In the child, write a sentinel (pipe or extra exit code) immediately before `moe_compute()`. Only a SIGABRT or SIGSEGV that happens after the sentinel counts as `kAborted`. Any signal before the sentinel is `kProbeFailed`.
2. Keep the child's stderr (or redirect it to a file the parent reads) and require the glibc/ggml assert text that names `i02` (or `ggml-cpu.c`). Without that match, do not classify as `KNOWN-BUG`.
3. Print the outcome detail in the parent (`WTERMSIG(status)` or exit code) so the log shows why the branch fired.
4. Map the `default:` exit-code branch to `kProbeFailed`, not `kAborted`.

### A2. Regex verification (applied with python to raw logs)

| Row | Pattern | v2 log (stock) | v3 log |
|---|---|---|---|
| all #1 | `=== \d+ checks, 0 failure\(s\) ===` | match | match |
| all #2 | `RESULT: PASS` | match | match |
| all #3-#10 | eight `[test] MUL_MAT_ID ...: PASS` lines | all match | all match |
| all #11 (stock only) | `neg-ids-stock-cpu: KNOWN-BUG \(aborts in CPU fallback\)` | match | not required (correct) |
| none (v3 only) | `neg-ids-stock-cpu: KNOWN-BUG` | n/a | clear (correct) |

The regexes match the logs. The remaining issue is the wording of the stock pattern (A3) and the count regex (A4).

Note on the doc's table row 11: "v3 NO MATCH" is accurate for the stock regex applied to v3 output, but the v3 row does not require that regex, so the table implies a failure that is not part of the v3 row. Cosmetic only.

### A3. `(aborts in CPU fallback)` is hard-coded (low)

`test_hax_routing.cpp:1969` prints `(aborts in CPU fallback)` for both `kAborted` and `kSilentlyWrong`. `kSilentlyWrong` is the stock Release (`-DNDEBUG`) mode the test comment at `test_hax_routing.cpp:1438-1444` describes as silent corruption, not an abort. The matrix stock row (`matrix.json:312`) pins the same wording. Either print the real outcome in the label, or drop `(aborts ...)` from both places.

### A4. Count regex accepts zero checks (low)

`matrix.json:302` and `:341` use `=== \d+ checks, 0 failure\(s\) ===`. `re.search` on the string `=== 0 checks, 0 failure(s) ===` matches (verified). The rows are still protected because all nine `[test] ... PASS` lines are required, and `Verdict` only prints `PASS` after running. Tighten to `[1-9]\d* checks` or add an `at_least` count of `[test]` PASS lines.

### A5. Hang path is not a known bug, but not bounded (nit)

`probe_neg_ids()` calls `waitpid(pid, &status, 0)` with no timeout (line 1532). A hung child therefore hangs the test. It is not counted as `KNOWN-BUG` (that part of the brief is satisfied), and the harness `timeout_sec: 900` applies to the whole row. The earlier deadlock is fixed by fork→execv, since the child no longer runs non-async-signal-safe code. A hang-timeout (for example `alarm()` in the child, or `WNOHANG` polling) would make the failure explicit.

### A6. Exec failure is not counted as `KNOWN-BUG` (PASS)

`execv` failure → `_exit(127)` (line 1529) → `kNegIdChildExecFailed` → `kProbeFailed` (line 1542) → `expect(false, ...)`. A missing `/proc/self/exe` cannot be mistaken for a known bug. Confirmed.

### A7. `W3-expert-route-v3` cannot pass vacuously (PASS, with A4 caveat)

- `exit_zero: true` applies to both commands (`matrix_runner.py:239-245`).
- Pattern checks run over the combined stdout+stderr of both commands (`matrix_runner.py:246`). `test_seq_validator` prints `%d checks, %d failures` and no `=== ` or `RESULT:` line (`test_seq_validator.cpp:1489`). It cannot satisfy `RESULT: PASS`.
- The nine `[test] MUL_MAT_ID ... PASS` lines are printed only by `Verdict` after its test body runs (`test_hax_routing.cpp:1103-1106`). They cannot appear without the tests running.
- The v3 probe-only path is not exercised by the `none` regex in a meaningful way: in v3 the neg-id test is the runtime CPU-parity case (line 1894). That case is covered by the `token counts ... CPU parity: PASS` line, which is required.

So the v3 row needs real output. The only gap is A4.

### A8. Stray files

- **`test_hax_routing_stats.json` at repo root (finding, pre-existing, medium).** The file is tracked (`git ls-files` lists it; introduced in `f7f6e3f`) and contains a stats dump (`schema ggml-xdna-stats-v1`, `profile auto`, `cpu_fallbacks_other: 4`). The current test writes its stats to `/tmp/ggml_xdna_test_hax_routing_stats.json` (`test_hax_routing.cpp:1091`) and deletes it at the end (`:2152`), so the root file is not produced by this test as written. It is a stray artefact. It is not in this diff and `W3-verify.md` does not mention it. Remove it in a follow-up commit (not done here).
- **Generated during this review:** none. Only this file was written.
- **Ignored artefacts:** `build/`, `build-v3/`, `bench/inkling/logs/`, `obsidian-vault/`, `__pycache__/`. The harness `__pycache__` directories are ignored and were not created by this review.

### A9. Unverifiable claims in W3-verify.md (nit)

- "Initial ctest hung in `futex_do_wait`" and "ran under `flock /tmp/inkling-model.lock`": no log in the repo records either the hang or the lock. The W3 logs contain no `flock` output.
- "`run_matrix.sh --only W3`: 2 passed" and "`unittest`: 121 OK": not logged in the repo. I did not run them (no run allowed under this brief).

---

## B. V1d count discrepancy (1306 vs 1320; fusion 14 vs 26)

### Which log says what

| Source | Log | MUL_MAT_ID summary | Spread (`spread=1`) cases | Fusion summary |
|---|---|---|---|---|
| `/tmp/v1d-mul-mat-id.log` (16:11) | outside repo | **1306/1306** (line 1406) | 42 | — |
| `/tmp/v1d-mul-mat-id-fusion.log` (16:15) | outside repo | — | — | **26/26** (line 35) |
| `bench/inkling/logs/v1d/tbo_mul_mat_id.log` (16:03) | repo | **1320/1320** (line 1420) | 56 | — |
| `bench/inkling/logs/v1d/tbo_mul_mat_id_fusion.log` (16:04) | repo | — | — | **none; 14 OK cases, no summary, truncated** |
| `/tmp/v1d-new-cases.log` (16:14) | outside repo | — | 30 | 34/34 (different run) |

Failures: 0 in all runs (`grep FAIL` clean).

### Why 1306 and 1320 differ

The two MUL_MAT_ID logs are both real, passing runs over different test-case sets. The repo log has 1411 `MUL_MAT_ID(` lines; the `/tmp` log has 1397. The difference is exactly 14 cases, all `type_a=nvfp4, n_mats=128, spread=1` (K=1152 and 2304, `n=1,8,9,32`, `scale_gran` 1 and 2, `b` 0 and 1). The 16:03 run includes them; the 16:11 run does not. The `zero_experts=1` cases (6) are present in the `/tmp` log.

The vkscale worktree moved between the runs. Its HEAD is `360d798d` (16:16:36, "test: cover Inkling NVFP4 scaled expert shapes", +10 lines in `tests/test-backend-ops.cpp`), which was committed after both runs. `VULKAN_SCALE.md` names `d83f1d7e` as the base and does not mention `360d798d`. The exact test-file state behind each run cannot be recovered from the repo. The working-tree edit described in V1d was trimmed ("reduced redundant negative-ID cases"), which is consistent with the 16:03 run having a larger case set than the 16:11 run. That is an inference, not proven.

**Which is right?** Neither is wrong for its own log. The number to cite is the one whose log is kept:
- `VULKAN_SCALE.md:142` (1,306/1,306) cites the later run, which matches the stated V1d edit. But its evidence is only at `/tmp`, which the doc itself notes as volatile (`VULKAN_SCALE.md:151`).
- The Obsidian note cites the repo log (1320), which is the only copy in the repo.

### Fusion 26/26 vs 14 OK (important)

The repo file `tbo_mul_mat_id_fusion.log` is a truncated capture: 2060 bytes, 14 `OK` cases, no `tests passed` summary, no `backends passed`, and it stops mid-run after an F16 control. It has no `FAIL` lines, so it is not a failure, but it is not a completed run. The full run is `/tmp/v1d-mul-mat-id-fusion.log` (16:15), which shows 26/26 and `2/2 backends passed`.

The Obsidian note, line 320, presents "14 OK lines" as the fusion result and says the 26/26 figure is "not confirmed by this log". That is accurate about the repo file and misleading as a statement of the test result. The 26/26 figure in `VULKAN_SCALE.md:143` and `:283` is correct, and the `/tmp` log confirms it.

### Recommendations (B)

1. Copy `/tmp/v1d-mul-mat-id-fusion.log` (26/26) over `bench/inkling/logs/v1d/tbo_mul_mat_id_fusion.log`, and copy `/tmp/v1d-mul-mat-id.log` (1306/1306) into the repo as a new file (or keep the 1320 file and cite it everywhere). Do not leave the repo copy truncated.
2. Use one number across `VULKAN_SCALE.md` and the Obsidian note. The Obsidian note is git-ignored (`.gitignore:54`), so it is not version-controlled. Update it by hand after the repo log is settled.
3. Record the vkscale commit in V1d (`360d798d` or whichever commit the chosen run used).

---

## Findings summary

| # | Severity | Location | Finding |
|---|---|---|---|
| 1 | important | `ggml-xdna/tests/test_hax_routing.cpp:1535-1543`, `:1963-1970`; `bench/inkling/harness/matrix.json:312` | Unrelated signal or unknown exit code classified as `KNOWN-BUG`; stock W3 row passes on it |
| 2 | important | `bench/inkling/logs/v1d/tbo_mul_mat_id_fusion.log` (16:04) | Repo fusion log truncated (14/26, no summary); Obsidian `09 - Inkling 2 Mini Bring-up.md:320` presents it as the result |
| 3 | important | `bench/inkling/VULKAN_SCALE.md:142` vs repo log; Obsidian `:303` | Two different passing runs (1306 vs 1320); the 1306 run's log is only in `/tmp` |
| 4 | low | `test_hax_routing.cpp:1969`; `matrix.json:312` | `(aborts in CPU fallback)` hard-coded for silent-corruption path too |
| 5 | low | `bench/inkling/harness/matrix.json:302`, `:341` | `\d+ checks` accepts `0` |
| 6 | medium (pre-existing) | `test_hax_routing_stats.json` (repo root, tracked) | Stray stats artefact committed in `f7f6e3f`; not produced by the test at its current `/tmp` path |
| 7 | nit | `test_hax_routing.cpp:1532` | `waitpid` has no timeout; a hung child hangs the row |
| 8 | nit | `W3-verify.md` §3 row 11 | "v3 NO MATCH" implies failure for a regex the v3 row does not require |
| 9 | nit | `W3-verify.md` §2, §4 | `flock` use, deadlock trace, and harness counts not recorded in any repo log |

## Required before PASS

1. Finding 1: fix the classifier (sentinel before `moe_compute`, keep stderr for the assert match, map unknown exits and pre-sentinel signals to `kProbeFailed`), then re-run the stock W3 row. Do this under the usual harness; no build was run here.
2. Finding 2 and 3: replace the truncated fusion log with the complete 26/26 run, and make `VULKAN_SCALE.md` and the Obsidian note cite the same copied log.
3. Finding 6: remove `test_hax_routing_stats.json` from the repo root (not done in this review).

Findings 4, 5, 7, 8, 9 do not block.
