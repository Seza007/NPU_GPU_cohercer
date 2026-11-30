# Y2 Review: WP-04 (Wave Executor & Fake Engine)

**Verdict:** `PASS-WITH-FIXES`

**Reviewed files (in `/home/eternal_whisker/.t3/worktrees/NPU_GPU_cohercer/t3-3ad1c95d-04fb35603b03b647`):**
- `ggml-xdna/src/v2/xdna-coexec-exec.cpp`
- `ggml-xdna/tests/v2/xdna-coexec-fake.hpp`
- `ggml-xdna/tests/v2/test_v2_exec.cpp`

**Spec & Contract:**
- `ggml-xdna/docs/v2_parallel_cohercer_plan_r2.md` (§2, §3, §5 WP-04)
- `ggml-xdna/src/v2/xdna-coexec.hpp` (unmodified)

---

## Findings & Fixes Applied

1. **`FAILED_POST_SUBMIT` on `co->submit()` skipped `join()`, left dangling worker threads, and dropped tasks (`xdna-coexec-exec.cpp`)**
   - **Defect:** When `co->submit(task)` returned `CoStatus::FAILED_POST_SUBMIT`, `task` was not added to `pending`, and the loop broke out of `plan.co`. When `plan.co` had a single task (as in `test_v2_exec`), `pending` remained empty, so `if (!pending.empty())` skipped `co->join()` completely, causing `test_v2_exec` to fail at line 24 and abort via `std::terminate()` on unjoined `FakeCoEngine::workers`. Any remaining tasks in `plan.co` were also silently dropped, and `joined == CoStatus::OK` after a `submit()` `FAILED_POST_SUBMIT` was treated as unrecoverable.
   - **Fix:** Added `task` to `pending` (and incremented `out.co_tasks`) on `FAILED_POST_SUBMIT`, rerouted any remaining unsubmitted `plan.co` tasks to `rerouted`, called `co->join()` unconditionally whenever `co != nullptr`, and treated `co_failed` with `joined == OK || joined == FAILED_POST_SUBMIT` as recoverable when `co->post_submit_failure_recoverable()` is true.

2. **Pre-submit rerouting ran `npu(task)` inline during `plan.co` submission (`xdna-coexec-exec.cpp`)**
   - **Defect:** On `DECLINED` / `FAILED_PRE_SUBMIT`, `npu(task)` executed synchronously inside the `plan.co` loop before subsequent `plan.co` tasks were submitted to `co`, violating the contract (`plan.co` submitted before the first NPU task) and preventing overlap.
   - **Fix:** Deferred rerouted tasks into a `rerouted` vector and executed them in Step 2 after all `co->submit()` calls complete.

3. **Missing `try/catch` and early return on `co == nullptr` NPU path (`xdna-coexec-exec.cpp`)**
   - **Defect:** The `co == nullptr` branch called `npu(task)` without `try/catch`, allowing exceptions (or empty `std::function` `std::bad_function_call`) to escape, and returned early without running `plan.npu` or updating `out.npu_tasks`.
   - **Fix:** Unified `co == nullptr` rerouting into the `rerouted` vector so all `npu` calls share the same `try/catch` loop.

4. **Incomplete `FakeCoEngine` and missing WP-04 test coverage (`xdna-coexec-fake.hpp`, `test_v2_exec.cpp`)**
   - **Defect:** `FakeCoEngine::submit()` had `(void)t;` and did not write a per-row pattern into a host `dst` buffer. `test_v2_exec.cpp` lacked real row-write/poison/counter verification, `FAILED_PRE_SUBMIT` and `co == nullptr` rerouting, submission-before-NPU ordering, exception handling for `npu_fn`/`cpu_fn`/empty `std::function`, and `stats == nullptr` coverage.
   - **Fix:** Added per-row deterministic pattern writes (`write_rows`) and optional atomic per-row write counters + event logging to `FakeCoEngine`, and expanded `test_v2_exec.cpp` to cover all 8 WP-04 test cases, invariants I1–I5, ordering, and exception safety.

---

## Verification

- **`ggml-xdna/build-v2-api2` (API v2, `GGML_XDNA_V2_SANITIZE=address`):**
  - `flock /tmp/ggml-xdna-build.lock cmake --build ggml-xdna/build-v2-api2 -j4` — clean build.
  - `ctest --test-dir ggml-xdna/build-v2-api2 --output-on-failure` — **9/9 passed**.
- **`ggml-xdna/build-v2-api3` (API v3, `GGML_XDNA_V2_SANITIZE=address`):**
  - `flock /tmp/ggml-xdna-build.lock cmake --build ggml-xdna/build-v2-api3 -j4` — clean build.
  - `ctest --test-dir ggml-xdna/build-v2-api3 --output-on-failure` — **9/9 passed**.
- **TSAN (`-DGGML_XDNA_V2_SANITIZE=thread`):**
  - Built and ran `test_v2_exec` in a temporary `ggml-xdna/build-v2-tsan` directory (removed after verification) — clean build, **passed** with no ThreadSanitizer findings.
- **Mutation checks on `xdna-coexec-exec.cpp` (mutated, tested, and restored; SHA-256 confirmed identical):**
  - `M1_no_overlap_join_before_npu`: failed (`exit=1`).
  - `M2_reroute_immediately_breaks_order`: failed (`exit=1`).
  - `M3_cpu_before_join`: failed (`exit=1`).
  - `M4_ignore_recoverable_false`: failed (`exit=1`).
  - `M5_early_return_on_npu_fail_skips_join`: failed (`exit=-6` / `SIGABRT`).
  - Restored `xdna-coexec-exec.cpp` (`sha256=95eed7cdbb4e3243a3db1487f7d076c6a4318d41590e9ce084ebf125701c0452`) and re-ran `test_v2_exec` — **passed**.
