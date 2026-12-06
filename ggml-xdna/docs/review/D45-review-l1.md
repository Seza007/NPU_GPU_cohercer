# V3-D4 / V3-D5 adversarial review (L1)

**Verdict: FAIL**

Reviewed `src/xdna-exec.cpp`, `src/xdna-cache.hpp`, `tests/v2/test_t1_lru.cpp`, and
`tests/v2/test_t2_stream_cache.cpp` against `docs/v3_plan_r1.md` and
`docs/notes/2026-12-06-v3-research-backend.md` sections 3, 6, and 8. The concurrent edits to
`src/ggml-xdna.cpp`, `src/xdna_common.hpp`, and `tests/v2/test_min_n_gate.cpp` were excluded.

## Findings

### P1 — Concurrent duplicate patched-stream misses corrupt the LRU bookkeeping

[`src/xdna-cache.hpp:173-211`](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-cache.hpp:173)

`patched()` checks for a hit under `mu_`, drops the lock while copying, patching, and validating,
then unconditionally appends the key to `lru_` and assigns `patched_[pk]`. Two callers that miss
the same key concurrently can both reach the insertion block. The second assignment replaces the
map slot but leaves the first list node in place and adds the stream size to `bytes_` a second
time. When eviction later reaches the stale duplicate list node, `patched_.find()` can return
`end()` and lines 203-204 dereference it. This can crash; before eviction, duplicate accounting
can also evict entries too early.

Current engine dispatch entry points hold `Impl::mu` around cache access, so the integrated engine
serializes this today. However, the cache is explicitly exercised as concurrently safe by the
new test at [`tests/v2/test_t2_stream_cache.cpp:308-351`](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/tests/v2/test_t2_stream_cache.cpp:308),
and the cache's own mutex suggests the same contract. The test's workers mostly converge on an
already-cached key and is probabilistic about forcing simultaneous misses; it does not prove the
insert path safe. Make insertion recheck for an existing key under the lock before touching the
LRU/accounting, or serialize cache misses.

### P2 — The 64 MiB limit is not strict for a single stream larger than the limit

[`src/xdna-cache.hpp:201-210`](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/src/xdna-cache.hpp:201)

The eviction loop removes old entries only while `lru_` is nonempty. If one validated stream has
`sz > MAX_BYTES`, the loop empties the cache, then inserts that oversized stream and sets
`bytes_ > MAX_BYTES`. No maximum T2 instruction-stream size is enforced on this path. The current
test at [`tests/v2/test_t2_stream_cache.cpp:318-324`](/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/tests/v2/test_t2_stream_cache.cpp:318)
uses many copies of one ordinary stream, so it does not catch the oversized-single-entry case.
Bypass caching for an entry larger than the budget (or reject it) and add a test that verifies the
configured limit remains true for that case.

## Correctness and coverage notes

- **Patched-stream key:** the patched cache key is `(sequence id, A base, B base, C base)` at
  `src/xdna-cache.hpp:172`; the sequence memo key includes weight type, padded M/N, K, num_cols,
  coalesce mode, and C accumulation at lines 254-265. Those fields carry the stream geometry and
  patch addends, so a reused device address paired with a different represented shape does not hit
  the old stream. A/B/C base changes are separately covered by the test at lines 156-174.
- **Instruction BO tag writers:** the T1 write clears both tags before its copy/sync at
  `src/xdna-exec.cpp:2219-2224`; the shared T2 install clears the T1 tag and only sets its T2 id
  after write/sync succeeds (`src/xdna-cache.hpp:281-295`); FA invalidates before its write at
  `src/xdna-exec.cpp:3922-3924`; reset and BO reallocation clear both tags at lines 900-902 and
  957-962. T1 eviction also invalidates the ring tag at lines 1433-1455. No other
  `ptr_inst`/`bo_inst` writer or `bo_inst.sync` site was found by repository search.
- **Engine locking:** single-op, batch, FA, and MoE public dispatch entry points take the shared
  device `exec_mu` and the instance `Impl::mu`; cache state is internally protected by its mutex,
  and buffer-free callbacks only increment an atomic generation. This prevents the duplicate-miss
  race in current same-engine dispatch paths, but does not make the cache primitive safe for
  concurrent direct use or future call paths.
- **T1 eviction:** one LRU victim has its kernels cleared and hw_context destroyed while the
  `LoadedXclbin` and registered UUID remain (`src/xdna-exec.cpp:1442-1455`). Reopen calls the
  existing `get_or_load_xclbin()` path, which recreates an absent hw_context from that UUID without
  calling `register_xclbin()` (`src/xdna-exec.cpp:1577-1588`). This matches the existing
  teardown/recreate recovery behavior. The fallback still flushes T1 entries after another
  open failure; bad xclbin/kernel failures can therefore trigger broader eviction, but the number
  of attempts is bounded by the helper.
- **Fault and partial-install paths:** T2 clears its stream tag before invoking the copy/sync
  closure and commits the new id only after that closure returns. A sync exception therefore
  cannot leave a matching tag for a partial write. T1 behaves similarly. Invalid patched streams
  still fail before run submission and follow the existing exception/fallback recovery path.
- **Stats JSON:** new keys are appended only inside the existing `staging_on` condition at
  `src/xdna-exec.cpp:350-370`; default-off output has no new keys. The test checks absence by
  default and presence behind the staging gate, though it does not compare the full default JSON
  byte-for-byte.

## Test run and mutation sensitivity

Ran the already-built `build-v3/test_t1_lru` and `build-v3/test_t2_stream_cache` binaries (no build
or model load): **443 checks, 0 failures** and **55 checks, 0 failures**.

- `test_t1_lru` would catch removal of cap eviction, the wrong LRU victim, whole-cache eviction on
  ordinary cap pressure, loss of the single-victim retry, unbounded repeated failures, broken
  bundle scan memoization, or exposing counters when the staging gate is off.
- `test_t2_stream_cache` would catch a missing sequence memo key dimension represented by its
  tested K/scope cases, wrong A/B/C patch reuse, source-sequence mutation, missing free-generation
  invalidation, validator failures being cached, skipping a changed/disabled stream write, and
  common-path byte growth beyond 64 MiB. It does not deterministically catch duplicate concurrent
  insertion, an oversized individual cache entry, or byte-for-byte default stats JSON drift.
- The tests use fake LRU/device state and generated host instruction streams. They cannot validate
  XRT slot-release or retained-xclbin registration semantics on real hardware; the code path is
  consistent with the in-tree context-recreation helper, but this review did not run hardware.

## Re-review (V3-D4/D5 fixes)

**Verdict: PASS.** Re-reviewed the listed uncommitted files and both prior reviews. The two L1 failures and the L2 dynamic-export finding are resolved in the current code.

- **Duplicate patched-stream insertion:** `patched()` reacquires `mu_`, applies any pending free generation, and rechecks `patched_` before assigning an ID, appending to `lru_`, or charging `bytes_`. A racing duplicate promotes and returns the resident entry, leaving one list node and one charge. Eviction checks `find()` before erasing and always pops the list node, so it also guards against a missing map entry. The new test launches eight threads in barrier-synchronized rounds with same-key races and eviction pressure, then checks list/map/byte invariants at each quiescent point. The test is mutation-sensitive by construction; I did not independently apply the old implementation to reproduce the claimed segfault.
- **Oversized stream:** after validation, `patched()` returns an entry whose byte size exceeds `max_bytes_` without inserting it or changing `bytes_`. The test checks repeated misses, valid returned bytes, fresh nonzero IDs, zero resident entries/bytes, and the exact-cap boundary.
- **Exported symbols:** the hidden-visibility push/pop encloses the cache declarations and inline helpers; the `-Wattributes` diagnostic suppression is scoped around the `Impl` definition containing the one hidden `t2_sequence` member. The requested command, `nm -D --defined-only build/libggml-xdna.so | c++filt | grep -iE 'T2Patched|T2Seq|StreamCache|xdna_counters|t1_lru'`, produced no matches. Per the task context, the non-C++ C ABI was separately verified identical to v1.0.3.
- **Locking and generations:** engine cache access follows `Impl::mu` then the cache mutex. The buffer-free callback takes neither and only atomically increments the generation; hook removal precedes cache destruction and waits for an in-flight callback. `patched()` applies the generation under its mutex on both hit and insertion paths, clearing stale residents and accounting. A free racing after lookup can leave a just-returned shared stream alive, but the key includes sequence ID and all three addresses, and the stream is immutable; a subsequent lookup observes the generation and cannot hit the stale resident entry.
- **Iterator/accounting safety:** LRU promotion uses `list::splice`, preserving iterators. Insertions create one list node and store its iterator only after the duplicate recheck. Eviction removes the mapped entry when present and pops the corresponding list node; `invariants_ok()` also checks one-to-one map/list membership and exact byte accounting.
- **T1 D4:** the LRU helper and single-victim retry/backstop behavior are unchanged from the prior review’s passing analysis; the implementation continues to retain the loaded xclbin/UUID when dropping one context. Real XRT slot-release and registration behavior still needs target-device coverage, as documented in L2.
- **Other prior notes:** stats counters remain gated by the existing staging condition; tests verify default absence and gated presence, but do not compare the entire default JSON byte-for-byte. `xclbin_file_ok()` intentionally skips a backing-file access check once the image is already loaded, as noted in L2. These are accepted limitations/behavior notes, not regressions found in this re-review.

Ran the existing `build/test_t1_lru` and `build/test_t2_stream_cache` binaries without building or loading a model: **443 checks, 0 failures** and **71 checks, 0 failures**, respectively. No target-device/XRT run was performed.
