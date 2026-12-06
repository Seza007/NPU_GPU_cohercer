# V3-D4/D5 independent review (L2)

**Verdict: FAIL.** The D4 policy and the default-off-path checks look consistent on inspection, and the requested host binaries pass. D5 has a concurrent-miss bookkeeping bug in its patched-stream LRU. The shared object also exports new C++ cache symbols, contrary to the no-new-exports expectation.

Scope: `src/xdna-exec.cpp`, `src/xdna-cache.hpp`, `tests/v2/test_t1_lru.cpp`, `tests/v2/test_t2_stream_cache.cpp`; compared with `HEAD` and `docs/v3_plan_r1.md` V3-D4/D5. Excluded the three paths named in the task. No source edits, builds, or model loads were performed.

## Findings

### Medium — concurrent patched-cache misses can corrupt LRU state

[`src/xdna-cache.hpp:173-210`](../../src/xdna-cache.hpp#L173) checks for a hit under `mu_`, releases the lock while patching and validating, then inserts under the lock without checking again. Two concurrent misses for the same `(sequence id, A, B, C)` can both append the same key to `lru_`, while `patched_[pk]` retains only the later list iterator. On a later eviction, line 203 finds the map entry for the later list node and erases it while popping the earlier duplicate. When the remaining duplicate reaches the eviction front, `find()` returns `end()` and line 204 dereferences it. `bytes_` is also charged twice for one map entry.

The engine currently serializes dispatches with `Impl::mu`, so ordinary engine calls do not race here. The cache itself and its threaded test promise concurrent use, though, and concurrent misses can reach this state, including the same-address miss window after `note_buffer_freed()` clears the resident cache. The current threaded test checks returned bytes but does not reliably create sustained cache pressure during the duplicate-insertion window, so its pass does not rule this out. Recheck for an existing key after acquiring the insertion lock (and return/promote that entry), or otherwise make insertion and LRU accounting single-writer atomic.

### Medium — new C++ cache implementation symbols are dynamically exported

`nm -D --defined-only build/libggml-xdna.so | c++filt` includes weak dynamic definitions for `xdna::XdnaT2StreamCache::sequence`, `patched`, and its destructor, plus the GNU-unique `xdna::xdna_counters()::c` and a weak instantiation of `xdna_t1_lru_acquire`. These are introduced through [`src/xdna-cache.hpp`](../../src/xdna-cache.hpp#L30) and its public inline class/template definitions. The existing plugin already exports C++ implementation symbols, but these cache symbols add a new implementation-level ABI surface and can collide/interpose with code that includes the header. Hide the cache implementation symbols or keep the implementation in the translation unit if “nothing new exported” is a hard acceptance condition.

## Requested checks

- **T1 behavior and fault paths:** The ordinary T1 run argument order and start/wait sequence are unchanged. On capacity, the new policy evicts one LRU context and preserves the registered xclbin; if open still fails it evicts one more, then uses the existing full-flush backstop and final retry. The original setup-failure CPU fallback and in-flight fault recovery / `t1_evict_all()` paths remain in place. No changed path was found that changes `OK_CPU_FALLBACK` or fallback stats accounting. The added `xclbin_file_ok()` does skip `access()` for an xclbin already loaded in this engine; this is intentional for a loaded image, but means deleting/replacing the backing file after load no longer causes a later CPU fallback.
- **Shared sequence ownership:** The batch/MoE paths hold `shared_ptr<const XdnaT2Seq>` and read sequence fields through const references. Patching copies `seq.words` into a separate `XdnaT2Patched`; it does not mutate the shared sequence. I found no aliasing or mutation issue there.
- **`GGML_XDNA_T2_STREAM_CACHE=0`:** Read at engine construction; false clears entries, every sequence lookup rebuilds, each patched lookup creates a new nonzero ID, and the per-ring tag therefore cannot skip the write. That restores the old T2 build/validate/patch/validate/copy/sync path for the engine lifetime. Changing the environment after engine construction does not toggle the setting.
- **Default stats JSON:** The new counters are appended only under the existing `staging_on` condition (`v2_on || GGML_XDNA_STATS_STAGING`), so the default JSON field set remains unchanged. Counter increments themselves do not alter fallback counters.
- **Header-only ODR/ABI:** Methods defined in the class and free helpers are inline/template definitions; no ordinary duplicate-definition problem is apparent. `xdna_counters()` uses an inline function local static (shown as GNU-unique by `nm`), which gives one shared counter object in this ELF build, but the dynamic exports above make that implementation detail externally visible. No binary ABI baseline comparison was available beyond inspecting this built `.so`.
- **Host tests:** Ran the existing `test_t1_lru` and `test_t2_stream_cache` binaries under `build`, `build-v2-api2`, `build-v2-api3`, and `build-v3`. Each run passed: 443 T1 checks and 55 T2 checks per directory. No build was run.

## Silicon verification before enabling by default

1. On the target XDNA device, warm up and cycle through more than 14 distinct T1 xclbins/shapes. Confirm only one context is evicted per capacity miss, surviving contexts remain usable, and `t1_xclbin_registrations` stays flat after warm-up.
2. Exercise actual driver slot exhaustion with non-T1 contexts resident. Confirm single-victim retry succeeds; then force the backstop case and verify full eviction, retry, and CPU fallback behavior.
3. Use a controlled NPU timeout/fault injection and verify `hw_faults`, `t1_evict_all_calls`, device health handling, and subsequent dispatch recovery match the pre-change contract.
4. For representative ordinary T2, batched T2, and MoE T2 workloads, compare cache enabled versus `GGML_XDNA_T2_STREAM_CACHE=0`: exact output equality, no stale-address reuse across buffer free/reallocation, and correct run arguments on device.
5. Record warm and cold host dispatch time and filesystem/stat-call counts. Check `t2_seq_hits`, `t2_stream_hits`, and `t2_inst_sync_skips` rise in steady state, then confirm a freed-buffer notification causes patched-stream misses.
6. Capture default stats JSON with staging disabled and verify it remains byte-identical; separately confirm counters appear when the existing staging stats gate is enabled.
