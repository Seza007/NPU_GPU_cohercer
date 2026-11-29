# X12 review — D2b

**Verdict: FIX-FIRST**

## Findings

1. **[P1] Negative shape-gate entries never notice bundles installed at runtime.** `t1_gate_cache` retains `false` for the lifetime of the engine and keys only on config and shape. `build_model_profile.py` writes compiled `.xclbin`/`.insts.bin` files into the configured profile output directory, and the runtime searches that directory. If a graph queried a shape before compilation/installation, later graph checks continue routing it to CPU, even though a subsequent `try_execute_t1` could scan and use the newly installed bundle. The test explicitly codifies this stale-negative behavior, but does not establish that runtime installation is unsupported. Add invalidation (or an explicit documented reload mechanism tied to the profile build/install workflow) and test that flow.

2. **[P2] The concatenated cache key is not unambiguous for legal config strings.** Fields are delimited with `|`, but paths/profile values may themselves contain `|`; different `(cache_dir, profile_dir, profile, fast_math, dtype, N, K)` tuples can then produce the same string. Since the gate shares this key with `t1_index`, a collision can incorrectly accept a shape based on another tuple's scan. Use length-prefixed/structured fields or reject/escape delimiters.

## Checks

- Lookup-affecting fields are otherwise represented: dtype, N, K, cache/profile dirs, profile, and fast-math variant preference. M tile is enumerated during scanning and does not change whether any bundle exists.
- `t1_gate_mu` is acquired only inside `t1_gate_has_bundle`; that code does not acquire `impl_->mu`. Some callers may already hold `impl_->mu` before taking the gate mutex, but there is no reverse acquisition path, so no lock-order cycle was found.
- Extracting `t1_index_key()` preserves the old execute-path key construction byte-for-byte for ordinary string inputs.
- Cache tests cover add/remove staleness, concurrency, and config-key change. The stale-negative expectation is the unresolved workflow issue above.

## X13 re-check of D2c

Review in progress.
