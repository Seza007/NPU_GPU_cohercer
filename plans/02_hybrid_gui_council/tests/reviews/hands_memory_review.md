# Hands and memory review

Reviewed against Phase 3/6 of `Local Admin Agent — Build Plan.md` and `tests/FINDINGS.md`. Read-only review; no project commands/tests were run. No files outside the project were read. Findings are source-based; probes below are minimal, invented-data repros by inspection.

## Findings (severity order)

### High — auto-allowed `git status` executes repo-configured program

**Location:** `hands/policy.py:15,126-171`; execution at `hands/runner.py` git exec path.

The allowlist approves `git status` without neutralizing repository configuration. Git honors `core.fsmonitor` and can invoke its configured helper while reporting status. This matches the active critical finding in `tests/FINDINGS.md` and violates Phase 6's destructive/arbitrary-command approval requirement.

**Repro:** In a disposable repo, set `git config core.fsmonitor '/tmp/marker-helper'`, where the helper writes an invented marker. Submit `git status`; policy returns `allow`, and git may execute the helper.

**Fix:** invoke git with system/global config disabled and a controlled config environment, or require approval for status in repositories with executable config (preferably both).

### Medium — state replacement is atomic but not fully durable; fixed temp name races

**Location:** `memory/state.py:31-45,50-72`.

The append path correctly locks a persistent `.lock` sidecar and fsyncs the temporary file before `os.replace`, so concurrent cooperating writers serialize and readers avoid torn content. However, temp names use only PID: concurrent threads in one process collide, and a crash after replace but before directory fsync can lose the rename after power loss. The `finally` cleanup can also unlink another thread's temp file.

**Repro:** Two threads append simultaneously to the same missing state file: both use `.project_state.md.tmp.<pid>`; one can truncate/replace the other's temp, causing lost updates or replace failure.

**Fix:** use unique `mkstemp` names in the same directory while holding the sidecar lock; fsync the parent directory after replace. Keep sidecar inode persistent.

### Medium — embedding response accepts invalid vector values and ambiguous indices

**Location:** `memory/embed.py:1193-1203`.

Reply structure and batch length are checked, but vector elements are not checked for numeric/finite values, vector widths need not agree, and duplicate/missing `index` values are silently sorted with defaults. Malformed replies can be stored and corrupt retrieval ranking or fail later during packing/search.

**Repro:** Stub transport returns two items indexed `0,0` with embeddings `["bad"]` and `[1,2]`; `embed(["a","b"])` accepts and returns them.

**Fix:** require unique integer indices exactly `0..n-1`, nonempty vectors of finite numeric values, and consistent dimension before returning.

### Medium — sqlite cache invalidation only observes this connection's writes

**Location:** `memory/index.py:230-243,323-345`.

`PRAGMA data_version` changes when another connection commits, but not for commits made by the same connection. `index_directories` manually clears this instance's cache; other `Index` instances each own a connection/cache and should detect external commits. Verify that every delete/reindex path goes through the manual invalidation; direct mutations through exposed DB or another same-connection method can leave the vector list stale. Cache entries can also temporarily retain removed chunk IDs until the next cache rebuild if invalidation is omitted.

**Repro:** Build cache with `search`, mutate `chunks` through the same connection/connection handle without clearing cache, then search again; cached rows remain the previous snapshot.

**Fix:** centralize all writes behind methods that invalidate; preferably key cache by a monotonically updated metadata revision changed transactionally on every insert/delete/reindex, and test cross-instance plus same-connection mutations.

### Low — audit log is append-only but tampering is not detectable

**Location:** `hands/audit.py`.

Records are serialized and append/fsync behavior is present, but there is no hash chain or `verify()` despite `tests/FINDINGS.md` fix order item 6. A privileged/local editor can alter or remove prior records without detection, weakening Phase 6 auditability.

**Repro:** Change one byte in an old JSONL record; there is no verifier that reports corruption.

**Fix:** chain each record to the previous record hash and expose verification, while documenting that this detects edits but does not prevent them.

## Verified as sound

- `hands/policy.py:36-45,174-197`: command strings reject shell metacharacters; argv execution does not use a shell; inherited PATH is not used for bare executable resolution.
- `hands/runner.py:237-267`: child environment is allowlisted and resolved executable basename is checked against the requested name, blocking inherited-PATH hijacks and cross-name symlink substitution.
- `hands/policy.py:84-105,149-171`: recognized output/path flags and positional paths reject traversal and resolved paths outside the workspace.
- `hands/audit.py` and `hands/tests/test_hands.py` indicate append writes use locking/rollback and fsync; audit tail bounds returned records and skips malformed lines.
- `memory/state.py:50-72`: a persistent sidecar lock serializes cooperating processes; temp file is flushed/fsynced before atomic replace.
- `memory/embed.py:39-66,1183-1202`: HTTP response has a 4 MiB cap; empty/missing `data`, wrong batch count, and non-object replies fail closed.
- `memory/slots.py:25-42`: slot response body is capped and non-object JSON is rejected.
- `memory/truncate.py:16-42,44-88`: output is byte-budgeted at UTF-8 boundaries and ANSI sequences are removed.

## Scope notes

No runtime probes were executed: the request restricted commands to temporary workspaces with harmless stubs, and source inspection already established the cases above. The `tests/FINDINGS.md` snapshot records the hands git-config issue and expected memory defects; this review does not claim the snapshot's test suite was run.
