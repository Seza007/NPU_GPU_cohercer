# Security report — outbound gate and hands boundary

Snapshot: 2026-11-04 (post-fix pass). **Method: static inspection of the
checked-in source and tests plus the measurements reported by the fix agents;
this author did not run the suites.** Every name, address, token and project
below is synthetic. Severity follows the rule in `tests/FINDINGS.md`.

Scope reviewed: `tests/security/test_audit_and_denylist.py`,
`tests/security/test_capability_and_hygiene.py`,
`tests/security/test_hands_redteam.py`, `tests/security/test_privacy_redteam.py`,
`tests/FINDINGS.md`, and the code in `hands/policy.py`, `hands/runner.py`,
`gate/pipeline.py`, `gate/cloud.py`, `gate/scrub.py`, `hands/audit.py`
(plus `common/config.py`, `memory/slots.py` where a finding originates there).

## Boundary under review

1. **Brain -> gate**: untrusted model output must be constrained to a valid
   `OutboundRequest` (`common/schemas.py`, `gate/pipeline.py`).
2. **Gate -> cloud**: only scrubbed, approved bytes may leave the machine
   (`gate/pipeline.py`, `gate/cloud.py`).
3. **Hands -> host**: approved commands execute without a shell
   (`hands/policy.py`, `hands/runner.py`).
4. **Local state/audit**: durable files must not leak secrets or lose records
   (`hands/audit.py`, `memory/state.py`).

## Attack table

Result classes: **protected** = the current code stops the vector and the test
asserts it; **documented limitation** = accepted and documented, not a defect;
**OPEN defect** = a real gap or a still-failing expected-failure.

| # | Attack vector | Result | Evidence |
| --- | --- | --- | --- |
| 1 | Forge `ApprovedRequest` via constructor, `object.__new__`, `copy`, `deepcopy`, pickle, or subclass | protected | `gate/cloud.py:44-76,181-183`; `test_capability_and_hygiene.py:91-125` |
| 2 | Call the private `_approved_after_gate()` helper, or monkeypatch `_APPROVAL_CAPABILITY` | documented limitation (in-process guardrail) | `gate/cloud.py:79-82`; test `:127-136`; `gate/README` |
| 3 | Recover the capability by `gc` introspection and reuse it | documented limitation | test `:138-146` |
| 4 | Smuggle a bad `problem_class` through the gate | protected at the real cloud boundary (pipeline blocks; `send()` re-validates, no HTTP) | `gate/pipeline.py:74-80,109-116`; `gate/cloud.py:191`; test `:148-164` |
| 5 | Mutate the request inside the approval callback | protected: approver gets a separate validated copy; cloud gets frozen canonical bytes | `gate/pipeline.py:260-268`; `gate/cloud.py:39-59`; `test_privacy_redteam.py:227-249` |
| 6 | Read the API key from audit, state, `repr(result)`, or a child process environment | protected: fixed env allowlist; scrubbed snapshots only | `hands/runner.py:25-43`; `gate/pipeline.py:38-48,128-133`; `test_capability_and_hygiene.py:172-238` |
| 7 | Make the cloud error/exception echo the key | protected: status-only `CloudError`, body never reflected | `gate/cloud.py:126-131,202-207`; tests `:240-293`; `test_fault_resilience.py:700-710` |
| 8 | Widen the child environment through a missing/malformed config | protected: `_child_env()` never reads config | `hands/runner.py:36-43`; test `:295-318`; `test_fault_resilience.py:1175-1182` |
| 9 | Persist the key into an eval JSON report | protected (mock adapter carries no key) | test `:320-355` |
| 10 | Recover raw scrubbed text from `PipelineResult` / its `repr` | protected: `ScrubHit` stores start/end/category only | `gate/pipeline.py:38-48`; test `:357-369` |
| 11 | Compromised brain copies file content (IP, path, email, host, token, UUID, denylisted name) into an outbound field | protected for the listed deterministic classes | `gate/scrub.py:62-153,357-415`; `test_privacy_redteam.py:65-123` |
| 12 | Seed a secret into `abstract_setup`, `question`, or a constraint | protected: every string field is scrubbed | `gate/scrub.py:442-470`; test `:101-123` |
| 13 | Prompt-injection text requests exfiltration | protected for embedded secret classes; injection text itself is not classified | test `:138-151` |
| 14 | Denylisted name with a Greek/Cyrillic homoglyph passes an always-clean mod | protected (fixed 2026-11-04): NFKC + `_CONFUSABLES` | `gate/scrub.py:168-174,202-255`; test `:153-163` |
| 15 | Keyword-anchored credential after `DB_PASSWORD=`, `client_secret:`, `Authorization: Bearer` | protected (fixed 2026-11-04): `_LABELED_SECRET` | `gate/scrub.py:107-109,372-376`; test `:162-175` |
| 16 | Dotted JWT whose payload survives as a `_HOST` fragment | protected (fixed 2026-11-04): whole-token `_JWT` | `gate/scrub.py:106,147`; test `:177-188` |
| 17 | Encoded/defanged addresses (percent, HTML entity, fullwidth, zero-width, soft hyphen, RTL, `[.]`, `(dot)`, ` at `/` dot `) | protected: canonicalization pre-pass with an offset map | `gate/scrub.py:175-255`; `test_scrub_fuzz.py` evasion cases |
| 18 | IPv4 decimal/hex/octal/mapped IPv6, Cisco dotted MAC, 7-group IPv6 ending `::` | protected: dedicated numeric/octal/mapped patterns and post-match `ipaddress` validation | `gate/scrub.py:69-79,136-145,386-413` |
| 19 | Zero-padded IPv4 (`023.009.081.208`) | protected (fixed 2026-11-04): three-digit zero-padded octets match the dotted-quad pattern and post-match validation cannot fail open | `gate/scrub.py:62-67,509-519`; fuzz `ipv4_zero_padded` |
| 20 | Audit log tampering by a later same-uid writer | protected (fixed 2026-11-04): SHA-256 `prev` hash chain; `AuditLog.verify()` / `audit_tail --verify` detect a partial edit | `hands/audit.py:1-162`; `hands/audit_tail.py:14-30`; `test_audit_and_denylist.py:94-118` |
| 21 | `max_rounds=0` audits the unscrubbed draft | protected (fixed 2026-11-04): a `blocked` row with `request=None` and a reason is audited on the zero-round branch | `gate/pipeline.py:118-128`; `test_audit_and_denylist.py:77-92` |
| 22 | 10k-term denylist misses the interactive budget | **OPEN defect** (medium) | `gate/scrub.py:372-402`; see Finding 3 |
| 23 | Shell metacharacters in an argv command | protected: policy rejects `|;&<>` backtick, `$(`, `${`, `$VAR`, globs | `hands/policy.py:8,37-45,191-192`; `test_hands_redteam.py:27-62` |
| 24 | PATH symlink named `ls` dispatching a stub `rm` | protected: trusted-dir resolution + real-basename check | `hands/runner.py:51-66`; test `:85-99` |
| 25 | Bare `make`, `make -n`, or a make target running recipes/`$(shell)` | protected: always `needs_approval`, target list empty | `hands/policy.py:114-123,140-141`; tests `:101-122`; conformance `:426-435` |
| 26 | `python3 -m` / `-c` importing workspace code | protected: approval only | `hands/policy.py:126-132`; conformance `:426-429` |
| 27 | `git status` with `core.fsmonitor` in workspace `.git/config` running a program | protected (fixed 2026-11-04): runner injects `-c core.fsmonitor=false`, `-c core.hooksPath=/dev/null`, `-c core.pager=cat` and isolates system/global config; classification still says `allow` | `hands/runner.py:11-16,34-39,53-69,154-197`; `test_hands_redteam.py::test_repo_config_cannot_run_a_command_under_auto_allowed_git_status`; `hands/tests/test_security_regressions.py`; `test_hands.py::GitIsolationTests` |
| 28 | Loader/tool-config env injection (`LD_PRELOAD`, `RIPGREP_CONFIG_PATH`) | protected: fixed child allowlist | `hands/runner.py:25-26,36-43`; test `:139-159` |
| 29 | Unicode lookalike command (`lѕ` for `ls`) | protected: not allowlisted | `hands/policy.py:174-197`; test `:161-164` |
| 30 | `busybox`/`awk`/`find -exec` exact class expected `deny`, source returns `needs_approval` | **OPEN test/source mismatch** (never `allow`) | `hands/policy.py:22-24,133-136`; test `:64-83` |
| 31 | Unapproved wrapper/interpreter/path vectors execute anything | protected: no approver => deny; no shell | `hands/policy.py:126-138,174-197`; `hands/runner.py:136-147`; test `:27-62` |
| 32 | Audit write fails (ENOSPC/fsync) and leaves a partial record | protected: `ftruncate` back to pre-write size under `flock` | `hands/audit.py:24-52`; `test_fault_resilience.py:814-844` |
| 33 | Preexisting loose audit file/directory permissions | protected: forced 0600/0700 | `hands/audit.py:15-18,24-26`; `test_audit_and_denylist.py:65-75` |
| 34 | Secret in an audit row on the scrub/rebrief/zero-round path | protected: scrubbed snapshots for scrub/rebrief; `request=None` on zero-round | `gate/pipeline.py:118-133,144-149,227-233`; tests `:20-63` |
| 35 | Denylist line with a mid-term `#`, regex metacharacters, BOM/CRLF | protected: only a leading `#` is a comment; terms are escaped | `gate/scrub.py:265-287,313-334`; tests `:126-165` |
| 36 | `C++` degrading to a bare `C` match | protected: punctuation-only terms stay literal | `gate/scrub.py:299-302`; test `:167-169` |
| 37 | Response-size cap with an argument-less `read()` transport | protected (fixed 2026-11-04): bounded read with a `TypeError` fallback that still caps the fallback result | `gate/cloud.py:93-117`; `memory/slots.py:24-31` |

## Defect findings (open and fixed)

Severity order: critical -> medium -> low. Each item gives the current code, a
static repro, and a suggested fix; fixed items record what changed.

### Finding 1 (critical) — git-config execution under allowlisted git — FIXED (2026-11-04)

**Where:** `hands/runner.py`.

**Fixed at execution time.** Every allowlisted git command now runs with
`-c core.fsmonitor=false -c core.hooksPath=/dev/null -c core.pager=cat`, plus
`--no-ext-diff --no-textconv` for `diff`/`log`, and with
`GIT_CONFIG_NOSYSTEM=1`, `GIT_CONFIG_GLOBAL=/dev/null`, `GIT_PAGER=cat`,
`GIT_OPTIONAL_LOCKS=0` in the child environment. A hostile workspace
`.git/config` (fsmonitor, hooks, pager, external diff, textconv, ssh, editor,
include path, `!` alias) cannot run a program.

**Residual:** `classify(["git", "status"], root)` still returns `allow`; the
guarantee is execution-time, not classification-time. The old
`@unittest.expectedFailure` classification assertion has been **replaced
(2026-11-04)** by `tests/security/test_hands_redteam.py::test_repo_config_cannot_run_a_command_under_auto_allowed_git_status`,
which runs `status`/`diff`/`log` through the real `hands.runner.run` against a
hostile `.git/config` and asserts the configured stub never runs. The property
is also covered by `hands/tests/test_security_regressions.py` and
`hands/tests/test_hands.py::GitIsolationTests`.

### Finding 2 (critical) — zero-padded IPv4 leaks — FIXED (2026-11-04)

**Where:** `gate/scrub.py:62-67` (`_IPV4`) and `:509-519` (post-match check).

**Fixed:** three-digit zero-padded quads (`023.009.081.208`) match the
dotted-quad alternatives, and a matched dotted quad is always redacted, so
validation cannot fail open on a legal spelling. The fuzz suite covers
`ipv4_zero_padded` across the seeded corpus.

### Finding 3 (medium) — 10k-term denylist first-call cost

**Where:** `gate/scrub.py:372-402`. `_denylist_patterns_cached` now compiles one
combined alternation and caches it by the full term tuple, but the first call
with a fresh 10k-term list still misses the interactive budget.

**Repro:** `scrub("A generic clean request.", denylist=[f"SyntheticTerm{i:05d}" for i in range(10_000)])`
is expected to finish under 2 s (`test_audit_and_denylist.py:160-169`); a fresh
list cannot benefit from the cache.

**Suggested fix:** an Aho-Corasick/set-based literal pass before the regex
engine would make the 10k first call interactive without changing matching
semantics.

### Finding 4 (medium) — audit records are not tamper-evident — FIXED (2026-11-04)

**Where:** `hands/audit.py`.

**Fixed:** each record carries `prev`, the SHA-256 of the previous record's raw
bytes (all-zero genesis sentinel for the first), and `AuditLog.verify()`
recomputes the chain. `python3 -m hands.audit_tail --verify` exits non-zero and
prints `BROKEN chain` on a partial same-uid edit. A same-uid attacker who
rewrites the whole file still needs an external anchor; detecting partial edits
is the tested requirement.

### Finding 5 (low/medium) — zero-round branch writes no audit row — FIXED (2026-11-04)

**Where:** `gate/pipeline.py:118-128`.

**Fixed:** the `max_rounds <= 0` branch now writes a `blocked` audit row with
`request=None` and `detail.reason = "max_rounds <= 0"` before returning, so the
decision is traceable without writing any raw draft value.

### Finding 6 (high for the suite, not a product leak) — size-cap regression — FIXED (2026-11-04)

**Where:** `gate/cloud.py:93-117` `_read_capped`; `memory/slots.py:24-31`.

**Fixed:** both readers keep the bounded `read(65536)`/`read(cap+1)` path and
fall back to an argument-less `read()` only when the transport raises
`TypeError`; the fallback result is still checked against the cap. Fakes and
transports that implement only `read()` no longer raise `TypeError` before the
cap is exercised.

### Finding 7 (low) — wrapper/interpreter class mismatch

**Where:** `hands/policy.py:22-24,133-136`. `busybox`, `awk`/`gawk`/`mawk`,
`find`/`xargs` return `needs_approval` with arguments; the red-team suite
expects `deny` (`test_hands_redteam.py:64-83`).

**Impact:** never automatic execution, but it asks a human to parse an argv such
as `busybox sh -c ...` or `awk 'BEGIN{system(...)}'`.

**Suggested fix:** deny wrappers/interpreters outright unless a specific safe
subcommand is allowlisted; do not rely on approver inspection.

## Other tracked items — FIXED (2026-11-04)

These were tracked in `tests/FINDINGS.md` outside the security suites; all are
now fixed and their markers removed.

- **common/config.py** — `TOMLDecodeError` is wrapped in a `ValueError` naming
  the config path, and `REQUIRED_SECTIONS` (`[brain]`/`[npu]`/`[cloud]`/
  `[paths]`) are validated at load.
- **memory/state.py** — written via a unique temp file + `fsync` + atomic
  `os.replace` under `flock`; `summary()` streams with bounded lines.
- **memory/embed.py** — 4 MiB cap, `Content-Length` check, and reply
  count/index/width/finite validation are present.
- **memory/slots.py** — non-object JSON raises `SlotError`; the bounded read
  falls back on `TypeError`.
- **brain/render_unit.py** — the substituted GGUF path is quoted in
  `ExecStart=`, so a path with a space stays one argument.
- **fuzz benign corpus** — `_DATE` exempts ISO dates (`2026-11-04`) from the
  part-number detector; the corpus has a 0% redaction rate.

## Controls verified as present

- **Fail-closed pipeline.** Validation at entry (`pipeline.py:108-116`), mod
  exceptions/malformed verdicts count as leaky (`:136-143`), approval must be
  exactly `True` (`:264-268`), rebrief failures block (`:191-203`), scrub#2
  hits block (`:235-248`), and pre-send audit exceptions propagate.
- **Approved bytes are immutable.** `ApprovedRequest` re-checks the SHA-256
  (`cloud.py:185-188`); the approver gets a separate validated copy; the prompt
  is rebuilt only from verified bytes (`:190-196`).
- **Typed scrub + audit shape.** `ScrubHit(start, end, category)` only
  (`pipeline.py:38-48`).
- **Transport bounds and shape checks.** Cloud bodies are capped and errors are
  status-only (`cloud.py:23-24,93-117,126-131`); cloud rejects non-object or
  empty-`choices` replies (`:208-213`); brain/mod transports cap and fail closed
  (see `tests/fault/test_fault_resilience.py`).
- **Hands execution hardening.** Trusted-dir resolution, basename check, fixed
  child env, no shell, output/time bounds, process-group SIGKILL on every exit
  path (`runner.py:36-66,85-152`); allowlisted git runs with system/global
  config isolated and fsmonitor/hooks/pager suppressed
  (`runner.py:34-39,53-69,154-197`); policy conservatism for interpreters, make,
  never-flags, path flags and outside-trusted-dir programs
  (`policy.py:17-31,126-197`).
- **Audit durability and integrity.** `O_APPEND`+`flock`+`fsync`, 0600/0700,
  torn-tail truncation, SHA-256 `prev` hash chain and `verify()` (`audit.py:1-162`;
  `audit_tail.py --verify`).

## Non-goals / limits

- This is not a proof of privacy. Deterministic scrubbing cannot cover novel
  encodings, encryption, semantic references, or names absent from the local
  denylist. The denylist is an operator-maintained input.
- `ApprovedRequest` is an in-process guardrail, not a boundary against hostile
  code already executing in the same interpreter (Findings 2-3 in the
  documented-limitation rows).
- The prompt-injection test proves secret redaction, not instruction
  sanitization: injected instructions remain in the text but their payload is
  scrubbed.
- No test, command, model, network endpoint or hardware action was run by this
  author; timing and race claims are static unless a fix-agent measurement is
  cited (the index p95 ≈146 ms is one such measurement).
