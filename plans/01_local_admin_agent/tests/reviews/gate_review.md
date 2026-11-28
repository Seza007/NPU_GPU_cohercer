# Gate review (2026-11-04)

Reviewed Phase 4 requirements against current `gate/` state and `tests/FINDINGS.md`. Findings below are based on source inspection and local invented-value probes; no real data or network access used.

## Findings

### High — configured missing denylist still silently disables name checks

- **Location:** `gate/scrub.py:324-334`
- **Repro:** call `load_denylist('/tmp/nonexistent-parent-xyz/denylist')` where the parent exists but the file does not; it warns and returns `[]`. A typo in a configured path therefore continues with no project-name defense.
- **Fix:** distinguish a deliberately optional file from a configured path; raise on `FileNotFoundError` and `PermissionError` for configured paths. Do not use `Path.stat()` as an access check.

### Medium — zero-round budget blocks without an audit record

- **Location:** `gate/pipeline.py:118-119`
- **Repro:** `run(draft, ..., max_rounds=0)` returns blocked before any audit invocation. The prior raw-draft audit defect is removed (no raw value is logged), but this branch loses the required local decision trace.
- **Fix:** audit a validated/scrubbed snapshot before returning, with failures propagating.

### Low — ISO date exemption may be bypassed by current scrub shape

- **Location:** `gate/scrub.py:382`
- **Repro:** compare scrub of ordinary prose containing `2026-11-04` with the corpus’s expected behavior; exemption only applies when the matched span exactly matches `_DATE`.
- **Fix:** retain the explicit date exemption and add/keep corpus coverage against adjacent punctuation and prose.

## Verified as sound

- `gate/pipeline.py:126-132, 225-232`: audit payloads for scrub stages contain scrubbed data; raw spans are not placed in audit metadata.
- `gate/pipeline.py:141-143, 264-268`: mod and approval failures fail closed; approval only accepts literal `True`.
- `gate/pipeline.py:250-282` and `gate/cloud.py:181-191`: canonical JSON is frozen before approval, cloud receives an `ApprovedRequest`, and cloud verifies its digest before deriving the prompt from those exact bytes.
- `gate/pipeline.py:281-282`: send audit is before cloud invocation and audit exceptions are not swallowed.
- `gate/scrub.py:197-255`: canonicalization covers NFKC, format characters, HTML/percent encodings, and common defanged separators; matched offsets map back to original text.
- `gate/mod.py:115-125`: malformed/unreachable mod responses fail closed.
- `gate/approve.py:11-33`: non-TTY and input errors deny by default.
- No raw invented secret was observed in the checked scrub outputs or audit payload paths. `tests/FINDINGS.md` documents remaining detector gaps; the current source appears to have fixed the previously listed credential-label and several normalization cases, but the report has not been rerun here.
