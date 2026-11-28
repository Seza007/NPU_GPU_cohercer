# gate — Privacy gate (Phase 4)

The gate ensures nothing raw leaves the laptop. It sanitizes outbound
requests, runs them past a local NPU mod, bounces leaky requests back to
the brain, and only sends approved, re-scrubbed requests to the cloud.

## Modules

- `scrub.py` — deterministic detectors (IPs, paths, emails, hostnames,
  part numbers, hex/tokens/UUIDs, denylist) with typed placeholders.
- `grammar.gbnf` — GBNF grammar forcing exactly the OutboundRequest shape.
- `brain_request.py` — ask the brain for an `OutboundRequest` via GBNF or
  `response_format: json_schema`.
- `mod.py` — client for the NPU mod; malformed replies fail closed.
- `pipeline.py` — `run(draft, *, mod, approve, cloud, denylist, audit=default,
  rebrief=None, max_rounds=2) -> PipelineResult`.
- `approve.py` — terminal approval CLI; requires typing exactly `yes`.
- `cloud.py` — OpenAI-compatible cloud client; only accepts `ApprovedRequest`.

## Privacy behavior and limits

- Scrub #1 redacts deterministic matches before the mod sees the request. A
  clean mod verdict proceeds with that redacted request. A leaky verdict
  bounces to `rebrief`; exhausting `max_rounds` blocks.
- Scrub #2 runs on the selected rewrite. Any new match blocks the request.
  The surviving request is frozen as canonical JSON (`OutboundRequest.to_json()`)
  before approval. The approver receives a separate copy built from those bytes;
  mutating the copy cannot change what is sent. Only an exact `True` from the
  approver approves; an exception or any other value denies.
- The pipeline wraps the frozen bytes in a pipeline-issued, immutable
  `ApprovedRequest`. It stores a SHA-256 of those bytes, and `cloud.send`
  re-checks the hash before building the prompt. The `sent` audit record
  includes the same SHA-256.
- `PipelineResult.scrub_hits` holds `ScrubHit(start, end, category)` only. The
  matched text is never kept, so `repr(result)` contains no raw values.
- Audit writes before send are not caught. If any raises, the exception
  propagates and cloud is not called.
- Fail-closed: a mod exception, a malformed verdict, or a verdict with a
  non-request rewrite counts as leaky. A rebrief exception or a non-request
  rebrief result blocks. An approval exception denies. A non-TTY stdin denies.
- Cloud receives one user message containing a fixed generic instruction and
  only the approved request fields. It receives no project system prompt.
- Cloud errors report HTTP status only; they never include the reply body or
  the API key. A reply that is not a JSON object is an error, and a reply over
  1 MiB is rejected unread past the cap. The NPU mod and the gate's brain
  transport are bounded the same way.
- Audit defaults to `hands.audit.default_audit`. Tests inject a sink or patch
  that function, so they never write to the configured user audit path. Audit
  request fields contain scrubbed snapshots; raw detected values are not logged.
- The scrubber is deterministic, not a proof of privacy. Unknown names need
  a maintained local denylist. Novel encodings, encryption, semantic
  references, or identifiers not covered by the rules can pass. Hostnames,
  URLs, paths, denylist variants and long key-like tokens can be redacted
  broadly; this can reduce useful context. The regression suite preserves
  AXI4, FIFO, CDC, I2C, DDR4, PCIe Gen3, HTTP/2, UTF-8, x86_64, 3.14 and
  v1.2.3.

## Performance and scaling

- Fast-path ASCII canonicalization: skips HTML unescaping, percent-decoding,
  and Unicode NFKC/confusable normalization passes when the input text is pure
  ASCII without `%`, `&`, `[.]`, or defanged token patterns.
- Zero-allocation identity offset maps (`_IdentityMap`): replaces per-character
  `tuple` allocations on clean/ASCII text, reducing peak `tracemalloc` overhead
  from >240 MiB down to ~1 MiB on 1 MiB workloads.
- Compiled pattern caching & selective execution: patterns for HTML entities,
  percent encoding, and denylists are compiled once at module level or cached via
  `lru_cache`. Inapplicable detector passes (e.g. email/URL/IP/path) are short-circuited
  when required delimiter characters (`@`, `://`, `.`, `/`, `:`) are absent.
- ReDoS mitigation: repetition limits on domain labels and path segments prevent
  polynomial/exponential backtracking on adversarial inputs (`'a'*100000`, `a.a.a.`, `////`),
  ensuring scrub operations complete in <0.5 s.

## Run tests

```bash
python3 -m unittest discover -s gate/tests -t .
```

## Plan checkboxes covered

Phase 4:
- [x] Brain writes outbound requests through a JSON schema/GBNF grammar.
- [x] Deterministic scrub with denylist.
- [x] Mod client returning constrained JSON.
- [x] Leaky → bounce → scrub again → approval → cloud.
- [x] Cloud advisor receives only a sanitized, generic prompt.

## Known gaps

- `brain_request.py` reuses `brain.client.post_json` for the same
  OpenAI-compatible transport as the brain package. `mod.py` uses stdlib
  `http.client`; no external libraries are used.
- The GBNF grammar forbids escaped quotes/backslashes to keep length
  constraints simple; the schema validation still accepts normal strings.
- No real HTTP server or model is contacted by the test suite.
- Python's private capability is an in-process guardrail, not protection
  against hostile code already executing in the same interpreter. A forged
  object that carries a valid capability but no stored digest skips the hash
  check; the pipeline never produces one.
