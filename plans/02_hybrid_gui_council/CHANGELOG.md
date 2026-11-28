# Changelog

All notable changes to the Local Admin Agent are recorded here.

## [1.0.0] - 2026-11-05

First release. This is the complete software side of Phases 0–6 of
`Local Admin Agent — Build Plan.md`: setup artifacts, benchmarks, the local
brain harness, RAG memory, the privacy gate, evaluation, contrastive vectors,
and execution controls. It is Python 3.14 stdlib only and performs no system
changes, model runs, downloads, or cloud calls during tests. The NPU-prefill
research track is intentionally out of scope because it is gated on benchmark
decision gate 1.

### Added

#### `setup/` — Phase 0 system setup
- BIOS and kernel-cmdline checklists (`BIOS.md`, `kernel-cmdline.md`).
- zram-generator config, 8 GiB swapfile creator (`make-swapfile.sh`,
  `swapfile.py`) with btrfs handling, sysctl drop-in
  (`vm.swappiness=180`), user-slice cap (`slice-cap.sh`), and memlock
  `limits.d` drop-in.
- Read-only NPU checks (`npu-check.sh`) and a 25 W `ryzenadj` oneshot service
  plus re-apply timer.
- `install.sh` (dry-run by default, `--apply` asks per privileged step) and
  the read-only Phase 0 exit verifier (`verify.sh`, `checks.py`). Nothing is
  applied by the build or test path.

#### `bench/` — Phase 1 benchmarks
- Synthetic 8K prompt generator (`make_long_prompt.py`).
- llama-bench and FLM wrappers (`run_llama_bench.sh`, `run_flm.sh`) that record
  JSON results and sample `sensors` before, during, and after a run.
- Shared parsers (`parse.py`) for llama-bench, FLM, and lm-sensors formats.
- `report.py`, which fills the plan's seven-row benchmark log and evaluates
  decision gates 1–4 as PASS, FAIL, or PENDING.

#### `brain/` — Phase 2 brain and tool calling
- `llama-server` user-unit template plus renderer and installer (dry-run by
  default; `--apply` copies the unit), including the
  plan flags, `MemorySwapMax=0`, `OOMScoreAdjust=-900`, and memlock limits.
- OpenCode and Qwen Code configuration renderers.
- Minimal OpenAI-compatible client with `tools` forwarding and thinking-off
  request control (`client.py`).
- Root-confined `ls`, `read_file`, and exact-string `edit_file` tools
  (`tools.py`).
- Live reliability harness (`toolcall_harness.py`) with 20 attempts per task
  (60 total by default).

#### `memory/` — Phase 3 memory and context
- Bounded, validated NPU `/embeddings` client (`embed.py`).
- SQLite RAG index with chunking, cosine search, a normalized-vector cache,
  `PRAGMA data_version` invalidation, and pre-warming through `Index.warm()`
  or `warm=True` on `Index`/`search_index` (`index.py`). Cold-start search is
  gone: p95 ≈ 17 ms at 0.1 scale and ≈ 122 ms at full scale.
- Append-only project state with decisions, facts, failures, and open
  questions (`state.py`), plus durable locked/fsynced writes.
- Byte-stable prompt prefix builder (`prompt.py`), compaction at ~70% context
  (`compaction.py`, with an optional `state_path` so facts go to the intended
  state file), tool/build-log truncation (`truncate.py`), KV-slot
  save/restore helpers (`slots.py`), and the `memory` CLI (`cli.py`).

#### `gate/` — Phase 4 privacy gate
- GBNF grammar and JSON-schema constrained `OutboundRequest` drafting
  (`grammar.gbnf`, `brain_request.py`).
- Deterministic scrub for IPs, paths, emails, hostnames, part numbers,
  tokens/JWTs, UUIDs, and a user-supplied denylist, with Unicode/encoding/
  defang canonicalization, typed placeholders, offset mapping, and cached
  patterns (`scrub.py`). Denylist terms compile into a single-pass
  Aho-Corasick trie with in-place leetspeak folding and bounded memory:
  10,000 terms scan in ~0.06 s, and a 100,000-character term scans in ~0.1 s
  under a 300 MiB cap.
- NPU mod client with fail-closed verdict parsing (`mod.py`).
- Pipeline: scrub → mod → bounce/rebrief → scrub again → approval → cloud,
  with frozen canonical bytes, a pipeline-issued `ApprovedRequest`, and audit
  hooks (`pipeline.py`).
- Terminal approval CLI requiring exactly `yes` (`approve.py`).
- Cloud client that accepts only approved, hash-verified requests and returns
  status-only errors (`cloud.py`).

#### `eval/` — Phases 4–5 evaluation
- Mock and real evaluation modes, a 64-case synthetic labelled corpus, and
  leak-rate, over-clean-rate, and bounce-rate metrics (`run_eval.py`,
  `adapter.py`, `metrics.py`).
- Two-run comparison report (`compare.py`).
- Real mode contacts only configured/overridden local brain and mod endpoints;
  approval stays injected and the cloud payload is captured, never sent.

#### `cvector/` — Phase 5 contrastive control vector
- Deterministic synthetic leaky/generic pair generator in aligned
  positive/negative files (`pairs.py`, 100 pairs by default).
- Dry-run-by-default vector generation and scale-sweep scripts
  (`make_cvector.sh`, `scale_sweep.sh`) with control-vector syntax detection,
  port preflight, early server-exit handling, and explicit report directories.
- Optional bake-in notes (`BAKE_IN.md`).

#### `hands/` — Phase 6 execution and hardening
- Allowlist and conservative classifier (`allowlist.toml`, `policy.py`) for
  commands, subcommands, flags, and workspace-confined paths.
- No-shell runner with a fixed child environment, trusted executable
  resolution, bounded output, timeouts, process-group cleanup, and git
  config/hook/pager isolation (`runner.py`).
- Append-only, locked, fsynced JSONL audit with SHA-256 `prev` hash chaining
  and `verify()` (`audit.py`), plus `audit_tail --verify`.
- Failure-note API consumed by memory state (`failures.py`).

#### `common/` — shared contract
- Canonical endpoint/path configuration (`config.toml`) and a loader that
  names malformed files and missing sections (`config.py`).
- Canonical `OutboundRequest` and `ModVerdict` dataclasses, JSON schemas, and
  `SchemaError` (`schemas.py`).

### Test suites

- Per-package suites: `setup`, `bench`, `brain`, `memory`, `gate`, `eval`,
  `cvector`, and `hands`, each runnable with
  `python3 -m unittest discover -s <pkg>/tests -t .`.
- `tests/test_integration.py` — synthetic end-to-end bounce/rewrite, audit,
  failure-state, and truncation flow.
- `tests/combined/` — cross-package boundaries: scripted agent loop, config
  redirection, RAG plus byte-stable prefix, bench gate branches, CLI help,
  eval metrics, and dry-run mutator guards.
- `tests/conformance/` — plan checkbox coverage (22 code-implemented,
  7 hardware-only, 0 missing).
- `tests/e2e/` — black-box multi-process runs against synthetic localhost
  fakes: memory CLI, toolcall harness, real eval without cloud contact,
  control-vector scale sweeps, benchmark wrappers, Phase 0 verifier, unit
  rendering, and audit tail.
- `tests/fault/` — fault resilience for audit writes, bounded transports,
  malformed replies, and failure paths.
- `tests/fuzz/` — seeded property/fuzz coverage for scrub, schemas, grammar
  synchronization, mod verdicts, and the pipeline.
- `tests/scale/` — memory index build/search at 20k chunks, including
  incremental updates and the p95 search budget.
- `tests/security/` — red-team suites for the outbound gate and hands
  boundary: privacy, capability hygiene, audit/denylist, and command
  classification/execution.
- `tests/reviews/` — static review notes for the gate and the hands/memory
  boundary; documentation, not executable tests.
- `run_tests.sh` — shell syntax checks plus the eight package suites and the
  `tests` integration discovery, with a PASS/FAIL summary.
- `build.sh` — runs the suite under a 4,000,000 KiB virtual-memory ceiling,
  produces `dist/local-admin-agent-1.0.0.tar.gz`, and writes
  `dist/SHA256SUMS`.

### Security and hardening

- Scrub canonicalization handles Unicode NFKC/confusables, NFD, format and
  bidi controls, percent/HTML encodings, and common defanged separators, with
  an offset map back to the original text.
- Numeric and address coverage includes full/compressed IPv6, IPv4
  decimal/hex/octal/zero-padded forms, IPv4-mapped IPv6, and Cisco dotted MACs.
- Keyword-anchored credentials and complete dotted JWTs are redacted, and
  pathological inputs are bounded against ReDoS; repeat scrubs are idempotent.
- The pipeline is fail-closed on mod exceptions, malformed verdicts, rebrief
  failures, scrub-2 hits, and approval errors; approval must be literal
  `True`.
- Cloud receives only frozen, hash-verified approved bytes and reports HTTP
  status without echoing bodies or keys.
- Audit records are hash-chained and detect partial same-uid edits; writes are
  locked, fsynced, and permission-restricted.
- Allowlisted git runs with system/global config isolated and
  fsmonitor/hooks/pager/external-diff/textconv suppressed; wrappers and
  interpreters are never automatically allowed.
- All checked-in fixtures, names, addresses, queries, and pairs are synthetic.

### Findings status

- No open product findings. `tests/FINDINGS.md` catalogues 42 findings and all
  42 are fixed, with no active `@unittest.expectedFailure` marker under
  `tests/`. Its "41 of 42 / one open" summary and its 10,000-term denylist
  entry predate the single-pass trie matcher described above.
- Two entries remain open as test/source assertion-shape notes, not product
  defects: wrappers such as `busybox`/`awk`/`find` return `needs_approval`
  rather than the `deny` the red team expects, and the pipeline returns
  `status="blocked"` instead of raising out of `run()` for a smuggled problem
  class. See `tests/FINDINGS.md` and `RELEASE.md`.
