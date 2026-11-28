# Local Admin Agent v1.0.0

Release date: 2026-11-05

This is the first release of the Local Admin Agent: a local-first admin agent
that keeps project context on the laptop, asks a local brain to do the work,
and sends only scrubbed, approved, generic questions to a cloud advisor. It
implements the software side of Phases 0–6 of
`Local Admin Agent — Build Plan.md`.

## What v1 includes

- **Phase 0 — `setup/`**: BIOS/kernel checklists; zram, swapfile, sysctl,
  user-slice cap, memlock, NPU checks, and a 25 W `ryzenadj` service/timer.
  `install.sh` is dry-run by default; `verify.sh` is a read-only Phase 0 exit
  check.
- **Phase 1 — `bench/`**: synthetic 8K prompt generation, llama-bench and FLM
  wrappers that save JSON results, sensor sampling, normalized parsers, and a
  benchmark report that evaluates decision gates 1–4.
- **Phase 2 — `brain/`**: `llama-server` user-unit template, renderer, dry-run
  installer, OpenCode/Qwen Code config renderers, a minimal OpenAI-compatible
  client with tool calls and thinking-off control, sandboxed file tools, and a
  20-attempts-per-task live reliability harness.
- **Phase 3 — `memory/`**: NPU embedding client, SQLite RAG index with a
  pre-warmed normalized-vector cache (`Index.warm()`, `warm=True`) and cosine
  search, append-only project state, stable prompt prefix, ~70% compaction
  (`compact(..., state_path=...)` writes durable facts to the state file
  directly), output truncation, KV-slot helpers, and a CLI.
- **Phase 4 — `gate/`**: schema/GBNF-constrained outbound requests,
  deterministic scrub with a single-pass trie (Aho-Corasick) denylist matcher,
  NPU mod client, fail-closed bounce/rebrief/approval pipeline, approval CLI,
  audited send boundary, and a cloud client that only accepts frozen,
  hash-verified approved bytes.
- **Phases 4–5 — `eval/`**: 64-case synthetic corpus, mock and local-real
  evaluation modes, leak/over-clean/bounce metrics, and two-run comparison.
- **Phase 5 — `cvector/`**: deterministic synthetic contrastive pairs,
  dry-run-by-default generation and scale-sweep scripts with control-vector
  syntax detection and port preflight, plus optional bake-in notes.
- **Phase 6 — `hands/`**: command allowlist and classifier, no-shell runner
  with a fixed child environment and git isolation, append-only hash-chained
  audit log, `audit_tail --verify`, and failure notes consumed by memory.
- **`common/`**: canonical configuration, loader validation, wire schemas,
  `OutboundRequest`, `ModVerdict`, and `SchemaError`.

The RAG index no longer pays a cold-start penalty. `Index.warm()` (also
reachable as `Index(..., warm=True)` and `search_index(..., warm=True)`) fills
the normalized-vector cache up front, and `PRAGMA data_version` invalidates it
when another connection commits, so the cache is rebuilt instead of serving
rows that were replaced or deleted. Measured p95 is ~17 ms on the 0.1-scale
corpus and ~122 ms at full scale, inside the 500 ms budget in `tests/scale/`.

All checked-in names, paths, addresses, queries, and pairs are synthetic. The
software is Python 3.14 stdlib only: no pip installs, model weights, hardware
runs, system changes, or cloud calls in the test path. The NPU-prefill research
track is not included; it is gated on benchmark decision gate 1.

## Known limits

### Hardware exit tests are yours to run

The automated suites are synthetic and mocked. Every phase exit test still
requires the target laptop, local models, and in some cases system changes.
Run them in order; do not start a phase until the previous exit test passes.

| Phase | Exit test you must run |
| --- | --- |
| 0 | `bash setup/install.sh --apply`, reboot, `bash setup/verify.sh` prints `PHASE 0: PASS`; confirm the desktop stays under the 5 GB slice with a browser open and the brain loaded. |
| 1 | Run all seven benchmark rows, then `python3 -m bench.report`; choose the brain model/quant and mark the hybrid track go or drop from gates 1–4. |
| 2 | Start the configured `llama-server` and run `python3 -m brain.toolcall_harness`; it must reach 60/60 (20 each for `ls`, `read`, `edit`). |
| 3 | Index the intended project/notes with the real NPU embedder and answer 10 project questions in a fresh session. |
| 4 | Run local real-mode eval on 50 of your own queries with your own denylist; review leak and over-clean rates. |
| 5 | Generate/apply a control vector and compare each scale with the Phase 4 report; leak rate should fall without over-clean rate rising. |
| 6 | Complete the plan's one-week daily-use test, approve destructive commands deliberately, and record failures in project state. |

`setup/install.sh --apply` and the phase commands above are user actions. The
build and test scripts in this release never apply system changes.

The Phase 0–6 hardware exit runs are being performed with a thermal guard:
`hw/thermal_guard.sh` aborts the run at 95 °C, and each run's output is kept
under `hw/logs/`. Do not disable the guard to get a phase over the line; a
run cut short by it is evidence about the cooling and power limits, not noise.

Some steps are root-only and must be run by you, not by an agent and not by
the build or test path: `sudo bash setup/install.sh --apply` and the 25 W
`ryzenadj` apply/re-apply actions (the `ryzenadj-cap` service and its timer).
The archive ships the unit, the oneshot script, and the timer; it never
executes them.

### No open product findings

`tests/FINDINGS.md` catalogues **42 findings; all 42 are fixed**, so this
release has **no open product findings** and **no active
`@unittest.expectedFailure` marker** under `tests/`. The document's own summary
line still says "41 of the 42 ... 1 remains open" with the 10,000-term denylist
item named; that snapshot predates the matcher rewrite below and should be read
that way. Two entries remain open as test/source assertion-shape notes, not
product defects: wrappers such as `busybox`/`awk`/`find` are never auto-allowed
(they return `needs_approval` rather than the `deny` the red team expects), and
the pipeline blocks a smuggled problem class with `status="blocked"` rather
than raising out of `run()`.

The former 10k-term denylist finding is fixed. `gate/scrub.py` builds one
Aho-Corasick trie per denylist and matches the folded text in a single pass;
ordinary alphanumeric terms are folded for leetspeak in place instead of
expanding into spelling variants, and the nodes are parallel lists rather than
per-node objects to keep memory bounded. A fresh
10,000-term list scans a request in ~0.06 s, and a 100,000-character term scans
in ~0.1 s under the 300 MiB address-space cap exercised by
`gate/tests/test_denylist_memory.py`; both are well inside the 2.0 s
interactive budget. Matching remains correct, including separator spellings and
leet forms.

### The audit chain has no external anchor

`hands/audit.py` hash-chains every record with the SHA-256 of the previous
record, and `AuditLog.verify()` / `python3 -m hands.audit_tail --verify`
detect partial edits by a later same-uid writer. This is tamper-evident
against accidental or partial modification, not against a same-uid actor who
rewrites the whole file and recomputes the chain. Anchor the log externally if
that threat matters: copy the latest record hash or the file off-host on a
schedule, or ship it to a write-once location.

### A missing denylist warns and continues

`gate.scrub.load_denylist` warns and names the configured path when the file
is genuinely missing, then returns an empty list. Name-based redaction is
therefore disabled until the file exists; the other deterministic detectors
still run. Other read errors (for example an unreadable directory) propagate
instead of silently disabling checks. Create the configured denylist before
relying on the gate:

```bash
mkdir -p ~/.config/admin-agent
$EDITOR ~/.config/admin-agent/denylist.txt
```

The repository ships `gate/denylist.example.txt` with invented terms and an
empty-looking template contract; copy it to the configured path and replace
the terms. Keep the real file local and untracked.

### Other documented limits

- Deterministic scrubbing is not a proof of privacy. Unknown names, novel
  encodings, encryption, semantic references, and identifiers absent from both
  the rules and the denylist can pass. The denylist is operator-maintained.
- The `ApprovedRequest` capability is an in-process guardrail, not protection
  against hostile code already running in the same interpreter.
- Prompt injection is not instruction-sanitized; the tests show that embedded
  secret classes are redacted, not that injected instructions are removed.
- Real-brain/model and Qwen Code/OpenCode schema compatibility must be checked
  against the versions installed on the laptop.
- Reports under `tests/security/` and `tests/fuzz/` predate the 2026-11-04 fix
  pass; their XFAIL/attack tables are historical. `tests/FINDINGS.md` is newer
  but still carries the pre-rewrite "one open" denylist summary, so read its
  open list against the fixed state described above rather than literally.

## Install

### From the release archive

The archive contains a top-level `local-admin-agent-1.0.0/` directory and
excludes `dist/`, `__pycache__`, `*.pyc`, `.git`, and local `*.sqlite`/`*.db`
files.

```bash
cd dist
sha256sum -c SHA256SUMS
tar -xzf local-admin-agent-1.0.0.tar.gz -C /path/to/parent
cd /path/to/parent/local-admin-agent-1.0.0
```

Requirements: Linux (the plan targets Arch Linux), Python 3.14, and the
external tools for the phase you are running (`llama.cpp`/`llama-server`,
`llama-bench`, FastFlowLM/Lemonade, `sensors`, `vulkan-tools`, `ryzenadj`).
There is no Python package to install; all modules are executed from the
project root with `python3 -m ...` or `bash <script>`.

### From source

```bash
bash build.sh
cd dist
sha256sum -c SHA256SUMS
```

`build.sh` applies `ulimit -v 4000000`, runs `bash run_tests.sh`, builds
`dist/local-admin-agent-1.0.0.tar.gz`, and writes `dist/SHA256SUMS`. It keeps
all temporary files inside the project and refuses to package if the suite
fails.

## Configure

1. Edit `common/config.toml` (or point `ADMIN_AGENT_CONFIG` at a copy) for the
   brain, NPU, cloud, and local paths.
2. Export the cloud API key named by `[cloud].api_key_env` when you actually
   want to use the cloud advisor. It is not needed for tests:
   `export ADMIN_AGENT_CLOUD_KEY=...`.
3. Create the local denylist at `[paths].denylist`.
4. Keep `[paths].state_dir`, `project_state`, `audit_log`, `rag_index`, and the
   slot path local and out of version control.

## Run

Verify the software:

```bash
bash run_tests.sh
```

Then follow `README.md` in phase order. Condensed entry points:

```bash
# Phase 0 (user-run system changes)
bash setup/install.sh --dry-run
bash setup/install.sh --apply
bash setup/verify.sh

# Phase 1
python3 -m bench.make_long_prompt --tokens 8192 -o /tmp/bench-long-prompt.txt
bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/bench-long-prompt.txt \
  --test baseline-npu --row baseline-npu --model-name Qwen3.5-4B --power-cap uncapped
# ...the remaining rows from README.md...
python3 -m bench.report

# Phase 2
python3 -m brain.toolcall_harness

# Phase 3
python3 -m memory.cli index --dir /path/to/project --dir /path/to/notes
python3 -m memory.cli search 'a question about the indexed project'
python3 -m memory.cli state show

# Phase 4
python3 -m eval.run_eval --mode real \
  --denylist eval/data/denylist.local.txt \
  --queries eval/data/queries.local.jsonl \
  --out eval/results/phase4-local.json

# Phase 5
python3 -m cvector.pairs --output-dir cvector/data --count 120 --seed 0
bash cvector/make_cvector.sh
bash cvector/scale_sweep.sh

# Phase 6
python3 -m hands.audit_tail --verify
```

`README.md` and each package's `README.md` have the full flags, hardware
prerequisites, dry-run/execute behavior, and local-only privacy guidance.
