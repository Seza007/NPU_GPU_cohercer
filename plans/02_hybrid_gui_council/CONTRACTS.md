# Contracts for parallel agents

Source plan: `Local Admin Agent — Build Plan.md`. **Read it. Never edit it or tick its checkboxes.**

## Hard rules (every agent)
1. **Directory ownership.** Write only inside your own package dir (table below). Read anything in this project. Never write to `common/`, `CONTRACTS.md`, or the plan. If you need a change in `common/`, say so in your final report.
2. **Privacy.** Read nothing outside this project directory (no other repos, `$HOME` notes, dotfiles). All fixtures, queries, names and contrastive pairs must be **invented/synthetic**. The denylist ships as an empty template. The user fills it in locally.
3. **No system changes.** No sudo or pacman/yay. Don't run kernel cmdline, sysctl, swap, zram, ryzenadj or `systemctl` changes on this machine. Write scripts/units and document them; never apply them.
4. **No hardware runs or big downloads.** No model weights, no llama.cpp builds, no `flm run`. Mock the OpenAI-compatible endpoints in tests (stdlib `http.server` fake or injected client).
5. **Stack.** Python 3.14, **stdlib only** (no pip installs). Tests use `unittest`, run from the project root:
   `python3 -m unittest discover -s <pkg>/tests -t .`
   Shell scripts: bash with `set -euo pipefail`, and they must pass `bash -n`.
6. Import shared things from `common`: `from common.config import load`, `from common.schemas import OutboundRequest, ModVerdict, OUTBOUND_JSON_SCHEMA, MOD_VERDICT_JSON_SCHEMA, SchemaError`. Don't redefine schemas, ports or paths.
7. Each package has `README.md` (what it is, how to run it, which plan checkboxes it covers, what the user must run on hardware) plus `tests/`. Add `__init__.py` in the package and in `tests/`.
8. Skip the research track (NPU prefill into llama.cpp). It's gated on benchmark gate 1.

## Package ownership
| Dir | Plan phase | Scope |
|---|---|---|
| `setup/` | 0 | BIOS checklist; kernel cmdline snippet; zram-generator conf + swapfile script; sysctl drop-in; user-slice cap; NPU checks (memlock limits.d, IOMMU, `flm validate`); ryzenadj 25 W systemd unit; `verify.sh` that checks the Phase 0 exit test read-only |
| `bench/` | 1 | wrappers around llama-bench / flm / sensors that write JSON results; `report.py` that fills the benchmark-log table (markdown) and evaluates decision gates 1–4 from the JSON |
| `brain/` | 2 | `llama-server` systemd user unit (flags from the plan, MemorySwapMax=0, OOMScoreAdjust=-900); opencode + Qwen Code configs pointing at `[brain]`; minimal OpenAI-tools client; `toolcall_harness.py` running ls/read/edit tasks N=20 in a temp sandbox and reporting the success rate |
| `memory/` | 3 | RAG: chunker + sqlite index + cosine search, embeddings via `[npu].embed_model` at `/embeddings`; `project_state.md` append API; stable-prefix prompt builder; compaction at ~70% context; tool/log output truncation |
| `gate/` | 4 | Deterministic scrub (IPs, paths, emails, hostnames, part numbers, denylist); GBNF grammar + JSON-schema `response_format` for OutboundRequest; mod client (NPU) returning ModVerdict; pipeline: scrub → mod → leaky? bounce : scrub → approval → cloud; approval CLI; cloud client sends only the sanitized request. Uses `hands.audit` if present, otherwise an injected logger |
| `eval/` | 4–5 | 50+ synthetic queries (leaky + clean, labelled, invented projects); leak-rate and over-clean-rate metrics against the gate pipeline (mocked models by default, real endpoints via flag); compare-two-runs report |
| `cvector/` | 5 | 50–100 synthetic contrastive pairs (leaky vs generic) in llama-cvector-generator's positive/negative file format; generation + scale-sweep scripts; optional bake-in notes |
| `hands/` | 6 | Tool allowlist and runner; destructive-command classifier needing approval; `audit.py` append-only JSONL outbound log (format in `common/schemas.py`) |

## Shared files (orchestrator-owned)
- `common/config.toml`: endpoints, models, paths
- `common/config.py`: `load()`
- `common/schemas.py`: OutboundRequest, ModVerdict, JSON schemas, audit line format
