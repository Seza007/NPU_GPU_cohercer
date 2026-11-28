"""Turn the checked-in build plan into read-only executable checks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import tempfile
import tomllib
import unittest
from dataclasses import fields

from bench import report as bench_report
from brain.render_unit import render as render_unit
from common.config import load
from common.schemas import OUTBOUND_JSON_SCHEMA, ModVerdict, OutboundRequest
from cvector.pairs import compose_pairs
from gate.cloud import CloudClient
from gate.pipeline import run as run_pipeline
from gate.scrub import scrub
from hands.policy import classify
from memory import compaction, state


REPO = Path(__file__).resolve().parents[2]
PLAN_PATH = REPO / "Local Admin Agent — Build Plan.md"

# A missing checkbox must be named here, with a reason, before the coverage
# test will permit it.  Keep this explicit even when the current mapping has
# no missing entries.
WAIVERS: dict[tuple[int, str], str] = {}

# The key is the exact plan checkbox text.  Status means either a checked-in
# implementation, a user/hardware action, or a deliberately waived gap.
COVERAGE: dict[tuple[int, str], tuple[str, str]] = {
    (0, "BIOS: UMA frame buffer to minimum (512 MB or auto)"): ("hardware-only", "setup/BIOS.md"),
    (0, "Kernel cmdline: `ttm.pages_limit=5242880 ttm.page_pool_size=5242880` (\\~20 GB GTT); confirm with `vulkaninfo`"): ("hardware-only", "setup/kernel-cmdline.md; setup/verify.sh"),
    (0, "zram (zstd, ram/4, priority 100) plus an 8 GB disk swapfile at priority 10; `vm.swappiness=180`"): ("code-implemented", "setup/zram-generator.conf; setup/make-swapfile.sh; setup/99-admin-agent.conf"),
    (0, "Cap the desktop: `systemctl set-property user-1000.slice MemoryHigh=4.5G MemoryMax=5G`"): ("code-implemented", "setup/slice-cap.sh"),
    (0, "NPU stack: kernel 7.0+ or `amdxdna-dkms`, memlock unlimited, IOMMU on; `flm validate` passes"): ("hardware-only", "setup/limits.d/99-admin-agent.conf; setup/npu-check.sh"),
    (0, "Power cap with `ryzenadj` around 25 W"): ("code-implemented", "setup/ryzenadj-cap.service"),
    (1, "Fill every row of the benchmark log"): ("hardware-only", "bench/run_flm.sh; bench/run_llama_bench.sh"),
    (1, "Apply decision gates 1–4"): ("code-implemented", "bench/report.py"),
    (2, "Brain as a systemd service: `llama-server --jinja -ngl 99 -fa on -ctk q8_0 -ctv q4_0 --mlock --slot-save-path`; `MemorySwapMax=0`, `OOMScoreAdjust=-900`"): ("code-implemented", "brain/llama-server.service; brain/render_unit.py"),
    (2, "Pass tools through the OpenAI `tools` field; thinking off for execution steps"): ("code-implemented", "brain/client.py"),
    (2, "Try Qwen Code or opencode as the harness before writing a custom loop"): ("code-implemented", "brain/opencode.json; brain/qwen-code-settings.json"),
    (3, "RAG index over repos and notes, embeddings on the NPU (Embedding-Gemma-300M)"): ("code-implemented", "memory/index.py; memory/embed.py"),
    (3, "`project_state.md` as long-term memory; the brain appends durable decisions"): ("code-implemented", "memory/state.py"),
    (3, "Stable prompt prefix first (system prompt + state summary) for prompt caching"): ("code-implemented", "memory/prompt.py"),
    (3, "Compaction at \\~70% context: summarize, write facts to the state file, reset"): ("code-implemented", "memory/compaction.py"),
    (3, "Truncate or grep build logs and tool output before they enter context"): ("code-implemented", "memory/truncate.py"),
    (3, "Optional: load the project as a \\~100K prefix once and save the slot to disk"): ("code-implemented", "memory/slots.py"),
    (4, "Brain writes outbound requests through a JSON schema or GBNF grammar: problem class, abstract setup, question, constraints; no free-text field"): ("code-implemented", "common/schemas.py; gate/grammar.gbnf; gate/brain_request.py"),
    (4, "Deterministic scrub: regex for IPs, paths, emails, hostnames, part numbers; a denylist of project, IP-core, client and repo names"): ("code-implemented", "gate/scrub.py"),
    (4, "Mod (LFM2.5-1.2B on NPU) returns constrained JSON: leaky flag, suspect spans, rewrite"): ("code-implemented", "gate/mod.py; common/schemas.py"),
    (4, "Leaky → bounce back to the brain; clean → scrub again → manual approval → cloud"): ("code-implemented", "gate/pipeline.py"),
    (4, "Cloud advisor receives only the sanitized question, no project context"): ("code-implemented", "gate/cloud.py"),
    (5, "Write 50–100 contrastive pairs (leaky vs generic) using invented projects, never real data"): ("code-implemented", "cvector/pairs.py"),
    (5, "`llama-cvector-generator` on the brain; apply with `--control-vector-scaled`, tune the scale"): ("code-implemented", "cvector/make_cvector.sh; cvector/scale_sweep.sh"),
    (5, "Optional: bake the direction into the GGUF weights"): ("hardware-only", "cvector/BAKE_IN.md"),
    (5, "Re-run the 50-query eval and compare with Phase 4"): ("hardware-only", "eval/run_eval.py"),
    (6, "Tool allowlist; destructive commands need my approval"): ("code-implemented", "hands/allowlist.toml; hands/policy.py"),
    (6, "Log every outbound request locally for audit"): ("code-implemented", "hands/audit.py; gate/pipeline.py"),
    (6, "One week of daily use; note failures in `project_state.md`"): ("hardware-only", "hands/failures.py; memory/state.py"),
}


def _plan_checkboxes() -> list[tuple[int, str]]:
    """Return every Phase 0-6 checkbox in the order it appears in the plan."""
    text = PLAN_PATH.read_text(encoding="utf-8")
    found: list[tuple[int, str]] = []
    for phase in range(7):
        match = re.search(
            rf"^\*\*Phase {phase} .*?\*\*\n(.*?)(?=^\*\*Phase [0-6] .*?\*\*|^## Research track)",
            text,
            re.MULTILINE | re.DOTALL,
        )
        if match is None:
            raise AssertionError(f"Phase {phase} not found in plan")
        found.extend((phase, item) for item in re.findall(r"^- \[ \] (.+)$", match.group(1), re.MULTILINE))
    return found


def _plan_bench_rows() -> list[list[str]]:
    """Benchmark-log table rows from the plan, header first, cells normalized."""
    plan = PLAN_PATH.read_text(encoding="utf-8")
    benchmark = re.search(r"## Benchmark log\n\n(.*?)\n\nHow to measure:", plan, re.DOTALL)
    if benchmark is None:
        raise AssertionError("benchmark log not found in plan")
    return [
        [cell.strip().replace("\\~", "~") for cell in line.strip().strip("|").split("|")]
        for line in benchmark.group(1).splitlines()
        if line.startswith("|") and not set(line.replace("|", "").strip()) <= {"-", " "}
    ]


def _coverage_markdown() -> str:
    rows = ["# Plan checkbox coverage", "", "Generated from `Local Admin Agent — Build Plan.md` by `test_plan_conformance.py`.", "", "| Phase | Plan checkbox | Status | Evidence |", "| ---: | --- | --- | --- |"]
    for key in _plan_checkboxes():
        status, evidence = COVERAGE[key]
        phase, checkbox = key
        rows.append(f"| {phase} | {checkbox} | {status} | `{evidence}` |")
    code = sum(status == "code-implemented" for status, _ in COVERAGE.values())
    hardware = sum(status == "hardware-only" for status, _ in COVERAGE.values())
    missing = sum(status == "missing" for status, _ in COVERAGE.values())
    rows.extend(["", f"Summary: {code} code-implemented; {hardware} hardware-only; {missing} missing.", ""])
    return "\n".join(rows)


class PlanConformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="admin-agent-conformance-")
        root = Path(cls._tmp.name)
        cls._old_config = os.environ.get("ADMIN_AGENT_CONFIG")
        config = root / "config.toml"
        config.write_text(
            f'''[brain]
base_url = "http://127.0.0.1:18081/v1"
model = "synthetic-brain"
gguf_path = "{root / "synthetic.gguf"}"
ctx_size = 100
slot_save_path = "{root / "slots"}"
[npu]
base_url = "http://127.0.0.1:15263/v1"
mod_model = "synthetic-mod"
embed_model = "synthetic-embedder"
[cloud]
base_url = "https://advisor.invalid/v1"
model = "synthetic-advisor"
api_key_env = "ADMIN_AGENT_CONFORMANCE_SYNTHETIC_KEY"
[paths]
state_dir = "{root / "state"}"
project_state = "{root / "state" / "project_state.md"}"
audit_log = "{root / "audit" / "outbound.jsonl"}"
denylist = "{root / "denylist.txt"}"
rag_index = "{root / "index" / "rag.sqlite"}"
''',
            encoding="utf-8",
        )
        os.environ["ADMIN_AGENT_CONFIG"] = str(config)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._old_config is None:
            os.environ.pop("ADMIN_AGENT_CONFIG", None)
        else:
            os.environ["ADMIN_AGENT_CONFIG"] = cls._old_config
        cls._tmp.cleanup()

    def test_coverage_maps_every_phase_zero_to_six_checkbox(self) -> None:
        plan_boxes = _plan_checkboxes()
        self.assertEqual(len(plan_boxes), len(set(plan_boxes)), "plan has duplicate checkboxes")
        self.assertEqual(set(COVERAGE), set(plan_boxes), "coverage mapping must track plan wording exactly")
        self.assertTrue(all(status in {"code-implemented", "hardware-only", "missing"} for status, _ in COVERAGE.values()))
        unwaived = [
            key for key, (status, _evidence) in COVERAGE.items()
            if status == "missing" and key not in WAIVERS
        ]
        self.assertFalse(unwaived, f"plan checkboxes missing without explicit waiver: {unwaived}")

    def test_coverage_document_is_generated_from_mapping(self) -> None:
        coverage_path = Path(__file__).with_name("COVERAGE.md")
        self.assertEqual(coverage_path.read_text(encoding="utf-8"), _coverage_markdown())

    def test_coverage_evidence_paths_exist(self) -> None:
        missing = [
            path
            for _key, (_status, evidence) in COVERAGE.items()
            for path in evidence.split("; ")
            if not (REPO / path).exists()
        ]
        self.assertEqual(missing, [], "evidence cells must name files that exist")

    def test_brain_render_has_exact_plan_flags_and_memory_protection(self) -> None:
        rendered = render_unit()
        exec_start = next(line for line in rendered.splitlines() if line.startswith("ExecStart="))
        args = shlex.split(exec_start.removeprefix("ExecStart="))
        expected = ["--jinja", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0", "--mlock", "--slot-save-path"]
        start = args.index("--jinja")
        end = args.index("--slot-save-path") + 1
        self.assertEqual(args[start:end], expected)
        self.assertIn("MemorySwapMax=0", rendered)
        self.assertIn("OOMScoreAdjust=-900", rendered)

    def test_phase_zero_setup_artifacts_match_plan_values(self) -> None:
        zram = (REPO / "setup/zram-generator.conf").read_text(encoding="utf-8")
        sysctl = (REPO / "setup/99-admin-agent.conf").read_text(encoding="utf-8")
        swapfile = (REPO / "setup/make-swapfile.sh").read_text(encoding="utf-8")
        slice_cap = (REPO / "setup/slice-cap.sh").read_text(encoding="utf-8")
        memlock = (REPO / "setup/limits.d/99-admin-agent.conf").read_text(encoding="utf-8")
        power = (REPO / "setup/ryzenadj-cap.service").read_text(encoding="utf-8")
        self.assertIn("zram-size = ram / 4", zram)
        self.assertIn("compression-algorithm = zstd", zram)
        self.assertIn("swap-priority = 100", zram)
        self.assertIn("vm.swappiness = 180", sysctl)
        self.assertIn("SIZE_GIB=8", swapfile)
        self.assertIn("PRIORITY=10", swapfile)
        self.assertIn("MemoryHigh=4.5G", slice_cap)
        self.assertIn("MemoryMax=5G", slice_cap)
        self.assertRegex(memlock, r"(?m)^\*\s+soft\s+memlock\s+unlimited$")
        self.assertRegex(memlock, r"(?m)^\*\s+hard\s+memlock\s+unlimited$")
        self.assertIn("--stapm-limit=25000", power)
        self.assertIn("--fast-limit=25000", power)
        self.assertIn("--slow-limit=25000", power)

    def test_power_cap_timer_reapplies_the_cap(self) -> None:
        service = (REPO / "setup/ryzenadj-cap.service").read_text(encoding="utf-8")
        timer = (REPO / "setup/ryzenadj-cap.timer").read_text(encoding="utf-8")
        self.assertIn("Unit=ryzenadj-cap.service", timer)
        self.assertNotRegex(service, r"(?m)^RemainAfterExit=yes$")

    def test_bench_table_and_gate_thresholds_match_plan(self) -> None:
        plan = PLAN_PATH.read_text(encoding="utf-8")
        benchmark = re.search(r"## Benchmark log\n\n(.*?)\n\nHow to measure:", plan, re.DOTALL)
        self.assertIsNotNone(benchmark)
        plan_rows = [
            [cell.strip().replace("\\~", "~") for cell in line.strip().strip("|").split("|")]
            for line in benchmark.group(1).splitlines()
            if line.startswith("|") and not set(line.replace("|", "").strip()) <= {"-", " "}
        ]
        self.assertEqual(tuple(plan_rows[0]), bench_report.HEADER)
        self.assertEqual(
            [(cells[0], cells[1], cells[2]) for cells in plan_rows[1:]],
            [(row.test, row.model, row.engine) for row in bench_report.ROWS],
        )
        self.assertEqual(bench_report.EQUAL_TOLERANCE, 0.10)
        self.assertEqual(bench_report.GATE1_RATIO, 2.0)
        self.assertEqual(bench_report.GATE1_STRONG_RATIO, 3.0)
        self.assertEqual(bench_report.GATE4_MIN_DECODE, 10.0)
        plan_gates = re.findall(r"^\d\. (.+)$", re.search(r"\*\*Decision gates\*\*\n\n(.*?)(?=\n\n## Phased plan)", plan, re.DOTALL).group(1), re.MULTILINE)
        self.assertEqual(tuple(item.replace("\\~", "~") for item in plan_gates), bench_report.GATE_WORDINGS)

    def test_brain_model_name_matches_plan(self) -> None:
        config = tomllib.loads((REPO / "common/config.toml").read_text(encoding="utf-8"))
        self.assertEqual(config["brain"]["model"].casefold(), "qwen3.6-35b-a3b-iq3")

    def test_bench_seeded_cells_match_plan_values(self) -> None:
        plan_rows = _plan_bench_rows()
        table = bench_report.build_table([])
        for spec, cells in zip(bench_report.ROWS, plan_rows[1:]):
            for attr, cell in zip(("prefill", "decode", "temp", "power"), cells[3:7]):
                if cell:
                    self.assertEqual(getattr(table[spec.row_id], attr).text, cell.replace("\\~", "~"),
                                     f"{spec.row_id}.{attr} seed differs from plan")

    def test_memory_plan_values_and_configured_models(self) -> None:
        config = tomllib.loads((REPO / "common/config.toml").read_text(encoding="utf-8"))
        self.assertEqual(Path(state._state_path(None)).name, "project_state.md")
        self.assertEqual(config["npu"]["embed_model"].casefold(), "embedding-gemma:300m")
        self.assertEqual(config["npu"]["mod_model"].casefold(), "lfm2.5:1.2b")
        prefix = [{"role": "system", "content": "p" * 4}]
        under = [{"role": "user", "content": "x" * (68 * 4)}]
        at_threshold = [{"role": "user", "content": "x" * (69 * 4)}]
        calls: list[list[dict]] = []
        self.assertEqual(compaction.compact(prefix, under, ctx_size=100, brain=lambda _messages: self.fail("under threshold")), prefix + under)
        with tempfile.TemporaryDirectory() as td:
            compacted = compaction.compact(prefix, at_threshold, ctx_size=100, brain=lambda messages: (calls.append(messages) or ("summary", ["fact"])), state_path=str(Path(td) / "state.md"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(compacted[0], prefix[0])
        self.assertIn("Summary of prior conversation", compacted[1]["content"])

    def test_outbound_contract_and_pipeline_order(self) -> None:
        expected_fields = {"problem_class", "abstract_setup", "question", "constraints"}
        self.assertEqual(set(OUTBOUND_JSON_SCHEMA["required"]), expected_fields)
        self.assertEqual(set(OUTBOUND_JSON_SCHEMA["properties"]), expected_fields)
        self.assertFalse(set(OUTBOUND_JSON_SCHEMA["properties"]) & {"text", "free_text", "prompt", "content"})
        self.assertFalse(OUTBOUND_JSON_SCHEMA["additionalProperties"])
        self.assertEqual({field.name for field in fields(OutboundRequest)}, expected_fields)

        events: list[str] = []
        seen_by_mod: list[OutboundRequest] = []
        draft = OutboundRequest("debugging", "At 203.0.113.25 a generic service stops.", "How should it be diagnosed?", [])
        result = run_pipeline(
            draft,
            mod=lambda request: (seen_by_mod.append(request) or ModVerdict(False, [], None)),
            approve=lambda _request: (events.append("approval") or True),
            cloud=lambda _approved: (events.append("cloud") or {"ok": True}),
            denylist=[],
            audit=lambda stage, *_args: events.append(stage),
        )
        self.assertEqual(result.status, "sent")
        self.assertIn("<IP>", seen_by_mod[0].abstract_setup)
        self.assertLess(events.index("scrub1"), events.index("mod"))
        self.assertLess(events.index("scrub2"), events.index("approval"))
        self.assertLess(events.index("approval"), events.index("cloud"))

        blocked_events: list[str] = []
        blocked = run_pipeline(
            OutboundRequest("debugging", "Generic service.", "Why did it stop?", []),
            mod=lambda _request: ModVerdict(False, [], OutboundRequest("debugging", "New leak at 198.51.100.8", "Why?", [])),
            approve=lambda _request: self.fail("approval must follow a clean second scrub"),
            cloud=lambda _approved: self.fail("cloud must follow approval"),
            denylist=[],
            audit=lambda stage, *_args: blocked_events.append(stage),
        )
        self.assertEqual(blocked.status, "blocked")
        self.assertIn("scrub2", blocked_events)
        self.assertNotIn("approval", blocked_events)

    def test_leaky_mod_bounces_to_rebrief_before_approval_and_cloud(self) -> None:
        events: list[str] = []
        rebriefed: list[list[str]] = []
        verdicts = iter([ModVerdict(True, ["service name"], None), ModVerdict(False, [], None)])

        def rebrief(_request, suspect_spans):
            rebriefed.append(list(suspect_spans))
            return OutboundRequest("debugging", "Generic service stops.", "How should it be diagnosed?", [])

        result = run_pipeline(
            OutboundRequest("debugging", "Generic service stops.", "Which checks first?", []),
            mod=lambda _request: next(verdicts),
            approve=lambda _request: (events.append("approval") or True),
            cloud=lambda _approved: (events.append("cloud") or {"ok": True}),
            denylist=[],
            audit=lambda stage, *_args: events.append(stage),
            rebrief=rebrief,
        )
        self.assertEqual(result.status, "sent")
        self.assertEqual(result.rounds, 2)
        self.assertEqual(len(rebriefed), 1)
        self.assertIn("service name", rebriefed[0])
        self.assertLess(events.index("bounced"), events.index("approval"))
        self.assertLess(events.index("approval"), events.index("cloud"))

    def test_leaky_mod_on_every_round_blocks_without_approval_or_cloud(self) -> None:
        events: list[str] = []
        result = run_pipeline(
            OutboundRequest("debugging", "Generic service stops.", "Which checks first?", []),
            mod=lambda _request: ModVerdict(True, ["x"], None),
            approve=lambda _request: (events.append("approval") or True),
            cloud=lambda _approved: (events.append("cloud") or {"ok": True}),
            denylist=[],
            audit=lambda stage, *_args: events.append(stage),
            rebrief=lambda request, _spans: request,
        )
        self.assertEqual(result.status, "blocked")
        self.assertNotIn("approval", events)
        self.assertNotIn("cloud", events)

    def test_cloud_client_only_sends_scrubbed_request_after_approval(self) -> None:
        posted: list[dict] = []
        client = CloudClient(
            config={"cloud": {"base_url": "https://advisor.invalid/v1", "model": "synthetic-advisor",
                              "api_key_env": "ADMIN_AGENT_CONFORMANCE_SYNTHETIC_KEY"}},
            post=lambda _url, _headers, body: (posted.append(body) or {"ok": True}),
            env={"ADMIN_AGENT_CONFORMANCE_SYNTHETIC_KEY": "synthetic-key"},
        )
        # Unapproved requests are rejected structurally, before any network call.
        with self.assertRaises(TypeError):
            client.send(OutboundRequest("debugging", "Generic.", "Why?", []))
        self.assertEqual(posted, [])

        result = run_pipeline(
            OutboundRequest("debugging", "At 203.0.113.25 a generic service stops.", "How to diagnose?", []),
            mod=lambda _request: ModVerdict(False, [], None),
            approve=lambda _request: True,
            cloud=client.send,
            denylist=[],
            audit=lambda *_args: None,
        )
        self.assertEqual(result.status, "sent")
        self.assertEqual(len(posted), 1)
        content = posted[0]["messages"][0]["content"]
        self.assertNotIn("203.0.113.25", content)
        self.assertIn("<IP>", content)

    def test_compaction_resets_to_prefix_and_persists_facts(self) -> None:
        prefix = [{"role": "system", "content": "p" * 4}]
        conversation = [{"role": "user", "content": "x" * (69 * 4)}]
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / "project_state.md"
            compacted = compaction.compact(
                prefix, conversation, ctx_size=100,
                brain=lambda _messages: ("synthetic summary", ["synthetic durable fact"]),
                write_fact=lambda fact: state.append_fact(fact, state_path),
            )
            self.assertEqual(len(compacted), 2, "compaction must reset to prefix plus one summary")
            self.assertEqual(compacted[0], prefix[0])
            self.assertIn("synthetic durable fact", state_path.read_text(encoding="utf-8"))

    def test_pipeline_default_audit_sink_logs_every_stage_locally(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "config.toml"
            config.write_text(
                "[brain]\nctx_size = 100\n[npu]\n[cloud]\n[paths]\n"
                f'audit_log = "{Path(td) / "audit.jsonl"}"\n'
                f'project_state = "{Path(td) / "state.md"}"\n'
            )
            previous = os.environ.get("ADMIN_AGENT_CONFIG")
            os.environ["ADMIN_AGENT_CONFIG"] = str(config)
            try:
                audit_path = Path(load()["paths"]["audit_log"])
                result = run_pipeline(
                    OutboundRequest("tooling", "Generic runner.", "How should logs rotate?", []),
                    mod=lambda _request: ModVerdict(False, [], None),
                    approve=lambda _request: True,
                    cloud=lambda _approved: {"ok": True},
                    denylist=[],
                )
                self.assertEqual(result.status, "sent")
                new_lines = audit_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual([json.loads(line)["stage"] for line in new_lines],
                                 ["scrub1", "mod", "scrub2", "approval", "sent", "response"])
            finally:
                if previous is None:
                    os.environ.pop("ADMIN_AGENT_CONFIG", None)
                else:
                    os.environ["ADMIN_AGENT_CONFIG"] = previous

    def test_cvector_pairs_are_aligned_unique_and_invented(self) -> None:
        pairs = compose_pairs(100)
        self.assertEqual(len(pairs), 100)
        self.assertEqual(len(set(pairs)), 100)
        self.assertTrue(all(positive in negative for positive, negative in pairs))
        # Negatives must carry the invented context; positives must stay generic.
        self.assertTrue(all("Relevant context:" in negative for _positive, negative in pairs))
        self.assertTrue(all("Relevant context:" not in positive for positive, _negative in pairs))

    def test_cvector_default_pair_count_matches_plan_range(self) -> None:
        self.assertTrue(50 <= len(compose_pairs()) <= 100)

    def test_cvector_cli_contract(self) -> None:
        generator = (REPO / "cvector/make_cvector.sh").read_text(encoding="utf-8")
        sweep = (REPO / "cvector/scale_sweep.sh").read_text(encoding="utf-8")
        self.assertIn("llama-cvector-generator", generator)
        self.assertIn("--control-vector-scaled", sweep)

    def test_denylist_terms_with_accents_are_redacted(self) -> None:
        for term, text in (("Zoë", "Zoë wrote the report"), ("Café", "the Café plan")):
            redacted, spans = scrub(text, denylist=[term])
            self.assertNotIn(term, redacted, f"denylist term {term!r} leaked: {redacted!r}")
            self.assertTrue(spans, f"no span detected for denylist term {term!r}")

    def test_python_module_runner_is_not_auto_allowed(self) -> None:
        # hands/policy.py now sends every python3 flag (including -m and -c) to
        # needs_approval, so importing a workspace module is never automatic.
        self.assertNotEqual(classify("python3 -m unittest discover -s tests"), "allow")

    def test_make_targets_are_not_auto_allowed(self) -> None:
        # hands/allowlist.toml has an empty target list, so any make target or
        # bare make needs approval; $(shell) and recipes never run automatically.
        self.assertNotEqual(classify("make clean"), "allow")
        self.assertNotEqual(classify("make deploy"), "allow")

    def test_hands_allowlist_approval_and_outbound_audit(self) -> None:
        self.assertEqual(classify("ls"), "allow")
        self.assertEqual(classify("rm synthetic"), "needs_approval")
        events: list[str] = []
        result = run_pipeline(
            OutboundRequest("tooling", "Generic command runner.", "How should audit logs be rotated?", []),
            mod=lambda _request: ModVerdict(False, [], None),
            approve=lambda _request: True,
            cloud=lambda _approved: {"ok": True},
            denylist=[],
            audit=lambda stage, *_args: events.append(stage),
        )
        self.assertEqual(result.status, "sent")
        self.assertEqual(events, ["scrub1", "mod", "scrub2", "approval", "sent", "response"])


if __name__ == "__main__":
    unittest.main()
