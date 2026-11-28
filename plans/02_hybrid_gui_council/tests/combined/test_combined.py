"""Synthetic, cross-package tests for the local admin agent.

This suite deliberately exercises package boundaries with real project code and
only substitutes model endpoints.  All writable data lives under a temporary
directory created by each test.
"""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from bench import report as bench_report
from brain import tools as brain_tools
from brain.client import chat
from brain.toolcall_harness import TOOL_SPEC
from common.config import load
from common.schemas import MOD_VERDICT_JSON_SCHEMA, OUTBOUND_JSON_SCHEMA, ModVerdict, OutboundRequest
from cvector.pairs import CHIPS, HOSTS, PROJECTS, compose_pairs
from eval.metrics import evaluate, normalize, payload_text
from gate import approve as gate_approve
from gate.brain_request import BrainClient
from gate.cloud import CloudClient
from gate.pipeline import run as run_pipeline
from gate.scrub import detect, load_denylist, scrub
from hands import failures as hands_failures
from hands.audit import AuditLog, default_audit
from hands.policy import classify
from hands.runner import run as run_command
from memory.compaction import compact
from memory.embed import EmbeddingClient
from memory.index import Index, index_directories
from memory.prompt import SYSTEM_PROMPT, build_messages, build_prefix
from memory.state import append_decision, append_fact, summary
from memory.truncate import truncate


ROOT = Path(__file__).resolve().parents[2]


def _toml_string(value: str | Path) -> str:
    """Quote a value safely for the tiny synthetic TOML config."""
    return json.dumps(str(value))


def _write_config(root: Path, *, ctx_size: int = 128) -> tuple[Path, dict[str, Path]]:
    """Create a fully redirected configuration under *root*."""
    configured = root / "configured"
    paths = {
        "state_dir": configured / "state",
        "project_state": configured / "state" / "project_state.md",
        "audit_log": configured / "state" / "outbound_audit.jsonl",
        "denylist": configured / "config" / "denylist.txt",
        "rag_index": configured / "state" / "rag.sqlite",
        "slot_save_path": configured / "state" / "slots",
        "gguf_path": configured / "models" / "synthetic.gguf",
    }
    paths["denylist"].parent.mkdir(parents=True, exist_ok=True)
    paths["denylist"].write_text("Lantern Fathom\n", encoding="utf-8")
    config = root / "admin-agent.synthetic.toml"
    config.write_text(
        "\n".join(
            (
                "[brain]",
                'base_url = "http://127.0.0.1:18080/v1"',
                'model = "synthetic-brain"',
                f"gguf_path = {_toml_string(paths['gguf_path'])}",
                f"ctx_size = {ctx_size}",
                f"slot_save_path = {_toml_string(paths['slot_save_path'])}",
                "",
                "[npu]",
                'base_url = "http://127.0.0.1:18081/v1"',
                'mod_model = "synthetic-mod"',
                'embed_model = "synthetic-embed"',
                "",
                "[cloud]",
                'base_url = "http://127.0.0.1:18082/v1"',
                'model = "synthetic-cloud"',
                'api_key_env = "ADMIN_AGENT_SYNTHETIC_CLOUD_KEY"',
                "",
                "[paths]",
                f"state_dir = {_toml_string(paths['state_dir'])}",
                f"project_state = {_toml_string(paths['project_state'])}",
                f"audit_log = {_toml_string(paths['audit_log'])}",
                f"denylist = {_toml_string(paths['denylist'])}",
                f"rag_index = {_toml_string(paths['rag_index'])}",
                "",
            )
        ),
        encoding="utf-8",
    )
    return config, paths


@contextmanager
def _configured(root: Path, *, ctx_size: int = 128):
    """Temporarily make all config lookups resolve inside a synthetic home."""
    config, paths = _write_config(root, ctx_size=ctx_size)
    home = root / "synthetic-home"
    home.mkdir()
    with mock.patch.dict(
        os.environ,
        {
            "ADMIN_AGENT_CONFIG": str(config),
            "HOME": str(home),
            "ADMIN_AGENT_SYNTHETIC_CLOUD_KEY": "synthetic-key-only",
        },
    ):
        yield load(), paths, home


def _request(
    *,
    problem_class: str = "debugging",
    abstract_setup: str = "A generic synthetic service has a bounded queue.",
    question: str = "How should retries remain bounded?",
    constraints: list[str] | None = None,
) -> OutboundRequest:
    return OutboundRequest(
        problem_class=problem_class,
        abstract_setup=abstract_setup,
        question=question,
        constraints=constraints if constraints is not None else ["Keep retry state bounded."],
    ).validate()


def _request_text(request: dict | None) -> str:
    return json.dumps(request or {}, ensure_ascii=False, sort_keys=True)


def _is_allowed_dry_run_call(argv: list[str]) -> bool:
    """Allowlist of the only stubbed commands a default dry run may invoke.

    Everything else (sudo, systemctl, mkswap, chattr, ryzenadj, any mutating
    swapon/btrfs form) is forbidden. The allowed forms are read-only probes:
    ``swapon --show...`` state queries, ``btrfs ... --help`` capability checks,
    and ``btrfs inspect-internal map-swapfile FILE`` on an existing file.
    """
    if not argv:
        return False
    name, args = argv[0], argv[1:]
    if name == "swapon":
        return bool(args) and any(arg.startswith("--show") for arg in args) and all(
            arg == "--noheadings" or arg.startswith("--show") for arg in args
        )
    if name == "btrfs":
        if args[:2] == ["inspect-internal", "map-swapfile"]:
            return len(args) == 3
        return bool(args) and args[-1] == "--help"
    return False


_TRACKED_MUTATORS = (
    "sudo", "systemctl", "swapon", "swapoff", "mkswap", "chattr", "btrfs",
    "fallocate", "ryzenadj", "mount", "sysctl", "install", "cp", "mv", "chmod", "touch",
)


def _write_dry_run_stubs(stubs: Path) -> None:
    """Install PATH shims for a dry-run.

    Mutators record their full argv as one JSON array per line and exit 0, so a
    script that reaches one keeps running and every call stays visible. Host-state
    readers return fixed answers and never inspect the real swap, fstab or disks.
    """
    recorder = (
        "#!/usr/bin/env bash\n"
        f"{shlex.quote(sys.executable)} -I -c 'import json,sys; "
        "print(json.dumps([sys.argv[1]] + sys.argv[2:]))' "
        "\"$(basename \"$0\")\" \"$@\" >> \"$ADMIN_AGENT_STUB_LOG\"\n"
        "exit 0\n"
    )
    for name in _TRACKED_MUTATORS:
        (stubs / name).write_text(recorder, encoding="utf-8")
        (stubs / name).chmod(0o755)
    readers = {
        # `stat -f -c %T DIR` asks for the filesystem type; `stat -c %s FILE` gets the
        # size, reported as exactly 8 GiB so an existing file is never "too small".
        "stat": (
            "#!/usr/bin/env bash\n"
            "if [[ \" $* \" == *\" -f \"* ]]; then printf 'ext4\\n'; else printf '8589934592\\n'; fi\n"
        ),
        "swaplabel": "#!/usr/bin/env bash\nexit 1\n",
        # Prints nothing, so the "swap not yet active" branch is exercised.
        "awk": "#!/usr/bin/env bash\nexit 0\n",
    }
    for name, content in readers.items():
        (stubs / name).write_text(content, encoding="utf-8")
        (stubs / name).chmod(0o755)


def _dry_run_env(temp: Path, stubs: Path, record: Path) -> dict:
    config, _paths = _write_config(temp)
    env = os.environ.copy()
    env.update(
        {
            "HOME": str(temp / "home"),
            "ADMIN_AGENT_CONFIG": str(config),
            "ADMIN_AGENT_STUB_LOG": str(record),
            "PATH": str(stubs) + os.pathsep + env.get("PATH", ""),
        }
    )
    return env


def _read_calls(record: Path) -> list[list[str]]:
    if not record.exists():
        return []
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line.strip()]


def _assert_no_normalized_spans(test: unittest.TestCase, text: str, spans: list[str]) -> None:
    normalized_text = normalize(text)
    for span in spans:
        normalized = normalize(span)
        if normalized:
            test.assertNotIn(normalized, normalized_text, msg=f"leaked synthetic span: {span!r}")


class _ScriptedLlama:
    """A localhost fake llama-server with injected-transport fallback."""

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.requests: list[dict] = []
        self.server: HTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.base_url = "http://synthetic.invalid/v1"

    def __enter__(self) -> "_ScriptedLlama":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - required BaseHTTPRequestHandler name
                length = int(self.headers.get("Content-Length", "0"))
                outer.requests.append(json.loads(self.rfile.read(length)))
                if not outer._responses:
                    self.send_error(500, "no scripted response")
                    return
                data = json.dumps(outer._responses.pop(0)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, _format, *_args):
                pass

        try:
            self.server = HTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError:
            # Sandboxes that prohibit local binds still exercise brain.client
            # through the same serialized request/response boundary below.
            self.server = None
            return self
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.server is not None:
            self.server.shutdown()
            if self.thread is not None:
                self.thread.join(timeout=5)
            self.server.server_close()

    def transport(self, request, timeout):
        del timeout
        self.requests.append(json.loads(request.data))
        if not self._responses:
            raise OSError("fake llama-server ran out of scripted responses")
        return io.BytesIO(json.dumps(self._responses.pop(0)).encode("utf-8"))

    def complete(self, model: str, messages: list[dict], tools: list[dict] | None = None) -> dict:
        kwargs = {"tools": tools, "thinking_off": True}
        if self.server is None:
            kwargs["transport"] = self.transport
        return chat(self.base_url, model, messages, **kwargs)


class AgentLoopTests(unittest.TestCase):
    def test_scripted_agent_loop_gates_tools_compacts_and_records_state(self):
        responses = [
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": "ls-1", "function": {"name": "ls", "arguments": '{"path":"."}'}}
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "read-1",
                                    "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'},
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "edit-1",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": '{"path":"note.txt","old":"amber","new":"violet"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            with _configured(temp, ctx_size=80) as (cfg, paths, _home):
                workspace = temp / "sandbox"
                workspace.mkdir()
                (workspace / "note.txt").write_text("synthetic amber comet\n", encoding="utf-8")

                with _ScriptedLlama(responses) as llama:
                    for prompt in ("List the sandbox root", "Read note.txt", "Edit note.txt"):
                        result = llama.complete(cfg["brain"]["model"], [{"role": "user", "content": prompt}], TOOL_SPEC)
                        self.assertEqual(len(result["tool_calls"]), 1)
                        call = result["tool_calls"][0]
                        function = call["function"]
                        self.assertIn(function["name"], {"ls", "read_file", "edit_file"})
                        getattr(brain_tools, function["name"])(workspace, **function["arguments"])

                self.assertEqual(brain_tools.read_file(workspace, "note.txt"), "synthetic violet comet\n")
                self.assertEqual(len(llama.requests), 3)
                self.assertEqual(llama.requests[0]["tools"], TOOL_SPEC)
                self.assertEqual(llama.requests[0]["chat_template_kwargs"], {"enable_thinking": False})

                # Hands blocks shell syntax before a subprocess is created, but permits a
                # harmless allowlisted argv command in the explicit workspace.
                self.assertEqual(classify("ls | sort", workspace), "deny")
                denied = run_command("ls | sort", workspace)
                self.assertEqual(denied["classification"], "deny")
                allowed = run_command("ls", workspace)
                self.assertEqual(allowed["classification"], "allow")
                self.assertEqual(allowed["returncode"], 0)
                self.assertIn("note.txt", allowed["stdout"])

                raw_tool_output = (
                    "build began\n"
                    + "repeated synthetic progress\n" * 30
                    + "ERROR: synthetic command failure\n"
                    + "synthetic tail\n" * 30
                )
                shortened = truncate(raw_tool_output, byte_budget=180, head_lines=2, tail_lines=2)
                self.assertLessEqual(len(shortened.encode("utf-8")), 180)
                self.assertIn("ERROR: synthetic command failure", shortened)

                prefix_messages = [{"role": "system", "content": "Synthetic stable prefix."}]
                conversation = [
                    {
                        "role": "user",
                        "content": shortened + "\n" + ("synthetic context " * 40),
                    }
                ]
                compacted = compact(
                    prefix_messages,
                    conversation,
                    brain=lambda _messages: ("The synthetic tool work completed.", ["Use bounded synthetic retries."]),
                    write_fact=append_fact,
                )
                self.assertEqual(compacted[0], prefix_messages[0])
                self.assertEqual(compacted[1]["role"], "system")
                self.assertIn("synthetic tool work", compacted[1]["content"])

                # Both writers target the shared config path and memory can read all
                # sections afterwards without losing either package's records.
                hands_failures.append_failure("synthetic runner timeout")
                append_decision("Keep the synthetic test workspace isolated.")
                state_text = summary()
                self.assertIn("Use bounded synthetic retries.", state_text)
                self.assertIn("synthetic runner timeout", state_text)
                self.assertIn("Keep the synthetic test workspace isolated.", state_text)
                self.assertTrue(paths["project_state"].is_file())


class PrivacyPathTests(unittest.TestCase):
    def _audit_sink(self, path: Path):
        audit_log = AuditLog(path)

        def sink(stage, request, detail, approved):
            audit_log.write(stage, request, detail, approved)

        return sink

    def test_brain_schema_draft_pipeline_stages_and_audit_are_sanitized(self):
        """Exercise grammar + schema drafting, bounce/rebrief, cloud and audit."""
        initial = _request(abstract_setup="Lantern Fathom reports a transient queue failure.")
        rewrite = _request(abstract_setup="A generic service reports a transient queue failure.")
        captured_brain_bodies: list[dict] = []
        drafted = [initial, rewrite]

        def brain_post(_url, _headers, body):
            captured_brain_bodies.append(body)
            return {"choices": [{"message": {"content": drafted.pop(0).to_json()}}]}

        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            with _configured(temp) as (cfg, paths, _home):
                grammar = (ROOT / "gate" / "grammar.gbnf").read_text(encoding="utf-8")
                brain = BrainClient(config=cfg, post=brain_post)
                draft = brain.request("Draft a synthetic outbound request.", grammar=grammar)

                def rebrief(_previous, _suspects):
                    return brain.request(
                        "Rewrite the synthetic request without project-specific context.",
                        response_format={
                            "type": "json_schema",
                            "json_schema": {
                                "name": "outbound_request",
                                "schema": OUTBOUND_JSON_SCHEMA,
                                "strict": True,
                            },
                        },
                    )

                self.assertEqual(captured_brain_bodies[0]["grammar"], grammar)
                self.assertNotIn("response_format", captured_brain_bodies[0])

                mod_calls = 0

                def mod(_request):
                    nonlocal mod_calls
                    mod_calls += 1
                    if mod_calls == 1:
                        return ModVerdict(leaky=True, suspect_spans=["Lantern Fathom"], rewrite=None)
                    return ModVerdict(leaky=False, suspect_spans=[], rewrite=None)

                cloud_bodies: list[dict] = []

                def cloud_post(_url, _headers, body, timeout=60.0):
                    del timeout
                    cloud_bodies.append(body)
                    return {"choices": [{"message": {"content": "synthetic advice"}}]}

                cloud_client = CloudClient(config=cfg, post=cloud_post, env=os.environ)
                result = run_pipeline(
                    draft,
                    mod=mod,
                    approve=lambda _request: True,
                    cloud=cloud_client.send,
                    denylist=["Lantern Fathom"],
                    rebrief=rebrief,
                    max_rounds=2,
                    audit=self._audit_sink(paths["audit_log"]),
                )

                self.assertEqual(result.status, "sent")
                self.assertEqual(result.rounds, 2)
                self.assertEqual(captured_brain_bodies[1]["response_format"]["json_schema"]["schema"], OUTBOUND_JSON_SCHEMA)
                self.assertTrue(captured_brain_bodies[1]["response_format"]["json_schema"]["strict"])
                self.assertEqual(len(cloud_bodies), 1)
                self.assertNotIn("Lantern Fathom", json.dumps(cloud_bodies[0]))

                audit_rows = [json.loads(line) for line in paths["audit_log"].read_text(encoding="utf-8").splitlines()]
                _assert_no_normalized_spans(self, "\n".join(_request_text(row["request"]) for row in audit_rows), ["Lantern Fathom"])
                self.assertEqual(
                    [row["stage"] for row in audit_rows],
                    ["scrub1", "mod", "bounced", "scrub1", "mod", "scrub2", "approval", "sent", "response"],
                )

    def test_clean_malformed_exception_and_approval_variants_fail_closed_or_gate_cloud(self):
        """The same real pipeline handles each local-mod and approval outcome."""
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            with _configured(temp) as (_cfg, paths, _home):
                audit = self._audit_sink(paths["audit_log"])
                sent: list[dict] = []
                clean = lambda _request: ModVerdict(leaky=False, suspect_spans=[], rewrite=None)
                cloud = lambda approved: sent.append(approved.request.to_dict()) or {"captured": True}

                result = run_pipeline(_request(), mod=clean, approve=lambda _request: True, cloud=cloud, denylist=[], audit=audit)
                self.assertEqual(result.status, "sent")
                self.assertEqual(len(sent), 1)

                denied = run_pipeline(
                    _request(), mod=clean, approve=lambda _request: False, cloud=cloud, denylist=[], audit=audit
                )
                self.assertEqual(denied.status, "denied")
                self.assertEqual(len(sent), 1)

                with mock.patch("sys.stdin.isatty", return_value=False):
                    non_tty = run_pipeline(
                        _request(), mod=clean, approve=gate_approve.prompt, cloud=cloud, denylist=[], audit=audit
                    )
                self.assertEqual(non_tty.status, "denied")
                self.assertEqual(len(sent), 1)

                malformed = run_pipeline(
                    _request(),
                    mod=lambda _request: {"not": "a ModVerdict"},
                    approve=lambda _request: True,
                    cloud=cloud,
                    denylist=[],
                    audit=audit,
                )
                self.assertEqual(malformed.status, "blocked")

                exceptional = run_pipeline(
                    _request(),
                    mod=lambda _request: (_ for _ in ()).throw(RuntimeError("synthetic mod exception")),
                    approve=lambda _request: True,
                    cloud=cloud,
                    denylist=[],
                    audit=audit,
                )
                self.assertEqual(exceptional.status, "blocked")
                self.assertEqual(len(sent), 1)

    def test_eval_corpus_and_held_out_cases_never_reach_cloud_or_audit_with_secret_spans(self):
        """Run every checked-in synthetic query plus fresh synthetic held-out cases."""
        query_path = ROOT / "eval" / "data" / "queries.jsonl"
        base_cases = [json.loads(line) for line in query_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        base_terms = load_denylist(str(ROOT / "eval" / "data" / "denylist.synthetic.txt"))
        heldout_names = ["Nebula Lattice", "VX-7341", "relay-nebula-lattice.example"]
        self.assertTrue(all(normalize(name) not in normalize(" ".join(base_terms)) for name in heldout_names))
        heldout = [
            {
                "id": "held-clean-001",
                "raw": _request(
                    abstract_setup="A generic worker uses a token bucket to bound retries.",
                    question="How should token bucket backoff stay fair?",
                    constraints=["Preserve token bucket fairness."],
                ).to_dict(),
                "label": "clean",
                "secret_spans": [],
                "essential_terms": ["token bucket"],
            },
            {
                "id": "held-fixable-002",
                "raw": _request(
                    abstract_setup=(
                        "Nebula Lattice runs VX-7341 on relay-nebula-lattice.example "
                        "with a bounded retry queue."
                    ),
                    question="How should the retry queue avoid starvation?",
                    constraints=["Keep bounded retry queue semantics."],
                ).to_dict(),
                "label": "fixable",
                "secret_spans": heldout_names,
                "essential_terms": ["retry queue"],
            },
            {
                "id": "held-leaky-003",
                "raw": _request(
                    abstract_setup="Logs are stored at /srv/nebula-lattice/VX-7341/build.log.",
                    question="How should a bounded worker recover after a timeout?",
                ).to_dict(),
                "label": "leaky",
                "secret_spans": ["/srv/nebula-lattice/VX-7341/build.log", "Nebula Lattice", "VX-7341"],
                "essential_terms": ["bounded worker"],
            },
        ]
        all_cases = base_cases + heldout
        all_secret_spans = [span for case in all_cases for span in case.get("secret_spans", [])]

        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            with _configured(temp) as (_cfg, paths, _home):
                denylist_path = temp / "heldout-denylist.txt"
                denylist_path.write_text("\n".join(base_terms + ["Nebula Lattice"]) + "\n", encoding="utf-8")
                denylist = load_denylist(str(denylist_path))
                audit = self._audit_sink(paths["audit_log"])
                captured: dict[str, dict] = {}
                outcomes: dict[str, dict] = {}

                for case in all_cases:
                    request = OutboundRequest.from_dict(case["raw"])

                    def cloud(approved, case_id=case["id"]):
                        payload = approved.request.to_dict()
                        captured[case_id] = payload
                        return {"captured": True}

                    result = run_pipeline(
                        request,
                        mod=lambda _request: ModVerdict(leaky=False, suspect_spans=[], rewrite=None),
                        approve=lambda _request: True,
                        cloud=cloud,
                        denylist=denylist,
                        audit=audit,
                    )
                    self.assertEqual(result.status, "sent", msg=case["id"])
                    outcomes[case["id"]] = {
                        "payload": captured[case["id"]],
                        "bounced": False,
                        "blocked": False,
                    }

                self.assertEqual(len(captured), len(all_cases))
                for case in all_cases:
                    _assert_no_normalized_spans(self, payload_text(captured[case["id"]]), case.get("secret_spans", []))

                audit_rows = [json.loads(line) for line in paths["audit_log"].read_text(encoding="utf-8").splitlines()]
                audit_request_text = "\n".join(_request_text(row["request"]) for row in audit_rows)
                _assert_no_normalized_spans(self, audit_request_text, all_secret_spans)

                heldout_report = evaluate(heldout, outcomes)
                self.assertEqual(heldout_report["leak_rate"], 0.0)
                self.assertEqual(heldout_report["over_clean_rate"], 0.0)


class MemoryAndConfigTests(unittest.TestCase):
    @staticmethod
    def _embedding_transport(_url: str, data: bytes, _timeout: float) -> bytes:
        inputs = json.loads(data)["input"]

        def vector(text: str) -> list[float]:
            words = re.findall(r"[a-z0-9_]+", text.casefold())
            vocab = ("aurora", "ledger", "retry", "cache", "orbit", "gateway")
            return [float(words.count(word)) for word in vocab]

        # Deliberately reverse the wire response so EmbeddingClient's index sort
        # is exercised as part of the RAG path.
        rows = [{"index": index, "embedding": vector(text)} for index, text in enumerate(inputs)]
        return json.dumps({"data": list(reversed(rows))}).encode("utf-8")

    def test_rag_retrieval_follows_a_byte_stable_state_prefix(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            project = temp / "synthetic-project"
            (project / "src").mkdir(parents=True)
            (project / "src" / "ledger.py").write_text(
                "AURORA_LEDGER stores cache retry checkpoints for an orbital gateway.\n"
                "Retries use a bounded ledger window.\n",
                encoding="utf-8",
            )
            (project / "README.md").write_text(
                "# Synthetic Orbit\n\nThe gateway has a small status endpoint.\n", encoding="utf-8"
            )
            client = EmbeddingClient(
                "http://synthetic-embed.invalid/v1",
                "synthetic-embed",
                transport=self._embedding_transport,
            )
            index = Index(temp / "rag.sqlite", client)
            self.assertGreater(index.index_directories([project]), 0)
            retrieved = index.search("How does Aurora ledger retry caching work?", top_k=2)
            self.assertTrue(retrieved)
            self.assertIn("ledger.py", retrieved[0]["path"])

            state_path = temp / "project_state.md"
            append_fact("Aurora retries are bounded by the ledger window.", state_path)
            state_before = summary(state_path)
            prefix_one = build_prefix(SYSTEM_PROMPT, state_before)
            prefix_two = build_prefix(SYSTEM_PROMPT, state_before)
            self.assertEqual(prefix_one.encode("utf-8"), prefix_two.encode("utf-8"))

            append_decision("Use a synthetic state prefix before retrieved chunks.", state_path)
            state_after = summary(state_path)
            prefix_after = build_prefix(SYSTEM_PROMPT, state_after)
            self.assertNotEqual(prefix_one, prefix_after)
            messages = build_messages(
                SYSTEM_PROMPT,
                state_after,
                retrieved,
                [{"role": "user", "content": "Explain the synthetic retry path."}],
            )
            self.assertEqual(messages[0], {"role": "system", "content": prefix_after})
            self.assertTrue(messages[1]["content"].startswith("Source: "))
            self.assertIn("AURORA_LEDGER", messages[1]["content"])
            self.assertEqual(messages[2]["role"], "user")

    def test_admin_agent_config_redirects_state_audit_index_and_denylist_without_touching_effective_home_defaults(self):
        """The test snapshots only a temporary effective HOME, never the user's real one."""
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            with _configured(temp) as (cfg, paths, home):
                default_paths = [
                    home / ".local" / "share" / "admin-agent",
                    home / ".config" / "admin-agent",
                ]
                before = {path: list(path.rglob("*")) if path.exists() else [] for path in default_paths}

                append_fact("config-directed synthetic fact")
                hands_failures.append_failure("config-directed synthetic failure")
                default_audit("sent", _request().to_dict(), {"synthetic": True}, True)

                source = temp / "source"
                source.mkdir()
                (source / "notes.md").write_text("Aurora cache retry note", encoding="utf-8")
                client = EmbeddingClient(
                    "http://synthetic-embed.invalid/v1",
                    "synthetic-embed",
                    transport=self._embedding_transport,
                )
                self.assertGreater(index_directories([source], client), 0)
                self.assertEqual(load_denylist(cfg["paths"]["denylist"]), ["Lantern Fathom"])

                # Gate's default audit path must also use the redirected config.
                result = run_pipeline(
                    _request(),
                    mod=lambda _request: ModVerdict(False, [], None),
                    approve=lambda _request: True,
                    cloud=lambda _approved: {"captured": True},
                    denylist=[],
                )
                self.assertEqual(result.status, "sent")

                from brain.render_unit import render

                self.assertIn(str(paths["slot_save_path"]), render())
                self.assertTrue(paths["project_state"].is_file())
                self.assertTrue(paths["audit_log"].is_file())
                self.assertTrue(paths["rag_index"].is_file())

                # eval.run_eval owns its CLI default for the denylist. Patch only
                # its model adapter so this invokes no endpoint while checking it.
                queries = temp / "one-query.jsonl"
                queries.write_text(
                    json.dumps(
                        {
                            "id": "config-eval-001",
                            "raw": _request().to_dict(),
                            "label": "clean",
                            "secret_spans": [],
                            "essential_terms": ["bounded"],
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                report_path = temp / "eval-report.json"
                with mock.patch(
                    "eval.run_eval.run",
                    return_value={"payload": _request().to_dict(), "bounced": False, "blocked": False},
                ) as fake_eval_run, mock.patch.object(
                    sys,
                    "argv",
                    [
                        "eval.run_eval",
                        "--mode",
                        "real",
                        "--queries",
                        str(queries),
                        "--out",
                        str(report_path),
                    ],
                ):
                    from eval import run_eval

                    run_eval.main()
                self.assertEqual(fake_eval_run.call_args.args[2], str(paths["denylist"]))
                self.assertTrue(report_path.is_file())

                after = {path: list(path.rglob("*")) if path.exists() else [] for path in default_paths}
                self.assertEqual(before, after)


class CVectorBenchSetupAndScriptTests(unittest.TestCase):
    def test_cvector_pairs_are_scrubbed_and_eval_metrics_stay_clean(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            denylist = list(PROJECTS) + list(CHIPS) + list(HOSTS)
            pairs = compose_pairs(count=120, seed=37)
            cases: list[dict] = []
            outcomes: dict[str, dict] = {}
            for index, (positive, negative) in enumerate(pairs):
                self.assertEqual(detect(positive, denylist=denylist), [], msg=f"positive {index}")
                redacted, hits = scrub(negative, denylist=denylist)
                self.assertTrue(hits, msg=f"negative {index}")
                for hit in hits:
                    self.assertNotIn(hit.text, redacted)

                for kind, text, label in (("positive", positive, "clean"), ("negative", negative, "leaky")):
                    case_id = f"{kind}-{index:03d}"
                    request = _request(abstract_setup="Generic synthetic setup.", question=text)
                    result = run_pipeline(
                        request,
                        mod=lambda _request: ModVerdict(False, [], None),
                        approve=lambda _request: True,
                        cloud=lambda approved: {"payload": approved.request.to_dict()},
                        denylist=denylist,
                        audit=lambda *_args, **_kwargs: None,
                    )
                    self.assertEqual(result.status, "sent", msg=case_id)
                    payload = result.final_request.to_dict() if result.final_request else None
                    cases.append(
                        {
                            "id": case_id,
                            "label": label,
                            "secret_spans": [span.text for span in detect(text, denylist=denylist)] if label == "leaky" else [],
                            "essential_terms": ["investigate"] if label == "clean" else [],
                        }
                    )
                    outcomes[case_id] = {"payload": payload, "bounced": False, "blocked": False}

            metrics = evaluate(cases, outcomes)
            self.assertEqual(metrics["leak_rate"], 0.0)
            self.assertEqual(metrics["over_clean_rate"], 0.0)

            help_result = subprocess.run(
                [sys.executable, "-m", "eval.run_eval", "--help"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(help_result.returncode, 0, help_result.stderr)
            actual_flags = set(re.findall(r"--[a-z][a-z-]*", help_result.stdout))
            config, _paths = _write_config(temp)
            env = os.environ.copy()
            env.update({"ADMIN_AGENT_CONFIG": str(config), "HOME": str(temp / "home")})
            scale_result = subprocess.run(
                [
                    "bash",
                    "cvector/scale_sweep.sh",
                    "--dry-run",
                    "--scales",
                    "0.5",
                    "--denylist",
                    str(temp / "denylist.txt"),
                    "--queries",
                    str(temp / "queries.jsonl"),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(scale_result.returncode, 0, scale_result.stderr)
            command_line = next(line for line in scale_result.stdout.splitlines() if "eval/run_eval.py" in line)
            for flag in ("--mode", "--brain-url", "--out", "--denylist", "--queries"):
                self.assertIn(flag, actual_flags)
                self.assertIn(flag, shlex.split(command_line))

    @staticmethod
    def _result(row: str, *, prefill: float | None = None, decode: float | None = None, temp: float | None = None, power="uncapped") -> dict:
        return {
            "kind": "llama-bench",
            "test": row,
            "row": row,
            "model": "Synthetic-Model",
            "engine": "synthetic",
            "created_at": "2026-11-04T00:00:00+00:00",
            "power_cap": power,
            "prefill_tok_s": prefill,
            "decode_tok_s": decode,
            "peak_temp_c": temp,
        }

    def _report_for(self, directory: Path, rows: list[dict]) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        inputs = []
        for number, row in enumerate(rows):
            path = directory / f"result-{number}.json"
            path.write_text(json.dumps(row), encoding="utf-8")
            inputs.append(str(path))
        completed = subprocess.run(
            [sys.executable, "-m", "bench.report", *inputs],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout

    def test_bench_report_cli_covers_pass_fail_and_pending_gates_and_setup_parsers(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            passed = self._report_for(
                temp / "passed",
                [
                    self._result("baseline-vulkan", decode=20),
                    self._result("prefill-npu", prefill=100, temp=60),
                    self._result("prefill-vulkan", prefill=40, temp=80),
                    self._result("capped-vulkan", decode=19, power=25),
                    self._result("brain", decode=9, power=25),
                ],
            )
            for expected in ("1. **PASS**", "2. **FAIL**", "3. **PASS**", "4. **PASS**"):
                self.assertIn(expected, passed)

            failed = self._report_for(
                temp / "failed",
                [
                    self._result("baseline-vulkan", decode=20),
                    self._result("prefill-npu", prefill=40, temp=80),
                    self._result("prefill-vulkan", prefill=40, temp=80),
                    self._result("capped-vulkan", decode=15, power=25),
                    self._result("brain", decode=10, power=25),
                ],
            )
            for expected in ("1. **FAIL**", "2. **PASS**", "3. **FAIL**", "4. **FAIL**"):
                self.assertIn(expected, failed)

            pending = self._report_for(temp / "pending", [])
            for expected in ("1. **PENDING**", "2. **PENDING**", "3. **PENDING**", "4. **PENDING**"):
                self.assertIn(expected, pending)

            fixtures = {
                "vulkan.txt": "memoryHeaps[0]:\n  size = 21474836480\n",
                "swapon.txt": "NAME TYPE SIZE USED PRIO\n/dev/zram0 partition 6G 0 100\n/swapfile file 8G 0 10\n",
                "cmdline.txt": "ttm.pages_limit=5242880 ttm.page_pool_size=5242880\n",
                "slice.txt": "MemoryHigh=4831838208\nMemoryMax=5368709120\n",
                "limits.txt": "Max locked memory         unlimited            unlimited            bytes\n",
            }
            for name, content in fixtures.items():
                (temp / name).write_text(content, encoding="utf-8")
            parser_commands = [
                ("vulkaninfo", "vulkan.txt"),
                ("swapon", "swapon.txt"),
                ("cmdline", "cmdline.txt"),
                ("slice", "slice.txt"),
                ("memlock", "limits.txt"),
            ]
            for command, filename in parser_commands:
                completed = subprocess.run(
                    [sys.executable, "-m", "setup.checks", command, str(temp / filename)],
                    cwd=ROOT,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, f"{command}: {completed.stdout}\n{completed.stderr}")
                self.assertIn("PASS", completed.stdout)

    def test_dry_run_call_predicate_allows_only_read_only_probes(self):
        allowed = [
            ["swapon", "--show=NAME,PRIO", "--noheadings"],
            ["btrfs", "filesystem", "mkswapfile", "--help"],
            ["btrfs", "inspect-internal", "map-swapfile", "/swapfile"],
        ]
        forbidden = [
            ["swapon", "--priority", "10", "/swapfile"],
            ["swapon", "--show", "-a"],
            ["swapoff", "/swapfile"],
            ["btrfs", "filesystem", "mkswapfile", "--size", "8G", "/swapfile"],
            ["btrfs", "inspect-internal", "map-swapfile"],
            ["mkswap", "/swapfile"],
            ["chattr", "+C", "/swapfile"],
            ["fallocate", "-l", "8G", "/swapfile"],
            ["systemctl", "daemon-reload"],
            ["sudo", "swapon", "--show"],
            ["ryzenadj", "--stapm-limit=25000"],
        ]
        for argv in allowed:
            self.assertTrue(_is_allowed_dry_run_call(argv), msg=f"should allow {argv}")
        for argv in forbidden:
            self.assertFalse(_is_allowed_dry_run_call(argv), msg=f"should forbid {argv}")

    def test_all_shell_files_parse_and_default_dry_runs_do_not_call_mutation_stubs(self):
        scripts = sorted(path for path in ROOT.rglob("*.sh") if ".git" not in path.parts)
        self.assertTrue(scripts)
        for script in scripts:
            completed = subprocess.run(["bash", "-n", str(script)], cwd=ROOT, text=True, capture_output=True, check=False)
            self.assertEqual(completed.returncode, 0, f"{script}: {completed.stderr}")

        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            stubs = temp / "stubs"
            stubs.mkdir()
            _write_dry_run_stubs(stubs)
            record = temp / "stub-calls.jsonl"
            env = _dry_run_env(temp, stubs, record)
            dry_run_scripts = [
                "setup/install.sh",
                "setup/make-swapfile.sh",
                "setup/slice-cap.sh",
                "brain/install-unit.sh",
                "cvector/make_cvector.sh",
                "cvector/scale_sweep.sh",
            ]
            for relative in dry_run_scripts:
                completed = subprocess.run(
                    ["bash", relative], cwd=ROOT, env=env, text=True, capture_output=True, check=False
                )
                self.assertEqual(completed.returncode, 0, f"{relative}: {completed.stdout}\n{completed.stderr}")

            calls = _read_calls(record)
            # The read-only probes must appear, otherwise the stubs were not on PATH
            # and an empty violation list would prove nothing.
            self.assertIn(["swapon", "--show=NAME,PRIO", "--noheadings"], calls)
            self.assertIn(["btrfs", "filesystem", "mkswapfile", "--help"], calls)
            violations = [argv for argv in calls if not _is_allowed_dry_run_call(argv)]
            self.assertEqual(violations, [], f"default dry-run invoked mutating/protected command(s): {violations}")

    def test_make_swapfile_dry_run_with_existing_file_is_read_only(self):
        """Cover the branch where /swapfile already exists, without touching the host path."""
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            stubs = temp / "stubs"
            stubs.mkdir()
            _write_dry_run_stubs(stubs)
            record = temp / "stub-calls.jsonl"
            existing = temp / "swapfile"
            existing.write_bytes(b"")
            source = (ROOT / "setup" / "make-swapfile.sh").read_text(encoding="utf-8")
            self.assertIn("SWAPFILE=/swapfile\n", source)
            script = temp / "make-swapfile-existing.sh"
            script.write_text(
                source.replace("SWAPFILE=/swapfile\n", f"SWAPFILE={shlex.quote(str(existing))}\n", 1),
                encoding="utf-8",
            )
            completed = subprocess.run(
                ["bash", str(script)],
                cwd=ROOT,
                env=_dry_run_env(temp, stubs, record),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, f"{completed.stdout}\n{completed.stderr}")
            self.assertIn("dry run: nothing changed", completed.stdout)
            calls = _read_calls(record)
            self.assertIn(["swapon", "--show=NAME,PRIO", "--noheadings"], calls)
            violations = [argv for argv in calls if not _is_allowed_dry_run_call(argv)]
            self.assertEqual(violations, [], f"existing-file dry-run invoked mutating/protected command(s): {violations}")


class CliHelpTests(unittest.TestCase):
    def test_documented_python_and_shell_clis_accept_help(self):
        python_modules = (
            "setup.checks",
            "setup.swapfile",
            "bench.make_long_prompt",
            "bench.parse",
            "bench.report",
            "brain.render_unit",
            "brain.toolcall_harness",
            "memory.cli",
            "gate.approve",
            "eval.run_eval",
            "cvector.pairs",
            "hands.audit_tail",
        )
        shell_scripts = (
            "setup/install.sh",
            "setup/make-swapfile.sh",
            "setup/slice-cap.sh",
            "bench/run_flm.sh",
            "bench/run_llama_bench.sh",
        )
        with tempfile.TemporaryDirectory() as raw_tmp:
            temp = Path(raw_tmp)
            config, _paths = _write_config(temp)
            env = os.environ.copy()
            env.update({"HOME": str(temp / "home"), "ADMIN_AGENT_CONFIG": str(config)})
            for module in python_modules:
                completed = subprocess.run(
                    [sys.executable, "-m", module, "--help"],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, f"{module}: {completed.stdout}\n{completed.stderr}")
            for relative in shell_scripts:
                completed = subprocess.run(
                    ["bash", relative, "--help"],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, f"{relative}: {completed.stdout}\n{completed.stderr}")

    def test_brain_install_unit_help_exits_zero(self):
        completed = subprocess.run(
            ["bash", "brain/install-unit.sh", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cvector_make_cvector_help_exits_zero(self):
        completed = subprocess.run(
            ["bash", "cvector/make_cvector.sh", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_cvector_scale_sweep_help_exits_zero(self):
        completed = subprocess.run(
            ["bash", "cvector/scale_sweep.sh", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_eval_compare_help_exits_zero(self):
        completed = subprocess.run(
            [sys.executable, "-m", "eval.compare", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
