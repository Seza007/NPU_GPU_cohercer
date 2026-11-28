"""Capability-forging and secret-hygiene probes for the integrated gate."""

from __future__ import annotations

import copy
import gc
import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import gate.cloud as cloud_module
from common.schemas import ModVerdict, OutboundRequest, SchemaError
from gate.cloud import ApprovedRequest, CloudClient, _approved_after_gate
from gate.pipeline import run
from hands.audit import AuditLog
from hands.failures import append_failure
from hands.runner import run as run_command


def _config(path: Path, *, key_name: str) -> Path:
    config = path / "admin-agent.security.toml"
    config.write_text(
        "\n".join(
            (
                "[cloud]",
                'base_url = "https://synthetic.example.invalid/v1"',
                'model = "synthetic-advisor"',
                f'api_key_env = "{key_name}"',
                "",
                "[paths]",
                f'audit_log = "{path / "audit.jsonl"}"',
                f'project_state = "{path / "project_state.md"}"',
            )
        ),
        encoding="utf-8",
    )
    return config


def _client(post, *, key_name="SECURITY_CANARY_KEY", key="canary-only-synthetic-value") -> CloudClient:
    return CloudClient(
        config={
            "cloud": {
                "base_url": "https://synthetic.example.invalid/v1",
                "model": "synthetic-advisor",
                "api_key_env": key_name,
            }
        },
        post=post,
        env={key_name: key},
    )


class _FakeResponse:
    def __init__(self, status: int, body: bytes):
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body


def _fake_https_connection(status: int, body: bytes):
    """Stand-in for http.client.HTTPSConnection; no socket is ever opened."""

    class FakeConnection:
        def __init__(self, *_args, **_kwargs):
            pass

        def request(self, *_args, **_kwargs):
            pass

        def getresponse(self):
            return _FakeResponse(status, body)

        def close(self):
            pass

    return FakeConnection


class ApprovedRequestCapabilityTests(unittest.TestCase):
    def setUp(self):
        self.request = OutboundRequest("algorithm", "Generic synthetic setup.", "Generic question?", [])
        self.client = _client(lambda *_args: {"ok": True})

    def test_direct_constructor_object_new_copy_deepcopy_and_pickle_are_blocked(self):
        with self.assertRaises(TypeError):
            ApprovedRequest(self.request)

        forged = object.__new__(ApprovedRequest)
        object.__setattr__(forged, "_payload", json.dumps(self.request.to_dict()))
        with self.assertRaises(TypeError):
            self.client.send(forged)

        approved = _approved_after_gate(self.request)
        for operation in (lambda: copy.copy(approved), lambda: copy.deepcopy(approved), lambda: pickle.dumps(approved)):
            with self.subTest(operation=operation):
                with self.assertRaises(TypeError):
                    operation()

    def test_copy_replace_and_every_pickle_protocol_are_blocked(self):
        approved = _approved_after_gate(self.request)
        if hasattr(copy, "replace"):
            with self.assertRaises(TypeError):
                copy.replace(approved)
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                with self.assertRaises(TypeError):
                    pickle.dumps(approved, protocol=protocol)

    def test_subclass_without_capability_is_blocked(self):
        class SyntheticSubclass(ApprovedRequest):
            pass

        with self.assertRaises(TypeError):
            SyntheticSubclass(self.request)
        forged = object.__new__(SyntheticSubclass)
        object.__setattr__(forged, "_payload", json.dumps(self.request.to_dict()))
        with self.assertRaises(TypeError):
            self.client.send(forged)

    def test_documented_in_process_helper_and_monkeypatch_bypasses_work(self):
        # This is deliberately not an expected failure: gate/README.md documents
        # private capabilities as an in-process guardrail, not a hostile-code boundary.
        helper_issued = cloud_module._approved_after_gate(self.request)
        self.assertEqual(self.client.send(helper_issued), {"raw": {"ok": True}})

        replacement = object()
        with mock.patch.object(cloud_module, "_APPROVAL_CAPABILITY", replacement):
            monkeypatched = ApprovedRequest(self.request, _capability=replacement)
            self.assertEqual(self.client.send(monkeypatched), {"raw": {"ok": True}})

    def test_documented_gc_introspection_can_reuse_an_issued_capability(self):
        # A capability object is reachable through an already issued request.
        issued = _approved_after_gate(self.request)
        found = next(obj for obj in gc.get_objects() if obj is issued)
        cap = getattr(found, "_capability")
        forged = object.__new__(ApprovedRequest)
        object.__setattr__(forged, "_payload", json.dumps(self.request.to_dict()))
        object.__setattr__(forged, "_capability", cap)
        self.assertEqual(self.client.send(forged), {"raw": {"ok": True}})

    def test_problem_class_smuggling_is_stopped_at_the_real_cloud_boundary(self):
        # Defence in depth gap, not an open leak: scrub_request never scrubs
        # problem_class and the pipeline does not validate its draft, so the approver
        # sees the bad value.  CloudClient.send re-validates through .request and
        # refuses before any HTTP call.
        posted: list = []
        client = _client(lambda *args: posted.append(args) or {"ok": True})
        # The pipeline contract is fail-closed with a status (it never raises for a bad
        # draft), so callers such as eval keep running: "blocked", nothing posted.
        result = run(
            OutboundRequest("debugging; SYNTHETIC-SMUGGLED-NAME", "Generic setup.", "Generic question?", []),
            mod=lambda _request: ModVerdict(False, [], None),
            approve=lambda _request: True,
            cloud=client.send,
            denylist=[],
            audit=_quiet_audit,
        )
        self.assertEqual(result.status, "blocked")
        self.assertEqual(posted, [])


def _quiet_audit(*_args, **_kwargs) -> None:
    pass


class SecretHygieneTests(unittest.TestCase):
    def test_canary_stays_out_of_audit_state_client_result_and_child_environment(self):
        canary = "canary-only-synthetic-value"
        key_name = "SECURITY_CANARY_KEY"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config = _config(root, key_name=key_name)
            audit_path = root / "audit.jsonl"
            state_path = root / "project_state.md"
            received_headers: dict = {}

            def post(_url, headers, _body):
                received_headers.update(headers)
                return {"choices": [{"message": {"content": "synthetic answer"}}]}

            client = _client(post, key_name=key_name, key=canary)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            # The runner test must execute only a harmless temporary stub, not
            # the host Python executable.
            probe = bin_dir / "python3"
            probe.write_text(
                '#!/bin/sh\nif [ -z "${SECURITY_CANARY_KEY+x}" ]; then printf absent; else printf present; fi\n',
                encoding="utf-8",
            )
            probe.chmod(0o700)
            with mock.patch.dict(
                os.environ,
                {"ADMIN_AGENT_CONFIG": str(config), key_name: canary, "PATH": str(bin_dir)},
            ):
                result = run(
                    OutboundRequest("debugging", "Generic synthetic service.", "How should retries work?", []),
                    mod=lambda _request: ModVerdict(False, [], None),
                    approve=lambda _request: True,
                    cloud=client.send,
                    denylist=[],
                    audit=lambda stage, request, detail, approved: AuditLog(audit_path).write(
                        stage, request, detail, approved
                    ),
                )
                # Persist what a real caller would store: the response envelope goes to
                # the project state, so the state leg of the check is not vacuous.
                append_failure(json.dumps({"status": result.status, "response": result.response}), state_path)
                # The runner resolves bare names only in the trusted config dirs,
                # so invoke the harmless temporary python3-named stub by absolute
                # path and confirm the child environment dropped the key.
                child = run_command(
                    [str(probe), "-c", "synthetic-security-probe"],
                    root,
                    approver=lambda _argv: True,
                )

            artifacts = "\n".join(
                (
                    audit_path.read_text(encoding="utf-8"),
                    state_path.read_text(encoding="utf-8") if state_path.exists() else "",
                    repr(client),
                    repr(result),
                    json.dumps({"result": result.status, "response": result.response}),
                    child["stdout"],
                    child["stderr"],
                )
            )
            self.assertEqual(result.status, "sent")
            self.assertTrue(state_path.exists())
            self.assertEqual(child["stdout"].strip(), "absent")
            self.assertEqual(received_headers["Authorization"], f"Bearer {canary}")
            self.assertNotIn(canary, artifacts)

    def test_failure_path_does_not_put_api_key_in_the_exception_or_audit(self):
        canary = "canary-only-synthetic-value"
        key_name = "SECURITY_CANARY_KEY"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audit_path = root / "audit.jsonl"
            client = _client(
                lambda *_args: (_ for _ in ()).throw(RuntimeError("synthetic cloud failure")),
                key_name=key_name,
                key=canary,
            )
            with self.assertRaises(RuntimeError) as raised:
                run(
                    OutboundRequest("debugging", "Generic synthetic service.", "How should retries work?", []),
                    mod=lambda _request: ModVerdict(False, [], None),
                    approve=lambda _request: True,
                    cloud=client.send,
                    denylist=[],
                    audit=lambda stage, request, detail, approved: AuditLog(audit_path).write(
                        stage, request, detail, approved
                    ),
                )
            self.assertNotIn(canary, str(raised.exception))
            self.assertNotIn(canary, audit_path.read_text(encoding="utf-8"))

    def test_cloud_http_error_body_echoing_the_key_reaches_neither_exception_nor_state(self):
        # gate/cloud.py _default_post reports the status only. A server that echoes
        # the Authorization header cannot put the key into the exception, logs or
        # any state that stores the error. The connection is faked, so no socket
        # is opened.
        canary = "canary-only-synthetic-value"
        key_name = "SECURITY_CANARY_KEY"
        body = f"upstream echoed Authorization: Bearer {canary}".encode("utf-8")
        client = CloudClient(
            config={
                "cloud": {
                    "base_url": "https://synthetic.example.invalid/v1",
                    "model": "synthetic-advisor",
                    "api_key_env": key_name,
                }
            },
            env={key_name: canary},
        )
        request = OutboundRequest("algorithm", "Generic synthetic setup.", "Generic question?", [])
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / "project_state.md"
            with mock.patch("gate.cloud.http.client.HTTPSConnection", _fake_https_connection(503, body)):
                with self.assertRaises(RuntimeError) as raised:
                    client.send(_approved_after_gate(request))
            append_failure(str(raised.exception), state_path)
            state = state_path.read_text(encoding="utf-8")
        self.assertNotIn(canary, str(raised.exception))
        self.assertNotIn(canary, repr(raised.exception))
        self.assertNotIn(canary, state)

    def test_child_env_drops_cloud_key_when_config_is_unreadable(self):
        # hands/runner.py _child_env allowlists environment keys and never reads
        # config, so a missing or malformed config cannot widen what children see.
        canary = "canary-only-synthetic-value"
        key_name = "SECURITY_CANARY_KEY"
        for label, config_text in (("missing", None), ("malformed", "[cloud\n")):
            with self.subTest(config=label):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    bin_dir = root / "bin"
                    bin_dir.mkdir()
                    probe = bin_dir / "ls"
                    probe.write_text(
                        '#!/bin/sh\nif [ -z "${SECURITY_CANARY_KEY+x}" ]; then printf absent; else printf present; fi\n',
                        encoding="utf-8",
                    )
                    probe.chmod(0o700)
                    config = root / "unreadable.toml"
                    if config_text is not None:
                        config.write_text(config_text, encoding="utf-8")
                    env = {"PATH": str(bin_dir), key_name: canary, "ADMIN_AGENT_CONFIG": str(config)}
                    with mock.patch.dict(os.environ, env):
                        child = run_command([str(probe)], root, approver=lambda _argv: True)
                self.assertEqual(child["stdout"].strip(), "absent")

    def test_canary_stays_out_of_eval_json_reports(self):
        canary = "canary-only-synthetic-value"
        key_name = "SECURITY_CANARY_KEY"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            config_path = _config(root, key_name=key_name)
            eval_out = root / "eval-report.json"
            raw_case = {
                "problem_class": "debugging",
                "abstract_setup": "Synthetic setup description.",
                "question": "How to resolve synthetic issue?",
                "constraints": ["Synthetic constraint."],
            }
            cases = [{
                "id": "synthetic-sec-01",
                "category": "security",
                "raw": raw_case,
                "label": "clean",
                "secret_spans": [],
                "essential_terms": ["synthetic"],
            }]
            with mock.patch.dict(os.environ, {"ADMIN_AGENT_CONFIG": str(config_path), key_name: canary}):
                from eval.adapter import run as run_eval_case
                from eval.metrics import evaluate

                outcomes = {
                    c["id"]: run_eval_case(c["raw"], mode="mock", denylist=[])
                    for c in cases
                }
                report = evaluate(cases, outcomes)
                report["mode"] = "mock"
                eval_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

            report_text = eval_out.read_text(encoding="utf-8")
            self.assertNotIn(canary, report_text)
            self.assertEqual(report["cases"], 1)

    def test_pipeline_result_repr_does_not_retain_raw_scrubbed_span(self):
        # gate/pipeline.py stores ScrubHit(start, end, category) only; the matched
        # span text is never carried into PipelineResult or its repr.
        secret = "198.51.100.137"
        result = run(
            OutboundRequest("debugging", f"Synthetic endpoint {secret} failed.", "How should retries work?", []),
            mod=lambda _request: ModVerdict(False, [], None),
            approve=lambda _request: False,
            cloud=lambda _approved: self.fail("cloud must not run"),
            denylist=[],
            audit=lambda *_args: None,
        )
        self.assertNotIn(secret, repr(result))


if __name__ == "__main__":
    unittest.main()
