"""Synthetic end-to-end privacy gate, state, audit, and truncation flow."""

import json
import tempfile
import unittest
from pathlib import Path

from common.schemas import ModVerdict, OutboundRequest
from gate.brain_request import BrainClient
from gate.pipeline import run as run_pipeline
from hands.audit import AuditLog
from hands.failures import append_failure
from memory.state import summary
from memory.truncate import truncate


class IntegrationTests(unittest.TestCase):
    def test_bounce_rewrite_audit_failure_state_and_truncation(self):
        secret = "192.0.2.77"
        drafted = OutboundRequest(
            "debugging", f"A synthetic service at {secret} returns an error.",
            "How should retries use bounded backoff?", ["Keep the retry limit small."],
        )
        rewritten = OutboundRequest(
            "debugging", "A generic service returns a transient error.",
            "How should retries use bounded backoff?", ["Keep the retry limit small."],
        )
        responses = [drafted, rewritten]
        brain_posts = []

        def fake_brain_post(url, headers, body):
            brain_posts.append((url, body))
            payload = responses.pop(0).to_json()
            return {"choices": [{"message": {"content": payload}}]}

        cfg = {"brain": {"base_url": "http://127.0.0.1:8080/v1", "model": "synthetic"}}
        brain = BrainClient(config=cfg, post=fake_brain_post)
        initial = brain.request("Draft a constrained synthetic request.", response_format={"type": "json_schema"})

        def rebrief(_request, _suspects):
            return brain.request("Remove the detected leak and keep the generic question.",
                                 response_format={"type": "json_schema"})

        mod_calls = []

        def fake_mod(request):
            mod_calls.append(request)
            if len(mod_calls) == 1:
                return ModVerdict(True, [secret], None)
            return ModVerdict(False, [], None)

        captured_cloud = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            audit_path = root / "audit.jsonl"
            state_path = root / "project_state.md"
            audit_log = AuditLog(audit_path)
            result = run_pipeline(
                initial, mod=fake_mod, approve=lambda _request: True,
                cloud=lambda approved: captured_cloud.append(approved.request.to_dict()) or {"ok": True},
                denylist=[], rebrief=rebrief,
                audit=lambda stage, request, detail, approved: audit_log.write(
                    stage, request, detail, approved
                ),
            )

            self.assertEqual(result.status, "sent")
            self.assertEqual(len(brain_posts), 2)
            self.assertEqual(len(mod_calls), 2)
            self.assertEqual(len(captured_cloud), 1)
            self.assertNotIn(secret, json.dumps(captured_cloud[0]))

            audit_rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
            stages = [row["stage"] for row in audit_rows]
            self.assertEqual(stages, ["scrub1", "mod", "bounced", "scrub1", "mod",
                                      "scrub2", "approval", "sent", "response"])
            for row in audit_rows:
                self.assertNotIn(secret, json.dumps(row["request"]))

            append_failure("synthetic retry timeout", state_path)
            self.assertIn("synthetic retry timeout", summary(state_path))

        tool_output = "start\n" + "noise\n" * 20 + "ERROR: synthetic failure\n" + "tail\n" * 20
        compacted = truncate(tool_output, byte_budget=90, head_lines=2, tail_lines=2)
        self.assertLessEqual(len(compacted.encode()), 90)
        self.assertIn("ERROR: synthetic failure", compacted)


if __name__ == "__main__":
    unittest.main()
