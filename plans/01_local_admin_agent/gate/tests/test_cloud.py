"""Property-style tests for gate/cloud.py."""

from __future__ import annotations
import json
import unittest
import copy
import pickle
from dataclasses import replace
from common.schemas import OutboundRequest
from gate.cloud import ApprovedRequest, CloudClient, _approved_after_gate


class CloudPropertyTests(unittest.TestCase):
    def _send_request(self, request: OutboundRequest) -> tuple[dict, str]:
        captured: dict = {}

        def fake_post(url, headers, body):
            captured["url"] = url
            captured["headers"] = headers
            captured["body"] = body
            return {"choices": [{"message": {"content": "ok"}}]}

        config = {
            "cloud": {
                "base_url": "https://api.example.invalid/v1",
                "model": "frontier-model",
                "api_key_env": "TEST_CLOUD_KEY",
            }
        }
        client = CloudClient(config=config, post=fake_post, env={"TEST_CLOUD_KEY": "sk-test"})
        response = client.send(_approved_after_gate(request))
        return response, json.dumps(captured["body"], ensure_ascii=False)

    def test_synthetic_secret_does_not_appear_in_prompt(self):
        secret_ip = "203.0.113.42"
        secret_email = "synthetic-leak@example.invalid"
        request = OutboundRequest(
            problem_class="debugging",
            abstract_setup=f"Server {secret_ip} is down.",
            question=f"Why does {secret_email} receive errors?",
            constraints=["Fix fast"],
        )
        # Simulate a pipeline that has scrubbed the request.
        from gate.scrub import scrub_request
        scrubbed, _ = scrub_request(request)
        _, prompt = self._send_request(scrubbed)

        self.assertNotIn(secret_ip, prompt)
        self.assertNotIn(secret_email, prompt)
        self.assertIn("<IP>", prompt)
        self.assertIn("<EMAIL>", prompt)

    def test_prompt_is_fixed_and_generic(self):
        request = OutboundRequest(
            problem_class="algorithm",
            abstract_setup="Generic setup.",
            question="Generic question.",
            constraints=["c1"],
        )
        _, prompt = self._send_request(request)
        self.assertIn("Answer only the generic question below", prompt)
        self.assertIn("Problem class:", prompt)
        self.assertIn("Setup:", prompt)
        self.assertIn("Question:", prompt)

    def test_requires_approved_request(self):
        request = OutboundRequest(
            problem_class="algorithm",
            abstract_setup="x",
            question="y",
            constraints=[],
        )
        client = CloudClient(
            config={
                "cloud": {
                    "base_url": "https://api.example.invalid/v1",
                    "model": "m",
                    "api_key_env": "K",
                }
            },
            env={"K": "k"},
        )
        with self.assertRaises(TypeError):
            client.send(request)
        with self.assertRaises(TypeError):
            ApprovedRequest(request)

    def test_approval_capability_cannot_be_copied_or_forged(self):
        request = OutboundRequest("algorithm", "generic setup", "generic question", [])
        approved = _approved_after_gate(request)
        for operation in (lambda: copy.copy(approved), lambda: copy.deepcopy(approved),
                          lambda: pickle.dumps(approved), lambda: replace(approved)):
            with self.subTest(operation=operation):
                with self.assertRaises((TypeError, ValueError)):
                    operation()
        with self.assertRaises(AttributeError):
            approved._payload = "forged"
        approved.request.abstract_setup = "mutated after approval"
        self.assertEqual(approved.request.abstract_setup, "generic setup")
        forged = object.__new__(ApprovedRequest)
        object.__setattr__(forged, "_payload", json.dumps(request.to_dict()))
        client = CloudClient(config={"cloud": {"base_url": "https://api.example.invalid", "model": "m", "api_key_env": "K"}}, env={"K": "k"})
        with self.assertRaises(TypeError):
            client.send(forged)

    def test_cloud_body_has_only_user_prompt_and_sanitized_fields(self):
        request = OutboundRequest("algorithm", "<IP> generic setup", "generic question", ["AXI4"])
        _, captured = self._send_request(request)
        body = json.loads(captured)
        self.assertEqual([m["role"] for m in body["messages"]], ["user"])
        content = body["messages"][0]["content"]
        self.assertIn("<IP>", content)
        self.assertIn("AXI4", content)
        self.assertNotIn("Bluefin", content)


if __name__ == "__main__":
    unittest.main()
