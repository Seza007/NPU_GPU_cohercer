"""Tests for gate/mod.py."""

from __future__ import annotations
import json
import unittest
from common.schemas import OutboundRequest
from gate.mod import ModClient


class ModTests(unittest.TestCase):
    def test_malformed_reply_fails_closed(self):
        def bad_post(*args, **kwargs):
            return {"choices": [{"message": {"content": "not json"}}]}

        client = ModClient(config={"npu": {"base_url": "http://npu", "mod_model": "m"}}, post=bad_post)
        request = OutboundRequest(
            problem_class="debugging",
            abstract_setup="Generic setup.",
            question="Why?",
            constraints=[],
        )
        verdict = client.judge(request)
        self.assertTrue(verdict.leaky)
        self.assertIn("<mod parse error>", verdict.suspect_spans)

    def test_bad_schema_fails_closed(self):
        def bad_post(*args, **kwargs):
            return {
                "choices": [
                    {"message": {"content": json.dumps({"leaky": "yes", "suspect_spans": [], "rewrite": None})}}
                ]
            }

        client = ModClient(config={"npu": {"base_url": "http://npu", "mod_model": "m"}}, post=bad_post)
        request = OutboundRequest(
            problem_class="debugging",
            abstract_setup="Generic setup.",
            question="Why?",
            constraints=[],
        )
        verdict = client.judge(request)
        self.assertTrue(verdict.leaky)
        self.assertIn("<mod schema error>", verdict.suspect_spans)

    def test_post_exception_fails_closed(self):
        def broken_post(*args, **kwargs):
            raise RuntimeError("synthetic local failure")
        client = ModClient(config={"npu": {"base_url": "http://npu", "mod_model": "m"}}, post=broken_post)
        request = OutboundRequest("debugging", "Generic setup.", "Why?", [])
        verdict = client.judge(request)
        self.assertTrue(verdict.leaky)

    def test_valid_json_scalar_is_malformed_and_fails_closed(self):
        def scalar_post(*args, **kwargs):
            return {"choices": [{"message": {"content": "123"}}]}
        client = ModClient(config={"npu": {"base_url": "http://npu", "mod_model": "m"}}, post=scalar_post)
        request = OutboundRequest("debugging", "Generic setup.", "Why?", [])
        self.assertTrue(client.judge(request).leaky)

    def test_clean_verdict(self):
        verdict_dict = {"leaky": False, "suspect_spans": [], "rewrite": None}

        def good_post(*args, **kwargs):
            return {"choices": [{"message": {"content": json.dumps(verdict_dict)}}]}

        client = ModClient(config={"npu": {"base_url": "http://npu", "mod_model": "m"}}, post=good_post)
        request = OutboundRequest(
            problem_class="debugging",
            abstract_setup="Generic setup.",
            question="Why?",
            constraints=[],
        )
        verdict = client.judge(request)
        self.assertFalse(verdict.leaky)
        self.assertEqual(verdict.suspect_spans, [])
        self.assertIsNone(verdict.rewrite)


if __name__ == "__main__":
    unittest.main()
