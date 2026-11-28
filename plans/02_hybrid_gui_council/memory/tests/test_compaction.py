import unittest
import os
import json
import tempfile
from pathlib import Path

from memory import compaction


class CompactionTests(unittest.TestCase):
    def test_estimate_uses_chars_over_four(self):
        messages = [{"role": "user", "content": "a" * 80}]
        self.assertEqual(compaction.estimate_tokens(messages), 20)

    def test_estimate_uses_tokenize_callable(self):
        messages = [{"role": "user", "content": "x"}]
        self.assertEqual(compaction.estimate_tokens(messages, tokenize=lambda m: 100), 100)

    def test_endpoint_tokenizer_injected_transport(self):
        seen = {}
        def transport(url, data, timeout):
            seen["url"] = url
            seen["body"] = json.loads(data)
            seen["timeout"] = timeout
            return json.dumps({"tokens": [1, 2, 3]}).encode()
        tokenizer = compaction.endpoint_tokenizer("http://brain.invalid/v1/", transport)
        self.assertEqual(tokenizer([{"role": "user", "content": "hello"}]), 3)
        self.assertEqual(seen["url"], "http://brain.invalid/tokenize")
        self.assertIn("user: hello", seen["body"]["content"])

    def test_compact_triggers_when_over_threshold(self):
        prefix = [{"role": "system", "content": "prefix"}]
        conversation = [{"role": "user", "content": "x" * 1000}]
        called = {}

        def brain(msgs):
            called["yes"] = True
            return "summary", ["fact1"]

        with tempfile.TemporaryDirectory() as td:
            result = compaction.compact(prefix, conversation, ctx_size=10, brain=brain,
                                        state_path=str(Path(td) / "state.md"))
        self.assertIn("yes", called)
        self.assertEqual(result[0], prefix[0])
        self.assertIn("Summary of prior conversation", result[1]["content"])

    def test_compact_passes_through_when_small(self):
        prefix = [{"role": "system", "content": "prefix"}]
        conversation = [{"role": "user", "content": "x"}]

        def brain(msgs):
            raise AssertionError("should not be called")

        result = compaction.compact(prefix, conversation, ctx_size=1000, brain=brain)
        self.assertEqual(len(result), 2)

    def test_configured_ctx_size_tokenize_and_durable_facts(self):
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "config.toml"
            config.write_text(
                "[brain]\nctx_size = 100\nbase_url = 'http://127.0.0.1:8080/v1'\n"
                "[npu]\nbase_url = 'http://127.0.0.1:15262/v1'\n"
                "[cloud]\nbase_url = 'https://example.invalid/v1'\n"
                "[paths]\nproject_state = 'state.md'\n"
            )
            old = os.environ.get("ADMIN_AGENT_CONFIG")
            os.environ["ADMIN_AGENT_CONFIG"] = str(config)
            try:
                prefix = [{"role": "system", "content": "stable"}]
                conversation = [{"role": "user", "content": "x"}]
                facts = []
                calls = []
                result = compaction.compact(prefix, conversation,
                    brain=lambda messages: ("short recap", ["keep this"]),
                    tokenize=lambda messages: calls.append(messages) or 70,
                    write_fact=facts.append)
                self.assertEqual(len(calls), 1)
                self.assertEqual(facts, ["keep this"])
                self.assertEqual(result[0], prefix[0])
                self.assertIn("short recap", result[1]["content"])
            finally:
                if old is None:
                    os.environ.pop("ADMIN_AGENT_CONFIG", None)
                else:
                    os.environ["ADMIN_AGENT_CONFIG"] = old

    def test_brain_failure_does_not_mutate_context(self):
        prefix = [{"role": "system", "content": "p"}]
        conversation = [{"role": "user", "content": "x" * 100}]
        before = [dict(m) for m in prefix + conversation]
        def broken(messages):
            messages[0]["content"] = "mutated by broken brain"
            raise RuntimeError("brain unavailable")
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            compaction.compact(prefix, conversation, 10, broken)
        self.assertEqual(prefix + conversation, before)


if __name__ == "__main__":
    unittest.main()
