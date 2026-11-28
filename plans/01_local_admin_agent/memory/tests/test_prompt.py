import unittest

from memory import prompt


class PromptTests(unittest.TestCase):
    def test_prefix_is_stable(self):
        prefix1 = prompt.build_prefix("You are a test agent.", "- fact\n")
        prefix2 = prompt.build_prefix("You are a test agent.", "- fact\n")
        self.assertEqual(prefix1.encode(), prefix2.encode())
        self.assertNotEqual(prefix1, prompt.build_prefix("You are a test agent.", "- changed\n"))

    def test_messages_structure(self):
        chunks = [
            {"path": "/tmp/a.py", "line_start": 1, "line_end": 2, "text": "print()"},
        ]
        conv = [{"role": "user", "content": "hello"}]
        messages = prompt.build_messages("sys", "summary", chunks, conv)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("sys", messages[0]["content"])
        self.assertIn("summary", messages[0]["content"])
        self.assertIn("Source:", messages[1]["content"])
        self.assertEqual(messages[-1]["content"], "hello")
        self.assertEqual(messages[0]["content"], prompt.build_prefix("sys", "summary"))


if __name__ == "__main__":
    unittest.main()
