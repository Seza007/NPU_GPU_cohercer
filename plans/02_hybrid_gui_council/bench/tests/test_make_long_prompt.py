"""Tests for bench/make_long_prompt.py (synthetic prefill prompt generator)."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from bench import make_long_prompt
from bench.parse import estimate_tokens


class GenerateTests(unittest.TestCase):
    def test_default_is_about_eight_k_tokens(self):
        text = make_long_prompt.generate()
        count = estimate_tokens(text)
        self.assertGreaterEqual(count, 8192)
        self.assertLessEqual(count, int(8192 * 1.15))

    def test_target_is_respected_for_smaller_prompts(self):
        count = estimate_tokens(make_long_prompt.generate(1024))
        self.assertGreaterEqual(count, 1024)
        self.assertLessEqual(count, int(1024 * 1.25))

    def test_deterministic_for_a_seed(self):
        self.assertEqual(
            make_long_prompt.generate(512, seed=3),
            make_long_prompt.generate(512, seed=3),
        )

    def test_seed_changes_the_text(self):
        self.assertNotEqual(
            make_long_prompt.generate(512, seed=1),
            make_long_prompt.generate(512, seed=2),
        )

    def test_text_is_ascii_synthetic_prose(self):
        text = make_long_prompt.generate(2048)
        self.assertTrue(text.isascii())
        self.assertIn("The ", text)
        self.assertNotIn("http", text)

    def test_rejects_tiny_targets(self):
        with self.assertRaises(ValueError):
            make_long_prompt.generate(8)

    def test_paragraph_shape(self):
        text = make_long_prompt.generate(1024)
        self.assertIn("\n\n", text)
        self.assertFalse(text.startswith("\n"))


class CliTests(unittest.TestCase):
    def test_writes_file_without_polluting_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "prompt.txt"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(io.StringIO()):
                code = make_long_prompt.main(["--tokens", "1024", "-o", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual(stdout.getvalue(), "")
            text = out.read_text(encoding="utf-8")
            self.assertGreaterEqual(estimate_tokens(text), 1024)

    def test_stdout_by_default(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(io.StringIO()):
            code = make_long_prompt.main(["--tokens", "256"])
        self.assertEqual(code, 0)
        self.assertGreaterEqual(estimate_tokens(stdout.getvalue()), 256)

    def test_count_only_prints_the_estimate(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(io.StringIO()):
            code = make_long_prompt.main(["--tokens", "512", "--count-only"])
        self.assertEqual(code, 0)
        self.assertGreaterEqual(int(stdout.getvalue().strip()), 512)


if __name__ == "__main__":
    unittest.main()
