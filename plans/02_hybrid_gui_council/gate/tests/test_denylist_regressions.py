"""Regression tests for denylist parsing and literal punctuation handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from gate.scrub import load_denylist, scrub


class DenylistRegressionTests(unittest.TestCase):
    def test_hash_without_preceding_whitespace_is_part_of_term(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "denylist.txt"
            path.write_text("Project#Narwhal\n# comment\nOther # trailing comment\n", encoding="utf-8")
            terms = load_denylist(path)
        self.assertEqual(terms, ["Project#Narwhal", "Other"])
        cleaned, _hits = scrub("Project#Narwhal ships on schedule.", denylist=terms)
        self.assertNotIn("Narwhal", cleaned)

    def test_regex_metacharacters_are_literal_chunk_separators(self):
        terms = ("Foo.*Bar", "Foo|Bar", "Foo(x)Bar", "Foo+Bar?", "Foo\\Bar", "Foo^Bar$")
        for term in terms:
            with self.subTest(term=term):
                cleaned, hits = scrub(f"Synthetic {term} note.", denylist=[term])
                self.assertNotIn("Foo", cleaned)
                self.assertNotIn("Bar", cleaned)
                self.assertTrue(hits)

    def test_plain_separator_terms_do_not_redact_individual_words(self):
        cleaned, hits = scrub("This test is synthetic.", denylist=["Zephyr-test"])
        self.assertEqual(cleaned, "This test is synthetic.")
        self.assertFalse(hits)

    def test_metacharacter_term_still_redacts_literal_parts(self):
        cleaned, hits = scrub("Foo is synthetic.", denylist=["Foo.*Bar"])
        self.assertNotIn("Foo", cleaned)
        self.assertTrue(hits)


if __name__ == "__main__":
    unittest.main()
