"""Bounded-memory regression coverage for denylist matcher construction."""

from __future__ import annotations

import subprocess
import sys
import unittest

from gate.scrub import scrub


class DenylistMemoryTests(unittest.TestCase):
    def test_fast_matcher_keeps_non_separator_punctuation_as_a_boundary(self):
        cleaned, hits = scrub("Blue#fin", denylist=["Bluefin"])
        self.assertEqual((cleaned, hits), ("Blue#fin", []))

        cleaned, hits = scrub("Blue_fin", denylist=["Bluefin"])
        self.assertNotIn("Blue_fin", cleaned)
        self.assertTrue(hits)

    def test_long_and_large_denylists_fit_a_subprocess_memory_cap(self):
        script = r'''import resource
import time
from gate.scrub import scrub

cap = 300 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

def check_clean(term_list):
    start = time.monotonic()
    result = scrub("A generic clean request.", denylist=term_list)
    elapsed = time.monotonic() - start
    assert result == ("A generic clean request.", []), result
    assert elapsed < 2.0, elapsed

check_clean(["a" * 100_000])
check_clean(["a" * 5_000])
check_clean([f"denylist-entry-{index:05d}-" + "x" * 29 for index in range(10_000)])
cleaned, hits = scrub("ioeast", denylist=["1o3457"])
assert cleaned == "<NAME>" and hits, (cleaned, hits)
'''
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
