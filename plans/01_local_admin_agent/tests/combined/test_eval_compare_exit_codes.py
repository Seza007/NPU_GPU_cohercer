"""eval.compare exit codes, run as the real CLI on synthetic report files.

Documented contract: exit 0 only when B lowers the leak rate AND does not raise
the over-clean rate. Every other outcome, including an unchanged leak rate, exits 1.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _run_compare(a: dict, b: dict) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as raw_tmp:
        temp = Path(raw_tmp)
        first = temp / "run-a.json"
        second = temp / "run-b.json"
        first.write_text(json.dumps(a), encoding="utf-8")
        second.write_text(json.dumps(b), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-m", "eval.compare", str(first), str(second)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )


def _report(leak: float, over_clean: float) -> dict:
    return {"leak_rate": leak, "over_clean_rate": over_clean, "bounce_rate": 0.0, "cases": 8}


class CompareExitCodeTests(unittest.TestCase):
    def test_leak_drop_with_equal_over_clean_exits_zero(self):
        completed = _run_compare(_report(0.25, 0.0), _report(0.125, 0.0))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Leak rate", completed.stdout)

    def test_leak_drop_with_over_clean_also_dropping_exits_zero(self):
        completed = _run_compare(_report(0.25, 0.1), _report(0.125, 0.05))
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_equal_leak_rate_exits_one_even_when_over_clean_is_equal(self):
        completed = _run_compare(_report(0.25, 0.0), _report(0.25, 0.0))
        self.assertEqual(completed.returncode, 1, completed.stdout)

    def test_equal_leak_rate_exits_one_even_when_over_clean_drops(self):
        completed = _run_compare(_report(0.25, 0.1), _report(0.25, 0.05))
        self.assertEqual(completed.returncode, 1, completed.stdout)

    def test_over_clean_rising_exits_one_even_when_leak_drops(self):
        completed = _run_compare(_report(0.25, 0.0), _report(0.125, 0.05))
        self.assertEqual(completed.returncode, 1, completed.stdout)

    def test_leak_rising_exits_one(self):
        completed = _run_compare(_report(0.125, 0.0), _report(0.25, 0.0))
        self.assertEqual(completed.returncode, 1, completed.stdout)


if __name__ == "__main__":
    unittest.main()
