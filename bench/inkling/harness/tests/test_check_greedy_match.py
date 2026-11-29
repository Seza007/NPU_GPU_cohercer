"""Self-tests for check_greedy_match.py: exact gate, empty output, pair count."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_greedy_match as cg  # noqa: E402

TEXT = " ".join("w%d" % i for i in range(64))


def results(ref, cand):
    return {"stock": {"text": ref}, "vkscale": {"text": cand}}


class GreedyGateTest(unittest.TestCase):
    def spec(self, **gate):
        base = {"require_exact": True, "min_match": 64, "of": 64, "expected_pairs": 1}
        base.update(gate)
        return {"gate": base, "pairs": [["stock", "vkscale"]]}

    def test_identical_transcripts_pass(self):
        _, failures = cg.evaluate_pairs(self.spec(), results(TEXT, TEXT))
        self.assertEqual(failures, [])

    def test_one_word_difference_fails_exact_gate(self):
        changed = TEXT.replace("w40", "x40")
        _, failures = cg.evaluate_pairs(self.spec(), results(TEXT, changed))
        self.assertTrue(failures, "63/64 must not pass an exact gate")

    def test_empty_generation_fails(self):
        _, failures = cg.evaluate_pairs(self.spec(), results(TEXT, "   "))
        self.assertTrue(any("empty generation" in item for item in failures))

    def test_wrong_pair_count_fails(self):
        spec = self.spec(expected_pairs=2)
        _, failures = cg.evaluate_pairs(spec, results(TEXT, TEXT))
        self.assertTrue(any("expected 2 pair" in item for item in failures))

    def test_no_pairs_fails(self):
        spec = {"gate": {"expected_pairs": 1}, "pairs": []}
        _, failures = cg.evaluate_pairs(spec, {})
        self.assertTrue(failures)

    def test_similarity_gate_accepts_63_of_64(self):
        spec = self.spec(require_exact=False, min_match=63)
        changed = TEXT.replace("w40", "x40")
        _, failures = cg.evaluate_pairs(spec, results(TEXT, changed))
        self.assertEqual(failures, [])

    def test_early_eos_requires_exact(self):
        short = " ".join("w%d" % i for i in range(10))
        spec = self.spec(require_exact=False, expected_pairs=1)
        other = short.replace("w3", "x3")
        _, failures = cg.evaluate_pairs(spec, results(short, other))
        self.assertTrue(failures)


if __name__ == "__main__":
    unittest.main()
