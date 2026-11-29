"""Self-tests for check_perplexity.py: strict parsing and the G-K3 quality gate."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_perplexity as cp  # noqa: E402

GOOD_QUALITY = """
llama_perf_context_print: load time = 1.0 ms
Mean    KLD:   0.000812 ± 0.000100
Maximum KLD:   0.123000
Mean PPL(Q)/PPL(base)         :   1.001000 ± 0.000300
Same top p:  99.512 ± 0.123 %
"""

GATE = {"max_mean_kld": 0.003, "max_dppl_pct": 0.3, "min_top1_pct": 98.5}


class ParseTest(unittest.TestCase):
    def test_ppl_exactly_one(self):
        value, err = cp.parse_ppl("Final estimate: PPL = 6.1234 +/- 0.05")
        self.assertEqual(err, "")
        self.assertAlmostEqual(value, 6.1234)

    def test_ppl_ambiguous_rejected(self):
        text = "Final estimate: PPL = 6.1 +/- 0.1\nFinal estimate: PPL = 6.2 +/- 0.1"
        value, err = cp.parse_ppl(text)
        self.assertIsNone(value)
        self.assertIn("expected exactly one", err)

    def test_ppl_missing_rejected(self):
        value, err = cp.parse_ppl("nothing useful here")
        self.assertIsNone(value)
        self.assertTrue(err)

    def test_quality_parses_good_output(self):
        values, errors = cp.parse_quality(GOOD_QUALITY)
        self.assertEqual(errors, [])
        self.assertAlmostEqual(values["mean_kld"], 0.000812)
        self.assertAlmostEqual(values["dppl_pct"], 0.1, places=6)
        self.assertAlmostEqual(values["top1_pct"], 99.512)

    def test_quality_missing_kld_rejected(self):
        text = GOOD_QUALITY.replace("Mean    KLD:", "Other:")
        values, errors = cp.parse_quality(text)
        self.assertIsNone(values)
        self.assertTrue(any("Mean KLD" in item for item in errors))

    def test_quality_non_finite_rejected(self):
        text = GOOD_QUALITY.replace("0.000812", "nan")
        values, errors = cp.parse_quality(text)
        self.assertIsNone(values)
        self.assertTrue(errors)

    def test_quality_top1_out_of_range_rejected(self):
        text = GOOD_QUALITY.replace("99.512", "150.0")
        values, errors = cp.parse_quality(text)
        self.assertIsNone(values)
        self.assertTrue(any("out of range" in item for item in errors))


class GateTest(unittest.TestCase):
    def test_good_values_pass(self):
        _, failures = cp.quality_gates({"mean_kld": 0.001, "dppl_pct": 0.1, "top1_pct": 99.0}, GATE)
        self.assertEqual(failures, [])

    def test_kld_over_threshold_fails(self):
        _, failures = cp.quality_gates({"mean_kld": 0.004, "dppl_pct": 0.0, "top1_pct": 99.0}, GATE)
        self.assertTrue(any("Mean KLD" in item for item in failures))

    def test_ppl_increase_over_threshold_fails(self):
        _, failures = cp.quality_gates({"mean_kld": 0.001, "dppl_pct": 0.5, "top1_pct": 99.0}, GATE)
        self.assertTrue(any("dPPL" in item for item in failures))

    def test_top1_below_threshold_fails(self):
        _, failures = cp.quality_gates({"mean_kld": 0.001, "dppl_pct": 0.0, "top1_pct": 98.0}, GATE)
        self.assertTrue(any("Same top p" in item for item in failures))

    def test_ppl_decrease_is_not_a_failure(self):
        _, failures = cp.quality_gates({"mean_kld": 0.001, "dppl_pct": -1.0, "top1_pct": 99.0}, GATE)
        self.assertEqual(failures, [])


class ArgvTest(unittest.TestCase):
    def test_reference_saves_logits_candidate_reads_them(self):
        run = {"argv": ["llama-perplexity", "-m", "m.gguf"]}
        base = cp.build_argv(run, "quality", 0, "/w/base.logits")
        cand = cp.build_argv(run, "quality", 1, "/w/base.logits")
        self.assertIn("--save-all-logits", base)
        self.assertIn("--kl-divergence", cand)
        self.assertEqual(cand[cand.index("--kl-divergence-base") + 1], "/w/base.logits")


if __name__ == "__main__":
    unittest.main()
