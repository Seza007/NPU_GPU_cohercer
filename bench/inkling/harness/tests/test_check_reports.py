"""Self-tests for check_reports.py: the W8 speed gate must fail closed."""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_reports as cr  # noqa: E402

OK_GATES = {"gates": {"speed": {"ok": True}}, "ok": True}


def e2e(stock_pp=100.0, stock_tg=20.0, cand_pp=120.0, cand_tg=25.0, with_candidate=True, with_stock=True):
    results = {}
    if with_stock:
        results["i-stock"] = {"rows": [
            {"n_prompt": 512, "n_gen": 0, "avg_ts": stock_pp},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": stock_tg},
        ]}
    if with_candidate:
        results["mode2a-accel"] = {"rows": [
            {"n_prompt": 512, "n_gen": 0, "avg_ts": cand_pp},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": cand_tg},
        ]}
    payload = copy.deepcopy(OK_GATES)
    payload["results"] = results
    return payload


class CheckReportsTest(unittest.TestCase):
    def test_candidate_beats_stock_passes(self):
        failures, lines = cr.evaluate(copy.deepcopy(OK_GATES), e2e(), copy.deepcopy(OK_GATES))
        self.assertEqual(failures, [])
        self.assertEqual(len(lines), 2)

    def test_candidate_slower_fails(self):
        failures, _ = cr.evaluate(copy.deepcopy(OK_GATES), e2e(cand_tg=10.0), copy.deepcopy(OK_GATES))
        self.assertTrue(any("tg128" in item for item in failures))

    def test_missing_candidate_rows_fail_closed(self):
        failures, _ = cr.evaluate(copy.deepcopy(OK_GATES), e2e(with_candidate=False), copy.deepcopy(OK_GATES))
        self.assertTrue(failures, "missing candidate rows must not pass")

    def test_missing_stock_rows_fail_closed(self):
        failures, _ = cr.evaluate(copy.deepcopy(OK_GATES), e2e(with_stock=False), copy.deepcopy(OK_GATES))
        self.assertTrue(failures, "missing stock rows must not pass")

    def test_missing_report_fails(self):
        failures, _ = cr.evaluate(None, e2e(), copy.deepcopy(OK_GATES))
        self.assertTrue(any("stock report missing" in item for item in failures))

    def test_failed_gate_fails(self):
        bad = {"gates": {"speed": {"ok": False, "reason": "x"}}, "ok": True}
        failures, _ = cr.evaluate(bad, e2e(), copy.deepcopy(OK_GATES))
        self.assertTrue(failures)

    def test_report_without_gates_fails(self):
        failures, _ = cr.evaluate({"ok": True}, e2e(), copy.deepcopy(OK_GATES))
        self.assertTrue(any("no gates" in item for item in failures))


def stock_report(pp=100.0, tg=20.0, ok=True):
    return {"ok": ok, "results": {"stock": {"rows": [
        {"n_prompt": 512, "n_gen": 0, "avg_ts": pp},
        {"n_prompt": 0, "n_gen": 128, "avg_ts": tg},
    ]}}}


class StockOnlyGateTest(unittest.TestCase):
    def test_complete_stock_report_passes(self):
        failures, lines = cr.evaluate_stock_only(stock_report())
        self.assertEqual(failures, [])
        self.assertEqual(len(lines), 2)

    def test_missing_report_fails(self):
        failures, _ = cr.evaluate_stock_only(None)
        self.assertTrue(failures)

    def test_ok_false_fails(self):
        failures, _ = cr.evaluate_stock_only(stock_report(ok=False))
        self.assertTrue(any("ok != true" in item for item in failures))

    def test_missing_tg_row_fails(self):
        report = stock_report()
        report["results"]["stock"]["rows"] = report["results"]["stock"]["rows"][:1]
        failures, _ = cr.evaluate_stock_only(report)
        self.assertTrue(any("tg128" in item for item in failures))

    def test_zero_throughput_fails(self):
        failures, _ = cr.evaluate_stock_only(stock_report(pp=0.0))
        self.assertTrue(any("pp512" in item for item in failures))


if __name__ == "__main__":
    unittest.main()
