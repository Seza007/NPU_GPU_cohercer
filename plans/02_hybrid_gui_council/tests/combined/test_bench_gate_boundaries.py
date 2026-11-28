"""bench.report gate decisions at the exact documented thresholds.

Thresholds come from the plan's gate wording: gate 1 "at least 2-3x" (2.0x
inclusive), "roughly equal" / "within ~10%" (inclusive ±10%), "clearly cooler"
(>= 5 C), and "under ~10 tok/s" (strict, so 10.0 is not under). Results are
synthetic and fed in-process through build_table / evaluate_gates / decide.
Every case sets baseline-vulkan decode explicitly so the plan's seeded 18.5
never silently becomes the denominator.
"""

from __future__ import annotations

import unittest

from bench import report as bench_report


CREATED = "2026-11-04T00:00:00+00:00"


def _row(row: str, *, prefill=None, decode=None, temp=None, power=None) -> dict:
    return {
        "kind": "llama-bench",
        "test": row,
        "row": row,
        "model": "Synthetic-Model",
        "engine": "synthetic",
        "created_at": CREATED,
        "power_cap": power,
        "prefill_tok_s": prefill,
        "decode_tok_s": decode,
        "peak_temp_c": temp,
    }


def _prefill_rows(npu: float, vulkan: float, npu_temp: float = 80.0, vulkan_temp: float = 80.0) -> list[dict]:
    return [
        _row("prefill-npu", prefill=npu, temp=npu_temp),
        _row("prefill-vulkan", prefill=vulkan, temp=vulkan_temp),
    ]


def _decode_rows(capped: float, baseline: float) -> list[dict]:
    return [
        _row("baseline-vulkan", decode=baseline),
        _row("capped-vulkan", decode=capped, power=25),
    ]


def _gates(results: list[dict]) -> list[bench_report.GateResult]:
    return bench_report.evaluate_gates(bench_report.build_table(results))


def _statuses(results: list[dict]) -> list[str]:
    return [gate.status for gate in _gates(results)]


class Gate1BoundaryTests(unittest.TestCase):
    def test_exactly_two_x_prefill_passes(self):
        gate1 = _gates(_prefill_rows(80.0, 40.0))[0]
        self.assertEqual(gate1.status, "PASS", gate1.numbers)

    def test_just_under_two_x_prefill_fails(self):
        gate1 = _gates(_prefill_rows(79.9, 40.0))[0]
        self.assertEqual(gate1.status, "FAIL", gate1.numbers)

    def test_equal_speed_exactly_five_c_cooler_passes(self):
        gate1 = _gates(_prefill_rows(100.0, 100.0, npu_temp=75.0, vulkan_temp=80.0))[0]
        self.assertEqual(gate1.status, "PASS", gate1.numbers)

    def test_equal_speed_just_under_five_c_cooler_fails(self):
        gate1 = _gates(_prefill_rows(100.0, 100.0, npu_temp=75.1, vulkan_temp=80.0))[0]
        self.assertEqual(gate1.status, "FAIL", gate1.numbers)

    def test_equal_speed_plus_ten_percent_and_five_c_cooler_passes(self):
        gate1 = _gates(_prefill_rows(110.0, 100.0, npu_temp=75.0, vulkan_temp=80.0))[0]
        self.assertEqual(gate1.status, "PASS", gate1.numbers)


class Gate2BoundaryTests(unittest.TestCase):
    def test_exactly_minus_ten_percent_is_roughly_equal(self):
        gate2 = _gates(_prefill_rows(90.0, 100.0))[1]
        self.assertEqual(gate2.status, "PASS", gate2.numbers)

    def test_exactly_plus_ten_percent_is_roughly_equal(self):
        gate2 = _gates(_prefill_rows(110.0, 100.0))[1]
        self.assertEqual(gate2.status, "PASS", gate2.numbers)

    def test_just_outside_ten_percent_is_not_equal_on_either_side(self):
        self.assertEqual(_gates(_prefill_rows(111.0, 100.0))[1].status, "FAIL")
        self.assertEqual(_gates(_prefill_rows(89.0, 100.0))[1].status, "FAIL")


class Gate3BoundaryTests(unittest.TestCase):
    def test_exactly_ninety_percent_capped_decode_passes(self):
        # Several pairs that all equal 0.9 as a ratio, to guard against a single lucky float.
        for capped, baseline in ((18.0, 20.0), (27.0, 30.0), (22.5, 25.0), (17.1, 19.0), (9.0, 10.0)):
            with self.subTest(capped=capped, baseline=baseline):
                gate3 = _gates(_decode_rows(capped, baseline))[2]
                self.assertEqual(gate3.status, "PASS", gate3.numbers)

    def test_just_under_ninety_percent_capped_decode_fails(self):
        gate3 = _gates(_decode_rows(17.9, 20.0))[2]
        self.assertEqual(gate3.status, "FAIL", gate3.numbers)

    def test_capped_run_faster_than_baseline_passes(self):
        gate3 = _gates(_decode_rows(22.0, 20.0))[2]
        self.assertEqual(gate3.status, "PASS", gate3.numbers)


class Gate4BoundaryTests(unittest.TestCase):
    def _brain(self, decode: float) -> list[dict]:
        return [_row("brain", decode=decode, power=25)]

    def test_exactly_ten_tok_per_s_is_not_under_ten_so_fails(self):
        gate4 = _gates(self._brain(10.0))[3]
        self.assertEqual(gate4.status, "FAIL", gate4.numbers)

        decisions = bench_report.decide(_gates(self._brain(10.0)))
        self.assertEqual(decisions.brain_quant, "ok")

    def test_just_under_ten_tok_per_s_passes_and_drops_the_quant(self):
        gate4 = _gates(self._brain(9.99))[3]
        self.assertEqual(gate4.status, "PASS", gate4.numbers)

        decisions = bench_report.decide(_gates(self._brain(9.99)))
        self.assertEqual(decisions.brain_quant, "drop")


if __name__ == "__main__":
    unittest.main()
