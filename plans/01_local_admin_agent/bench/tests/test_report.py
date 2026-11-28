"""Tests for bench/report.py: table filling, gate logic and markdown output."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench import report


def result(
    row=None,
    *,
    kind="flm",
    model="",
    engine="",
    power_cap=None,
    prefill=None,
    decode=None,
    temp=None,
    created_at="2026-11-04T00:00:00+00:00",
    source=None,
):
    data = {
        "kind": kind,
        "test": "t",
        "row": row,
        "model": model,
        "engine": engine,
        "power_cap": power_cap,
        "created_at": created_at,
        "prefill_tok_s": prefill,
        "decode_tok_s": decode,
        "peak_temp_c": temp,
    }
    if source:
        data["_source"] = source
    return data


def gates_by_number(results):
    table = report.build_table(results)
    gates = report.evaluate_gates(table)
    return table, {gate.number: gate for gate in gates}, report.decide(gates)


class SeedTests(unittest.TestCase):
    def test_preseeded_baseline_rows(self):
        table = report.build_table([])
        self.assertEqual(table["baseline-npu"].decode.text, "~19")
        self.assertEqual(table["baseline-npu"].temp.text, "~80")
        self.assertEqual(table["baseline-npu"].power.text, "uncapped")
        self.assertEqual(table["baseline-vulkan"].decode.text, "~18–19")
        self.assertEqual(table["baseline-vulkan"].temp.text, "~80")
        self.assertEqual(table["capped-vulkan"].power.text, "25")
        self.assertEqual(table["brain"].power.text, "25")
        self.assertEqual(table["prefill-npu"].prefill.text, "")
        self.assertTrue(table["baseline-npu"].decode.approx)
        self.assertAlmostEqual(table["baseline-vulkan"].decode.value, 18.5)

    def test_result_overrides_seed(self):
        table, _, _ = gates_by_number(
            [result(row="baseline-vulkan", decode=20.4, temp=84.0)]
        )
        self.assertEqual(table["baseline-vulkan"].decode.text, "20.4")
        self.assertFalse(table["baseline-vulkan"].decode.approx)
        self.assertEqual(table["baseline-vulkan"].temp.text, "84.0")

    def test_newest_result_wins(self):
        results = [
            result(row="baseline-vulkan", decode=20.0, created_at="2026-11-04T01:00:00+00:00"),
            result(row="baseline-vulkan", decode=19.0, created_at="2026-11-04T02:00:00+00:00"),
        ]
        table = report.build_table(results)
        self.assertEqual(table["baseline-vulkan"].decode.text, "19.0")

    def test_missing_temperature_keeps_seed(self):
        table = report.build_table([result(row="baseline-npu", decode=18.0)])
        self.assertEqual(table["baseline-npu"].decode.text, "18.0")
        self.assertEqual(table["baseline-npu"].temp.text, "~80")


class RowInferenceTests(unittest.TestCase):
    def test_explicit_row_wins(self):
        self.assertEqual(
            report.resolve_row(result(row="mod", model="Qwen3.6-35B-A3B-IQ3")), "mod"
        )

    def test_unknown_row_falls_back_to_inference(self):
        self.assertEqual(
            report.resolve_row(result(row="nope", model="LFM2.5-1.2B", engine="npu")),
            "mod",
        )

    def test_npu_prefill_and_baseline(self):
        self.assertEqual(
            report.resolve_row(result(model="Qwen3.5-4B", engine="npu", prefill=100.0)),
            "prefill-npu",
        )
        self.assertEqual(
            report.resolve_row(result(model="Qwen3.5-4B", engine="flm")), "baseline-npu"
        )

    def test_vulkan_variants(self):
        self.assertEqual(
            report.resolve_row(
                result(model="Qwen3.5-4B", engine="vulkan", power_cap=25)
            ),
            "capped-vulkan",
        )
        self.assertEqual(
            report.resolve_row(
                result(model="Qwen3.5-4B", engine="vulkan", power_cap="uncapped", prefill=100.0)
            ),
            "prefill-vulkan",
        )
        self.assertEqual(
            report.resolve_row(result(model="Qwen3.5-4B", engine="vulkan")),
            "baseline-vulkan",
        )

    def test_brain_and_mod(self):
        self.assertEqual(
            report.resolve_row(
                result(model="Qwen3.6-35B-A3B-IQ3", engine="vulkan", power_cap=25)
            ),
            "brain",
        )
        self.assertEqual(
            report.resolve_row(result(model="LFM2.5-1.2B", engine="npu")), "mod"
        )


class Gate1Tests(unittest.TestCase):
    def test_pass_at_two_times(self):
        _, gates, decisions = gates_by_number(
            [
                result(row="prefill-npu", prefill=840.0),
                result(row="prefill-vulkan", prefill=420.0),
            ]
        )
        self.assertEqual(gates[1].status, "PASS")
        self.assertIn("2.00×", gates[1].numbers)
        self.assertEqual(decisions.hybrid, "go")

    def test_pass_at_three_times_or_more(self):
        _, gates, _ = gates_by_number(
            [
                result(row="prefill-npu", prefill=1260.0),
                result(row="prefill-vulkan", prefill=420.0),
            ]
        )
        self.assertEqual(gates[1].status, "PASS")
        self.assertIn("3.00×", gates[1].numbers)

    def test_pass_when_clearly_cooler_at_equal_speed(self):
        _, gates, decisions = gates_by_number(
            [
                result(row="prefill-npu", prefill=420.0, temp=70.0),
                result(row="prefill-vulkan", prefill=420.0, temp=80.0),
            ]
        )
        self.assertEqual(gates[1].status, "PASS")
        self.assertIn("cooler", gates[1].numbers)
        self.assertEqual(decisions.hybrid, "go")

    def test_fail_when_slower_and_not_cooler(self):
        _, gates, decisions = gates_by_number(
            [
                result(row="prefill-npu", prefill=210.0, temp=79.0),
                result(row="prefill-vulkan", prefill=420.0, temp=80.0),
            ]
        )
        self.assertEqual(gates[1].status, "FAIL")
        self.assertIn("0.50×", gates[1].numbers)
        self.assertEqual(decisions.hybrid, "drop")

    def test_fail_when_equal_but_not_cooler(self):
        _, gates, _ = gates_by_number(
            [
                result(row="prefill-npu", prefill=420.0, temp=79.0),
                result(row="prefill-vulkan", prefill=420.0, temp=80.0),
            ]
        )
        self.assertEqual(gates[1].status, "FAIL")

    def test_pending_without_both_prefills(self):
        _, gates, decisions = gates_by_number(
            [result(row="prefill-npu", prefill=840.0)]
        )
        self.assertEqual(gates[1].status, "PENDING")
        self.assertIn("Vulkan", gates[1].numbers)
        self.assertEqual(decisions.hybrid, "pending")


class Gate2Tests(unittest.TestCase):
    def test_pass_when_roughly_equal(self):
        _, gates, decisions = gates_by_number(
            [
                result(row="prefill-npu", prefill=420.0),
                result(row="prefill-vulkan", prefill=430.0),
            ]
        )
        self.assertEqual(gates[2].status, "PASS")
        self.assertEqual(decisions.hybrid, "drop")

    def test_fail_when_not_equal(self):
        _, gates, _ = gates_by_number(
            [
                result(row="prefill-npu", prefill=840.0),
                result(row="prefill-vulkan", prefill=420.0),
            ]
        )
        self.assertEqual(gates[2].status, "FAIL")

    def test_pending_without_data(self):
        _, gates, _ = gates_by_number([])
        self.assertEqual(gates[2].status, "PENDING")


class Gate3Tests(unittest.TestCase):
    def test_pass_within_ten_percent(self):
        _, gates, decisions = gates_by_number(
            [result(row="capped-vulkan", power_cap=25, decode=17.5)]
        )
        self.assertEqual(gates[3].status, "PASS")
        self.assertIn("94.6%", gates[3].numbers)
        self.assertIn("preseeded", gates[3].numbers)
        self.assertEqual(decisions.power_cap, "keep")

    def test_fail_beyond_ten_percent(self):
        _, gates, decisions = gates_by_number(
            [result(row="capped-vulkan", power_cap=25, decode=15.0)]
        )
        self.assertEqual(gates[3].status, "FAIL")
        self.assertEqual(decisions.power_cap, "revisit")

    def test_pending_without_capped_run(self):
        _, gates, decisions = gates_by_number(
            [result(row="baseline-vulkan", decode=19.0)]
        )
        self.assertEqual(gates[3].status, "PENDING")
        self.assertEqual(decisions.power_cap, "pending")

    def test_uses_measured_baseline_when_present(self):
        _, gates, _ = gates_by_number(
            [
                result(row="baseline-vulkan", decode=20.0),
                result(row="capped-vulkan", decode=18.0),
            ]
        )
        self.assertEqual(gates[3].status, "PASS")
        self.assertIn("90.0%", gates[3].numbers)
        self.assertNotIn("preseeded", gates[3].numbers)


class Gate4Tests(unittest.TestCase):
    def test_pass_under_ten(self):
        _, gates, decisions = gates_by_number([result(row="brain", decode=8.0)])
        self.assertEqual(gates[4].status, "PASS")
        self.assertEqual(decisions.brain_quant, "drop")

    def test_fail_at_or_above_ten(self):
        _, gates, decisions = gates_by_number([result(row="brain", decode=15.0)])
        self.assertEqual(gates[4].status, "FAIL")
        self.assertEqual(decisions.brain_quant, "ok")

    def test_pending_without_brain_run(self):
        _, gates, decisions = gates_by_number([])
        self.assertEqual(gates[4].status, "PENDING")
        self.assertEqual(decisions.brain_quant, "pending")


class RenderTests(unittest.TestCase):
    def test_table_matches_plan_layout(self):
        table = report.build_table([])
        gates = report.evaluate_gates(table)
        markdown = report.render(table, gates, report.decide(gates), [])
        self.assertIn(
            "| Test | Model | Engine | Prefill (tok/s) | Decode (tok/s) | "
            "Peak temp (°C) | Power cap (W) |",
            markdown,
        )
        self.assertIn(
            "| Baseline decode | Qwen3.5-4B | NPU (FLM) |  | ~19 | ~80 | uncapped |",
            markdown,
        )
        self.assertIn(
            "| Baseline decode | Qwen3.5-4B | Vulkan + CPU |  | ~18–19 | ~80 | uncapped |",
            markdown,
        )
        self.assertIn(
            "| Capped run | Qwen3.5-4B | Vulkan, -ngl 99 |  |  |  | 25 |",
            markdown,
        )
        self.assertIn("| Brain | Qwen3.6-35B-A3B IQ3 | Vulkan |  |  |  | 25 |", markdown)
        self.assertIn("| Mod | LFM2.5-1.2B | NPU (FLM) |  |  |  |  |", markdown)
        self.assertIn("| --- | --- | --- | --- | --- | --- | --- |", markdown)

    def test_gates_and_decisions_rendered(self):
        table, gate_map, decisions = gates_by_number(
            [
                result(row="prefill-npu", prefill=840.0, temp=70.0),
                result(row="prefill-vulkan", prefill=420.0, temp=80.0),
                result(row="brain", decode=8.0),
            ]
        )
        gates = list(gate_map.values())
        markdown = report.render(table, gates, decisions, [])
        self.assertIn("1. **PASS**", markdown)
        self.assertIn("Gate: NPU prefill at least 2–3×", markdown)
        self.assertIn("Hybrid track (NPU prefill into llama.cpp): **go**", markdown)
        self.assertIn("Brain quant (Qwen3.6-35B-A3B IQ3): **drop**", markdown)
        self.assertIn("25 W power cap: **pending**", markdown)

    def test_sources_section_lists_result_files(self):
        results = [
            result(row="prefill-npu", prefill=840.0, source="a-npu-20261104.json"),
            {
                "kind": "eval",
                "cases": 64,
                "created_at": "2026-11-04T00:00:00+00:00",
            },
        ]
        table = report.build_table(results)
        gates = report.evaluate_gates(table)
        markdown = report.render(table, gates, report.decide(gates), results)
        self.assertIn("`a-npu-20261104.json` → row `prefill-npu`", markdown)


class MainTests(unittest.TestCase):
    def test_markdown_out_matches_stdout_and_skips_foreign_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            (tmpdir / "a.json").write_text(
                json.dumps(result(row="prefill-npu", prefill=840.0)), encoding="utf-8"
            )
            (tmpdir / "b.json").write_text(
                json.dumps(result(row="prefill-vulkan", prefill=420.0)), encoding="utf-8"
            )
            (tmpdir / "eval.json").write_text(
                json.dumps({"cases": 64, "leak_rate": 0.1}), encoding="utf-8"
            )
            (tmpdir / "bad.json").write_text("{not json", encoding="utf-8")
            out = tmpdir / "benchmark-log.md"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = report.main(
                    ["--results-dir", str(tmpdir), "--markdown-out", str(out)]
                )
            self.assertEqual(code, 0)
            printed = stdout.getvalue()
            self.assertEqual(printed, out.read_text(encoding="utf-8"))
            self.assertIn("1. **PASS**", printed)
            self.assertIn("Hybrid track (NPU prefill into llama.cpp): **go**", printed)
            self.assertIn("skip", stderr.getvalue())

    def test_explicit_files_argument(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.json"
            path.write_text(json.dumps(result(row="brain", decode=12.0)), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                code = report.main([str(path)])
            self.assertEqual(code, 0)
            self.assertIn("4. **FAIL**", stdout.getvalue())
            self.assertIn("Brain quant (Qwen3.6-35B-A3B IQ3): **ok**", stdout.getvalue())

    def test_empty_results_dir_still_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = report.main(["--results-dir", tmp])
            self.assertEqual(code, 0)
            self.assertIn("## Benchmark log", stdout.getvalue())
            self.assertIn("no bench results", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
