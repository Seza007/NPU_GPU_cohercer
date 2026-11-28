"""Tests for bench/parse.py against plausible fixture output."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench import parse

FIXTURES = Path(__file__).with_name("fixtures")


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class LlamaBenchTests(unittest.TestCase):
    def test_prefill_and_decode_rows(self):
        result = parse.parse_llama_bench(fixture("llama_bench.json"))
        self.assertEqual(result.prefill_tok_s, 610.44)
        self.assertEqual(result.decode_tok_s, 18.63)
        self.assertEqual(result.prefill_tokens, 8192)
        self.assertEqual(result.decode_tokens, 128)
        self.assertEqual(result.n_gpu_layers, 99)
        self.assertEqual(len(result.rows), 2)

    def test_accepts_wrapper_dict(self):
        payload = {"bench": json.loads(fixture("llama_bench.json"))}
        result = parse.parse_llama_bench(payload)
        self.assertEqual(result.prefill_tok_s, 610.44)
        self.assertEqual(result.decode_tok_s, 18.63)

    def test_derives_rate_from_avg_ns(self):
        payload = [{"n_prompt": 8192, "n_gen": 0, "avg_ns": 16_384_000_000.0}]
        result = parse.parse_llama_bench(payload)
        self.assertAlmostEqual(result.prefill_tok_s, 500.0, places=3)
        self.assertIsNone(result.decode_tok_s)

    def test_picks_largest_prompt_row(self):
        payload = [
            {"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0},
            {"n_prompt": 8192, "n_gen": 0, "avg_ts": 600.0},
            {"n_prompt": 0, "n_gen": 32, "avg_ts": 20.0},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 18.0},
        ]
        result = parse.parse_llama_bench(payload)
        self.assertEqual(result.prefill_tok_s, 600.0)
        self.assertEqual(result.decode_tok_s, 18.0)

    def test_decode_only_output(self):
        payload = [{"n_prompt": 0, "n_gen": 128, "avg_ts": 19.2}]
        result = parse.parse_llama_bench(payload)
        self.assertIsNone(result.prefill_tok_s)
        self.assertEqual(result.decode_tok_s, 19.2)

    def test_rejects_non_benchmark_json(self):
        with self.assertRaises(parse.ParseError):
            parse.parse_llama_bench('{"nope": 1}')

    def test_rejects_garbage(self):
        with self.assertRaises(parse.ParseError):
            parse.parse_llama_bench("not json at all")


class FlmParserTests(unittest.TestCase):
    def test_labelled_verbose_lines(self):
        metrics = parse.parse_flm_output(fixture("flm_verbose.txt"))
        self.assertEqual(metrics.prefill_tok_s, 126.4)
        self.assertEqual(metrics.decode_tok_s, 19.11)
        self.assertEqual(metrics.prompt_tokens, 8192)
        self.assertEqual(metrics.gen_tokens, 128)
        self.assertFalse(metrics.prefill_derived)

    def test_llamacpp_perf_lines(self):
        metrics = parse.parse_flm_output(fixture("flm_llamacpp.txt"))
        self.assertEqual(metrics.prefill_tok_s, 6590.12)
        self.assertEqual(metrics.decode_tok_s, 18.92)
        self.assertEqual(metrics.prompt_tokens, 8191)
        self.assertEqual(metrics.gen_tokens, 127)

    def test_derives_prefill_from_ttft(self):
        metrics = parse.parse_flm_output(fixture("flm_ttft.txt"))
        self.assertTrue(metrics.prefill_derived)
        self.assertAlmostEqual(metrics.prefill_tok_s, 8192 / 32.8, places=6)
        self.assertEqual(metrics.decode_tok_s, 19.4)
        self.assertEqual(metrics.ttft_s, 32.8)
        self.assertEqual(metrics.prompt_tokens, 8192)
        self.assertEqual(metrics.gen_tokens, 128)

    def test_prompt_tokens_hint_enables_derivation(self):
        metrics = parse.parse_flm_output("[flm] TTFT: 10 s", prompt_tokens=1000)
        self.assertAlmostEqual(metrics.prefill_tok_s, 100.0, places=6)
        self.assertTrue(metrics.prefill_derived)

    def test_single_unlabelled_rate_is_decode(self):
        metrics = parse.parse_flm_output(fixture("flm_single_rate.txt"))
        self.assertIsNone(metrics.prefill_tok_s)
        self.assertEqual(metrics.decode_tok_s, 19.1)

    def test_no_timings(self):
        metrics = parse.parse_flm_output(fixture("flm_garbage.txt"))
        self.assertIsNone(metrics.prefill_tok_s)
        self.assertIsNone(metrics.decode_tok_s)
        self.assertIsNone(metrics.ttft_s)

    def test_ansi_and_carriage_returns(self):
        log = "\x1b[32mPrefill: 100.5 tok/s\x1b[0m\rDecode: 20.25 tok/s\r"
        metrics = parse.parse_flm_output(log)
        self.assertEqual(metrics.prefill_tok_s, 100.5)
        self.assertEqual(metrics.decode_tok_s, 20.25)

    def test_combined_single_line(self):
        log = (
            "Prompt: 8192 tokens (prefill 65.1s, 125.8 tok/s), "
            "generated 128 tokens (decode 6.7s, 19.1 tok/s)\n"
        )
        metrics = parse.parse_flm_output(log)
        self.assertEqual(metrics.prefill_tok_s, 125.8)
        self.assertEqual(metrics.decode_tok_s, 19.1)
        self.assertEqual(metrics.prompt_tokens, 8192)
        self.assertEqual(metrics.gen_tokens, 128)

    def test_thousands_separator_tokens(self):
        log = "prompt: 8,192 tokens\nTTFT: 64 s\n"
        metrics = parse.parse_flm_output(log)
        self.assertEqual(metrics.prompt_tokens, 8192)
        self.assertAlmostEqual(metrics.prefill_tok_s, 128.0, places=6)


class SensorsTests(unittest.TestCase):
    def test_k10temp_and_amdgpu(self):
        temps = parse.parse_sensors(fixture("sensors.json"))
        self.assertAlmostEqual(temps["cpu_tctl"], 78.625, places=6)
        self.assertAlmostEqual(temps["cpu_tccd1"], 74.5, places=6)
        self.assertAlmostEqual(temps["gpu_edge"], 80.0, places=6)
        self.assertAlmostEqual(temps["gpu_junction"], 86.0, places=6)
        self.assertAlmostEqual(temps["gpu_mem"], 79.0, places=6)
        self.assertNotIn("nvme", " ".join(temps))

    def test_finds_json_after_warning_prefix(self):
        temps = parse.parse_sensors(fixture("sensors_warning.txt"))
        self.assertAlmostEqual(temps["cpu_tctl"], 55.5, places=6)

    def test_peaks_from_snapshot_stream(self):
        samples = parse.load_samples_text(fixture("sensors_snapshots.jsonl"))
        self.assertEqual(len(samples), 3)
        peak, source, peaks = parse.peak_temps(samples)
        self.assertAlmostEqual(peak, 83.5, places=6)
        self.assertEqual(source, "cpu_tctl")
        self.assertAlmostEqual(peaks["gpu_edge"], 80.5, places=6)

    def test_sampler_emits_one_line_per_sample(self):
        readings = iter([fixture("sensors.json")] * 3)

        def reader():
            return next(readings)

        slept: list[float] = []
        out = io.StringIO()
        emitted = parse.sample_sensors(
            interval=0.5, count=2, out=out, reader=reader, sleeper=slept.append
        )
        self.assertEqual(emitted, 2)
        self.assertEqual(slept, [0.5])
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertAlmostEqual(lines[0]["cpu_tctl"], 78.625, places=6)

    def test_sampler_survives_missing_sensors(self):
        def reader():
            raise parse.ParseError("sensors not found in PATH")

        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            emitted = parse.sample_sensors(
                count=1, out=out, reader=reader, sleeper=lambda _s: None
            )
        self.assertEqual(emitted, 0)
        self.assertIn("sensors not found", err.getvalue())


class HelperTests(unittest.TestCase):
    def test_estimate_tokens(self):
        self.assertEqual(parse.estimate_tokens("a" * 400), 100)
        self.assertEqual(parse.estimate_tokens("abcd"), 1)
        self.assertEqual(parse.estimate_tokens(""), 1)

    def test_normalize_power_cap(self):
        self.assertEqual(parse.normalize_power_cap(25), 25)
        self.assertEqual(parse.normalize_power_cap("25"), 25)
        self.assertEqual(parse.normalize_power_cap("28.5"), 28.5)
        self.assertEqual(parse.normalize_power_cap("uncapped"), "uncapped")
        self.assertIsNone(parse.normalize_power_cap(""))
        self.assertIsNone(parse.normalize_power_cap(None))
        self.assertEqual(parse.normalize_power_cap("custom"), "custom")

    def test_is_bench_result(self):
        self.assertTrue(parse.is_bench_result({"kind": "flm"}))
        self.assertFalse(parse.is_bench_result({"cases": 64}))
        self.assertFalse(parse.is_bench_result([]))


class ResultFileTests(unittest.TestCase):
    def test_build_llama_bench_result(self):
        result = parse.build_llama_bench_result(
            fixture("llama_bench.json"),
            test="prefill-8k-vulkan",
            model="Qwen3.5-4B",
            engine="vulkan",
            row="prefill-vulkan",
            power_cap="uncapped",
            created_at="2026-11-04T00:00:00+00:00",
        )
        self.assertEqual(result["kind"], "llama-bench")
        self.assertEqual(result["prefill_tok_s"], 610.44)
        self.assertEqual(result["decode_tok_s"], 18.63)
        self.assertEqual(result["power_cap"], "uncapped")
        self.assertEqual(len(result["bench"]), 2)
        self.assertEqual(result["created_at"], "2026-11-04T00:00:00+00:00")

    def test_build_flm_result(self):
        result = parse.build_flm_result(
            fixture("flm_verbose.txt"),
            test="prefill-8k-npu",
            model="Qwen3.5-4B",
            power_cap=25,
        )
        self.assertEqual(result["kind"], "flm")
        self.assertEqual(result["prefill_tok_s"], 126.4)
        self.assertEqual(result["decode_tok_s"], 19.11)
        self.assertEqual(result["power_cap"], 25)
        self.assertIn("126.4", result["raw_log"])
        self.assertEqual(result["flm"]["prompt_tokens"], 8192)

    def test_attach_temperatures(self):
        result = {"kind": "flm"}
        parse.attach_temperatures(
            result, samples_text=fixture("sensors_snapshots.jsonl")
        )
        self.assertEqual(result["peak_temp_c"], 83.5)
        self.assertEqual(result["temp_source"], "cpu_tctl")
        self.assertEqual(result["temps"]["gpu_edge"], 80.5)

    def test_attach_temperatures_without_samples(self):
        result = {"kind": "flm"}
        parse.attach_temperatures(result, samples_text="")
        self.assertIsNone(result["peak_temp_c"])
        self.assertIsNone(result["temp_source"])
        self.assertEqual(result["temps"], {})

    def test_write_result_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            temps = tmpdir / "temps.jsonl"
            temps.write_text(fixture("sensors_snapshots.jsonl"), encoding="utf-8")
            out = tmpdir / "results" / "prefill-vulkan-20261104-090000.json"
            with contextlib.redirect_stdout(io.StringIO()) as stdout, \
                    contextlib.redirect_stderr(io.StringIO()):
                code = parse.main(
                    [
                        "write-result",
                        "--kind",
                        "llama-bench",
                        "--bench-path",
                        str(FIXTURES / "llama_bench.json"),
                        "--temps-path",
                        str(temps),
                        "--test",
                        "prefill-8k-vulkan",
                        "--model",
                        "Qwen3.5-4B",
                        "--engine",
                        "vulkan",
                        "--row",
                        "prefill-vulkan",
                        "--power-cap",
                        "25",
                        "--command",
                        "llama-bench -m model.gguf -p 8192 -n 128 -o json",
                        "--out",
                        str(out),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(stdout.getvalue().strip(), str(out))
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["peak_temp_c"], 83.5)
            self.assertEqual(data["power_cap"], 25)
            self.assertEqual(data["row"], "prefill-vulkan")
            self.assertEqual(data["decode_tok_s"], 18.63)

    def test_write_result_cli_flm(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "npu.json"
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
                code = parse.main(
                    [
                        "write-result",
                        "--kind",
                        "flm",
                        "--log-path",
                        str(FIXTURES / "flm_verbose.txt"),
                        "--test",
                        "prefill-8k-npu",
                        "--model",
                        "Qwen3.5-4B",
                        "--row",
                        "prefill-npu",
                        "--out",
                        str(out),
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["engine"], "npu")
            self.assertEqual(data["prefill_tok_s"], 126.4)
            self.assertIsNone(data["peak_temp_c"])

    def test_bad_json_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("not json", encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = parse.main(["llama-bench", str(bad)])
            self.assertEqual(code, 2)
            self.assertIn("error:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
