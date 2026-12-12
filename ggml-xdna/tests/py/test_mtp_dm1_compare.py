"""Tests for the D-M1 MTP quality gate (``bench/v3/moe/mtp_dm1/compare_logprobs.py``).

The module's HTTP layer is replaced with a fake, so no server, model, GPU, or
network is involved.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

GGML_XDNA_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = (
    GGML_XDNA_ROOT / "bench" / "v3" / "moe" / "mtp_dm1" / "compare_logprobs.py"
)


def _load_module():
    name = "mtp_dm1_compare_logprobs"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _dist(*pairs: tuple[int, float]) -> list[tuple[int, float]]:
    """Build a top list from (token id, probability) pairs."""
    return [(token, math.log(prob)) for token, prob in pairs]


def _top_response(
    top: list[tuple[int, float]],
    *,
    field: str = "top_logprobs",
    value: str = "logprob",
) -> dict:
    return {
        "completion_probabilities": [
            {field: [{"id": token, value: logprob} for token, logprob in top]}
        ]
    }


class _Server:
    """Fake llama-server HTTP layer; responses are consumed in call order."""

    def __init__(self, tokenize_ids: list[int], completions: list[dict]):
        self.tokenize_ids = list(tokenize_ids)
        self.completions = list(completions)
        self.tokenize_requests: list[dict] = []
        self.completion_requests: list[dict] = []

    def post_json(self, url: str, body: dict, timeout: float) -> dict:
        if url.endswith("/tokenize"):
            self.tokenize_requests.append(body)
            return {"tokens": list(self.tokenize_ids)}
        if url.endswith("/completion"):
            self.completion_requests.append(body)
            if not self.completions:
                raise AssertionError("unexpected completion request")
            return self.completions.pop(0)
        raise AssertionError(f"unexpected URL {url}")


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_module()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _write_jsonl(self, name: str, rows: list[dict]) -> Path:
        path = self.tmp / name
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        return path

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", stdout), mock.patch("sys.stderr", stderr):
            rc = self.mod.main(argv)
        return rc, stdout.getvalue(), stderr.getvalue()

    def _row(
        self,
        prompt_id: str,
        position: int,
        top: list[tuple[int, float]],
        *,
        forced: int | None = None,
        label: str = "run",
    ) -> dict:
        return {
            "id": prompt_id,
            "k": position,
            "label": label,
            "forced": top[0][0] if forced is None else forced,
            "top": [[token, logprob] for token, logprob in top],
        }

    def _capture_file(self, name: str, rows: list[dict]) -> Path:
        return self._write_jsonl(name, rows)


class KlMathTests(_Base):
    def test_identical_distributions_have_zero_kl(self) -> None:
        top = _dist((1, 0.5), (2, 0.5))
        self.assertAlmostEqual(self.mod.approximate_kl(top, top), 0.0, places=12)

    def test_kl_hand_computed_two_token_shift(self) -> None:
        # KL(.5/.5 || .25/.75) = .5 ln 2 + .5 ln(2/3)
        top_a = _dist((1, 0.5), (2, 0.5))
        top_b = _dist((1, 0.25), (2, 0.75))
        expected = 0.5 * math.log(2.0) + 0.5 * math.log(2.0 / 3.0)
        self.assertAlmostEqual(
            self.mod.approximate_kl(top_a, top_b), expected, places=12
        )

    def test_kl_uses_remainder_bucket(self) -> None:
        # A covers .9 (other .1); B covers .8 (other .2).
        top_a = _dist((1, 0.7), (2, 0.2))
        top_b = _dist((1, 0.4), (2, 0.4))
        expected = (
            0.7 * math.log(0.7 / 0.4)
            + 0.2 * math.log(0.2 / 0.4)
            + 0.1 * math.log(0.1 / 0.2)
        )
        self.assertAlmostEqual(
            self.mod.approximate_kl(top_a, top_b), expected, places=12
        )

    def test_kl_clips_zero_probabilities(self) -> None:
        top_a = _dist((1, 1.0))
        top_b = _dist((2, 1.0))
        epsilon = self.mod.PROB_FLOOR
        expected = math.log(1.0 / epsilon) + epsilon * math.log(epsilon)
        self.assertAlmostEqual(
            self.mod.approximate_kl(top_a, top_b), expected, places=6
        )

    def test_percentile_interpolates(self) -> None:
        values = [0.0, 1.0, 2.0, 3.0]
        self.assertAlmostEqual(self.mod.percentile(values, 0.5), 1.5)
        self.assertAlmostEqual(self.mod.percentile(values, 0.95), 2.85)
        self.assertIsNone(self.mod.percentile([], 0.95))


class NormalizeTopTests(_Base):
    def test_top_logprobs_is_read_directly(self) -> None:
        entry = {
            "top_logprobs": [
                {"id": 5, "logprob": -0.1},
                {"id": 7, "logprob": -2.0},
            ]
        }
        self.assertEqual(
            self.mod.normalize_top_logprobs(entry), [(5, -0.1), (7, -2.0)]
        )

    def test_top_probs_falls_back_and_converts_probability(self) -> None:
        entry = {
            "top_probs": [
                {"id": 5, "prob": 0.9},
                {"id": 7, "prob": 0.01},
            ]
        }
        top = self.mod.normalize_top_logprobs(entry)
        self.assertEqual([token for token, _ in top], [5, 7])
        self.assertAlmostEqual(top[0][1], math.log(0.9), places=12)
        self.assertAlmostEqual(top[1][1], math.log(0.01), places=12)

    def test_probs_mapping_is_sorted_descending(self) -> None:
        entry = {"probs": {"5": 0.25, "6": 0.75}}
        top = self.mod.normalize_top_logprobs(entry)
        self.assertEqual([token for token, _ in top], [6, 5])
        self.assertAlmostEqual(top[0][1], math.log(0.75), places=12)
        self.assertAlmostEqual(top[1][1], math.log(0.25), places=12)

    def test_flat_probs_use_token_ids(self) -> None:
        entry = {"probs": [0.2, 0.8], "token_ids": [3, 4]}
        top = self.mod.normalize_top_logprobs(entry)
        self.assertEqual([token for token, _ in top], [4, 3])
        self.assertAlmostEqual(top[0][1], math.log(0.8), places=12)

    def test_logprob_field_wins_over_probability_name(self) -> None:
        entry = {"top_probs": [{"id": 5, "logprob": -0.3, "prob": 0.9}]}
        self.assertEqual(self.mod.normalize_top_logprobs(entry), [(5, -0.3)])

    def test_sampled_token_entry_is_a_one_element_fallback(self) -> None:
        entry = {"id": 9, "logprob": -0.5}
        self.assertEqual(self.mod.normalize_top_logprobs(entry), [(9, -0.5)])

    def test_missing_probability_fields_raise(self) -> None:
        with self.assertRaises(self.mod.MtpError):
            self.mod.normalize_top_logprobs({"content": "x"})


class CompareTests(_Base):
    def test_identical_captures_agree_with_zero_kl(self) -> None:
        rows = [
            self._row("p", 0, _dist((1, 0.5), (2, 0.5))),
            self._row("p", 1, _dist((4, 0.6), (5, 0.4))),
        ]
        first = self._capture_file("a.jsonl", rows)
        second = self._capture_file("b.jsonl", rows)
        summary = self.mod.compare_captures([first, second])
        self.assertEqual(summary["n_positions"], 2)
        pair = summary["per_file"][0]
        self.assertEqual(pair["top1_agree"], 1.0)
        self.assertEqual(pair["top1_disagree"], 0.0)
        self.assertAlmostEqual(pair["kl"]["mean"], 0.0, places=12)
        self.assertAlmostEqual(pair["forced_abs_dlogp"]["mean"], 0.0, places=12)
        self.assertIsNone(summary["noise_floor"])
        self.assertIsNone(summary["within_noise_floor"])

    def test_top1_agreement_detects_disagreement(self) -> None:
        a = self._capture_file(
            "a.jsonl", [self._row("p", 0, _dist((1, 0.9), (2, 0.1)))]
        )
        b = self._capture_file(
            "b.jsonl", [self._row("p", 0, _dist((2, 0.9), (1, 0.1)))]
        )
        pair = self.mod.compare_captures([a, b])["per_file"][0]
        self.assertEqual(pair["top1_agree"], 0.0)
        self.assertEqual(pair["top1_disagree"], 1.0)
        self.assertGreater(pair["kl"]["mean"], 0.0)

    def test_compare_uses_only_common_positions(self) -> None:
        top = _dist((1, 0.5), (2, 0.5))
        a = self._capture_file(
            "a.jsonl",
            [
                self._row("p", 0, top),
                self._row("p", 1, top),
                self._row("p", 2, top),
            ],
        )
        b = self._capture_file(
            "b.jsonl",
            [
                self._row("p", 1, top),
                self._row("p", 2, top),
                self._row("p", 3, top),
            ],
        )
        summary = self.mod.compare_captures([a, b])
        self.assertEqual(summary["n_positions"], 2)
        self.assertEqual(summary["per_file"][0]["n_positions"], 2)

    def test_forced_token_logprob_delta(self) -> None:
        a = self._capture_file(
            "a.jsonl",
            [self._row("p", 0, _dist((1, 0.9), (2, 0.1)), forced=2)],
        )
        b = self._capture_file(
            "b.jsonl",
            [self._row("p", 0, _dist((1, 0.9), (2, 0.2)), forced=2)],
        )
        pair = self.mod.compare_captures([a, b])["per_file"][0]
        self.assertEqual(pair["forced_abs_dlogp"]["n"], 1)
        self.assertAlmostEqual(
            pair["forced_abs_dlogp"]["mean"], abs(math.log(0.2) - math.log(0.1))
        )

    def test_three_files_report_noise_floor_and_candidate(self) -> None:
        base = _dist((1, 0.9), (2, 0.09))
        noise = _dist((1, 0.85), (2, 0.12))
        a = self._capture_file("a.jsonl", [self._row("p", 0, base)])
        a2 = self._capture_file("a2.jsonl", [self._row("p", 0, noise)])
        b = self._capture_file("b.jsonl", [self._row("p", 0, noise)])
        summary = self.mod.compare_captures([a, a2, b])
        expected_kl = (
            0.9 * math.log(0.9 / 0.85)
            + 0.09 * math.log(0.09 / 0.12)
            + 0.01 * math.log(0.01 / 0.03)
        )
        self.assertAlmostEqual(
            summary["noise_floor"]["kl_p95"], expected_kl, places=9
        )
        self.assertEqual(summary["noise_floor"]["top1_disagree"], 0.0)
        self.assertTrue(summary["per_file"][1]["within_noise_floor"])
        self.assertTrue(summary["within_noise_floor"])

    def test_candidate_outside_noise_floor_fails(self) -> None:
        base = _dist((1, 0.9), (2, 0.09))
        noise = _dist((1, 0.85), (2, 0.12))
        wild = _dist((9, 0.9), (1, 0.09))
        a = self._capture_file("a.jsonl", [self._row("p", 0, base)])
        a2 = self._capture_file("a2.jsonl", [self._row("p", 0, noise)])
        b = self._capture_file("b.jsonl", [self._row("p", 0, wild)])
        summary = self.mod.compare_captures([a, a2, b])
        self.assertFalse(summary["per_file"][1]["within_noise_floor"])
        self.assertFalse(summary["within_noise_floor"])

    def test_compare_requires_two_files(self) -> None:
        path = self._capture_file(
            "a.jsonl", [self._row("p", 0, _dist((1, 1.0)))]
        )
        with self.assertRaises(self.mod.MtpError):
            self.mod.compare_captures([path])


class CaptureTests(_Base):
    def _write_inputs(self, tokens: list[int]) -> tuple[Path, Path]:
        prompts = self._write_jsonl(
            "prompts.jsonl", [{"id": "p1", "prompt": "hello"}]
        )
        conts = self._write_jsonl(
            "conts.jsonl",
            [
                {
                    "id": "p1",
                    "prompt": "hello",
                    "continuation_tokens": tokens,
                }
            ],
        )
        return prompts, conts

    def test_capture_strides_positions_and_caps_them(self) -> None:
        prompts, conts = self._write_inputs([10, 11, 12, 13, 14])
        server = _Server(
            [100, 101],
            [_top_response([(10, -0.1)]), _top_response([(12, -0.2)])],
        )
        out = self.tmp / "capture.jsonl"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "capture",
                    "--url",
                    "http://localhost:9",
                    "--prompts",
                    str(prompts),
                    "--continuations",
                    str(conts),
                    "--n-probs",
                    "4",
                    "--positions-stride",
                    "2",
                    "--max-positions",
                    "2",
                    "--out",
                    str(out),
                    "--label",
                    "base",
                ]
            )
        self.assertEqual(rc, 0)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([row["k"] for row in rows], [0, 2])
        self.assertEqual([row["forced"] for row in rows], [10, 12])
        self.assertTrue(all(row["label"] == "base" for row in rows))
        self.assertEqual(
            server.tokenize_requests,
            [{"content": "hello", "add_special": True}],
        )
        first = server.completion_requests[0]
        self.assertEqual(first["prompt"], [100, 101])
        self.assertEqual(first["n_predict"], 1)
        self.assertEqual(first["temperature"], 0.0)
        self.assertEqual(first["n_probs"], 4)
        self.assertTrue(first["cache_prompt"])
        self.assertEqual(server.completion_requests[1]["prompt"], [100, 101, 10, 11])

    def test_capture_max_positions_without_stride(self) -> None:
        prompts, conts = self._write_inputs([10, 11, 12])
        server = _Server(
            [1],
            [_top_response([(10, -0.1)]), _top_response([(11, -0.2)])],
        )
        out = self.tmp / "capture.jsonl"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "capture",
                    "--prompts",
                    str(prompts),
                    "--continuations",
                    str(conts),
                    "--max-positions",
                    "2",
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(rc, 0)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual([row["k"] for row in rows], [0, 1])

    def test_capture_accepts_probability_field_names(self) -> None:
        prompts, conts = self._write_inputs([10])
        response = {
            "completion_probabilities": [
                {
                    "top_probs": [
                        {"id": 7, "prob": 0.75},
                        {"id": 8, "prob": 0.25},
                    ]
                }
            ]
        }
        server = _Server([1], [response])
        out = self.tmp / "capture.jsonl"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "capture",
                    "--prompts",
                    str(prompts),
                    "--continuations",
                    str(conts),
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(rc, 0)
        row = json.loads(out.read_text().splitlines()[0])
        self.assertEqual([item[0] for item in row["top"]], [7, 8])
        self.assertAlmostEqual(row["top"][0][1], math.log(0.75), places=12)

    def test_capture_without_continuation_tokens_points_at_make_conts(self) -> None:
        prompts = self._write_jsonl(
            "prompts.jsonl", [{"id": "p1", "prompt": "hello"}]
        )
        conts = self._write_jsonl("conts.jsonl", [{"id": "p1", "prompt": "hello"}])
        out = self.tmp / "capture.jsonl"
        rc, _out, err = self._run(
            [
                "capture",
                "--prompts",
                str(prompts),
                "--continuations",
                str(conts),
                "--out",
                str(out),
            ]
        )
        self.assertEqual(rc, 1)
        self.assertIn("make-conts", err)


class MakeContsTests(_Base):
    def test_stores_continuation_tokens(self) -> None:
        prompts = self._write_jsonl(
            "prompts.jsonl", [{"id": "p1", "prompt": "hello"}]
        )
        server = _Server(
            [1], [{"content": "there", "tokens": [11, 12], "timings": {}}]
        )
        out = self.tmp / "conts.jsonl"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "make-conts",
                    "--url",
                    "http://localhost:9",
                    "--prompts",
                    str(prompts),
                    "--n-predict",
                    "8",
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(rc, 0)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(
            rows,
            [{"id": "p1", "prompt": "hello", "continuation_tokens": [11, 12]}],
        )
        body = server.completion_requests[0]
        self.assertEqual(body["prompt"], "hello")
        self.assertEqual(body["n_predict"], 8)
        self.assertEqual(body["temperature"], 0.0)
        self.assertTrue(body["return_tokens"])


class GenerateTests(_Base):
    def test_stores_tokens_timings_and_draft_stats(self) -> None:
        prompts = self._write_jsonl(
            "prompts.jsonl", [{"id": "p1", "prompt": "hello"}]
        )
        response = {
            "content": "abc",
            "tokens": [7, 8],
            "timings": {
                "prompt_n": 3,
                "predicted_n": 2,
                "draft_n": 4,
                "draft_n_accepted": 3,
            },
        }
        server = _Server([1], [response])
        out = self.tmp / "gens.jsonl"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "generate",
                    "--prompts",
                    str(prompts),
                    "--n-predict",
                    "16",
                    "--label",
                    "mtp",
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(rc, 0)
        row = json.loads(out.read_text().splitlines()[0])
        self.assertEqual(row["id"], "p1")
        self.assertEqual(row["tokens"], [7, 8])
        self.assertEqual(row["label"], "mtp")
        self.assertEqual(row["content"], "abc")
        self.assertEqual(row["timings"]["draft_n"], 4)
        self.assertEqual(row["timings"]["draft_n_accepted"], 3)
        body = server.completion_requests[0]
        self.assertEqual(body["temperature"], 0.0)
        self.assertTrue(body["return_tokens"])


class ArgmaxCheckTests(_Base):
    def _write_gens(self, rows: list[dict]) -> Path:
        return self._write_jsonl("gens.jsonl", rows)

    def test_reports_argmax_margin_and_per_label_rates(self) -> None:
        gens = self._write_gens(
            [
                {"id": "b1", "prompt": "P", "tokens": [5, 6], "label": "baseline"},
                {"id": "m1", "prompt": "Q", "tokens": [6, 8], "label": "mtp"},
            ]
        )
        server = _Server(
            [100, 101],
            [
                _top_response([(5, -0.1), (9, -2.0)]),
                _top_response([(7, -0.1), (6, -0.8)]),
                _top_response([(7, -0.1), (6, -0.9)]),
                _top_response([(9, -0.1), (8, -0.15)]),
            ],
        )
        out = self.tmp / "check.json"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "argmax-check",
                    "--url",
                    "http://baseline:9",
                    "--gens",
                    str(gens),
                    "--n-probs",
                    "5",
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(rc, 0)
        summary = json.loads(out.read_text())
        self.assertEqual(summary["n_positions"], 4)
        self.assertEqual(summary["label_order"], ["baseline", "mtp"])

        baseline = summary["by_label"]["baseline"]
        self.assertEqual(baseline["tokens_checked"], 2)
        self.assertEqual(baseline["non_argmax"], 1)
        self.assertEqual(baseline["non_argmax_rate"], 0.5)
        self.assertEqual(baseline["margin_gt_0_5"], 1)
        self.assertEqual(baseline["non_argmax_rate_margin_gt_0_5"], 0.5)
        self.assertEqual(len(baseline["first_offending"]), 1)
        self.assertAlmostEqual(baseline["first_offending"][0]["margin"], 0.7)

        mtp = summary["by_label"]["mtp"]
        self.assertEqual(mtp["tokens_checked"], 2)
        self.assertEqual(mtp["non_argmax"], 2)
        self.assertEqual(mtp["non_argmax_rate"], 1.0)
        # Only the 0.8-margin position is not a near-tie.
        self.assertEqual(mtp["margin_gt_0_5"], 1)
        self.assertEqual(mtp["non_argmax_rate_margin_gt_0_5"], 0.5)
        self.assertEqual(len(mtp["first_offending"]), 2)

        self.assertEqual(
            [body["prompt"] for body in server.completion_requests],
            [[100, 101], [100, 101, 5], [100, 101], [100, 101, 6]],
        )
        self.assertTrue(
            all(body["cache_prompt"] for body in server.completion_requests)
        )
        self.assertEqual(server.completion_requests[0]["n_probs"], 5)
        self.assertEqual(len(server.tokenize_requests), 2)

    def test_generated_token_outside_top_n_has_null_margin(self) -> None:
        gens = self._write_gens(
            [{"id": "m1", "prompt": "P", "tokens": [4], "label": "mtp"}]
        )
        server = _Server(
            [1], [_top_response([(9, -0.1), (5, -0.2), (6, -3.0)])]
        )
        out = self.tmp / "check.json"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "argmax-check",
                    "--gens",
                    str(gens),
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(rc, 0)
        summary = json.loads(out.read_text())
        mtp = summary["by_label"]["mtp"]
        self.assertEqual(mtp["tokens_checked"], 1)
        self.assertEqual(mtp["non_argmax"], 1)
        # Lowest returned logprob -3.0 bounds the margin below by 2.9 > 0.5.
        self.assertEqual(mtp["outside_top_n"], 1)
        self.assertEqual(mtp["outside_top_n_unclassified"], 0)
        self.assertTrue(mtp["margin_filter_complete"])
        self.assertEqual(mtp["margin_gt_0_5"], 1)
        self.assertEqual(mtp["non_argmax_rate_margin_gt_0_5"], 1.0)
        self.assertIsNone(mtp["first_offending"][0]["margin"])
        self.assertAlmostEqual(mtp["first_offending"][0]["margin_lower_bound"], 2.9)

    def test_outside_top_n_with_small_bound_is_unclassified(self) -> None:
        gens = self._write_gens(
            [{"id": "m1", "prompt": "P", "tokens": [4], "label": "mtp"}]
        )
        server = _Server([1], [_top_response([(9, -0.1), (5, -0.3)])])
        out = self.tmp / "check.json"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                ["argmax-check", "--gens", str(gens), "--out", str(out)]
            )
        self.assertEqual(rc, 0)
        mtp = json.loads(out.read_text())["by_label"]["mtp"]
        self.assertEqual(mtp["outside_top_n_unclassified"], 1)
        self.assertFalse(mtp["margin_filter_complete"])
        self.assertEqual(mtp["margin_gt_0_5"], 0)
        self.assertIsNone(mtp["non_argmax_rate_margin_gt_0_5"])

    def test_probability_format_is_accepted(self) -> None:
        gens = self._write_gens(
            [{"id": "m1", "prompt": "P", "tokens": [6], "label": "mtp"}]
        )
        response = {
            "completion_probabilities": [
                {
                    "top_probs": [
                        {"id": 5, "prob": 0.5},
                        {"id": 6, "prob": 0.3},
                    ]
                }
            ]
        }
        server = _Server([1], [response])
        out = self.tmp / "check.json"
        with mock.patch.object(self.mod, "post_json", server.post_json):
            rc, _out, _err = self._run(
                [
                    "argmax-check",
                    "--gens",
                    str(gens),
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(rc, 0)
        mtp = json.loads(out.read_text())["by_label"]["mtp"]
        self.assertEqual(mtp["non_argmax"], 1)
        self.assertEqual(mtp["margin_gt_0_5"], 1)
        self.assertAlmostEqual(
            mtp["first_offending"][0]["margin"],
            math.log(0.5) - math.log(0.3),
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
