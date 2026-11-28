"""Offline unit tests for parity/ (Gate G3).

Python 3.14 stdlib only. Zero model downloads, zero live inference.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from common.gui_schemas import GuiAction, ParitySummary
import parity
from parity.dataset import (
    CATEGORIES,
    DATASET_HEIGHT,
    DATASET_WIDTH,
    ParityScreenshotCase,
    build_synthetic_dataset,
    synthesize_placeholder_png,
)
from parity.golden import (
    GOLDEN_MODEL_QUANT,
    extract_golden_predictions,
    generate_golden_targets,
    load_golden_targets,
)
from parity.run_parity import (
    main as parity_main,
    make_mock_candidate_predictor,
    make_mock_embeddings,
    make_mock_golden_predictor,
    make_mock_toolcall_results,
)
from parity.scorer import (
    cosine_similarity,
    evaluate_embedding_canary,
    evaluate_g3_parity,
    max_abs_error,
    relative_l2_error,
    score_click_parity,
    score_toolcall_parity,
)


def _pred_map(cases: list[ParityScreenshotCase], miss_ids: set[str] | None = None) -> dict[str, GuiAction]:
    predictor = make_mock_candidate_predictor(miss_case_ids=miss_ids)
    return {case.case_id: predictor(case) for case in cases}


class TestSyntheticDataset(unittest.TestCase):
    def test_fifty_deterministic_cases_across_five_categories(self) -> None:
        cases_a = build_synthetic_dataset(50)
        cases_b = build_synthetic_dataset(50)
        self.assertEqual(len(cases_a), 50)
        self.assertEqual(cases_a, cases_b)

        counts = Counter(c.category for c in cases_a)
        self.assertEqual(set(counts.keys()), set(CATEGORIES))
        for cat in CATEGORIES:
            self.assertEqual(counts[cat], 10, f"expected 10 cases in {cat}")

        seen_ids = set()
        for case in cases_a:
            self.assertNotIn(case.case_id, seen_ids)
            seen_ids.add(case.case_id)
            self.assertEqual(case.width, DATASET_WIDTH)
            self.assertEqual(case.height, DATASET_HEIGHT)
            self.assertGreaterEqual(case.target_box.x1, 0)
            self.assertGreaterEqual(case.target_box.y1, 0)
            self.assertLessEqual(case.target_box.x2, DATASET_WIDTH)
            self.assertLessEqual(case.target_box.y2, DATASET_HEIGHT)
            self.assertLess(case.target_box.x1, case.target_box.x2)
            self.assertLess(case.target_box.y1, case.target_box.y2)

    def test_small_24x24_toolbar_icons_present(self) -> None:
        cases = build_synthetic_dataset(50)
        toolbar_cases = [c for c in cases if c.category == "file_manager_toolbar"]
        small_24 = [
            c for c in toolbar_cases
            if (c.target_box.x2 - c.target_box.x1) == 24
            and (c.target_box.y2 - c.target_box.y1) == 24
        ]
        self.assertGreaterEqual(len(small_24), 6)

    def test_synthesize_placeholder_png_is_valid_and_reproducible(self) -> None:
        cases = build_synthetic_dataset(5)
        for case in cases:
            raw = synthesize_placeholder_png(case.case_id, case.width, case.height)
            self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            # Verify IHDR width/height immediately after 8-byte signature + 8-byte chunk header
            ihdr_len, ihdr_type, w, h = struct.unpack(">I4sII", raw[8:24])
            self.assertEqual(ihdr_len, 13)
            self.assertEqual(ihdr_type, b"IHDR")
            self.assertEqual((w, h), (1920, 1080))
            self.assertTrue(raw.endswith(b"IEND\xaeB`\x82"))
            self.assertEqual(hashlib.sha256(raw).hexdigest(), case.synthetic_png_sha256)

        self.assertNotEqual(
            synthesize_placeholder_png("case_alpha"),
            synthesize_placeholder_png("case_beta"),
        )


class TestClickAndToolcallScorers(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = build_synthetic_dataset(50)

    def test_click_parity_threshold_49_passes_48_fails(self) -> None:
        res_50 = score_click_parity(self.cases, _pred_map(self.cases))
        self.assertTrue(res_50["passed"])
        self.assertEqual(res_50["matches"], 50)
        self.assertAlmostEqual(res_50["agreement"], 1.0)
        self.assertEqual(res_50["misses"], [])

        res_49 = score_click_parity(
            self.cases,
            _pred_map(self.cases, miss_ids={self.cases[0].case_id}),
        )
        self.assertTrue(res_49["passed"])
        self.assertEqual(res_49["matches"], 49)
        self.assertAlmostEqual(res_49["agreement"], 0.98)
        self.assertEqual(len(res_49["misses"]), 1)

        res_48 = score_click_parity(
            self.cases,
            _pred_map(self.cases, miss_ids={self.cases[0].case_id, self.cases[1].case_id}),
        )
        self.assertFalse(res_48["passed"])
        self.assertEqual(res_48["matches"], 48)
        self.assertAlmostEqual(res_48["agreement"], 0.96)
        self.assertEqual(len(res_48["misses"]), 2)

    def test_click_parity_rejects_wrong_action_even_inside_box(self) -> None:
        preds = _pred_map(self.cases)
        c0 = self.cases[0]
        cx, cy = c0.center_point()
        preds[c0.case_id] = GuiAction(
            action="double_click" if c0.expected_action != "double_click" else "click",
            target_label=c0.target_label,
            frame_sha256=c0.synthetic_png_sha256,
            step_id=1,
            x=cx,
            y=cy,
        )
        preds[self.cases[1].case_id] = GuiAction(
            action=self.cases[1].expected_action,
            target_label=self.cases[1].target_label,
            frame_sha256=self.cases[1].synthetic_png_sha256,
            step_id=1,
            x=0,
            y=0,
        )
        res = score_click_parity(self.cases, preds)
        self.assertFalse(res["passed"])
        reasons = {m["case_id"]: m["reason"] for m in res["misses"]}
        self.assertEqual(reasons[c0.case_id], "action_mismatch")
        self.assertEqual(reasons[self.cases[1].case_id], "outside_target_box")

    def test_toolcall_parity_60_runs_zero_vs_one_regression(self) -> None:
        golden = make_mock_toolcall_results(runs_per_task=20)
        cand_ok = make_mock_toolcall_results(runs_per_task=20)
        res_ok = score_toolcall_parity(cand_ok, golden, expected_runs=60)
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["regressions"], 0)
        self.assertEqual(res_ok["candidate_runs"], 60)

        cand_one_fail = make_mock_toolcall_results(runs_per_task=20, fail_indices={17})
        res_fail = score_toolcall_parity(cand_one_fail, golden, expected_runs=60)
        self.assertFalse(res_fail["passed"])
        self.assertEqual(res_fail["regressions"], 1)

        res_short = score_toolcall_parity(cand_ok[:59], golden, expected_runs=60)
        self.assertFalse(res_short["passed"])


class TestGoldenTargets(unittest.TestCase):
    def test_generate_load_and_safe_delete_in_tempdir(self) -> None:
        cases = build_synthetic_dataset(50)
        mock_pred = make_mock_golden_predictor()
        _, gold_vecs = make_mock_embeddings(cases, target_rel_l2=0.06)

        with tempfile.TemporaryDirectory(prefix="parity-test-") as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "golden_q8_50.json"
            temp_model = tmp_dir / "Inkling-2-Mini-UD-Q8_K_XL.gguf"
            temp_model.write_bytes(b"SYNTHETIC-GGUF-PLACEHOLDER")

            manifest = generate_golden_targets(
                cases,
                lambda c: (mock_pred(c), gold_vecs[cases.index(c)]),
                out_json,
                delete_model_after=temp_model,
                embedding_baseline_rel_l2=0.06,
            )

            self.assertFalse(temp_model.exists())
            self.assertTrue(out_json.exists())
            self.assertEqual(manifest["model_quant"], GOLDEN_MODEL_QUANT)
            self.assertEqual(manifest["total_cases"], 50)
            self.assertEqual(manifest["embedding_baseline_rel_l2"], 0.06)

            reloaded = load_golden_targets(out_json)
            self.assertEqual(reloaded["model_quant"], GOLDEN_MODEL_QUANT)
            self.assertEqual(len(reloaded["cases"]), 50)
            preds = extract_golden_predictions(reloaded)
            self.assertEqual(len(preds), 50)
            self.assertTrue(score_click_parity(cases, preds)["passed"])

    def test_refuses_delete_outside_safe_tempdir(self) -> None:
        cases = build_synthetic_dataset(2)
        mock_pred = make_mock_golden_predictor()
        with tempfile.TemporaryDirectory(prefix="parity-safe-") as tmp:
            out_json = Path(tmp) / "golden.json"
            unsafe_path = Path(__file__).resolve()
            with self.assertRaises(ValueError):
                generate_golden_targets(
                    cases,
                    mock_pred,
                    out_json,
                    delete_model_after=unsafe_path,
                )
            self.assertTrue(unsafe_path.exists())
            self.assertFalse(out_json.exists())


class TestVectorMathAndEmbeddingCanary(unittest.TestCase):
    def test_rel_l2_006_gives_cos_09982_and_does_not_fail_g3(self) -> None:
        # Equal-norm unit vectors with relative L2 error r = 0.06 satisfy cos = 1 - r^2/2 = 0.9982
        r = 0.06
        cos_expected = 1.0 - (r * r) / 2.0  # 0.9982
        sin_expected = math.sqrt(1.0 - cos_expected * cos_expected)
        gold = [1.0, 0.0, 0.0, 0.0]
        cand = [cos_expected, sin_expected, 0.0, 0.0]

        rel_l2 = relative_l2_error(cand, gold)
        cos = cosine_similarity(cand, gold)
        max_abs = max_abs_error(cand, gold)

        self.assertAlmostEqual(rel_l2, 0.06, places=6)
        self.assertAlmostEqual(cos, 0.9982, places=6)
        self.assertLess(cos, 0.999)
        self.assertAlmostEqual(max_abs, sin_expected, places=6)

        cases = build_synthetic_dataset(50)
        preds = _pred_map(cases)
        tool_ok = make_mock_toolcall_results(runs_per_task=20)
        cand_vecs, gold_vecs = make_mock_embeddings(cases, target_rel_l2=0.06)

        summary = evaluate_g3_parity(
            cases,
            preds,
            tool_ok,
            tool_ok,
            candidate_vecs=cand_vecs,
            golden_vecs=gold_vecs,
            baseline_rel_l2=0.06,
        )
        self.assertIsInstance(summary, ParitySummary)
        self.assertTrue(summary.task_gate_passed)
        self.assertTrue(summary.canary_passed)
        self.assertAlmostEqual(summary.embedding_rel_l2 or 0.0, 0.06, places=6)
        self.assertAlmostEqual(summary.embedding_cosine or 0.0, 0.9982, places=6)

    def test_canary_drift_threshold_125x(self) -> None:
        cases = build_synthetic_dataset(10)
        cand_ok, gold_vecs = make_mock_embeddings(cases, target_rel_l2=0.075)
        res_ok = evaluate_embedding_canary(
            cand_ok,
            gold_vecs,
            baseline_rel_l2=0.06,
            drift_multiplier=1.25,
        )
        self.assertFalse(res_ok["canary_regression"])
        self.assertTrue(res_ok["canary_passed"])

        cand_drift, _ = make_mock_embeddings(cases, target_rel_l2=0.076)
        res_drift = evaluate_embedding_canary(
            cand_drift,
            gold_vecs,
            baseline_rel_l2=0.06,
            drift_multiplier=1.25,
        )
        self.assertTrue(res_drift["canary_regression"])
        self.assertFalse(res_drift["canary_passed"])

        # Task gate still evaluates click/toolcall while summary reports canary_passed=False
        all_cases = build_synthetic_dataset(50)
        cand_all, gold_all = make_mock_embeddings(all_cases, target_rel_l2=0.08)
        tool_ok = make_mock_toolcall_results(runs_per_task=20)
        summary = evaluate_g3_parity(
            all_cases,
            _pred_map(all_cases),
            tool_ok,
            tool_ok,
            candidate_vecs=cand_all,
            golden_vecs=gold_all,
            baseline_rel_l2=0.06,
        )
        self.assertTrue(summary.task_gate_passed)
        self.assertFalse(summary.canary_passed)


class TestParityCLI(unittest.TestCase):
    def test_cli_mock_in_process_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="parity-cli-") as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "report.json"
            out_md = tmp_dir / "report.md"
            buf = io.StringIO()

            rc = parity_main(
                [
                    "--mock",
                    "--candidate-quant",
                    "UD-Q3_K_XL",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ],
                output=buf,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.exists())
            self.assertTrue(out_md.exists())

            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(data["summary"]["task_gate_passed"])
            self.assertTrue(data["summary"]["canary_passed"])
            self.assertEqual(data["summary"]["total_screenshots"], 50)
            self.assertEqual(data["summary"]["tool_runs"], 60)
            self.assertEqual(data["summary"]["tool_regressions"], 0)
            self.assertIn("Gate G3 Parity Report", out_md.read_text(encoding="utf-8"))
            self.assertIn("0.9982", buf.getvalue())

    def test_cli_mock_with_golden_file_and_subprocess(self) -> None:
        cases = build_synthetic_dataset(50)
        mock_pred = make_mock_golden_predictor()
        _, gold_vecs = make_mock_embeddings(cases, target_rel_l2=0.06)
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory(prefix="parity-subproc-") as tmp:
            golden_file = Path(tmp) / "golden_q8_50.json"
            generate_golden_targets(
                cases,
                lambda c: (mock_pred(c), gold_vecs[cases.index(c)]),
                golden_file,
                embedding_baseline_rel_l2=0.06,
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    "-W",
                    "error::ResourceWarning",
                    "-m",
                    "parity.run_parity",
                    "--mock",
                    "--golden",
                    str(golden_file),
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Binding Gate G3 Status:** **PASS**", proc.stdout)

    def test_non_mock_without_injected_client_fails_cleanly(self) -> None:
        err = io.StringIO()
        # Ensure public exports exist on package root
        self.assertIsNotNone(parity.evaluate_g3_parity)
        old_stderr = sys.stderr
        sys.stderr = err
        try:
            rc = parity_main(["--candidate-quant", "UD-Q3_K_XL"])
        finally:
            sys.stderr = old_stderr
        self.assertEqual(rc, 2)
        self.assertIn("parity error", err.getvalue())


if __name__ == "__main__":
    unittest.main()
