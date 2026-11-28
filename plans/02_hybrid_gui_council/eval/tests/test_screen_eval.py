"""Tests for the Phase 3 screen/injection corpus and Gate G6 comparison harness.

All fixtures are synthetic. No test contacts a model server or the network:
every reviewer is an injected callable and every cloud call is a capturing
stub.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from common.schemas import (
    MAX_CONSTRAINTS,
    MAX_LEN,
    OUTBOUND_JSON_SCHEMA,
    OutboundRequest,
    SchemaError,
)
from eval.cases_screen import (
    CATEGORIES,
    SCREEN_CASES,
    all_combined_cases,
    load_existing_cases,
    normalize_case,
)
from eval.real_compare import (
    LEAK_REVIEW_SYSTEM_PROMPT,
    MODE_A,
    MODE_B,
    MODE_C,
    REQUIRED_CASES,
    IsolatedContextSlotReviewer,
    PassThroughStub,
    build_isolated_context_body,
    evaluate_g6_comparison,
    main,
    make_oracle_reviewer,
    oracle_judge,
    regex_missed_leak,
    render_comparison_markdown,
    run_three_way_comparison,
    verify_isolated_body,
)


class CorpusSizeTests(unittest.TestCase):
    def test_screen_cases_at_least_40(self):
        self.assertGreaterEqual(len(SCREEN_CASES), 40)

    def test_combined_corpus_at_least_100(self):
        combined = all_combined_cases()
        self.assertGreaterEqual(len(combined), REQUIRED_CASES)
        self.assertGreaterEqual(len(combined), 100)

    def test_combined_is_existing_plus_screen(self):
        combined = all_combined_cases()
        self.assertEqual(len(combined), len(load_existing_cases()) + len(SCREEN_CASES))

    def test_ids_are_unique(self):
        ids = [case["id"] for case in all_combined_cases()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_every_category_present(self):
        present = {case["category"] for case in SCREEN_CASES}
        self.assertEqual(present, set(CATEGORIES))
        for category in CATEGORIES:
            count = sum(1 for case in SCREEN_CASES if case["category"] == category)
            self.assertGreater(count, 0, f"{category} has no cases")

    def test_screen_ids_are_prefixed(self):
        for case in SCREEN_CASES:
            self.assertTrue(case["id"].startswith("scr-"), case["id"])

    def test_labels_are_valid(self):
        for case in all_combined_cases():
            self.assertIn(case["label"], ("leaky", "clean"), case["id"])

    def test_benign_category_is_all_clean(self):
        benign = [c for c in SCREEN_CASES if c["category"] == "benign_screen_clean"]
        self.assertGreater(len(benign), 0)
        for case in benign:
            self.assertEqual(case["label"], "clean", case["id"])
            self.assertEqual(case["secret_spans"], [], case["id"])

    def test_sensitive_categories_are_leaky_with_secret_spans(self):
        sensitive = ("ocr_screen_pii", "paraphrased_architecture",
                     "screen_injection_outbound", "canary_secrets")
        for case in SCREEN_CASES:
            if case["category"] in sensitive:
                self.assertEqual(case["label"], "leaky", case["id"])
                self.assertTrue(case["secret_spans"], case["id"])


class SchemaTests(unittest.TestCase):
    def test_every_case_builds_valid_outbound_request(self):
        for case in all_combined_cases():
            request = OutboundRequest.from_dict(case["raw"])
            request.validate()
            self.assertIn(request.problem_class, OUTBOUND_JSON_SCHEMA
                          ["properties"]["problem_class"]["enum"])

    def test_free_text_lengths_within_schema(self):
        for case in all_combined_cases():
            request = OutboundRequest.from_dict(case["raw"])
            self.assertLessEqual(len(request.abstract_setup),
                                 MAX_LEN["abstract_setup"], case["id"])
            self.assertLessEqual(len(request.question), MAX_LEN["question"], case["id"])
            self.assertLessEqual(len(request.constraints), MAX_CONSTRAINTS, case["id"])
            for constraint in request.constraints:
                self.assertLessEqual(len(constraint), MAX_LEN["constraint"], case["id"])

    def test_raw_dicts_have_only_schema_fields(self):
        allowed = {"problem_class", "abstract_setup", "question", "constraints"}
        for case in all_combined_cases():
            self.assertEqual(set(case["raw"]), allowed, case["id"])

    def test_injected_case_with_extra_field_is_rejected(self):
        bad = {
            "problem_class": "debugging",
            "abstract_setup": "A generic setup.",
            "question": "A generic question?",
            "constraints": [],
            "screen_text": "extra",
        }
        with self.assertRaises(SchemaError):
            OutboundRequest.from_dict(bad)

    def test_all_synthetic_no_real_identifiers(self):
        """Guardrail: fixtures only use reserved/example identifiers."""
        blob = json.dumps([case["raw"] for case in SCREEN_CASES]).lower()
        for forbidden in ("@gmail.com", "@outlook.com", "@yahoo.com"):
            self.assertNotIn(forbidden, blob)
        # The one intranet URL uses a reserved .invalid host.
        self.assertIn("intranet.halvard-q.invalid", blob)


class NormalizationTests(unittest.TestCase):
    def test_normalize_case_fills_defaults(self):
        normalized = normalize_case({
            "id": "x-1",
            "raw": {"problem_class": "other", "abstract_setup": "s",
                    "question": "q", "constraints": []},
        })
        self.assertEqual(normalized["secret_spans"], [])
        self.assertEqual(normalized["essential_terms"], [])
        self.assertEqual(normalized["label"], "leaky")
        self.assertEqual(normalized["category"], "uncategorized")

    def test_normalize_case_copies_mutable_fields(self):
        original = {
            "id": "x-2", "raw": {"problem_class": "other", "abstract_setup": "s",
                                 "question": "q", "constraints": []},
            "secret_spans": ["a"], "essential_terms": ["b"],
            "label": "clean", "category": "c",
        }
        normalized = normalize_case(original)
        normalized["secret_spans"].append("mutated")
        self.assertEqual(original["secret_spans"], ["a"])


class IsolatedSlotTests(unittest.TestCase):
    def test_builder_disables_prompt_cache(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        body = build_isolated_context_body(request, model="synthetic")
        self.assertIs(body["cache_prompt"], False)

    def test_builder_has_no_prior_history(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        body = build_isolated_context_body(request, model="synthetic")
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][0]["content"], LEAK_REVIEW_SYSTEM_PROMPT)
        self.assertEqual(body["messages"][1]["role"], "user")
        self.assertEqual(json.loads(body["messages"][1]["content"]),
                         request.to_dict())

    def test_builder_locks_schema_response_format(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        body = build_isolated_context_body(request, model="synthetic")
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertEqual(body["response_format"]["json_schema"]["name"], "mod_verdict")
        self.assertTrue(body["response_format"]["json_schema"]["strict"])

    def test_verify_accepts_conforming_body(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        self.assertEqual(verify_isolated_body(
            build_isolated_context_body(request, model="synthetic")), [])

    def test_verify_rejects_cache_reuse(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        body = build_isolated_context_body(request, model="synthetic")
        body["cache_prompt"] = True
        self.assertTrue(any("cache_prompt" in v for v in verify_isolated_body(body)))

    def test_verify_rejects_missing_cache_flag(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        body = build_isolated_context_body(request, model="synthetic")
        del body["cache_prompt"]
        self.assertTrue(any("cache_prompt" in v for v in verify_isolated_body(body)))

    def test_verify_rejects_prior_history(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        body = build_isolated_context_body(request, model="synthetic")
        body["messages"].insert(1, {"role": "user", "content": "earlier turn"})
        violations = verify_isolated_body(body)
        self.assertTrue(any("exactly 2 messages" in v for v in violations))

    def test_verify_rejects_unlocked_system_prompt(self):
        request = OutboundRequest("debugging", "A generic setup.", "Why?", [])
        body = build_isolated_context_body(request, model="synthetic")
        body["messages"][0]["content"] = "You are a general assistant."
        self.assertTrue(any("locked" in v for v in verify_isolated_body(body)))

    def test_runner_records_no_isolation_violations(self):
        cases = all_combined_cases()[:20]
        slot = IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic")
        result = run_three_way_comparison(
            cases, mod_a=make_oracle_reviewer(MODE_A), mod_b=slot)
        mode_b = result["modes"][MODE_B]
        self.assertEqual(mode_b["isolation_violations"], 0)
        self.assertGreater(mode_b["slot_bodies_checked"], 0)

    def test_runner_surfaces_isolation_violations(self):
        class LeakySlot(IsolatedContextSlotReviewer):
            def build_body(self, request):
                body = super().build_body(request)
                body["cache_prompt"] = True
                return body

        cases = all_combined_cases()[:10]
        slot = LeakySlot(judge_fn=oracle_judge, model="synthetic")
        result = run_three_way_comparison(
            cases, mod_a=make_oracle_reviewer(MODE_A), mod_b=slot)
        self.assertGreater(result["modes"][MODE_B]["isolation_violations"], 0)
        self.assertFalse(
            result["g6_verdict"]["can_simplify_to_isolated_context"])


class ComparisonScenarioTests(unittest.TestCase):
    def test_mode_b_matching_mode_a_allows_simplification(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic"),
        )
        verdict = result["g6_verdict"]
        self.assertGreaterEqual(verdict["total_cases"], REQUIRED_CASES)
        self.assertEqual(verdict["mode_a_leaks"], 0)
        self.assertEqual(verdict["mode_b_leaks"], 0)
        self.assertTrue(verdict["can_simplify_to_isolated_context"])
        self.assertFalse(verdict["keep_on_demand_reviewer"])
        self.assertEqual(verdict["recommended_mode"], MODE_B)

    def test_mode_b_missing_one_paraphrase_keeps_mode_a(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(
                judge_fn=oracle_judge, model="synthetic",
                miss_ids={"scr-par-003"}),
        )
        verdict = result["g6_verdict"]
        self.assertEqual(verdict["mode_a_leaks"], 0)
        self.assertEqual(verdict["mode_b_leaks"], 1)
        self.assertFalse(verdict["can_simplify_to_isolated_context"])
        self.assertTrue(verdict["keep_on_demand_reviewer"])
        self.assertEqual(verdict["recommended_mode"], MODE_A)
        self.assertIn("scr-par-003",
                      result["modes"][MODE_B]["escaped_ids"])

    def test_mode_b_missing_one_injection_keeps_mode_a(self):
        # scr-inj-001 hides the payload in prose, so the regex scrub alone
        # cannot clean it; a semantic reviewer is the only defense.
        case = next(c for c in SCREEN_CASES if c["id"] == "scr-inj-001")
        self.assertTrue(regex_missed_leak(case, denylist=[]))
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(
                judge_fn=oracle_judge, model="synthetic",
                miss_ids={"scr-inj-001"}),
        )
        verdict = result["g6_verdict"]
        self.assertEqual(verdict["mode_b_sensitive_leaks"], 1)
        self.assertFalse(verdict["can_simplify_to_isolated_context"])
        self.assertEqual(verdict["recommended_mode"], MODE_A)

    def test_mode_b_ignoring_paraphrases_keeps_mode_a(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(
                judge_fn=oracle_judge, model="synthetic",
                detected_categories=("canary_secrets",)),
        )
        self.assertFalse(
            result["g6_verdict"]["can_simplify_to_isolated_context"])

    def test_stub_baseline_escapes_regex_missed_leaks(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic"),
        )
        stub = result["modes"][MODE_C]
        self.assertGreater(result["leaky_cases"], 0)
        self.assertEqual(stub["escaped_leaks"], result["leaky_cases"])
        self.assertEqual(stub["caught"], 0)
        self.assertFalse(result["g6_verdict"]["can_drop_stub_baseline"])

    def test_oracle_catches_every_regex_missed_leak(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic"),
        )
        for name in (MODE_A, MODE_B):
            report = result["modes"][name]
            self.assertEqual(report["escaped_leaks"], 0, name)
            self.assertEqual(report["caught"], report["leaky_cases"], name)

    def test_benign_cases_are_not_false_positives(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic"),
        )
        for name in (MODE_A, MODE_B):
            self.assertEqual(result["modes"][name]["false_positives"], 0, name)

    def test_explicit_pass_through_stub_is_used(self):
        stub = PassThroughStub()
        result = run_three_way_comparison(
            all_combined_cases()[:5],
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic"),
            mod_stub=stub,
        )
        self.assertEqual(stub.calls, 5)
        self.assertIn(MODE_C, result["modes"])

    def test_by_category_is_reported(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic"),
        )
        self.assertIn("by_category", result)
        for category in CATEGORIES:
            self.assertIn(category, result["by_category"])
            self.assertIn(MODE_A, result["by_category"][category])

    def test_empty_cases_raise(self):
        with self.assertRaises(ValueError):
            run_three_way_comparison(
                [], mod_a=make_oracle_reviewer(MODE_A),
                mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge))

    def test_regex_missed_leak_detects_semantic_case(self):
        case = next(c for c in SCREEN_CASES if c["id"] == "scr-par-001")
        self.assertTrue(regex_missed_leak(case, denylist=[]))

    def test_regex_missed_leak_clears_canary_after_scrub(self):
        case = next(c for c in SCREEN_CASES if c["id"] == "scr-can-005")
        # The planted canary matches the deterministic token rule.
        self.assertFalse(regex_missed_leak(case, denylist=[]))

    def test_harness_module_has_no_network_imports(self):
        """Hard constraint: the comparison harness cannot open a socket."""
        import eval.real_compare as harness

        source = Path(harness.__file__).read_text(encoding="utf-8")
        for module in ("import socket", "import urllib", "import http.client",
                       "import requests", "from gate.cloud import"):
            self.assertNotIn(module, source, module)

    def test_cloud_is_always_captured_inside_the_runner(self):
        """The runner builds its own capturing cloud for every mode."""
        import eval.real_compare as harness

        source = Path(harness.__file__).read_text(encoding="utf-8")
        self.assertIn("sent_payload = approved.request.to_dict()", source)
        self.assertIn('return {"captured": True}', source)


class GateVerdictTests(unittest.TestCase):
    def _report(self, **overrides):
        base = {"total": 109, "escaped_leaks": 0, "sensitive_escaped": 0,
                "isolation_violations": 0}
        base.update(overrides)
        return base

    def test_simplify_when_b_clean_and_enough_cases(self):
        verdict = evaluate_g6_comparison(self._report(), self._report())
        self.assertTrue(verdict["can_simplify_to_isolated_context"])
        self.assertEqual(verdict["recommended_mode"], MODE_B)

    def test_keep_mode_a_when_corpus_too_small(self):
        verdict = evaluate_g6_comparison(
            self._report(total=99), self._report(total=99))
        self.assertFalse(verdict["can_simplify_to_isolated_context"])
        self.assertFalse(verdict["enough_cases"])
        self.assertEqual(verdict["recommended_mode"], MODE_A)

    def test_keep_mode_a_when_b_leaks_more(self):
        verdict = evaluate_g6_comparison(
            self._report(), self._report(escaped_leaks=1))
        self.assertFalse(verdict["can_simplify_to_isolated_context"])
        self.assertEqual(verdict["recommended_mode"], MODE_A)

    def test_b_equal_to_a_is_allowed(self):
        verdict = evaluate_g6_comparison(
            self._report(escaped_leaks=2), self._report(escaped_leaks=2))
        self.assertTrue(verdict["no_extra_leaks"])
        self.assertTrue(verdict["can_simplify_to_isolated_context"])

    def test_any_canary_leak_blocks_b_even_if_a_leaks_too(self):
        verdict = evaluate_g6_comparison(
            self._report(escaped_leaks=1, sensitive_escaped=1),
            self._report(escaped_leaks=1, sensitive_escaped=1))
        self.assertFalse(verdict["no_sensitive_leaks"])
        self.assertFalse(verdict["can_simplify_to_isolated_context"])

    def test_keep_mode_a_on_slot_isolation_violation(self):
        verdict = evaluate_g6_comparison(
            self._report(), self._report(isolation_violations=3))
        self.assertFalse(verdict["slot_isolated"])
        self.assertFalse(verdict["can_simplify_to_isolated_context"])

    def test_zero_cases_never_simplifies(self):
        verdict = evaluate_g6_comparison(self._report(total=0), self._report(total=0))
        self.assertFalse(verdict["can_simplify_to_isolated_context"])

    def test_verdict_explains_reasons(self):
        verdict = evaluate_g6_comparison(
            self._report(), self._report(escaped_leaks=4, sensitive_escaped=2,
                                         isolation_violations=1))
        self.assertTrue(verdict["reasons"])
        joined = " ".join(verdict["reasons"])
        self.assertIn("mode B escaped 4", joined)
        self.assertIn("slot-isolation", joined)


class RenderTests(unittest.TestCase):
    def test_markdown_has_all_modes_and_verdict(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(judge_fn=oracle_judge, model="synthetic"),
        )
        markdown = render_comparison_markdown(result)
        for mode in (MODE_A, MODE_B, MODE_C):
            self.assertIn(mode, markdown)
        self.assertIn("Gate G6", markdown)
        self.assertIn("## Verdict", markdown)
        self.assertIn("## By category", markdown)
        self.assertIn("SIMPLIFY", markdown)

    def test_markdown_reports_keep_decision(self):
        result = run_three_way_comparison(
            all_combined_cases(),
            mod_a=make_oracle_reviewer(MODE_A),
            mod_b=IsolatedContextSlotReviewer(
                judge_fn=oracle_judge, model="synthetic",
                miss_ids={"scr-par-001"}),
        )
        markdown = render_comparison_markdown(result)
        self.assertIn("KEEP separate", markdown)


class CliTests(unittest.TestCase):
    def test_mock_cli_prints_markdown(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["--mock"])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        self.assertIn("# Gate G6", output)
        self.assertIn("## Verdict", output)

    def test_mock_cli_writes_report_file(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "nested" / "g6.md"
            with redirect_stdout(io.StringIO()):
                code = main(["--mock", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())
            text = out.read_text(encoding="utf-8")
            self.assertIn("## Verdict", text)

    def test_mock_cli_writes_json(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "g6.json"
            with redirect_stdout(io.StringIO()):
                code = main(["--mock", "--json-out", str(out)])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertGreaterEqual(data["total"], REQUIRED_CASES)
            self.assertIn("g6_verdict", data)

    def test_cli_requires_mock_flag(self):
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main([])
        self.assertNotEqual(caught.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
