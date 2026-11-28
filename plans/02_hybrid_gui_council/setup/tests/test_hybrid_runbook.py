"""Unit tests for setup/hybrid_runbook.py and setup/flm-mit-rebuild.sh (stdlib only)."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest

from common.flm_provenance import load_provenance, sha256_file
from setup import hybrid_runbook

REPO = Path(__file__).resolve().parents[2]
REBUILD_SH = REPO / "setup" / "flm-mit-rebuild.sh"
VALID_COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = hybrid_runbook.main(argv)
    return code, buf.getvalue()


class SequentialDiskPlanTests(unittest.TestCase):
    def test_45_gib_rule_s_feasible_rule_c_infeasible_and_q8_deleted(self) -> None:
        plan = hybrid_runbook.plan_sequential_downloads(
            45.0,
            hybrid_runbook.DEFAULT_PHASE1_ARTIFACTS,
            safety_floor_gib=10.0,
        )
        self.assertTrue(plan["rule_s_feasible"])
        self.assertFalse(plan["rule_c_feasible"])
        self.assertEqual(plan["recommended_rule"], "Rule S")
        self.assertTrue(plan["q8_deletion_scheduled"])
        self.assertEqual(plan["blocking_reasons"], [])
        self.assertGreaterEqual(plan["rule_s_min_free_gib"], 10.0)

        for step in plan["steps"]:
            self.assertTrue(step["within_safety_floor"], msg=f"Violated safety floor: {step}")
            self.assertGreaterEqual(
                round(plan["free_gib"] - step["active_gib"], 6),
                10.0,
            )

        q8_steps = [s for s in plan["steps"] if s["artifact"] == "UD-Q8_K_XL"]
        self.assertEqual([s["action"] for s in q8_steps], ["download", "generate_golden", "delete"])
        self.assertIn("parity/golden_q8_50.json", q8_steps[1]["note"])
        self.assertIn("parity/golden_q8_50.json", q8_steps[2]["note"])
        self.assertEqual(q8_steps[2]["delta_gib"], -21.30)

        # Verify UD-Q8_K_XL is deleted immediately after generate_golden (no interleaved steps).
        gen_idx = q8_steps[1]["step_index"]
        del_idx = q8_steps[2]["step_index"]
        self.assertEqual(del_idx, gen_idx + 1)

    def test_85_gib_allows_rule_c(self) -> None:
        plan = hybrid_runbook.plan_sequential_downloads(
            85.0,
            hybrid_runbook.DEFAULT_PHASE1_ARTIFACTS,
            safety_floor_gib=10.0,
        )
        self.assertTrue(plan["rule_s_feasible"])
        self.assertTrue(plan["rule_c_feasible"])
        self.assertEqual(plan["recommended_rule"], "Rule C")
        self.assertGreaterEqual(plan["rule_c_min_free_gib"], 10.0)

    def test_insufficient_disk_blocks_both_rules(self) -> None:
        plan = hybrid_runbook.plan_sequential_downloads(
            30.0,
            hybrid_runbook.DEFAULT_PHASE1_ARTIFACTS,
            safety_floor_gib=10.0,
        )
        self.assertFalse(plan["rule_s_feasible"])
        self.assertFalse(plan["rule_c_feasible"])
        self.assertEqual(plan["recommended_rule"], "Blocked")
        self.assertTrue(plan["blocking_reasons"])

    def test_exact_safety_floor_boundary(self) -> None:
        ok_plan = hybrid_runbook.plan_sequential_downloads(
            31.30,
            [("UD-Q8_K_XL", 21.30)],
            safety_floor_gib=10.0,
        )
        self.assertTrue(ok_plan["rule_s_feasible"])
        self.assertEqual(ok_plan["rule_s_min_free_gib"], 10.0)

        bad_plan = hybrid_runbook.plan_sequential_downloads(
            31.29,
            [("UD-Q8_K_XL", 21.30)],
            safety_floor_gib=10.0,
        )
        self.assertFalse(bad_plan["rule_s_feasible"])
        self.assertEqual(bad_plan["recommended_rule"], "Blocked")

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            hybrid_runbook.plan_sequential_downloads(-1.0, [])
        with self.assertRaises(ValueError):
            hybrid_runbook.plan_sequential_downloads(50.0, [("bad", -2.0)])
        with self.assertRaises(ValueError):
            hybrid_runbook.plan_sequential_downloads(50.0, [("", 1.0)])

    def test_disk_plan_cli(self) -> None:
        code, out = _run_cli(["disk-plan", "--free-gib", "45"])
        self.assertEqual(code, 0)
        parsed = json.loads(out)
        self.assertEqual(parsed["recommended_rule"], "Rule S")
        self.assertTrue(parsed["q8_deletion_scheduled"])


class OptionBStateMachineTests(unittest.TestCase):
    def test_g0_failure_blocks_everything(self) -> None:
        res = hybrid_runbook.decide_option_b_outcome(
            g0_ok=False,
            g1a_ok=True,
            g1b_ok=True,
            g3_llama_ok=True,
            g3_flm_ok=True,
            g4_ok=True,
            g5_llama_ok=True,
            g5_flm_ok=True,
            g6b_flm_rebuild_ok=True,
            g7_option2_open=True,
        )
        self.assertEqual(res["winner"], "blocked")
        self.assertEqual(res["phase4_option2_action"], "closed")
        self.assertFalse(res["option_c_exit_ramp_triggered"])

    def test_g4_failure_blocks_pilot(self) -> None:
        res = hybrid_runbook.decide_option_b_outcome(
            g0_ok=True,
            g1a_ok=True,
            g1b_ok=True,
            g3_llama_ok=True,
            g3_flm_ok=True,
            g4_ok=False,
            g5_llama_ok=True,
            g5_flm_ok=True,
            g6b_flm_rebuild_ok=True,
            g7_option2_open=True,
        )
        self.assertEqual(res["winner"], "blocked")
        self.assertEqual(res["phase4_option2_action"], "closed")
        self.assertFalse(res["option_c_exit_ramp_triggered"])

    def test_flm_wins_with_passing_g6b_rebuild(self) -> None:
        res = hybrid_runbook.decide_option_b_outcome(
            g0_ok=True,
            g1a_ok=True,
            g1b_ok=True,
            g3_llama_ok=False,
            g3_flm_ok=True,
            g4_ok=True,
            g5_llama_ok=False,
            g5_flm_ok=True,
            g6b_flm_rebuild_ok=True,
            g7_option2_open=False,
        )
        self.assertEqual(res["winner"], "flm")
        self.assertEqual(res["phase4_option2_action"], "closed")
        self.assertFalse(res["option_c_exit_ramp_triggered"])
        self.assertFalse(res["demoted_from_option_b_to_a"])
        self.assertEqual(res["flm_role"], "permanent_production_brain")

    def test_flm_g6b_rebuild_fail_demotes_b_to_a_and_triggers_option_c_exit_ramp(self) -> None:
        res = hybrid_runbook.decide_option_b_outcome(
            g0_ok=True,
            g1a_ok=True,
            g1b_ok=True,
            g3_llama_ok=True,
            g3_flm_ok=True,
            g4_ok=True,
            g5_llama_ok=True,
            g5_flm_ok=True,
            g6b_flm_rebuild_ok=False,
            g7_option2_open=False,
        )
        self.assertEqual(res["winner"], "llama_cpp")
        self.assertEqual(res["phase4_option2_action"], "closed")
        self.assertTrue(res["option_c_exit_ramp_triggered"])
        self.assertTrue(res["demoted_from_option_b_to_a"])
        self.assertEqual(res["flm_role"], "demoted_benchmark_aux_only")
        self.assertEqual(res["phase4_engineering_days"], 0)
        self.assertIn("G6B", res["rationale"])

    def test_flm_fails_g1b_lane1_passes_g5_closes_phase4_at_zero_days(self) -> None:
        for flm_flags in (
            dict(g1b_ok=False, g3_flm_ok=False, g5_flm_ok=False, g6b_flm_rebuild_ok=False),
            dict(g1b_ok=True, g3_flm_ok=False, g5_flm_ok=False, g6b_flm_rebuild_ok=False),
            dict(g1b_ok=True, g3_flm_ok=True, g5_flm_ok=False, g6b_flm_rebuild_ok=False),
        ):
            res = hybrid_runbook.decide_option_b_outcome(
                g0_ok=True,
                g1a_ok=True,
                g3_llama_ok=True,
                g4_ok=True,
                g5_llama_ok=True,
                g7_option2_open=True,  # Even if G7 flag is true, Lane 1 passing G5 closes Option 2.
                **flm_flags,
            )
            self.assertEqual(res["winner"], "llama_cpp")
            self.assertEqual(res["phase4_option2_action"], "closed")
            self.assertTrue(res["option_c_exit_ramp_triggered"])
            self.assertEqual(res["phase4_engineering_days"], 0)

    def test_both_fail_latency_and_g7_fires_opens_phase4_option2(self) -> None:
        res = hybrid_runbook.decide_option_b_outcome(
            g0_ok=True,
            g1a_ok=True,
            g1b_ok=True,
            g3_llama_ok=True,
            g3_flm_ok=True,
            g4_ok=True,
            g5_llama_ok=False,
            g5_flm_ok=False,
            g6b_flm_rebuild_ok=False,
            g7_option2_open=True,
        )
        self.assertEqual(res["winner"], "phase4_option2")
        self.assertEqual(res["phase4_option2_action"], "open")
        self.assertFalse(res["option_c_exit_ramp_triggered"])
        self.assertTrue(res["demoted_from_option_b_to_a"])

    def test_both_fail_latency_and_g7_false_triggers_playbook_f1_f2(self) -> None:
        res = hybrid_runbook.decide_option_b_outcome(
            g0_ok=True,
            g1a_ok=True,
            g1b_ok=False,
            g3_llama_ok=True,
            g3_flm_ok=False,
            g4_ok=True,
            g5_llama_ok=False,
            g5_flm_ok=False,
            g6b_flm_rebuild_ok=False,
            g7_option2_open=False,
        )
        self.assertEqual(res["winner"], "playbook_f1_f2")
        self.assertEqual(res["phase4_option2_action"], "closed")
        self.assertFalse(res["option_c_exit_ramp_triggered"])
        self.assertIn("Playbook F1", res["rationale"])

    def test_lane1_accuracy_failure_cannot_open_phase4_option2(self) -> None:
        for g1a_ok, g3_llama_ok in ((False, True), (True, False), (False, False)):
            res = hybrid_runbook.decide_option_b_outcome(
                g0_ok=True,
                g1a_ok=g1a_ok,
                g1b_ok=False,
                g3_llama_ok=g3_llama_ok,
                g3_flm_ok=False,
                g4_ok=True,
                g5_llama_ok=False,
                g5_flm_ok=False,
                g6b_flm_rebuild_ok=False,
                g7_option2_open=True,
            )
            self.assertEqual(res["winner"], "blocked")
            self.assertEqual(res["phase4_option2_action"], "closed")
            self.assertFalse(res["option_c_exit_ramp_triggered"])


class Option3ReentryTests(unittest.TestCase):
    def test_all_criteria_met_at_exact_boundary_allows_reentry(self) -> None:
        res = hybrid_runbook.check_option3_reentry(
            upstream_ggml_xdna_merged=True,
            zero_duplicate_weight_bytes=True,
            prefill_speedup_x=2.0,
            g3_parity_ok=True,
            soak_hours=72.0,
            gpu_resets=0,
            npu_tdrs=0,
        )
        self.assertTrue(res["reentry_allowed"])
        self.assertEqual(res["option3_status"], "reentry_eligible")
        self.assertEqual(res["blocking_reasons"], [])
        self.assertTrue(all(res["criteria_met"].values()))

    def test_every_individual_boundary_failure_blocks_reentry(self) -> None:
        base = dict(
            upstream_ggml_xdna_merged=True,
            zero_duplicate_weight_bytes=True,
            prefill_speedup_x=2.5,
            g3_parity_ok=True,
            soak_hours=72.0,
            gpu_resets=0,
            npu_tdrs=0,
        )
        failures = [
            {"upstream_ggml_xdna_merged": False},
            {"zero_duplicate_weight_bytes": False},
            {"prefill_speedup_x": 1.99},
            {"prefill_speedup_x": float("nan")},
            {"g3_parity_ok": False},
            {"soak_hours": 71.99},
            {"soak_hours": float("inf")},
            {"gpu_resets": 1},
            {"gpu_resets": -1},
            {"npu_tdrs": 1},
            {"npu_tdrs": True},
        ]
        for patch in failures:
            kwargs = {**base, **patch}
            res = hybrid_runbook.check_option3_reentry(**kwargs)
            self.assertFalse(res["reentry_allowed"], msg=f"Should fail for {patch}")
            self.assertEqual(res["option3_status"], "formally_closed")
            self.assertTrue(res["blocking_reasons"], msg=f"Missing reason for {patch}")

    def test_option3_reentry_cli(self) -> None:
        code_fail, _ = _run_cli(["option3-reentry"])
        self.assertEqual(code_fail, 1)

        code_ok, out_ok = _run_cli(
            [
                "option3-reentry",
                "--upstream-merged",
                "--zero-duplicate-weights",
                "--prefill-speedup-x",
                "2.0",
                "--g3-parity-ok",
                "--soak-hours",
                "72.0",
                "--gpu-resets",
                "0",
                "--npu-tdrs",
                "0",
            ]
        )
        self.assertEqual(code_ok, 0)
        self.assertTrue(json.loads(out_ok)["reentry_allowed"])


class FlmMitRebuildScriptTests(unittest.TestCase):
    def test_script_is_executable_and_passes_bash_n(self) -> None:
        mode = REBUILD_SH.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), "flm-mit-rebuild.sh must be executable")
        proc = subprocess.run(
            ["bash", "-n", str(REBUILD_SH)],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_dry_run_default_prints_pinned_steps_and_v60_lock(self) -> None:
        proc = subprocess.run(
            [
                "bash",
                str(REBUILD_SH),
                "--commit",
                VALID_COMMIT,
                "--xrt-version",
                "2.21.75",
                "--mlir-aie-version",
                "matched-xrt-2.21.75",
                "--src-dir",
                "/tmp/nonexistent-flm-src",
                "--out-manifest",
                "/tmp/nonexistent-manifest.json",
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("dry-run:", proc.stdout)
        self.assertIn("V60 version-lock requirement", proc.stdout)
        self.assertIn("2.21.75", proc.stdout)
        self.assertIn("matched-xrt-2.21.75", proc.stdout)
        self.assertIn(VALID_COMMIT, proc.stdout)
        self.assertIn("flm-dev-kit/FLM_Xclbin", proc.stdout)
        self.assertIn("common/flm_provenance.py", proc.stdout)
        self.assertFalse(Path("/tmp/nonexistent-flm-src").exists())
        self.assertFalse(Path("/tmp/nonexistent-manifest.json").exists())

    def test_invalid_commit_sha_rejected(self) -> None:
        for bad_sha in ("main", "HEAD", "abc123", "g" * 40):
            proc = subprocess.run(
                ["bash", str(REBUILD_SH), "--commit", bad_sha],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, msg=f"Expected exit 2 for {bad_sha!r}")

    def test_emit_manifest_validates_against_flm_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bin_file = tmp / "flm"
            bin_file.write_bytes(b"ELF-mit-local-rebuilt-flm-binary")
            manifest = tmp / "flm_manifest.json"

            proc = subprocess.run(
                [
                    "bash",
                    str(REBUILD_SH),
                    "--emit-manifest",
                    str(manifest),
                    "--commit",
                    VALID_COMMIT,
                    "--binary",
                    str(bin_file),
                    "--xrt-version",
                    "2.21.75",
                    "--mlir-aie-version",
                    "matched-xrt-2.21.75",
                    "--click-agreement",
                    "0.98",
                    "--tool-regressions",
                    "0",
                    "--parity-screenshots",
                    "50",
                    "--egress-zero",
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertTrue(manifest.is_file())

            rec = load_provenance(manifest)
            self.assertEqual(rec.source_commit_sha, VALID_COMMIT)
            self.assertEqual(rec.license, "MIT")
            self.assertEqual(rec.binary_sha256, sha256_file(bin_file))
            self.assertTrue(rec.egress_zero_verified)
            self.assertEqual(rec.ip_outgoing_bytes, 0)
            self.assertEqual(rec.click_agreement, 0.98)
            self.assertEqual(rec.tool_regressions, 0)

            json_start = proc.stdout.index("{")
            verdict = json.loads(proc.stdout[json_start:])
            self.assertTrue(verdict["allowed_for_phase1_synthetic"])
            self.assertTrue(verdict["allowed_for_permanent_adoption"])
            self.assertEqual(verdict["blocking_reasons"], [])

            # Low click agreement fails Gate G3 / G6B permanent adoption.
            bad_manifest = tmp / "flm_manifest_bad_parity.json"
            proc_bad = subprocess.run(
                [
                    "bash",
                    str(REBUILD_SH),
                    "--emit-manifest",
                    str(bad_manifest),
                    "--commit",
                    VALID_COMMIT,
                    "--binary",
                    str(bin_file),
                    "--click-agreement",
                    "0.96",
                    "--tool-regressions",
                    "0",
                    "--egress-zero",
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 1)
            verdict_bad = json.loads(proc_bad.stdout[proc_bad.stdout.index("{") :])
            self.assertTrue(verdict_bad["allowed_for_phase1_synthetic"])
            self.assertFalse(verdict_bad["allowed_for_permanent_adoption"])

            # Missing --egress-zero fails both Phase 1 and permanent adoption.
            no_egress_manifest = tmp / "flm_manifest_no_egress.json"
            proc_no_egress = subprocess.run(
                [
                    "bash",
                    str(REBUILD_SH),
                    "--emit-manifest",
                    str(no_egress_manifest),
                    "--commit",
                    VALID_COMMIT,
                    "--binary",
                    str(bin_file),
                    "--click-agreement",
                    "0.99",
                    "--tool-regressions",
                    "0",
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_no_egress.returncode, 1)
            verdict_no_egress = json.loads(
                proc_no_egress.stdout[proc_no_egress.stdout.index("{") :]
            )
            self.assertFalse(verdict_no_egress["allowed_for_phase1_synthetic"])
            self.assertFalse(verdict_no_egress["allowed_for_permanent_adoption"])


if __name__ == "__main__":
    unittest.main()
