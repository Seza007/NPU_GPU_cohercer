"""Comprehensive unit tests for hybrid_config, gui_schemas, and flm_provenance."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from common.flm_provenance import (
    FlmProvenanceRecord,
    ProvenanceVerdict,
    load_provenance,
    save_provenance,
    sha256_file,
    verify_flm_provenance,
)
from common.gui_schemas import (
    MAX_GUI_TEXT_LEN,
    MAX_REASONING_BRIEF_LEN,
    MAX_TARGET_LABEL_LEN,
    VALID_GUI_ACTIONS,
    BoundingBox,
    FrameStamp,
    GuiAction,
    ParitySummary,
    PolicyDecision,
)
from common.hybrid_config import (
    INKLING_QUANT_GIB,
    REQUIRED_HYBRID_SECTIONS,
    GiB,
    PreflightMemoryError,
    check_bias_buffer_guard,
    estimate_llama_memory_gib,
    load_hybrid,
    parse_gib,
    unfused_bias_gib,
)
from common.schemas import OutboundRequest, SchemaError


class TestHybridConfig(unittest.TestCase):
    def test_load_hybrid_all_required_sections_and_defaults(self) -> None:
        cfg = load_hybrid()
        for sec in REQUIRED_HYBRID_SECTIONS:
            self.assertIn(sec, cfg)
            self.assertIsInstance(cfg[sec], dict)

        self.assertEqual(
            set(REQUIRED_HYBRID_SECTIONS),
            {"brain", "flm", "mod", "gui", "parity", "limits", "cloud", "paths"},
        )
        self.assertEqual(cfg["brain"]["ctx_size"], 16384)
        self.assertEqual(cfg["brain"]["ubatch_size"], 256)
        self.assertFalse(cfg["brain"]["use_mlock"])
        self.assertEqual(cfg["brain"]["oom_score_adjust"], 300)
        self.assertEqual(cfg["brain"]["max_action_tokens"], 60)

        self.assertEqual(cfg["flm"]["mod_model"], "lfm2.5-it:1.2b")
        self.assertEqual(cfg["flm"]["embed_model"], "embed-gemma:300m")
        self.assertTrue(cfg["flm"]["require_zero_egress"])
        self.assertFalse(cfg["flm"]["mit_rebuild_verified"])

        self.assertEqual(cfg["limits"]["slice_memory_high"], "16.5G")
        self.assertEqual(cfg["limits"]["slice_memory_max"], "17.5G")
        self.assertFalse(cfg["paths"]["audit_log"].startswith("~"))
        self.assertFalse(cfg["brain"]["slot_save_path"].startswith("~"))

    def test_load_hybrid_env_override_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bad_toml = tmp / "bad.toml"
            bad_toml.write_text("[brain\nruntime = 'llama_cpp'\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hybrid(bad_toml)

            incomplete = tmp / "incomplete.toml"
            incomplete.write_text("[brain]\nruntime = 'llama_cpp'\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hybrid(incomplete)

            old_env = os.environ.get("ADMIN_AGENT_HYBRID_CONFIG")
            try:
                os.environ["ADMIN_AGENT_HYBRID_CONFIG"] = str(incomplete)
                with self.assertRaises(ValueError):
                    load_hybrid()
            finally:
                if old_env is None:
                    os.environ.pop("ADMIN_AGENT_HYBRID_CONFIG", None)
                else:
                    os.environ["ADMIN_AGENT_HYBRID_CONFIG"] = old_env

    def test_unfused_bias_math_exact(self) -> None:
        self.assertEqual((32768 * 512 * 192) / GiB, 3.00)
        self.assertEqual(unfused_bias_gib(32768, 512), 3.00)
        self.assertEqual(unfused_bias_gib(32768, 128), 0.75)
        self.assertEqual(unfused_bias_gib(16384, 256), 0.75)
        self.assertEqual(unfused_bias_gib(32768, 512, fused_indexed_bias_fa=True), 0.0)

        with self.assertRaises(ValueError):
            unfused_bias_gib(0, 256)
        with self.assertRaises(ValueError):
            unfused_bias_gib(16384, 0)

    def test_check_bias_buffer_guard(self) -> None:
        with self.assertRaises(PreflightMemoryError):
            check_bias_buffer_guard(32768, 512)

        self.assertEqual(check_bias_buffer_guard(16384, 256), 0.75)
        self.assertEqual(check_bias_buffer_guard(32768, 128), 0.75)
        self.assertEqual(check_bias_buffer_guard(32768, 512, fused_indexed_bias_fa=True), 0.0)

    def test_estimate_llama_memory_gib_guards_and_quants(self) -> None:
        with self.assertRaises(PreflightMemoryError):
            estimate_llama_memory_gib(
                INKLING_QUANT_GIB["UD-IQ4_XS"],
                use_mlock=True,
                cpu_moe_offload=True,
            )

        mlock_warn = estimate_llama_memory_gib(
            INKLING_QUANT_GIB["UD-Q3_K_XL"],
            use_mlock=True,
            cpu_moe_offload=False,
        )
        self.assertTrue(any("--mlock" in w for w in mlock_warn.warnings))

        iq4_gib = INKLING_QUANT_GIB["UD-IQ4_XS"]
        self.assertAlmostEqual(iq4_gib, 14.65, places=2)
        iq4_report = estimate_llama_memory_gib(
            iq4_gib,
            ctx_size=16384,
            ubatch_size=256,
            kv_type_k="q8_0",
            kv_type_v="q8_0",
            slice_max_gib=17.5,
        )
        self.assertTrue(iq4_report.ok)
        self.assertLessEqual(iq4_report.total_gib, 17.5)
        self.assertEqual(iq4_report.bias_gib, 0.75)

        q8_gib = INKLING_QUANT_GIB["UD-Q8_K_XL"]
        self.assertAlmostEqual(q8_gib, 21.30, places=2)
        q8_resident = estimate_llama_memory_gib(
            q8_gib,
            ctx_size=16384,
            ubatch_size=256,
            slice_max_gib=17.5,
            cpu_moe_offload=False,
        )
        self.assertFalse(q8_resident.ok)
        self.assertGreater(q8_resident.total_gib, 17.5)

        q8_mmap = estimate_llama_memory_gib(
            q8_gib,
            ctx_size=16384,
            ubatch_size=256,
            slice_max_gib=17.5,
            cpu_moe_offload=True,
        )
        self.assertTrue(q8_mmap.ok)

        bad_bias_report = estimate_llama_memory_gib(
            INKLING_QUANT_GIB["UD-Q3_K_XL"],
            ctx_size=32768,
            ubatch_size=512,
            slice_max_gib=25.0,
        )
        self.assertFalse(bad_bias_report.ok)
        self.assertEqual(bad_bias_report.bias_gib, 3.0)

    def test_parse_gib(self) -> None:
        self.assertEqual(parse_gib("16.5G"), 16.5)
        self.assertEqual(parse_gib("17.5GiB"), 17.5)
        self.assertEqual(parse_gib("512M"), 0.5)
        self.assertEqual(parse_gib("256MiB"), 0.25)
        self.assertEqual(parse_gib(" 16.5 gib "), 16.5)
        self.assertEqual(parse_gib(18), 18.0)


class TestGuiSchemas(unittest.TestCase):
    _HASH = "a" * 32

    def test_frame_stamp_visual_token_estimate(self) -> None:
        f1080 = FrameStamp(self._HASH, 1, 1920, 1080, "2026-11-25T00:00:00Z", mode="1080p")
        f720 = FrameStamp(self._HASH, 2, 1280, 720, "2026-11-25T00:00:01Z", mode="720p_overview")
        froi = FrameStamp(self._HASH, 3, 480, 480, "2026-11-25T00:00:02Z", mode="roi_crop")

        self.assertEqual(f1080.visual_token_estimate(), 1296)
        self.assertEqual(f720.visual_token_estimate(), 576)
        self.assertEqual(froi.visual_token_estimate(), 144)

    def test_gui_action_all_nine_actions_valid(self) -> None:
        samples = [
            {"action": "click", "x": 100, "y": 200},
            {"action": "double_click", "x": 0, "y": 0},
            {"action": "right_click", "x": 1919, "y": 1079},
            {"action": "type_text", "text": "hello world"},
            {"action": "hotkey", "keys": ["ctrl", "c"]},
            {"action": "scroll", "scroll_dx": 0, "scroll_dy": -3},
            {"action": "wait"},
            {
                "action": "escalate_cloud",
                "escalation": {
                    "problem_class": "debugging",
                    "abstract_setup": "Local build fails with linker symbol error.",
                    "question": "Which CMake flag disables duplicate symbol exports?",
                    "constraints": ["Arch Linux", "GCC 15"],
                },
            },
            {"action": "done"},
        ]
        self.assertEqual([s["action"] for s in samples], list(VALID_GUI_ACTIONS))
        for idx, sample in enumerate(samples, start=1):
            payload = {
                "target_label": f"target-{sample['action']}",
                "frame_sha256": self._HASH,
                "step_id": idx,
                **sample,
            }
            act = GuiAction.from_dict(payload)
            self.assertEqual(act.action, sample["action"])
            raw = json.loads(act.to_json())
            self.assertEqual(raw["step_id"], idx)
            if sample["action"] == "escalate_cloud":
                self.assertIsInstance(act.escalation, OutboundRequest)
            else:
                self.assertNotIn("escalation", raw)

    def test_gui_action_rejects_invalid_inputs(self) -> None:
        base = {
            "action": "wait",
            "target_label": "idle",
            "frame_sha256": self._HASH,
            "step_id": 1,
        }

        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "unexpected": 123})

        for click_act in ("click", "double_click", "right_click"):
            with self.assertRaises(SchemaError):
                GuiAction.from_dict({**base, "action": click_act, "x": 10})
            with self.assertRaises(SchemaError):
                GuiAction.from_dict({**base, "action": click_act, "x": -1, "y": 10})

        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "action": "type_text", "text": ""})
        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "action": "type_text", "text": "x" * (MAX_GUI_TEXT_LEN + 1)})

        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "action": "hotkey", "keys": []})
        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "action": "hotkey", "keys": ["a", "b", "c", "d", "e"]})

        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "target_label": "t" * (MAX_TARGET_LABEL_LEN + 1)})
        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "reasoning_brief": "r" * (MAX_REASONING_BRIEF_LEN + 1)})
        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "frame_sha256": "short"})
        with self.assertRaises(SchemaError):
            GuiAction.from_dict({**base, "frame_sha256": "x" * 65})

        for bad_step in (0, -5, True, "1"):
            with self.assertRaises(SchemaError):
                GuiAction.from_dict({**base, "step_id": bad_step})

        with self.assertRaises(SchemaError):
            GuiAction.from_dict(
                {
                    **base,
                    "action": "escalate_cloud",
                    "escalation": {
                        "problem_class": "not_a_class",
                        "abstract_setup": "setup",
                        "question": "question",
                        "constraints": [],
                    },
                }
            )
        with self.assertRaises(SchemaError):
            GuiAction.from_dict(
                {
                    **base,
                    "action": "escalate_cloud",
                    "escalation": {
                        "problem_class": "math",
                        "abstract_setup": "setup",
                        "question": "   ",
                        "constraints": [],
                    },
                }
            )

    def test_bounding_box_contains_boundaries(self) -> None:
        box = BoundingBox(10, 20, 110, 220)
        self.assertTrue(box.contains(10, 20))
        self.assertTrue(box.contains(110, 220))
        self.assertTrue(box.contains(10, 220))
        self.assertTrue(box.contains(110, 20))
        self.assertTrue(box.contains(60, 120))

        self.assertFalse(box.contains(9, 20))
        self.assertFalse(box.contains(111, 20))
        self.assertFalse(box.contains(10, 19))
        self.assertFalse(box.contains(10, 221))

    def test_parity_summary_and_policy_decision(self) -> None:
        summary = ParitySummary(
            total_screenshots=50,
            click_matches=49,
            click_agreement=0.98,
            tool_runs=60,
            tool_regressions=0,
            task_gate_passed=True,
            embedding_rel_l2=0.12,
            embedding_cosine=0.992,
            canary_baseline_rel_l2=0.11,
            canary_passed=True,
            notes=["baseline recorded"],
        )
        self.assertEqual(summary.total_screenshots, 50)
        self.assertTrue(summary.task_gate_passed)
        self.assertTrue(summary.canary_passed)
        self.assertEqual(summary.notes, ["baseline recorded"])

        decision = PolicyDecision(
            allowed=False,
            needs_confirmation=True,
            risk_class="destructive",
            reason="Requires explicit human confirmation before deleting file.",
        )
        self.assertFalse(decision.allowed)
        self.assertTrue(decision.needs_confirmation)


class TestFlmProvenance(unittest.TestCase):
    _COMMIT = "0123456789abcdef0123456789abcdef01234567"

    def test_phase1_synthetic_allowed_with_zero_egress_only_permanent_blocked(self) -> None:
        rec = FlmProvenanceRecord(
            flm_version="v1.0.14",
            egress_zero_verified=True,
            ip_outgoing_bytes=0,
            egress_negative_connect_eperm=True,
        )
        verdict = verify_flm_provenance(rec)
        self.assertIsInstance(verdict, ProvenanceVerdict)
        self.assertTrue(verdict.allowed_for_phase1_synthetic)
        self.assertFalse(verdict.allowed_for_permanent_adoption)
        self.assertGreaterEqual(len(verdict.blocking_reasons), 4)

    def test_zero_egress_failures_block_both_phase1_and_permanent(self) -> None:
        bad_cases = [
            FlmProvenanceRecord(
                egress_zero_verified=False,
                ip_outgoing_bytes=0,
                egress_negative_connect_eperm=True,
            ),
            FlmProvenanceRecord(
                egress_zero_verified=True,
                ip_outgoing_bytes=64,
                egress_negative_connect_eperm=True,
            ),
            FlmProvenanceRecord(
                egress_zero_verified=True,
                ip_outgoing_bytes=None,
                egress_negative_connect_eperm=True,
            ),
            FlmProvenanceRecord(
                egress_zero_verified=True,
                ip_outgoing_bytes=0,
                egress_negative_connect_eperm=False,
            ),
        ]
        for rec in bad_cases:
            verdict = verify_flm_provenance(rec)
            self.assertFalse(verdict.allowed_for_phase1_synthetic)
            self.assertFalse(verdict.allowed_for_permanent_adoption)
            self.assertTrue(verdict.blocking_reasons)

    def test_permanent_adoption_all_conditions_and_tampered_binary_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            flm_bin = tmp / "flm"
            flm_bin.write_bytes(b"ELF-rebuilt-flm-binary-v1.0.14")
            digest = sha256_file(flm_bin)
            self.assertEqual(len(digest), 64)

            valid_record = FlmProvenanceRecord(
                source_repo="ROCm/FastFlowLM/flm-dev-kit",
                source_commit_sha=self._COMMIT,
                license="MIT",
                flm_version="v1.0.14",
                binary_sha256=digest,
                egress_zero_verified=True,
                ip_outgoing_bytes=0,
                egress_negative_connect_eperm=True,
                click_agreement=0.98,
                tool_regressions=0,
                parity_screenshots=50,
            )
            verdict = verify_flm_provenance(valid_record, binary_path=flm_bin)
            self.assertTrue(verdict.allowed_for_phase1_synthetic)
            self.assertTrue(verdict.allowed_for_permanent_adoption)
            self.assertEqual(verdict.blocking_reasons, [])
            self.assertEqual(verdict.computed_binary_sha256, digest)

            # Tamper binary on disk -> both Phase 1 and permanent adoption must fail.
            flm_bin.write_bytes(b"TAMPERED-flm-binary")
            tampered = verify_flm_provenance(valid_record, binary_path=flm_bin)
            self.assertFalse(tampered.allowed_for_phase1_synthetic)
            self.assertFalse(tampered.allowed_for_permanent_adoption)
            self.assertTrue(any("mismatch" in r for r in tampered.blocking_reasons))

            # Missing binary path -> rejected.
            missing = verify_flm_provenance(valid_record, binary_path=tmp / "nonexistent")
            self.assertFalse(missing.allowed_for_phase1_synthetic)
            self.assertFalse(missing.allowed_for_permanent_adoption)

    def test_permanent_adoption_blocks_individual_condition_failures(self) -> None:
        base = FlmProvenanceRecord(
            source_repo="FastFlowLM/FastFlowLM",
            source_commit_sha=self._COMMIT,
            license="MIT",
            binary_sha256="b" * 64,
            egress_zero_verified=True,
            ip_outgoing_bytes=0,
            egress_negative_connect_eperm=True,
            click_agreement=1.0,
            tool_regressions=0,
        )
        self.assertTrue(verify_flm_provenance(base).allowed_for_permanent_adoption)

        failures = [
            FlmProvenanceRecord(**{**base.__dict__, "source_commit_sha": "short123"}),
            FlmProvenanceRecord(**{**base.__dict__, "source_commit_sha": "z" * 40}),
            FlmProvenanceRecord(**{**base.__dict__, "license": "Proprietary"}),
            FlmProvenanceRecord(**{**base.__dict__, "source_repo": "evil/fork"}),
            FlmProvenanceRecord(**{**base.__dict__, "binary_sha256": "bad"}),
            FlmProvenanceRecord(**{**base.__dict__, "click_agreement": 0.979}),
            FlmProvenanceRecord(**{**base.__dict__, "click_agreement": None}),
            FlmProvenanceRecord(**{**base.__dict__, "tool_regressions": 1}),
            FlmProvenanceRecord(**{**base.__dict__, "tool_regressions": None}),
            FlmProvenanceRecord(**{**base.__dict__, "parity_screenshots": 49}),
        ]
        for rec in failures:
            verdict = verify_flm_provenance(rec)
            self.assertTrue(verdict.allowed_for_phase1_synthetic)
            self.assertFalse(verdict.allowed_for_permanent_adoption)
            self.assertTrue(verdict.blocking_reasons)

    def test_save_load_provenance_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            flm_bin = tmp / "flm"
            flm_bin.write_bytes(b"flm-local-build")
            manifest = tmp / "provenance.json"

            rec = FlmProvenanceRecord(
                source_repo="FastFlowLM/FastFlowLM",
                source_commit_sha=self._COMMIT,
                license="MIT",
                flm_version="v1.0.14",
                binary_sha256=sha256_file(flm_bin),
                egress_zero_verified=True,
                ip_outgoing_bytes=0,
                egress_negative_connect_eperm=True,
                click_agreement=0.98,
                tool_regressions=0,
            )
            save_provenance(rec, manifest)
            loaded = load_provenance(manifest)
            self.assertEqual(loaded, rec)

            repo_root = Path(__file__).resolve().parents[2]
            proc_ok = subprocess.run(
                [
                    sys.executable,
                    "common/flm_provenance.py",
                    "--manifest",
                    str(manifest),
                    "--binary",
                    str(flm_bin),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
            out_ok = json.loads(proc_ok.stdout)
            self.assertTrue(out_ok["allowed_for_permanent_adoption"])

            flm_bin.write_bytes(b"tampered-bytes")
            proc_tampered = subprocess.run(
                [
                    sys.executable,
                    "common/flm_provenance.py",
                    "--manifest",
                    str(manifest),
                    "--binary",
                    str(flm_bin),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_tampered.returncode, 1)
            out_bad = json.loads(proc_tampered.stdout)
            self.assertFalse(out_bad["allowed_for_phase1_synthetic"])
            self.assertFalse(out_bad["allowed_for_permanent_adoption"])


if __name__ == "__main__":
    unittest.main()
