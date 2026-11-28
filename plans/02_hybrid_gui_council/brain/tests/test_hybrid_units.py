"""Tests for Phase 0 hybrid systemd units, pre-flight guards, and install script."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from brain.hybrid_units import (
    active_openai_endpoint,
    render_flm_embed_unit,
    render_flm_serve_unit,
    render_llama_hybrid_unit,
    validate_unit_hardening,
)
from common.hybrid_config import PreflightMemoryError, load_hybrid

REPO_ROOT = Path(__file__).resolve().parents[2]
BRAIN_DIR = REPO_ROOT / "brain"
INSTALL_SCRIPT = BRAIN_DIR / "install-hybrid-units.sh"
HYBRID_PY = BRAIN_DIR / "hybrid_units.py"


def _exec_tokens(unit_text: str) -> list[str]:
    lines = [line for line in unit_text.splitlines() if line.startswith("ExecStart=")]
    if len(lines) != 1:
        raise AssertionError(f"Expected 1 ExecStart line, got {len(lines)}")
    return shlex.split(lines[0][len("ExecStart="):])


def _flag_val(tokens: list[str], flag: str) -> str:
    return tokens[tokens.index(flag) + 1]


class HybridUnitsTests(unittest.TestCase):
    def test_static_unit_templates_exist_and_pass_hardening(self):
        llama_tpl = (BRAIN_DIR / "llama-server-hybrid.service").read_text()
        flm_tpl = (BRAIN_DIR / "flm-serve.service").read_text()
        embed_tpl = (BRAIN_DIR / "flm-embed.service").read_text()

        self.assertEqual(validate_unit_hardening(llama_tpl), [])
        self.assertEqual(validate_unit_hardening(flm_tpl, require_zero_egress=True), [])
        self.assertEqual(validate_unit_hardening(embed_tpl, require_zero_egress=True), [])

        self.assertIn("Conflicts=flm-serve.service", llama_tpl.splitlines())
        self.assertIn("Conflicts=llama-server-hybrid.service", flm_tpl.splitlines())
        self.assertIn("MemorySwapMax=4G", llama_tpl.splitlines())
        self.assertIn("MemorySwapMax=4G", flm_tpl.splitlines())
        self.assertNotIn("--mlock", llama_tpl)

        llama_tokens = _exec_tokens(llama_tpl)
        self.assertEqual(_flag_val(llama_tokens, "--host"), "127.0.0.1")
        self.assertEqual(_flag_val(llama_tokens, "--port"), "8080")
        self.assertEqual(_flag_val(llama_tokens, "--ctx-size"), "16384")
        self.assertEqual(_flag_val(llama_tokens, "-ub"), "256")
        self.assertEqual(_flag_val(llama_tokens, "-fa"), "on")
        self.assertEqual(_flag_val(llama_tokens, "-ctk"), "q8_0")
        self.assertEqual(_flag_val(llama_tokens, "-ctv"), "q8_0")
        self.assertIn("--mmproj", llama_tokens)
        self.assertIn("--slot-save-path", llama_tokens)

        flm_tokens = _exec_tokens(flm_tpl)
        self.assertEqual(_flag_val(flm_tokens, "--host"), "127.0.0.1")
        self.assertEqual(_flag_val(flm_tokens, "--port"), "52625")
        self.assertEqual(_flag_val(flm_tokens, "--ctx-len"), "16384")

        embed_tokens = _exec_tokens(embed_tpl)
        self.assertEqual(_flag_val(embed_tokens, "--host"), "127.0.0.1")
        self.assertEqual(_flag_val(embed_tokens, "--port"), "52626")
        self.assertIn("embed-gemma:300m", embed_tokens)

    def test_render_llama_16k_ub256_and_32k_ub128(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                unit_16k = render_llama_hybrid_unit()
                unit_32k = render_llama_hybrid_unit(ctx_size=32768, ubatch_size=128)
                unit_32k_auto = render_llama_hybrid_unit(ctx_size=32768)

        self.assertEqual(validate_unit_hardening(unit_16k), [])
        self.assertEqual(validate_unit_hardening(unit_32k), [])
        self.assertEqual(validate_unit_hardening(unit_32k_auto), [])

        t16 = _exec_tokens(unit_16k)
        self.assertEqual(_flag_val(t16, "--ctx-size"), "16384")
        self.assertEqual(_flag_val(t16, "-ub"), "256")
        self.assertNotIn("--mlock", t16)
        self.assertIn(tmp, _flag_val(t16, "--slot-save-path"))

        t32 = _exec_tokens(unit_32k)
        self.assertEqual(_flag_val(t32, "--ctx-size"), "32768")
        self.assertEqual(_flag_val(t32, "-ub"), "128")

        t32_auto = _exec_tokens(unit_32k_auto)
        self.assertEqual(_flag_val(t32_auto, "--ctx-size"), "32768")
        self.assertEqual(_flag_val(t32_auto, "-ub"), "128")

    def test_rejects_32768_ub512_three_gib_unfused_bias(self):
        with self.assertRaises(PreflightMemoryError) as ctx:
            render_llama_hybrid_unit(ctx_size=32768, ubatch_size=512)
        self.assertIn("3.00 GiB", str(ctx.exception))

        # Config-driven 32K/-ub 512 must also be rejected
        bad_cfg = copy.deepcopy(load_hybrid())
        bad_cfg["brain"]["ctx_size"] = 32768
        bad_cfg["brain"]["ubatch_size"] = 512
        with self.assertRaises(PreflightMemoryError):
            render_llama_hybrid_unit(bad_cfg)

        # Fused GPU indexed-bias FA explicitly removes the unfused 3.00 GiB buffer
        fused_unit = render_llama_hybrid_unit(
            ctx_size=32768, ubatch_size=512, fused_indexed_bias_fa=True
        )
        self.assertEqual(validate_unit_hardening(fused_unit), [])

    def test_rejects_mlock_and_supports_playbook_f3_cpu_moe_offload(self):
        with self.assertRaises(PreflightMemoryError):
            render_llama_hybrid_unit(use_mlock=True, cpu_moe_offload=True)

        with self.assertRaises(PreflightMemoryError):
            render_llama_hybrid_unit(use_mlock=True)

        # UD-Q4_K_XL exceeds 17.5 GiB slice max without -ot exps=CPU
        with self.assertRaises(PreflightMemoryError):
            render_llama_hybrid_unit(quant="UD-Q4_K_XL", cpu_moe_offload=False)

        # Playbook F3: -ot exps=CPU allowed strictly without --mlock
        f3_unit = render_llama_hybrid_unit(quant="UD-Q4_K_XL", cpu_moe_offload=True)
        self.assertEqual(validate_unit_hardening(f3_unit), [])
        tokens = _exec_tokens(f3_unit)
        self.assertEqual(_flag_val(tokens, "-ot"), "exps=CPU")
        self.assertNotIn("--mlock", tokens)
        self.assertIn("UD-Q4_K_XL", _flag_val(tokens, "--model"))

    def test_flm_units_enforce_zero_egress_and_reject_weakening(self):
        flm_unit = render_flm_serve_unit()
        embed_unit = render_flm_embed_unit()

        self.assertEqual(validate_unit_hardening(flm_unit, require_zero_egress=True), [])
        self.assertEqual(validate_unit_hardening(embed_unit, require_zero_egress=True), [])

        for directive in (
            "Slice=agent-inference.slice",
            "OOMScoreAdjust=+300",
            "MemorySwapMax=4G",
            "IPAddressDeny=any",
            "IPAddressAllow=localhost",
            "IPAccounting=yes",
            "PrivateTmp=yes",
            "ProtectSystem=strict",
            "ProtectHome=read-only",
            "NoNewPrivileges=yes",
            "CapabilityBoundingSet=",
            "RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX",
            "DevicePolicy=closed",
            "DeviceAllow=/dev/accel/accel0 rw",
            "DeviceAllow=/dev/dri/renderD128 rw",
        ):
            self.assertIn(directive, flm_unit.splitlines())
            self.assertIn(directive, embed_unit.splitlines())

        bad_cfg = copy.deepcopy(load_hybrid())
        bad_cfg["flm"]["require_zero_egress"] = False
        with self.assertRaises(ValueError):
            render_flm_serve_unit(bad_cfg)
        with self.assertRaises(ValueError):
            render_flm_embed_unit(bad_cfg)

    def test_validate_unit_hardening_catches_mutations(self):
        valid_llama = render_llama_hybrid_unit()
        valid_flm = render_flm_serve_unit()

        self.assertTrue(
            validate_unit_hardening(valid_llama.replace("Slice=agent-inference.slice", "Slice=user-1000.slice"))
        )
        self.assertTrue(
            validate_unit_hardening(valid_llama.replace("OOMScoreAdjust=+300", "OOMScoreAdjust=-900"))
        )
        self.assertTrue(
            validate_unit_hardening(valid_llama.replace("Conflicts=flm-serve.service", ""))
        )
        self.assertTrue(
            validate_unit_hardening(valid_llama.replace("--jinja ", "--jinja --mlock "))
        )
        self.assertTrue(
            validate_unit_hardening(
                valid_flm.replace("Conflicts=llama-server-hybrid.service", ""),
                require_zero_egress=True,
            )
        )
        self.assertTrue(
            validate_unit_hardening(
                valid_flm.replace("IPAddressDeny=any", ""),
                require_zero_egress=True,
            )
        )
        self.assertTrue(
            validate_unit_hardening(
                valid_flm.replace("CapabilityBoundingSet=", "CapabilityBoundingSet=CAP_NET_ADMIN"),
                require_zero_egress=True,
            )
        )
        self.assertTrue(
            validate_unit_hardening(
                valid_flm.replace("DeviceAllow=/dev/accel/accel0 rw", ""),
                require_zero_egress=True,
            )
        )

    def test_active_openai_endpoint_config_only_switching(self):
        cfg = copy.deepcopy(load_hybrid())

        cfg["brain"]["runtime"] = "llama_cpp"
        ep_llama = active_openai_endpoint(cfg)
        self.assertEqual(ep_llama["runtime"], "llama_cpp")
        self.assertEqual(ep_llama["base_url"], "http://127.0.0.1:8080/v1")
        self.assertEqual(ep_llama["model"], "inkling-2-mini-ud-q3-k-xl")
        self.assertIsInstance(ep_llama["timeout_s"], float)

        cfg["brain"]["runtime"] = "flm"
        ep_flm = active_openai_endpoint(cfg)
        self.assertEqual(ep_flm["runtime"], "flm")
        self.assertEqual(ep_flm["base_url"], "http://127.0.0.1:52625/v1")
        self.assertEqual(ep_flm["model"], "inkling-2:mini")
        self.assertIsInstance(ep_flm["timeout_s"], float)

        cfg["brain"]["runtime"] = "unknown"
        with self.assertRaises(ValueError):
            active_openai_endpoint(cfg)

    def test_cli_entrypoint_and_install_script_syntax_and_dry_run(self):
        bash_syntax = subprocess.run(
            ["bash", "-n", str(INSTALL_SCRIPT)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bash_syntax.returncode, 0, msg=bash_syntax.stderr)
        self.assertTrue(os.access(INSTALL_SCRIPT, os.X_OK), "install-hybrid-units.sh must be executable")

        # CLI valid & invalid invocations
        cli_ok = subprocess.run(
            [sys.executable, str(HYBRID_PY), "--unit", "llama", "--ctx", "32768", "--ubatch", "128", "--validate"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cli_ok.returncode, 0, msg=cli_ok.stderr)
        self.assertIn("-ub 128", cli_ok.stdout)

        cli_bad = subprocess.run(
            [sys.executable, str(HYBRID_PY), "--unit", "llama", "--ctx", "32768", "--ubatch", "512", "--validate"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(cli_bad.returncode, 0)
        self.assertIn("3.00 GiB", cli_bad.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "systemd"
            dry = subprocess.run(
                ["bash", str(INSTALL_SCRIPT), "--dest", str(dest)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, msg=dry.stderr)
            self.assertFalse(dest.exists(), "dry-run must not create destination directory or files")
            self.assertIn("llama-server-hybrid.service", dry.stdout)
            self.assertIn("flm-serve.service", dry.stdout)
            self.assertIn("flm-embed.service", dry.stdout)

            applied = subprocess.run(
                ["bash", str(INSTALL_SCRIPT), "--apply", "--dest", str(dest)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(applied.returncode, 0, msg=applied.stderr)
            for fname, zero_egress in (
                ("llama-server-hybrid.service", False),
                ("flm-serve.service", True),
                ("flm-embed.service", True),
            ):
                written = dest / fname
                self.assertTrue(written.is_file(), f"missing {fname}")
                self.assertEqual(
                    validate_unit_hardening(written.read_text(), require_zero_egress=zero_egress),
                    [],
                )


if __name__ == "__main__":
    unittest.main()
