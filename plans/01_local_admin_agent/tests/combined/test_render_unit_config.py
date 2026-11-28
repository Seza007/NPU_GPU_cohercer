"""brain.render_unit must agree with the endpoint, context and slot path in common/config.toml.

Everything is synthetic or read from the checked-in config. HOME is redirected
to a temporary directory so the expanded slot path is deterministic and the
real home directory is never touched.
"""

from __future__ import annotations

import os
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

from brain.render_unit import render
from common.config import load


ROOT = Path(__file__).resolve().parents[2]
COMMON_CONFIG = ROOT / "common" / "config.toml"


def _exec_tokens(unit: str) -> list[str]:
    lines = [line for line in unit.splitlines() if line.startswith("ExecStart=")]
    if len(lines) != 1:
        raise AssertionError(f"expected exactly one ExecStart line, found {len(lines)}")
    return shlex.split(lines[0][len("ExecStart="):])


def _flag_value(tokens: list[str], flag: str) -> str:
    return tokens[tokens.index(flag) + 1]


class RenderUnitConfigTests(unittest.TestCase):
    def test_checked_in_config_port_ctx_model_and_slot_path_are_rendered(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            home = Path(raw_tmp) / "synthetic-home"
            home.mkdir()
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                cfg = load(COMMON_CONFIG)
                unit = render(cfg)

        self.assertNotIn("{", unit, msg="every template placeholder must be filled")
        tokens = _exec_tokens(unit)
        brain = cfg["brain"]
        parts = urlsplit(brain["base_url"])

        self.assertEqual(_flag_value(tokens, "--model"), brain["gguf_path"])
        self.assertEqual(_flag_value(tokens, "--host"), parts.hostname)
        self.assertEqual(_flag_value(tokens, "--port"), str(parts.port))
        self.assertEqual(_flag_value(tokens, "--ctx-size"), str(brain["ctx_size"]))
        # The config stores "~/..."; the unit must contain the expanded absolute path.
        self.assertEqual(
            _flag_value(tokens, "--slot-save-path"),
            str(home / ".local" / "share" / "admin-agent" / "slots"),
        )

    def test_plan_phase2_flags_and_hardening_directives_are_present(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            home = Path(raw_tmp)
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                unit = render(load(COMMON_CONFIG))
        tokens = _exec_tokens(unit)

        for flag in ("--jinja", "--mlock"):
            self.assertIn(flag, tokens)
        self.assertEqual(_flag_value(tokens, "-ngl"), "99")
        self.assertEqual(_flag_value(tokens, "-fa"), "on")
        self.assertEqual(_flag_value(tokens, "-ctk"), "q8_0")
        self.assertEqual(_flag_value(tokens, "-ctv"), "q4_0")
        self.assertIn("MemorySwapMax=0", unit.splitlines())
        self.assertIn("OOMScoreAdjust=-900", unit.splitlines())

    def test_synthetic_config_values_are_not_hardcoded(self):
        cfg = {
            "brain": {
                "base_url": "http://127.0.0.1:18080/v1",
                "gguf_path": "/synthetic/models/brain.gguf",
                "ctx_size": 4096,
                "slot_save_path": "/synthetic/slots",
            }
        }
        tokens = _exec_tokens(render(cfg))

        self.assertEqual(_flag_value(tokens, "--model"), "/synthetic/models/brain.gguf")
        self.assertEqual(_flag_value(tokens, "--host"), "127.0.0.1")
        self.assertEqual(_flag_value(tokens, "--port"), "18080")
        self.assertEqual(_flag_value(tokens, "--ctx-size"), "4096")
        self.assertEqual(_flag_value(tokens, "--slot-save-path"), "/synthetic/slots")

    def test_default_port_follows_scheme_when_base_url_omits_it(self):
        base = {"gguf_path": "/synthetic/brain.gguf", "ctx_size": 512, "slot_save_path": "/synthetic/slots"}
        https_tokens = _exec_tokens(render({"brain": dict(base, base_url="https://brain.synthetic.invalid/v1")}))
        http_tokens = _exec_tokens(render({"brain": dict(base, base_url="http://127.0.0.1/v1")}))
        self.assertEqual(_flag_value(https_tokens, "--port"), "443")
        self.assertEqual(_flag_value(https_tokens, "--host"), "brain.synthetic.invalid")
        self.assertEqual(_flag_value(http_tokens, "--port"), "80")

    def test_gguf_path_with_space_stays_one_exec_argument(self):
        cfg = {
            "brain": {
                "base_url": "http://127.0.0.1:8080/v1",
                "gguf_path": "/synthetic/My Models/brain.gguf",
                "ctx_size": 512,
                "slot_save_path": "/synthetic/slots",
            }
        }
        tokens = _exec_tokens(render(cfg))
        self.assertEqual(_flag_value(tokens, "--model"), "/synthetic/My Models/brain.gguf")


if __name__ == "__main__":
    unittest.main()
