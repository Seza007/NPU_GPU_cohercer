"""Unit tests for the portable ./cohercer CLI and ggml-xdna/scripts/cohercer.py.

Covers:
  * Pure-Python GGUF v3 header parser (`parse_gguf_metadata`) and hybrid vs.
    dense context budget math (`compute_ctx_budget`).
  * `serve --dry-run` via `build_serve_command()` and `./cohercer` subprocess:
    `-dev Vulkan0`, `-fa on`, `-ctk q8_0`, `-ctv q8_0`, `-ub 512`, `-np 1`,
    absence of `--mlock`, `GGML_BACKEND_PATH` + `GGML_XDNA_*` env, and
    non-creation of `state_dir` or PID files.
  * `install --dry-run` exit code 0 and `cmake`/`ctest` step generation without
    mutating disk.
  * `doctor --json` schema (`cohercer/doctor/v1`) and expected keys.
  * `chat` payload builder (`build_chat_payload` with `--no-think`, system +
    user turn ordering) and `status --json` against an empty temporary
    `COHERCER_STATE_DIR`.

Stdlib-only, lightweight, and clean under `-W error::ResourceWarning` and
`ulimit -v 256000`.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import io
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
REPO_ROOT = GGML_XDNA_ROOT.parent
COHERCER_WRAPPER = REPO_ROOT / "cohercer"
COHERCER_SCRIPT = GGML_XDNA_ROOT / "scripts" / "cohercer.py"

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _load_cohercer():
    name = "cohercer_cli"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, COHERCER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {COHERCER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_gguf_v3_bytes(
    metadata: list[tuple[str, object]],
    n_tensors: int = 0,
) -> bytes:
    """Serialize a minimal valid GGUF v3 header with typed metadata."""
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, n_tensors, len(metadata))
    for key, val in metadata:
        out += _gguf_str(key)
        if isinstance(val, str):
            out += struct.pack("<I", 8) + _gguf_str(val)
        elif isinstance(val, bool):
            out += struct.pack("<I", 7) + struct.pack("<?", val)
        elif isinstance(val, int):
            out += struct.pack("<I", 4) + struct.pack("<I", val & 0xFFFFFFFF)
        elif isinstance(val, float):
            out += struct.pack("<I", 6) + struct.pack("<f", val)
        elif isinstance(val, list):
            # String array (type 9, elem_type 8)
            out += struct.pack("<IIQ", 9, 8, len(val))
            for item in val:
                out += _gguf_str(str(item))
        else:
            raise TypeError(f"Unsupported synthetic GGUF metadata type: {type(val)!r}")
    return bytes(out)


def _get_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_cli_subprocess(
    args: list[str],
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [str(COHERCER_WRAPPER), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def _has_pair(argv: list[str], flag: str, value: str) -> bool:
    for idx in range(len(argv) - 1):
        if argv[idx] == flag and argv[idx + 1] == value:
            return True
    return False


class CohercerGgufAndBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def test_hybrid_qwen35_38_gguf_parse_and_ctx_budget(self) -> None:
        metadata: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-Qwen3.8-27B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 64),
            ("qwen35.embedding_length", 5120),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.inner_size", 6144),
            ("qwen35.ssm.conv_kernel", 4),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.time_step_rank", 48),
            # Large tokenizer array should be cleanly skipped by header parser.
            ("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(128)]),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_hybrid_") as td:
            gguf_path = Path(td) / "synthetic-qwen38-27b.gguf"
            gguf_path.write_bytes(_build_gguf_v3_bytes(metadata, n_tensors=12))

            parsed = self.coh.parse_gguf_metadata(gguf_path)
            self.assertEqual(parsed["version"], 3)
            self.assertEqual(parsed["n_tensors"], 12)
            self.assertEqual(parsed["n_kv"], len(metadata))
            self.assertNotIn("tokenizer.ggml.tokens", parsed["metadata"])
            self.assertEqual(parsed["metadata"]["qwen35.full_attention_interval"], 4)

            budget = self.coh.compute_ctx_budget(
                parsed,
                ngl=36,
                kv_types=("f16", "q8_0", "q4_0"),
                gtt_total_bytes=16 * GIB,
                mem_total_bytes=32 * GIB,
                file_size_bytes=16 * GIB,
            )

        self.assertEqual(budget["schema"], "cohercer/ctx-budget/v1")
        model = budget["model"]
        self.assertTrue(model["is_hybrid_recurrent"])
        self.assertEqual(model["n_full_attn_layers"], 16)
        self.assertEqual(model["n_recurrent_layers"], 48)

        fixed_mib = model["fixed_state_total_bytes"] / MIB
        self.assertGreaterEqual(fixed_mib, 144.0)
        self.assertLessEqual(fixed_mib, 156.0)

        evals = budget["evaluations"]
        self.assertAlmostEqual(evals["f16"]["kv_bytes_per_token"] * 1024 / MIB, 64.0, places=6)
        self.assertAlmostEqual(evals["q8_0"]["kv_bytes_per_token"] * 1024 / MIB, 34.0, places=6)
        self.assertAlmostEqual(evals["q4_0"]["kv_bytes_per_token"] * 1024 / MIB, 18.0, places=6)

    def test_dense_transformer_gguf_parse_and_ctx_budget(self) -> None:
        metadata: list[tuple[str, object]] = [
            ("general.architecture", "llama"),
            ("general.name", "Synthetic-Dense-8B"),
            ("llama.context_length", 131072),
            ("llama.block_count", 32),
            ("llama.embedding_length", 4096),
            ("llama.attention.head_count", 32),
            ("llama.attention.head_count_kv", 8),
            ("llama.attention.key_length", 128),
            ("llama.attention.value_length", 128),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_dense_") as td:
            gguf_path = Path(td) / "synthetic-dense.gguf"
            gguf_path.write_bytes(_build_gguf_v3_bytes(metadata, n_tensors=8))

            parsed = self.coh.parse_gguf_metadata(gguf_path)
            budget = self.coh.compute_ctx_budget(
                parsed,
                ngl=32,
                kv_types=("q8_0", "f16", "q4_0"),
                gtt_total_bytes=16 * GIB,
                mem_total_bytes=32 * GIB,
                file_size_bytes=5 * GIB,
            )

        model = budget["model"]
        self.assertFalse(model["is_hybrid_recurrent"])
        self.assertEqual(model["n_full_attn_layers"], 32)
        self.assertEqual(model["n_recurrent_layers"], 0)
        self.assertEqual(model["fixed_state_total_bytes"], 0)

    def test_dense_vulkan_host_counts_cpu_layers_in_gtt(self) -> None:
        metadata: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-27B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 64),
            ("qwen35.embedding_length", 5120),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
        ]
        file_size = int(15.66 * GIB)
        with tempfile.TemporaryDirectory(prefix="cohercer_vkhost_") as td:
            path = Path(td) / "synthetic-27b.gguf"
            path.write_bytes(_build_gguf_v3_bytes(metadata, n_tensors=1))
            os.truncate(path, file_size)
            parsed = self.coh.parse_gguf_metadata(path)
            budget_args = dict(
                ngl=36,
                kv_types=("q8_0",),
                tiers=(16384,),
                file_size_bytes=file_size,
                gtt_total_bytes=16 * GIB,
                mem_total_bytes=32 * GIB,
                mem_available_bytes=20 * GIB,
            )
            ram = self.coh.compute_ctx_budget(parsed, **budget_args)
            pinned = self.coh.compute_ctx_budget(
                parsed, vulkan_host=True, **budget_args
            )

            ram_row = ram["evaluations"]["q8_0"]["tiers"][0]
            pinned_row = pinned["evaluations"]["q8_0"]["tiers"][0]
            cpu_weights = file_size - ram["offload"]["gpu_weights_bytes"]
            self.assertFalse(ram["offload"]["vulkan_host"])
            self.assertTrue(pinned["offload"]["vulkan_host"])
            self.assertEqual(pinned["offload"]["cpu_weights_bytes"], cpu_weights)
            self.assertEqual(pinned_row["gtt_weights_bytes"] - ram_row["gtt_weights_bytes"], cpu_weights)
            self.assertEqual(pinned_row["gpu_gtt_bytes"] - ram_row["gpu_gtt_bytes"], cpu_weights)
            # Total physical memory is unchanged; only the GTT share moves.
            self.assertEqual(pinned_row["uma_total_bytes"], ram_row["uma_total_bytes"])

            gtt_ram, anon_ram = self.coh._dense_guard_needs(
                path, ngl=36, ctx=16384, kv_type="q8_0", mem_avail=20 * GIB
            )
            gtt_pin, anon_pin = self.coh._dense_guard_needs(
                path, ngl=36, ctx=16384, kv_type="q8_0", mem_avail=20 * GIB,
                vulkan_host=True,
            )
            self.assertEqual(gtt_pin - gtt_ram, cpu_weights)
            self.assertGreater(anon_ram, anon_pin)

            # Live preflight: Vulkan_Host overflows the 11.38 GiB GTT pool at
            # ngl 36, while the --no-host (anonymous RAM) placement fits.
            with self.assertRaises(self.coh.CohercerError) as ctx_gtt:
                self.coh.check_serve_memory_preflight(
                    path, ngl=36, ctx=16384, kv_type="q8_0",
                    mem_available_bytes=20 * GIB,
                    gtt_total_bytes=int(11.38 * GIB),
                    vulkan_host=True,
                )
            self.assertIn("GTT", str(ctx_gtt.exception))
            self.assertIn("--no-host", str(ctx_gtt.exception))
            ok = self.coh.check_serve_memory_preflight(
                path, ngl=36, ctx=16384, kv_type="q8_0",
                mem_available_bytes=20 * GIB,
                gtt_total_bytes=int(11.38 * GIB),
            )
            self.assertTrue(ok["ok"])
            self.assertFalse(ok["vulkan_host"])

    def test_ctx_budget_cli_json_subcommand(self) -> None:
        metadata: list[tuple[str, object]] = [
            ("general.architecture", "llama"),
            ("general.name", "CLI-Dense"),
            ("llama.context_length", 32768),
            ("llama.block_count", 32),
            ("llama.attention.head_count", 32),
            ("llama.attention.head_count_kv", 8),
            ("llama.attention.key_length", 128),
            ("llama.attention.value_length", 128),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_ctx_cli_") as td:
            gguf_path = Path(td) / "cli-dense.gguf"
            gguf_path.write_bytes(_build_gguf_v3_bytes(metadata))
            proc = _run_cli_subprocess(["ctx-budget", "--model", str(gguf_path), "--ngl", "32", "--json"])
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["schema"], "cohercer/ctx-budget/v1")
            self.assertEqual(payload["model"]["n_full_attn_layers"], 32)
            self.assertEqual(payload["model"]["fixed_state_total_bytes"], 0)

    def test_parse_gguf_rejects_bad_magic(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_bad_gguf_") as td:
            bad = Path(td) / "bad.gguf"
            bad.write_bytes(b"BAD!" + b"\x00" * 24)
            with self.assertRaises(self.coh.GgufMetadataError):
                self.coh.parse_gguf_metadata(bad)


class CohercerServeDryRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def test_build_serve_command_flags_and_env(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_srv_unit_") as td:
            state_dir = Path(td) / "state"
            plan = self.coh.build_serve_command(
                llama_server="/opt/llama/llama-server",
                model_path="/models/test-27b.gguf",
                backend_so="/repo/ggml-xdna/build/libggml-xdna.so",
                state_dir=state_dir,
                ngl=36,
                ctx=16384,
                kv_type="q8_0",
                profile="qwen38-27b",
            )
            argv = plan["argv"]
            env = plan["env"]

            self.assertTrue(_has_pair(argv, "-dev", "Vulkan0"))
            self.assertTrue(_has_pair(argv, "-fa", "on"))
            self.assertTrue(_has_pair(argv, "-ctk", "q8_0"))
            self.assertTrue(_has_pair(argv, "-ctv", "q8_0"))
            self.assertTrue(_has_pair(argv, "-ub", "512"))
            self.assertTrue(_has_pair(argv, "-np", "1"))
            self.assertTrue(_has_pair(argv, "--reasoning-format", "deepseek"))
            self.assertNotIn("--mlock", argv)

            self.assertEqual(env["GGML_BACKEND_PATH"], "/repo/ggml-xdna/build/libggml-xdna.so")
            self.assertEqual(env["GGML_XDNA_MODE"], "accel")
            self.assertEqual(env["GGML_XDNA_PROFILE"], "qwen38-27b")
            self.assertEqual(env["GGML_XDNA_FAST_MATH"], "1")
            self.assertEqual(env["GGML_XDNA_STATS"], "1")
            self.assertEqual(env["GGML_XDNA_STATS_OUT"], str(state_dir / "stats.json"))
            self.assertFalse(state_dir.exists())

            with self.assertRaises(self.coh.CohercerError):
                self.coh.build_serve_command(
                    llama_server="llama-server",
                    model_path="/models/m.gguf",
                    backend_so="/repo/libggml-xdna.so",
                    state_dir=state_dir,
                    ngl=16,
                    ctx=8192,
                    extra_args=["--mlock"],
                )

    def _plan_27b(self, **kw):
        with tempfile.TemporaryDirectory(prefix="cohercer_srv_xenv_") as td:
            args = dict(
                llama_server="/opt/llama/llama-server",
                model_path="/models/test-27b.gguf",
                backend_so="/repo/ggml-xdna/build/libggml-xdna.so",
                state_dir=Path(td) / "state",
                ngl=36,
                ctx=4096,
                profile="qwen38-27b",
            )
            args.update(kw)
            return self.coh.build_serve_command(**args)

    def test_27b_preset_pins_q6k_max_m_gate(self) -> None:
        preset_env = self.coh.PRESETS["27b"]["xdna_env"]
        self.assertEqual(preset_env, {"GGML_XDNA_T1_MAX_M_Q6K": "31"})
        for key in preset_env:
            self.assertIn(key, self.coh.XDNA_ENV_KEYS)
        # Other dense presets do not pin a gate.
        self.assertNotIn("xdna_env", self.coh.PRESETS["9b-npu"])

        plan = self._plan_27b(env={}, xdna_env=preset_env)
        self.assertEqual(plan["env"]["GGML_XDNA_T1_MAX_M_Q6K"], "31")
        # q4k stays on the NPU: no q4k or global limit is emitted.
        self.assertNotIn("GGML_XDNA_T1_MAX_M_Q4K", plan["env"])
        self.assertNotIn("GGML_XDNA_T1_MAX_M", plan["env"])

    def test_preset_xdna_env_user_value_wins_and_off_drops_it(self) -> None:
        preset_env = self.coh.PRESETS["27b"]["xdna_env"]
        # A value the user already exports is left alone (child env inherits it).
        plan = self._plan_27b(env={"GGML_XDNA_T1_MAX_M_Q6K": "0"}, xdna_env=preset_env)
        self.assertNotIn("GGML_XDNA_T1_MAX_M_Q6K", plan["env"])
        # No NPU backend -> no GGML_XDNA_* env at all.
        plan = self._plan_27b(env={}, xdna_env=preset_env, xdna=False)
        self.assertEqual(plan["env"], {})
        # Unknown keys are rejected rather than silently exported.
        with self.assertRaises(self.coh.CohercerError):
            self._plan_27b(env={}, xdna_env={"GGML_XDNA_NOT_A_KNOB": "1"})

    def test_serve_dry_run_27b_plan_includes_max_m_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_srv_cli_") as td:
            root = Path(td)
            model_file = root / "Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf"
            model_file.write_bytes(b"GGUF")
            cmd = ["serve", "--model", str(model_file), "--ngl", "36", "--ctx", "4096", "--dry-run", "--json"]
            clean = {"COHERCER_STATE_DIR": str(root / "state")}
            proc = _run_cli_subprocess(cmd, env_overrides=clean)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["env"].get("GGML_XDNA_T1_MAX_M_Q6K"), "31")

            # A user-exported value is never overridden by the preset.
            proc = _run_cli_subprocess(cmd, env_overrides={**clean, "GGML_XDNA_T1_MAX_M_Q6K": "128"})
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("GGML_XDNA_T1_MAX_M_Q6K", json.loads(proc.stdout)["env"])

    def test_serve_dry_run_subprocess_does_not_create_state_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_srv_cli_") as td:
            root = Path(td)
            model_file = root / "Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf"
            model_file.write_bytes(b"GGUF")
            state_dir = root / "state_never_created"

            proc = _run_cli_subprocess(
                [
                    "serve",
                    "--model", str(model_file),
                    "--ngl", "36",
                    "--ctx", "16384",
                    "--kv-type", "q8_0",
                    "--dry-run",
                    "--json",
                ],
                env_overrides={"COHERCER_STATE_DIR": str(state_dir)},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["schema"], "cohercer/serve-plan/v1")
            self.assertTrue(payload["dry_run"])

            argv = payload["argv"]
            env = payload["env"]
            self.assertTrue(_has_pair(argv, "-dev", "Vulkan0"))
            self.assertTrue(_has_pair(argv, "-fa", "on"))
            self.assertTrue(_has_pair(argv, "-ctk", "q8_0"))
            self.assertTrue(_has_pair(argv, "-ctv", "q8_0"))
            self.assertTrue(_has_pair(argv, "-ub", "512"))
            self.assertTrue(_has_pair(argv, "-np", "1"))
            self.assertTrue(_has_pair(argv, "--reasoning-format", "deepseek"))
            self.assertNotIn("--mlock", argv)

            for key in (
                "GGML_BACKEND_PATH",
                "GGML_XDNA_MODE",
                "GGML_XDNA_PROFILE",
                "GGML_XDNA_FAST_MATH",
                "GGML_XDNA_STATS",
                "GGML_XDNA_STATS_OUT",
            ):
                self.assertIn(key, env)
            self.assertEqual(env["GGML_XDNA_MODE"], "accel")
            self.assertEqual(env["GGML_XDNA_FAST_MATH"], "1")
            self.assertEqual(env["GGML_XDNA_STATS"], "1")
            self.assertEqual(env["GGML_XDNA_STATS_OUT"], str(state_dir / "stats.json"))

            self.assertFalse(state_dir.exists())
            self.assertFalse((state_dir / "server.pid").exists())
            self.assertFalse((state_dir / "server.json").exists())

    def test_serve_force_flag_and_auto_preset_dry_run(self) -> None:
        parser = self.coh.build_parser()
        self.assertFalse(parser.parse_args(["serve"]).force)
        self.assertTrue(parser.parse_args(["serve", "--force"]).force)

        with tempfile.TemporaryDirectory(prefix="cohercer_auto_") as td:
            root = Path(td)
            models_dir = root / "models"
            models_dir.mkdir()
            (models_dir / "Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf").write_bytes(b"GGUF")
            (models_dir / "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf").write_bytes(b"GGUF")
            state_dir = root / "state_auto_never_created"

            proc = _run_cli_subprocess(
                ["serve", "--preset", "auto", "--dry-run", "--json"],
                env_overrides={
                    "COHERCER_MODELS_DIR": str(models_dir),
                    "COHERCER_STATE_DIR": str(state_dir),
                },
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["schema"], "cohercer/serve-plan/v1")
            self.assertTrue(payload["dry_run"])
            self.assertIn(payload["preset"], ("9b", "27b"))
            self.assertFalse(state_dir.exists())

    def test_select_auto_preset_thresholds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_preset_sel_") as td:
            mdir = Path(td)
            (mdir / "Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf").write_bytes(b"GGUF")
            (mdir / "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf").write_bytes(b"GGUF")

            self.assertEqual(self.coh.select_auto_preset(20 * GIB, [mdir]), "27b")
            self.assertEqual(self.coh.select_auto_preset(int(14.5 * GIB), [mdir]), "9b")
            with self.assertRaises(self.coh.CohercerError):
                self.coh.select_auto_preset(4 * GIB, [mdir])

    def test_check_serve_memory_preflight_oom_and_gtt_guards(self) -> None:
        meta_27b: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-27B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 64),
            ("qwen35.embedding_length", 5120),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.inner_size", 6144),
            ("qwen35.ssm.conv_kernel", 4),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.time_step_rank", 48),
        ]
        meta_9b: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-9B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 32),
            ("qwen35.embedding_length", 4096),
            ("qwen35.attention.head_count", 16),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.inner_size", 4096),
            ("qwen35.ssm.conv_kernel", 4),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.time_step_rank", 32),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_preflight_") as td:
            root = Path(td)
            path_27b = root / "synthetic-27b.gguf"
            path_27b.write_bytes(_build_gguf_v3_bytes(meta_27b, n_tensors=1))
            os.truncate(path_27b, int(15.66 * GIB))

            path_9b = root / "synthetic-9b.gguf"
            path_9b.write_bytes(_build_gguf_v3_bytes(meta_9b, n_tensors=1))
            os.truncate(path_9b, int(5.24 * GIB))

            # 27B @ 14.5 GiB MemAvailable -> blocked by live MemAvailable guard
            with self.assertRaises(self.coh.CohercerError) as ctx_oom:
                self.coh.check_serve_memory_preflight(
                    path_27b,
                    ngl=36,
                    ctx=16384,
                    kv_type="q8_0",
                    mem_available_bytes=int(14.5 * GIB),
                    gtt_total_bytes=int(11.38 * GIB),
                )
            self.assertIn("MemAvailable", str(ctx_oom.exception))
            self.assertIn("--force", str(ctx_oom.exception))

            # 9B @ 32K ctx and 14.5 GiB MemAvailable -> passes cleanly
            res_9b = self.coh.check_serve_memory_preflight(
                path_9b,
                ngl=16,
                ctx=32768,
                kv_type="q8_0",
                mem_available_bytes=int(14.5 * GIB),
                gtt_total_bytes=int(11.38 * GIB),
            )
            self.assertTrue(res_9b["ok"])
            self.assertEqual(res_9b["mem_available_bytes"], int(14.5 * GIB))

            # GTT overflow check when gpu_gtt_bytes > gtt_total - 512 MiB
            with self.assertRaises(self.coh.CohercerError) as ctx_gtt:
                self.coh.check_serve_memory_preflight(
                    path_27b,
                    ngl=64,
                    ctx=16384,
                    kv_type="q8_0",
                    mem_available_bytes=24 * GIB,
                    gtt_total_bytes=int(11.38 * GIB),
                )
            self.assertIn("GTT", str(ctx_gtt.exception))
            self.assertIn("--force", str(ctx_gtt.exception))

    def test_cmd_serve_oom_preflight_blocks_before_state_dir(self) -> None:
        meta_27b: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-27B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 64),
            ("qwen35.embedding_length", 5120),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_srv_oom_") as td:
            root = Path(td)
            path_27b = root / "Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf"
            path_27b.write_bytes(_build_gguf_v3_bytes(meta_27b))
            os.truncate(path_27b, int(15.66 * GIB))
            state_dir = root / "state_blocked"

            err_buf = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": str(state_dir)}),
                mock.patch.object(
                    self.coh,
                    "read_proc_meminfo",
                    return_value={"MemTotal": 24 * GIB, "MemAvailable": int(14.5 * GIB)},
                ),
                mock.patch.object(
                    self.coh,
                    "read_gpu_memory_info",
                    return_value={"gtt_total_bytes": int(11.38 * GIB)},
                ),
                contextlib.redirect_stderr(err_buf),
            ):
                rc = self.coh.main(["serve", "--model", str(path_27b), "--ngl", "36", "--ctx", "16384"])
            self.assertEqual(rc, 1)
            self.assertIn("Preflight OOM check failed", err_buf.getvalue())
            self.assertFalse(state_dir.exists())

    def test_ctx_budget_reports_live_mem_available(self) -> None:
        meta_27b: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-27B"),
            ("qwen35.context_length", 65536),
            ("qwen35.block_count", 64),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_ctx_avail_") as td:
            gguf_path = Path(td) / "synthetic-27b.gguf"
            gguf_path.write_bytes(_build_gguf_v3_bytes(meta_27b))
            os.truncate(gguf_path, int(15.66 * GIB))

            buf = io.StringIO()
            with (
                mock.patch.object(
                    self.coh,
                    "read_proc_meminfo",
                    return_value={"MemTotal": 24 * GIB, "MemAvailable": int(14.5 * GIB)},
                ),
                mock.patch.object(
                    self.coh,
                    "read_gpu_memory_info",
                    return_value={"gtt_total_bytes": int(11.38 * GIB)},
                ),
                contextlib.redirect_stdout(buf),
            ):
                rc = self.coh.main(["ctx-budget", "--model", str(gguf_path), "--ngl", "36"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("avail=14.50 GiB", out)
            self.assertIn("Live desktop RAM leaves 14.50 GiB free", out)


class CohercerServeInhibitTests(unittest.TestCase):
    """systemd-inhibit wrapping of the serve command (2026-12-12 27b freeze)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def _plan(
        self,
        *,
        serve_args: list[str] | None = None,
        inhibit_available: bool = True,
        systemd_available: bool = True,
    ) -> tuple[dict, str]:
        preset = self.coh.PRESETS["27b"]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(
                self.coh, "resolve_model_and_preset",
                return_value=(Path("/models/fake.gguf"), preset),
            ),
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(Path("llama-server"), Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "read_mem_available_bytes", return_value=20 * GIB),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=systemd_available),
            mock.patch.object(self.coh, "probe_systemd_inhibit", return_value=inhibit_available),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = self.coh.main(
                ["serve", "--preset", "27b", "--dry-run", "--json", *(serve_args or [])]
            )
        self.assertEqual(rc, 0, err.getvalue())
        return json.loads(out.getvalue()), err.getvalue()

    def test_available_wraps_outside_systemd_run(self) -> None:
        plan, _ = self._plan()
        argv = plan["argv"]
        self.assertTrue(plan["inhibit"])
        self.assertEqual(argv[0], "systemd-inhibit")
        self.assertIn("--what=sleep:idle:handle-lid-switch", argv)
        self.assertIn("--mode=block", argv)
        self.assertIn("--who=cohercer", argv)
        self.assertIn("--why=llama-server 27b", argv)
        run_at = argv.index("systemd-run")
        self.assertEqual(argv[run_at - 1], "--why=llama-server 27b")
        self.assertEqual(
            argv[run_at:run_at + 4], ["systemd-run", "--user", "--scope", "--quiet"]
        )
        self.assertTrue(plan["guard"]["systemd_used"])

    def test_no_inhibit_opt_out(self) -> None:
        plan, _ = self._plan(serve_args=["--no-inhibit"])
        self.assertFalse(plan["inhibit"])
        self.assertNotIn("systemd-inhibit", plan["argv"])
        self.assertEqual(plan["argv"][:4], ["systemd-run", "--user", "--scope", "--quiet"])

    def test_unavailable_adds_no_wrapper_and_notice(self) -> None:
        plan, _ = self._plan(inhibit_available=False)
        self.assertFalse(plan["inhibit"])
        self.assertNotIn("systemd-inhibit", plan["argv"])
        self.assertEqual(plan["argv"][:4], ["systemd-run", "--user", "--scope", "--quiet"])
        self.assertTrue(
            any("systemd-inhibit is unavailable" in n for n in plan.get("notices", [])),
            plan.get("notices"),
        )

    def test_systemd_run_fallback_is_still_inhibited(self) -> None:
        plan, _ = self._plan(systemd_available=False)
        argv = plan["argv"]
        self.assertTrue(plan["inhibit"])
        self.assertFalse(plan["guard"]["systemd_used"])
        self.assertEqual(argv[0], "systemd-inhibit")
        self.assertNotIn("systemd-run", argv)
        sh_at = argv.index("sh")
        self.assertEqual(argv[sh_at:sh_at + 2], ["sh", "-c"])

    def test_resolve_inhibited_pid_reads_the_inhibit_child(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_inhibit_proc_") as td:
            root = Path(td)
            task = root / "1111" / "task" / "1111"
            task.mkdir(parents=True)
            (task / "children").write_text("4242\n", encoding="utf-8")
            self.assertEqual(self.coh._launched_child_pid(1111, root), 4242)
            self.assertEqual(self.coh.resolve_inhibited_pid(1111, proc_root=root), 4242)
            # No child and a dead parent (poll returns) fall back to the Popen PID.
            self.assertIsNone(self.coh._launched_child_pid(9999, root))
            self.assertEqual(
                self.coh.resolve_inhibited_pid(
                    9999, proc_root=root, timeout=0.0, poll=lambda: 1
                ),
                9999,
            )

    def test_daemon_records_the_inhibit_child_pid(self) -> None:
        preset = self.coh.PRESETS["9b"]
        with tempfile.TemporaryDirectory(prefix="cohercer_inhibit_pid_") as td:
            state_dir = Path(td) / "state"
            popen_argv: list[str] = []

            class _Proc:
                pid = 1111

                def poll(self):
                    return None

                def terminate(self):
                    pass

                def kill(self):
                    pass

                def wait(self, timeout=None):
                    return 0

            def _fake_popen(argv, **kwargs):
                popen_argv.extend(argv)
                return _Proc()

            out, err = io.StringIO(), io.StringIO()
            with (
                mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": str(state_dir)}),
                mock.patch.object(
                    self.coh, "resolve_model_and_preset",
                    return_value=(Path("/models/fake.gguf"), preset),
                ),
                mock.patch.object(
                    self.coh, "select_serve_toolchain",
                    return_value=(Path("llama-server"), Path("/repo/libggml-xdna.so")),
                ),
                mock.patch.object(self.coh, "read_mem_available_bytes", return_value=20 * GIB),
                mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
                mock.patch.object(self.coh, "probe_systemd_inhibit", return_value=True),
                mock.patch.object(
                    self.coh, "check_serve_memory_preflight", return_value={"ok": True}
                ),
                mock.patch.object(self.coh, "resolve_inhibited_pid", return_value=2222),
                mock.patch.object(self.coh.subprocess, "Popen", side_effect=_fake_popen),
                mock.patch.object(self.coh, "_http_get_json", return_value=(200, {"status": "ok"})),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                rc = self.coh.main(["serve", "--preset", "9b", "--daemon"])
            self.assertEqual(rc, 0, err.getvalue())
            self.assertEqual(popen_argv[0], "systemd-inhibit")
            self.assertEqual((state_dir / "server.pid").read_text().strip(), "2222")
            meta = json.loads((state_dir / "server.json").read_text())
            self.assertEqual(meta["pid"], 2222)


class CohercerInstallDoctorStatusChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def test_install_dry_run_emits_cmake_and_ctest_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_inst_") as td:
            fake_build = Path(td) / "build_out"
            proc = _run_cli_subprocess(
                ["install", "--dry-run", "--build-dir", str(fake_build)]
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("cmake", proc.stdout)
            self.assertIn("ctest", proc.stdout)
            self.assertIn(str(fake_build), proc.stdout)
            self.assertFalse(fake_build.exists())

    def test_doctor_json_schema_and_keys(self) -> None:
        proc = _run_cli_subprocess(["doctor", "--json"])
        self.assertIn(proc.returncode, (0, 1), msg=proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["schema"], "cohercer/doctor/v1")
        for key in (
            "ok",
            "kernel",
            "npu",
            "gpu_vulkan",
            "host_ram",
            "disk",
            "binaries",
            "backend",
            "cache_dir",
            "profiles",
            "models_dirs",
            "models",
        ):
            self.assertIn(key, report)
        self.assertIn("llama-server", report["binaries"])
        self.assertIn("accel_device", report["npu"])

    def test_build_chat_payload_no_think_and_turn_ordering(self) -> None:
        msgs = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ]
        payload = self.coh.build_chat_payload(
            model="qwen3.8-27b",
            messages=msgs,
            max_tokens=256,
            temperature=0.2,
            no_think=True,
        )
        self.assertEqual(payload["model"], "qwen3.8-27b")
        self.assertEqual(payload["messages"], msgs)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertFalse(payload["stream"])

        payload_think = self.coh.build_chat_payload(
            model="qwen3.8-27b",
            messages=msgs,
            no_think=False,
        )
        inkling = self.coh.build_chat_payload("inkling-2-mini", msgs, no_think=True)
        self.assertEqual(inkling["chat_template_kwargs"]["reasoning_effort"], 0)
        self.assertNotIn("reasoning_effort", inkling)
        self.assertNotIn("chat_template_kwargs", payload_think)

    def test_cmd_chat_single_shot_preserves_messages_and_no_think(self) -> None:
        captured: dict[str, object] = {}

        def _fake_post(_base_url: str, payload: dict[str, object], timeout: float = 300.0):
            captured["payload"] = payload
            return {
                "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }

        buf = io.StringIO()
        err_buf = io.StringIO()
        with (
            mock.patch.object(self.coh, "_post_chat", side_effect=_fake_post),
            contextlib.redirect_stdout(buf),
            contextlib.redirect_stderr(err_buf),
        ):
            rc = self.coh.main([
                "chat",
                "--model", "qwen3.5-9b",
                "--system", "Sys prompt",
                "--message", "User prompt",
                "--no-think",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "OK")
        sent = captured["payload"]
        self.assertEqual(
            sent["messages"],
            [
                {"role": "system", "content": "Sys prompt"},
                {"role": "user", "content": "User prompt"},
            ],
        )
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})

    def test_status_json_against_empty_state_dir(self) -> None:
        unused_port = _get_unused_port()
        with tempfile.TemporaryDirectory(prefix="cohercer_status_") as td:
            proc = _run_cli_subprocess(
                ["status", "--port", str(unused_port), "--json"],
                env_overrides={"COHERCER_STATE_DIR": td},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            status = json.loads(proc.stdout)
            self.assertEqual(status["schema"], "cohercer/status/v1")
            self.assertFalse(status["running"])
            self.assertIsNone(status["pid"])
            self.assertIsNone(status["server_meta"])
            self.assertIsNone(status["stats"])
            self.assertEqual(status["url"], f"http://127.0.0.1:{unused_port}")


class CohercerHarnessOpenCodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def test_build_opencode_provider_config_and_merge_write(self) -> None:
        cfg = self.coh.build_opencode_provider_config(
            host="127.0.0.1",
            port=8080,
            ctx_27b=32768,
            ctx_9b=65536,
            output_limit=8192,
        )
        self.assertIn("inkling-2-mini", cfg["models"])
        self.assertEqual(cfg["npm"], "@ai-sdk/openai-compatible")
        self.assertEqual(cfg["options"]["baseURL"], "http://127.0.0.1:8080/v1")
        self.assertEqual(cfg["options"]["timeout"], False)
        self.assertEqual(cfg["options"]["headerTimeout"], False)
        self.assertEqual(cfg["models"]["qwen3.8-27b"]["limit"], {"context": 32768, "output": 8192})
        self.assertEqual(cfg["models"]["qwen3.5-9b"]["limit"], {"context": 65536, "output": 8192})
        self.assertEqual(cfg["models"]["qwen3.8-27b"]["interleaved"], {"field": "reasoning_content"})

        with tempfile.TemporaryDirectory(prefix="cohercer_oc_") as td:
            oc_file = Path(td) / "opencode.jsonc"
            oc_file.write_text(
                '{\n'
                '  // existing user comment\n'
                '  "$schema": "https://opencode.ai/config.json",\n'
                '  "provider": {\n'
                '    "other": {"name": "Keep Me",},\n'
                '  },\n'
                '}\n',
                encoding="utf-8",
            )
            written = self.coh.write_opencode_config(
                oc_file,
                cfg,
                set_default_model="qwen3.8-27b",
            )
            self.assertEqual(written, oc_file)
            merged = json.loads(oc_file.read_text(encoding="utf-8"))
            self.assertIn("other", merged["provider"])
            self.assertEqual(merged["provider"]["cohercer"]["options"]["baseURL"], "http://127.0.0.1:8080/v1")
            self.assertEqual(merged["model"], "cohercer/qwen3.8-27b")

    def test_harness_opencode_cli_dry_stdout(self) -> None:
        proc = _run_cli_subprocess(["harness", "opencode", "--ctx", "32768"])
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn('"cohercer"', proc.stdout)
        self.assertIn('"qwen3.8-27b"', proc.stdout)
        self.assertIn('"@ai-sdk/openai-compatible"', proc.stdout)
        self.assertIn("http://127.0.0.1:8080/v1", proc.stdout)
        self.assertIn("opencode -m cohercer/qwen3.8-27b", proc.stdout)


class CohercerServeModeRoutingTests(unittest.TestCase):
    """`serve` runs the memory check that belongs to the selected model mode."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def setUp(self) -> None:
        for key in (
            "LLAMA_ARG_N_CPU_MOE",
            "LLAMA_ARG_CPU_MOE",
            "LLAMA_ARG_LOAD_MODE",
            "LLAMA_ARG_LAZY_MODE",
            "LLAMA_ARG_MLOCK",
            "LLAMA_ARG_MMAP",
            "LLAMA_ARG_DIO",
            "LLAMA_CPP_DIR",
            "GGML_BACKEND_PATH",
            "GGML_XDNA_CLAIM_MUL_MAT_ID",
            "GGML_XDNA_ALLOW_T2",
        ):
            os.environ.pop(key, None)

    def _serve(
        self,
        preset_key: str,
        args: list[str],
        patches: list,
        *,
        mem_available_bytes: int = int(17.5 * GIB),
        systemd_available: bool = True,
    ) -> tuple[int, str, str]:
        preset = self.coh.PRESETS[preset_key]
        model_path = Path("/models/fake.gguf")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            stack.enter_context(mock.patch.object(
                self.coh, "resolve_model_and_preset", return_value=(model_path, preset)
            ))
            stack.enter_context(mock.patch.object(
                self.coh, "select_serve_toolchain", return_value=(Path("llama-server"), COHERCER_SCRIPT)
            ))
            stack.enter_context(mock.patch.object(
                self.coh, "read_mem_available_bytes", return_value=mem_available_bytes
            ))
            stack.enter_context(mock.patch.object(
                self.coh, "probe_systemd_run", return_value=systemd_available
            ))
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = self.coh.main(["serve", "--preset", preset_key, *args])
        return rc, out.getvalue(), err.getvalue()

    def test_qwen_mode_runs_dense_check_not_moe_preflight(self) -> None:
        for preset_key in ("27b", "9b"):
            with self.subTest(preset=preset_key):
                patches = [
                    mock.patch.object(
                        self.coh, "check_serve_memory_preflight",
                        side_effect=self.coh.CohercerError("dense-check-called"),
                    ),
                    mock.patch.object(
                        self.coh, "_resolve_serve_cpu_moe",
                        side_effect=AssertionError("MoE preflight must not run for a Qwen mode"),
                    ),
                ]
                rc, _, err = self._serve(preset_key, [], patches)
                self.assertEqual(rc, 1)
                self.assertIn("dense-check-called", err)

    def test_inkling_mode_runs_moe_preflight_not_dense_check(self) -> None:
        report = {"applicable": True, "fits": True, "selected_n": 3, "best_effort_n": 3}
        captured: dict[str, object] = {}
        resolve = mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=(3, report))
        dense = mock.patch.object(
            self.coh, "check_serve_memory_preflight",
            side_effect=AssertionError("dense check must not run for the inkling MoE mode"),
        )

        def _capture_build(**kwargs):
            captured.update(kwargs)
            raise self.coh.CohercerError("build-called")

        rc, _, err = self._serve(
            "inkling", [],
            [resolve, dense, mock.patch.object(self.coh, "build_serve_command", side_effect=_capture_build)],
        )
        self.assertEqual(rc, 1)
        self.assertIn("build-called", err)
        self.assertEqual(captured["n_cpu_moe"], 3)

    def test_inkling_dry_run_embeds_moe_preflight(self) -> None:
        report = {"applicable": True, "fits": True, "selected_n": 3, "best_effort_n": 3}
        resolve = mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=(3, report))
        rc, out, err = self._serve("inkling", ["--dry-run", "--json"], [resolve])
        self.assertEqual(rc, 0, err)
        plan = json.loads(out)
        self.assertTrue(_has_pair(plan["argv"], "--n-cpu-moe", "3"))
        self.assertEqual(plan["moe_preflight"]["selected_n"], 3)

    def test_presets_declare_explicit_moe_mode(self) -> None:
        self.assertFalse(self.coh.PRESETS["27b"]["moe"])
        self.assertFalse(self.coh.PRESETS["9b"]["moe"])
        self.assertFalse(self.coh.PRESETS["9b-npu"]["moe"])
        self.assertTrue(self.coh.PRESETS["inkling"]["moe"])
        self.assertTrue(self.coh.PRESETS["qwen4-35b"]["moe"])
        self.assertFalse(self.coh.PRESETS["qwen4-35b"]["xdna"])
        self.assertTrue(self.coh.PRESETS["qwen4-35b"]["requires_mmap"])
        self.assertTrue(self.coh.PRESETS["inkling"]["requires_mmap"])


class V3PresetAndRoutingTests(unittest.TestCase):
    """V3-P1 (9b fast path / 9b-npu hybrid) and Qwen4 tree routing."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def setUp(self) -> None:
        for key in (
            "LLAMA_ARG_N_CPU_MOE",
            "LLAMA_ARG_CPU_MOE",
            "LLAMA_ARG_LOAD_MODE",
            "LLAMA_ARG_LAZY_MODE",
            "LLAMA_ARG_MLOCK",
            "LLAMA_ARG_MMAP",
            "LLAMA_ARG_DIO",
            "LLAMA_CPP_DIR",
            "GGML_BACKEND_PATH",
            "GGML_XDNA_MODE",
            "GGML_XDNA_CLAIM_MUL_MAT_ID",
            "COHERCER_MODELS_DIR",
        ):
            os.environ.pop(key, None)

    def test_9b_is_the_plain_vulkan_fast_path_and_9b_npu_keeps_the_hybrid(self) -> None:
        fast = self.coh.PRESETS["9b"]
        hybrid = self.coh.PRESETS["9b-npu"]
        self.assertEqual((fast["ngl"], fast["xdna"]), (99, False))
        self.assertEqual((hybrid["ngl"], hybrid["xdna"]), (16, True))
        for key in ("ctx", "kv_type", "profile", "alias", "moe", "preferred_filename", "globs"):
            self.assertEqual(fast[key], hybrid[key], key)

    def test_9b_gguf_resolves_to_the_fast_path_preset_by_default(self) -> None:
        preset = self.coh._match_preset_from_filename(
            Path("/models/Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf")
        )
        self.assertIs(preset, self.coh.PRESETS["9b"])
        with tempfile.TemporaryDirectory(prefix="cohercer_9b_resolve_") as td:
            mdir = Path(td)
            gguf = mdir / "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"
            gguf.write_bytes(b"GGUF")
            path, resolved = self.coh.resolve_model_and_preset(
                model_arg=str(gguf), models_dirs=[mdir]
            )
            self.assertEqual(path, gguf)
            self.assertIs(resolved, self.coh.PRESETS["9b"])
            # --preset auto also lands on the fast path, not the hybrid demo.
            self.assertEqual(self.coh.select_auto_preset(14 * GIB, [mdir]), "9b")

    def _dry_run(
        self, preset_key: str, model_path: Path | None = None, serve_args: list[str] | None = None
    ) -> dict:
        preset = self.coh.PRESETS[preset_key]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(
                self.coh, "resolve_model_and_preset",
                return_value=(model_path or Path("/models/fake.gguf"), preset),
            ),
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(Path("llama-server"), Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "read_mem_available_bytes", return_value=20 * GIB),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = self.coh.main(
                ["serve", "--preset", preset_key, "--dry-run", "--json", *(serve_args or [])]
            )
        self.assertEqual(rc, 0, err.getvalue())
        return json.loads(out.getvalue())

    def test_9b_dry_run_is_plain_vulkan_and_9b_npu_loads_xdna(self) -> None:
        fast = self._dry_run("9b")
        self.assertTrue(_has_pair(fast["argv"], "-ngl", "99"))
        self.assertEqual(fast["env"], {})
        for key in self.coh.XDNA_ENV_KEYS:
            self.assertNotIn(key, fast["env"])
        self.assertNotIn("xdna", fast)

        hybrid = self._dry_run("9b-npu")
        self.assertTrue(_has_pair(hybrid["argv"], "-ngl", "16"))
        self.assertEqual(hybrid["env"]["GGML_XDNA_MODE"], "accel")
        self.assertEqual(hybrid["env"]["GGML_XDNA_PROFILE"], "qwen35-9b")
        self.assertIn("GGML_BACKEND_PATH", hybrid["env"])

    def test_27b_no_xdna_drops_backend_env_and_keeps_ngl(self) -> None:
        # Test queue #13: 27b NPU hybrid vs Vulkan+CPU at the same -ngl. With
        # --no-xdna no GGML_XDNA_* env is set, so llama-server runs stock and
        # layers not offloaded to Vulkan stay on CPU.
        hybrid = self._dry_run("27b")
        plain = self._dry_run("27b", serve_args=["--no-xdna"])

        self.assertTrue(_has_pair(hybrid["argv"], "-ngl", "36"))
        self.assertEqual(
            set(hybrid["env"]),
            {
                "GGML_BACKEND_PATH", "GGML_XDNA_MODE", "GGML_XDNA_PROFILE",
                "GGML_XDNA_FAST_MATH", "GGML_XDNA_STATS", "GGML_XDNA_STATS_OUT",
                "GGML_XDNA_LOG_LEVEL", "GGML_XDNA_T1_MAX_M_Q6K",
            },
        )
        self.assertEqual(hybrid["env"]["GGML_XDNA_MODE"], "accel")
        self.assertEqual(hybrid["env"]["GGML_XDNA_T1_MAX_M_Q6K"], "31")
        self.assertEqual(hybrid["env"]["GGML_XDNA_PROFILE"], "qwen38-27b")
        self.assertNotIn("xdna", hybrid)

        self.assertEqual(plain["env"], {})
        for key in self.coh.XDNA_ENV_KEYS:
            self.assertNotIn(key, plain["env"])
        # Same ngl and device, no XDNA device selection; env differs and the
        # no-xdna run appends --no-host so CPU layers stay out of Vulkan_Host.
        self.assertTrue(_has_pair(plain["argv"], "-ngl", "36"))
        self.assertTrue(_has_pair(plain["argv"], "-dev", "Vulkan0"))
        self.assertNotIn("XDNA0", plain["argv"])
        self.assertEqual(plain["ngl"], hybrid["ngl"])
        self.assertEqual(plain["argv"].count("--no-host"), 1)
        self.assertEqual([a for a in plain["argv"] if a != "--no-host"], hybrid["argv"])
        self.assertTrue(plain["no_host"])
        self.assertFalse(hybrid["no_host"])
        self.assertNotIn("xdna", plain)

    def test_27b_no_xdna_honors_cli_ngl(self) -> None:
        plain = self._dry_run("27b", serve_args=["--no-xdna", "--ngl", "20"])
        self.assertTrue(_has_pair(plain["argv"], "-ngl", "20"))
        self.assertEqual(plain["argv"].count("--no-host"), 1)
        self.assertEqual(plain["env"], {})

    def test_dense_no_xdna_appends_no_host_by_default(self) -> None:
        # 27b --no-xdna and 9b (preset xdna=false) run stock Vulkan with no
        # XDNA_Host, so CPU layers must stay out of the pinned Vulkan_Host GTT.
        for preset_key, serve_args in (("27b", ["--no-xdna"]), ("9b", [])):
            with self.subTest(preset=preset_key):
                plan = self._dry_run(preset_key, serve_args=serve_args)
                self.assertEqual(plan["argv"].count("--no-host"), 1)
                self.assertTrue(plan["no_host"])
                self.assertFalse(plan["vulkan_host"])

        # ggml-xdna on: XDNA_Host takes the CPU layers, argv is unchanged.
        hybrid = self._dry_run("27b")
        self.assertNotIn("--no-host", hybrid["argv"])
        self.assertFalse(hybrid["no_host"])
        self.assertFalse(hybrid["vulkan_host"])

    def test_allow_vulkan_host_opts_out_of_the_auto_flag(self) -> None:
        plan = self._dry_run("27b", serve_args=["--no-xdna", "--allow-vulkan-host"])
        self.assertNotIn("--no-host", plan["argv"])
        self.assertFalse(plan["no_host"])
        self.assertTrue(plan["vulkan_host"])

    def test_no_host_is_not_duplicated(self) -> None:
        passthrough = self._dry_run("27b", serve_args=["--no-xdna", "--extra-arg=--no-host"])
        self.assertEqual(passthrough["argv"].count("--no-host"), 1)
        self.assertTrue(passthrough["no_host"])

        with mock.patch.dict(os.environ, {"LLAMA_ARG_NO_HOST": "1"}):
            env_plan = self._dry_run("27b", serve_args=["--no-xdna"])
        self.assertNotIn("--no-host", env_plan["argv"])
        self.assertTrue(env_plan["no_host"])

        common = dict(
            llama_server="llama-server",
            model_path="m.gguf",
            backend_so="b.so",
            state_dir="/state",
            ngl=36,
            ctx=16384,
        )
        plan = self.coh.build_serve_command(**common, no_host=True)
        self.assertEqual(plan["argv"].count("--no-host"), 1)
        plan = self.coh.build_serve_command(**common, no_host=True, extra_args=["--no-host"])
        self.assertEqual(plan["argv"].count("--no-host"), 1)
        with mock.patch.dict(os.environ, {"LLAMA_ARG_NO_HOST": "1"}):
            plan = self.coh.build_serve_command(**common, no_host=True)
        self.assertNotIn("--no-host", plan["argv"])

    def test_false_llama_arg_no_host_does_not_count_as_set(self) -> None:
        # llama.cpp only honours a void-flag env var for on/enabled/true/1, so
        # LLAMA_ARG_NO_HOST=0 leaves Vulkan_Host on and the CLI flag is still needed.
        for value in ("0", "false", "off", "disabled", "TRUE", " 1"):
            with self.subTest(value=value):
                with mock.patch.dict(os.environ, {"LLAMA_ARG_NO_HOST": value}):
                    plan = self._dry_run("27b", serve_args=["--no-xdna"])
                self.assertEqual(plan["argv"].count("--no-host"), 1)
                self.assertTrue(plan["no_host"])
                self.assertFalse(plan["vulkan_host"])
        with mock.patch.dict(os.environ, {"LLAMA_ARG_NO_HOST": "0"}):
            plan = self._dry_run("27b", serve_args=["--no-xdna", "--allow-vulkan-host"])
        self.assertNotIn("--no-host", plan["argv"])
        self.assertFalse(plan["no_host"])
        self.assertTrue(plan["vulkan_host"])

    def test_9b_npu_no_xdna_drops_backend_env_and_keeps_ngl(self) -> None:
        plain = self._dry_run("9b-npu", serve_args=["--no-xdna"])
        self.assertEqual(plain["env"], {})
        for key in self.coh.XDNA_ENV_KEYS:
            self.assertNotIn(key, plain["env"])
        self.assertTrue(_has_pair(plain["argv"], "-ngl", "16"))
        self.assertTrue(_has_pair(plain["argv"], "-dev", "Vulkan0"))

    def test_no_xdna_is_still_refused_for_the_plain_vulkan_preset(self) -> None:
        # 9b never loads ggml-xdna, so --no-xdna stays a no-op error there.
        parser = self.coh.build_parser()
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_serve_tuning(
                parser.parse_args(["serve", "--preset", "9b", "--no-xdna"]),
                self.coh.PRESETS["9b"],
            )

    def test_27b_build_without_xdna_omits_env_but_keeps_vulkan_device(self) -> None:
        # Mirrors the inkling arm: --no-xdna drops every GGML_XDNA_* env var
        # while -dev Vulkan0 and the preset -ngl are untouched.
        preset = self.coh.PRESETS["27b"]
        tuning = self.coh.resolve_serve_tuning(
            self.coh.build_parser().parse_args(["serve", "--preset", "27b", "--no-xdna"]),
            preset,
        )
        self.assertFalse(tuning["xdna"])
        plan = self.coh.build_serve_command(
            llama_server="llama-server",
            model_path="m.gguf",
            backend_so="b.so",
            state_dir="/state",
            ngl=int(preset["ngl"]),
            ctx=int(preset["ctx"]),
            kv_type=str(preset["kv_type"]),
            profile=str(preset["profile"]),
            ubatch=tuning["ubatch"],
            batch=tuning["batch"],
            flash_attn=tuning["flash_attn"],
            xdna=tuning["xdna"],
        )
        self.assertFalse(plan["xdna"])
        self.assertEqual(plan["env"], {})
        self.assertTrue(_has_pair(plan["argv"], "-dev", "Vulkan0"))
        self.assertTrue(_has_pair(plan["argv"], "-ngl", "36"))
        self.assertFalse(any("XDNA" in part for part in plan["argv"]))

    def test_dense_offload_check_warns_only_when_layers_fit_in_gtt(self) -> None:
        metadata: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-9B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 32),
            ("qwen35.embedding_length", 4096),
            ("qwen35.attention.head_count", 16),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_offload_") as td:
            model = Path(td) / "synthetic-9b.gguf"
            model.write_bytes(_build_gguf_v3_bytes(metadata, n_tensors=1))
            os.truncate(model, int(5.24 * GIB))
            run = self.coh.dense_offload_warning
            with mock.patch.object(
                self.coh, "read_gpu_memory_info",
                return_value={"gtt_total_bytes": int(11.38 * GIB)},
            ):
                warning = run(model, ngl=16, ctx=32768, kv_type="q8_0")
                self.assertIsNotNone(warning)
                self.assertIn("--ngl 33", warning)
                # All layers offloaded: nothing to warn about.
                self.assertIsNone(run(model, ngl=99, ctx=32768, kv_type="q8_0"))
            # Does not fit GTT even with every slot on the GPU: no warning.
            with mock.patch.object(
                self.coh, "read_gpu_memory_info",
                return_value={"gtt_total_bytes": int(6 * GIB)},
            ):
                self.assertIsNone(run(model, ngl=16, ctx=32768, kv_type="q8_0"))
            self.assertIsNone(run(Path(td) / "missing.gguf", ngl=16, ctx=32768, kv_type="q8_0"))

    def test_9b_npu_dry_run_reports_dense_offload_notice(self) -> None:
        metadata: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-9B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 32),
            ("qwen35.embedding_length", 4096),
            ("qwen35.attention.head_count", 16),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_offload_cli_") as td:
            model = Path(td) / "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"
            model.write_bytes(_build_gguf_v3_bytes(metadata, n_tensors=1))
            os.truncate(model, int(5.24 * GIB))
            with mock.patch.object(
                self.coh, "read_gpu_memory_info",
                return_value={"gtt_total_bytes": int(11.38 * GIB)},
            ):
                plan = self._dry_run("9b-npu", model_path=model)
            self.assertTrue(
                any("dense offload" in n for n in plan.get("notices", [])), plan.get("notices")
            )
            self.assertTrue(_has_pair(plan["argv"], "-ngl", "16"))

    def test_min_n_and_t2_env_keys_are_kept_with_xdna_and_dropped_without(self) -> None:
        # The ggml-xdna plugin reads per-type MIN_N gates (plus the T2 stream cache)
        # at load time, so serve must keep inherited copies when XDNA is enabled and
        # strip them when it is not (otherwise a stock launch inherits the plugin env).
        min_n_keys = (
            "GGML_XDNA_MIN_N",
            "GGML_XDNA_MIN_N_Q4_K",
            "GGML_XDNA_MIN_N_Q5_K",
            "GGML_XDNA_MIN_N_Q6_K",
            "GGML_XDNA_MIN_N_Q4_0",
            "GGML_XDNA_MIN_N_Q8_0",
            "GGML_XDNA_MIN_N_BF16",
            "GGML_XDNA_MIN_N_F16",
        )
        for key in (*min_n_keys, "GGML_XDNA_T2_STREAM_CACHE"):
            self.assertIn(key, self.coh.XDNA_ENV_KEYS)
        self.assertTrue(all(key.startswith("GGML_XDNA_MIN_N") for key in min_n_keys))

        inherited = {key: "8" for key in min_n_keys}
        inherited["GGML_XDNA_T2_STREAM_CACHE"] = "1"
        inherited["GGML_BACKEND_PATH"] = "/repo/libggml-xdna.so"

        # xdna on: nothing is reported for dropping or overriding, so the child keeps them.
        self.assertEqual(
            self.coh._xdna_env_notices(
                True, {"GGML_BACKEND_PATH": "/repo/libggml-xdna.so"}, env=dict(inherited)
            ),
            [],
        )
        # xdna off: the note lists every inherited MIN_N/T2 key as dropped.
        notes = self.coh._xdna_env_notices(False, {}, env=dict(inherited))
        dropped = next(note for note in notes if "dropping inherited" in note and "BACKEND" not in note)
        for key in (*min_n_keys, "GGML_XDNA_T2_STREAM_CACHE"):
            self.assertIn(key, dropped)

    def test_qwen4_routes_to_its_own_tree_and_falls_back_with_a_notice(self) -> None:
        self.assertEqual(self.coh.PRESETS["qwen4-35b"]["llama_tree"], "qwen4")
        with tempfile.TemporaryDirectory(prefix="cohercer_trees_") as td:
            home = Path(td)
            for tree in ("llama.cpp", "llama.cpp-inkling"):
                bin_dir = home / tree / "build" / "bin"
                bin_dir.mkdir(parents=True)
                (bin_dir / "llama-server").write_text("")
            repo = self.coh.get_repo_root()
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                notices: list[str] = []
                server, backend = self.coh.select_serve_toolchain(
                    self.coh.PRESETS["qwen4-35b"], repo, notices=notices
                )
                self.assertEqual(server, home / "llama.cpp-inkling" / "build" / "bin" / "llama-server")
                self.assertEqual(backend, repo / "ggml-xdna" / "build-v3" / "libggml-xdna.so")
                self.assertTrue(any("llama_tree=qwen4" in n for n in notices), notices)

                qwen4_bin = home / "llama.cpp-qwen4" / "build" / "bin"
                qwen4_bin.mkdir(parents=True)
                (qwen4_bin / "llama-server").write_text("")
                notices = []
                server, backend = self.coh.select_serve_toolchain(
                    self.coh.PRESETS["qwen4-35b"], repo, notices=notices
                )
                self.assertEqual(server, qwen4_bin / "llama-server")
                self.assertEqual(notices, [])

                # LLAMA_CPP_DIR / GGML_BACKEND_PATH still win over the tree.
                with mock.patch.dict(os.environ, {
                    "LLAMA_CPP_DIR": str(home / "llama.cpp"),
                    "GGML_BACKEND_PATH": "/custom/libggml-xdna.so",
                }):
                    server, backend = self.coh.select_serve_toolchain(
                        self.coh.PRESETS["qwen4-35b"], repo
                    )
                self.assertEqual(server, home / "llama.cpp" / "build" / "bin" / "llama-server")
                self.assertEqual(backend, Path("/custom/libggml-xdna.so"))

    @staticmethod
    def _install_tree(home: Path, name: str) -> None:
        bin_dir = home / name / "build" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "llama-server").write_text("")

    @staticmethod
    def _install_plugin(repo: Path, build_dir: str) -> None:
        plugin_dir = repo / "ggml-xdna" / build_dir
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "libggml-xdna.so").write_text("")

    def test_dense_xdna_presets_use_the_inkling_tree_and_build_v3_plugin(self) -> None:
        for key in ("27b", "9b-npu"):
            preset = self.coh.PRESETS[key]
            self.assertEqual(preset["llama_tree"], "inkling", key)
            self.assertTrue(preset["llama_tree_xdna_only"], key)
        with tempfile.TemporaryDirectory(prefix="cohercer_dense_trees_") as td:
            home, repo = Path(td) / "home", Path(td) / "repo"
            self._install_tree(home, "llama.cpp-inkling")
            self._install_tree(home, "llama.cpp")
            self._install_plugin(repo, "build-v3")
            self._install_plugin(repo, "build")
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                for key in ("27b", "9b-npu"):
                    notices: list[str] = []
                    server, backend = self.coh.select_serve_toolchain(
                        self.coh.PRESETS[key], repo, notices=notices, load_xdna=True
                    )
                    self.assertEqual(
                        server,
                        home / "llama.cpp-inkling" / "build" / "bin" / "llama-server",
                        key,
                    )
                    self.assertEqual(
                        backend, repo / "ggml-xdna" / "build-v3" / "libggml-xdna.so", key
                    )
                    self.assertEqual(notices, [], key)

    def test_dense_xdna_env_overrides_win_over_the_inkling_tree(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_dense_env_") as td:
            home, repo = Path(td) / "home", Path(td) / "repo"
            self._install_tree(home, "llama.cpp")
            repo.mkdir(parents=True)
            with mock.patch.dict(os.environ, {
                "HOME": str(home),
                "LLAMA_CPP_DIR": str(home / "llama.cpp"),
                "GGML_BACKEND_PATH": "/custom/libggml-xdna.so",
            }):
                notices: list[str] = []
                server, backend = self.coh.select_serve_toolchain(
                    self.coh.PRESETS["27b"], repo, notices=notices, load_xdna=True
                )
            self.assertEqual(server, home / "llama.cpp" / "build" / "bin" / "llama-server")
            self.assertEqual(backend, Path("/custom/libggml-xdna.so"))
            self.assertEqual(notices, [])

    def test_dense_xdna_missing_build_v3_falls_back_with_a_notice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_dense_fb_") as td:
            home, repo = Path(td) / "home", Path(td) / "repo"
            self._install_tree(home, "llama.cpp-inkling")
            self._install_tree(home, "llama.cpp")
            self._install_plugin(repo, "build")
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                notices: list[str] = []
                server, backend = self.coh.select_serve_toolchain(
                    self.coh.PRESETS["27b"], repo, notices=notices, load_xdna=True
                )
            self.assertEqual(server, home / "llama.cpp" / "build" / "bin" / "llama-server")
            self.assertEqual(backend, repo / "ggml-xdna" / "build" / "libggml-xdna.so")
            self.assertTrue(any("llama_tree=inkling" in n for n in notices), notices)
            self.assertTrue(any("build-v3" in n for n in notices), notices)
            self.assertTrue(any("falling back" in n for n in notices), notices)

    def test_dense_27b_no_xdna_keeps_the_default_tree_and_plugin(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_dense_noxdna_") as td:
            home, repo = Path(td) / "home", Path(td) / "repo"
            self._install_tree(home, "llama.cpp-inkling")
            self._install_tree(home, "llama.cpp")
            self._install_plugin(repo, "build-v3")
            self._install_plugin(repo, "build")
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                notices: list[str] = []
                server, backend = self.coh.select_serve_toolchain(
                    self.coh.PRESETS["27b"], repo, notices=notices, load_xdna=False
                )
            self.assertEqual(server, home / "llama.cpp" / "build" / "bin" / "llama-server")
            self.assertEqual(backend, repo / "ggml-xdna" / "build" / "libggml-xdna.so")
            self.assertEqual(notices, [])


class Qwen4AndLaunchGuardCliTests(unittest.TestCase):
    """WP-W1 dry-run contracts for 27B/9B, Inkling, Qwen4, Rule 6 guard, and globs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()
        cls._fixtures: dict[str, dict] = {}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._fixtures.clear()
        gc.collect()

    def _fixture(self, fixture_name: str) -> dict:
        if fixture_name not in self._fixtures:
            fixture_path = PY_DIR / "fixtures" / fixture_name
            self._fixtures[fixture_name] = json.loads(fixture_path.read_text(encoding="utf-8"))
        return self._fixtures[fixture_name]

    def setUp(self) -> None:
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for key in (
            "LLAMA_ARG_N_CPU_MOE",
            "LLAMA_ARG_CPU_MOE",
            "LLAMA_ARG_LOAD_MODE",
            "LLAMA_ARG_LAZY_MODE",
            "LLAMA_ARG_MLOCK",
            "LLAMA_ARG_MMAP",
            "LLAMA_ARG_DIO",
            "LLAMA_CPP_DIR",
            "GGML_BACKEND_PATH",
            "GGML_XDNA_MODE",
            "GGML_XDNA_CLAIM_MUL_MAT_ID",
            "GGML_XDNA_ALLOW_T2",
        ):
            os.environ.pop(key, None)

    def _run_qwen4_dry_run(
        self,
        fixture_name: str,
        mem_available_bytes: int,
        extra_cli: list[str] | None = None,
        *,
        gtt_free_bytes: int = int(10.0 * GIB),
        systemd_available: bool = True,
        inhibit_available: bool = False,
        zero_checkpoints: bool = True,
        server: Path | None = None,
    ) -> tuple[int, dict, str]:
        hdr = self._fixture(fixture_name)
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory(prefix="cohercer_q4_") as td:
            model_path = Path(td) / fixture_name.replace(".header.json", ".gguf")
            model_path.write_bytes(b"GGUF")
            hdr["path"] = str(model_path)
            with (
                mock.patch.object(self.coh, "read_gguf_model_tensors", return_value=hdr),
                mock.patch.object(
                    self.coh,
                    "read_gpu_memory_info",
                    return_value={
                        "sysfs_path": "/sys/fake",
                        "gtt_total_bytes": int(11.38 * GIB),
                        "gtt_used_bytes": max(int(11.38 * GIB) - gtt_free_bytes, 0),
                        "vram_total_bytes": 512 * MIB,
                        "vram_used_bytes": 0,
                    },
                ),
                mock.patch.object(
                    self.coh, "read_mem_available_bytes", return_value=mem_available_bytes
                ),
                mock.patch.object(
                    self.coh, "probe_systemd_run", return_value=systemd_available
                ),
                mock.patch.object(
                    self.coh, "probe_systemd_inhibit", return_value=inhibit_available
                ),
                mock.patch.object(
                    self.coh,
                    "select_serve_toolchain",
                    return_value=(
                        server or Path("/opt/llama-inkling/llama-server"),
                        Path("/repo/build-v3/libggml-xdna.so"),
                    ),
                ),
                mock.patch.object(
                    self.coh, "derive_physical_core_affinity", return_value=None
                ),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                rc = self.coh.main([
                    "serve",
                    "--preset", "qwen4-35b",
                    "--model", str(model_path),
                    "--dry-run",
                    "--json",
                    # These fixtures tune guard prefixing and N selection against a
                    # synthetic 4-byte GGUF; the host prompt-cache/checkpoint budget
                    # has its own tests (test_prompt_cache_budget). Disable the
                    # checkpoints so this contract keeps its pre-budget numbers.
                    *(["--extra-arg=--ctx-checkpoints=0"] if zero_checkpoints else []),
                    *(extra_cli or []),
                ])
        plan = json.loads(out.getvalue()) if rc == 0 else {}
        return rc, plan, err.getvalue()

    def test_dense_27b_and_9b_guard_prefix_and_warn_not_refuse_unless_strict(self) -> None:
        meta_27b: list[tuple[str, object]] = [
            ("general.architecture", "qwen35"),
            ("general.name", "Synthetic-27B"),
            ("qwen35.context_length", 262144),
            ("qwen35.block_count", 64),
            ("qwen35.embedding_length", 5120),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.full_attention_interval", 4),
        ]
        with tempfile.TemporaryDirectory(prefix="cohercer_dense_guard_") as td:
            p27 = Path(td) / "Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf"
            p27.write_bytes(_build_gguf_v3_bytes(meta_27b))
            os.truncate(p27, int(15.66 * GIB))

            p9 = Path(td) / "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"
            p9.write_bytes(_build_gguf_v3_bytes(meta_27b[:10]))
            os.truncate(p9, int(5.24 * GIB))

            # Healthy MemAvailable: both 27B and 9B get guard prefix, inner argv unchanged.
            for preset_key, mpath in (("27b", p27), ("9b", p9)):
                out, err = io.StringIO(), io.StringIO()
                with (
                    mock.patch.object(self.coh, "read_mem_available_bytes", return_value=20 * GIB),
                    mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
                    mock.patch.object(self.coh, "probe_systemd_inhibit", return_value=False),
                    mock.patch.object(
                        self.coh, "select_serve_toolchain",
                        return_value=(Path("llama-server"), Path("/repo/build/libggml-xdna.so")),
                    ),
                    contextlib.redirect_stdout(out),
                    contextlib.redirect_stderr(err),
                ):
                    rc = self.coh.main([
                        "serve", "--preset", preset_key, "--model", str(mpath), "--dry-run", "--json"
                    ])
                self.assertEqual(rc, 0, err.getvalue())
                plan = json.loads(out.getvalue())
                argv = plan["argv"]
                self.assertEqual(argv[:4], ["systemd-run", "--user", "--scope", "--quiet"])
                self.assertIn("OOMPolicy=kill", argv)
                self.assertNotIn("-fit", argv)
                self.assertNotIn("-lm", argv)
                self.assertEqual(plan["guard"]["hot_cpu_file_bytes"], 0)

            # Gate miss on 27B (12.5 GiB): warns and succeeds without --guard-strict.
            out_w, err_w = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(self.coh, "read_mem_available_bytes", return_value=int(12.5 * GIB)),
                mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
                mock.patch.object(self.coh, "probe_systemd_inhibit", return_value=False),
                mock.patch.object(
                    self.coh, "select_serve_toolchain",
                    return_value=(Path("llama-server"), Path("/repo/build/libggml-xdna.so")),
                ),
                contextlib.redirect_stdout(out_w),
                contextlib.redirect_stderr(err_w),
            ):
                rc_w = self.coh.main([
                    "serve", "--preset", "27b", "--model", str(p27), "--dry-run", "--json"
                ])
            self.assertEqual(rc_w, 0, err_w.getvalue())
            self.assertIn("launch guard gate missed", err_w.getvalue())

            # --guard-strict turns dense gate miss into refusal unless --force.
            err_s = io.StringIO()
            with (
                mock.patch.object(self.coh, "read_mem_available_bytes", return_value=int(12.5 * GIB)),
                mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
                mock.patch.object(self.coh, "probe_systemd_inhibit", return_value=False),
                mock.patch.object(
                    self.coh, "select_serve_toolchain",
                    return_value=(Path("llama-server"), Path("/repo/build/libggml-xdna.so")),
                ),
                contextlib.redirect_stderr(err_s),
            ):
                rc_s = self.coh.main([
                    "serve", "--preset", "27b", "--model", str(p27), "--guard-strict", "--dry-run"
                ])
            self.assertEqual(rc_s, 1)
            self.assertIn("shortfall", err_s.getvalue())

    def test_qwen4_iq2_m_and_iq3_xxs_dry_run_contract(self) -> None:
        os.environ["GGML_XDNA_CLAIM_MUL_MAT_ID"] = "0"
        os.environ["GGML_XDNA_ALLOW_T2"] = "1"
        rc2, plan2, err2 = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", mem_available_bytes=int(17.5 * GIB)
        )
        self.assertEqual(rc2, 0, err2)
        self.assertEqual(plan2["env"], {})
        for key in self.coh.XDNA_ENV_KEYS:
            self.assertNotIn(key, plan2["env"])
        self.assertIn("GGML_XDNA_CLAIM_MUL_MAT_ID", self.coh.XDNA_ENV_KEYS)
        self.assertIn("GGML_XDNA_ALLOW_T2", self.coh.XDNA_ENV_KEYS)
        self.assertTrue(
            any("GGML_XDNA_CLAIM_MUL_MAT_ID" in n and "GGML_XDNA_ALLOW_T2" in n for n in plan2.get("notices", [])),
            plan2.get("notices"),
        )
        argv2 = plan2["argv"]
        self.assertEqual(argv2[:4], ["systemd-run", "--user", "--scope", "--quiet"])
        self.assertTrue(any(a.startswith("MemoryHigh=") for a in argv2))
        self.assertTrue(any(a.startswith("MemoryMax=") for a in argv2))
        self.assertTrue(any(a.startswith("MemorySwapMax=") for a in argv2))
        self.assertIn("OOMPolicy=kill", argv2)
        for flag, val in (
            ("-lm", "mmap"),
            ("-lzm", "on"),
            ("-fit", "off"),
            ("-c", "32768"),
            ("-np", "1"),
        ):
            self.assertTrue(_has_pair(argv2, flag, val), (flag, val, argv2))
        self.assertIn("-nr", argv2)
        ncmoe2 = int(argv2[argv2.index("--n-cpu-moe") + 1])
        # Q6/Q7 raised the preflight compute margin to 1 GiB, so at ctx 32768 the
        # Fit is against the 10.88 GiB stop line, not the 11.38 GiB GTT size: the mock uses
        # 1.38 GiB, so 9.5 GiB is usable and the smallest N whose need (experts + KV + 1 GiB)
        # fits is 16.
        self.assertEqual(ncmoe2, 16)
        # qwen4-35b sets op_offload=False (Q7 A/B), so the exact flag reaches argv.
        self.assertIn("--no-op-offload", argv2)

        # N=19 keeps ~6.5 GiB of hot CPU-mapped experts, so §7.1 needs
        # live MemAvailable >= gtt + anon + hot + guard margin (~18.8 GiB).
        rc3, plan3, err3 = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq3_xxs.header.json", mem_available_bytes=int(19.5 * GIB)
        )
        self.assertEqual(rc3, 0, err3)
        self.assertEqual(plan3["env"], {})
        argv3 = plan3["argv"]
        self.assertTrue(_has_pair(argv3, "-lm", "mmap"))
        self.assertTrue(_has_pair(argv3, "-lzm", "on"))
        self.assertIn("-nr", argv3)
        self.assertTrue(_has_pair(argv3, "-fit", "off"))
        ncmoe3 = int(argv3[argv3.index("--n-cpu-moe") + 1])
        # Same 1 GiB margin and 10.88 GiB stop line on the IQ3_XXS fixture: N=20 is the
        # smallest GTT fit.
        self.assertEqual(ncmoe3, 20)
        self.assertIn("--no-op-offload", argv3)

    def test_qwen4_refuses_at_12_5_gib_with_shortfall(self) -> None:
        rc, _, err = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", mem_available_bytes=int(12.5 * GIB)
        )
        self.assertEqual(rc, 1)
        self.assertIn("shortfall", err)

    def _qwen4_server_tree(self, *, ngram: bool = True) -> Path:
        """A fake llama.cpp-qwen4 tree whose build advertises --cache-ram (and ngram-mod)."""
        td = tempfile.TemporaryDirectory(prefix="cohercer_q4_tree_")
        self.addCleanup(td.cleanup)
        tree = Path(td.name) / "llama.cpp-qwen4"
        (tree / "common").mkdir(parents=True)
        (tree / "build" / "bin").mkdir(parents=True)
        server = tree / "build" / "bin" / "llama-server"
        server.write_text("", encoding="utf-8")
        flags = '{"-cram", "--cache-ram"}\n'
        lib = b"ELF {--cache-ram}"
        if ngram:
            flags += '{"--spec-ngram-mod-n-match"}\n'
            lib += b" {--spec-ngram-mod-n-match}"
        (tree / "common" / "arg.cpp").write_text(flags, encoding="utf-8")
        (tree / "build" / "bin" / "libllama-common.so").write_bytes(lib)
        self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()
        self.addCleanup(self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear)
        return server

    def test_qwen4_default_checkpoints_fit_at_the_observed_mem_available(self) -> None:
        # Runs 18-20 (2026-12-13) were refused at 18.18 and 18.51 GiB with the
        # old 32-checkpoint default; the pinned 8 must launch there without --force.
        server = self._qwen4_server_tree()
        for mem_gib in (18.18, 18.51):
            for ctx in ("4096", "8192"):
                with self.subTest(mem_gib=mem_gib, ctx=ctx):
                    rc, plan, err = self._run_qwen4_dry_run(
                        "qwen4_35b_a3b_iq2_m.header.json", int(mem_gib * GIB),
                        ["--ctx", ctx], zero_checkpoints=False, server=server,
                    )
                    self.assertEqual(rc, 0, err)
                    self.assertEqual(plan["ctx_checkpoints"], 8)
                    self.assertFalse(plan["guard"]["forced"])
                    self.assertFalse(plan["guard"]["memory_high_unbounded"])
                    self.assertTrue(
                        any(a.startswith("MemoryHigh=") and a[11:].isdigit() for a in plan["argv"])
                    )

    def test_qwen4_refusal_names_each_component_and_the_knob_to_shrink(self) -> None:
        server = self._qwen4_server_tree()
        rc, _, err = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", int(18.18 * GIB),
            ["--ctx", "8192", "--extra-arg=--ctx-checkpoints=32"],
            zero_checkpoints=False, server=server,
        )
        self.assertEqual(rc, 1, err)
        self.assertIn("Launch guard refused (qwen4-35b)", err)
        self.assertIn("shortfall", err)
        self.assertIn("32 ctx-checkpoints", err)
        self.assertIn("--cache-ram 0.50 GiB", err)
        self.assertIn("hot CPU file", err)
        self.assertIn("GTT need", err)
        self.assertIn("shrink --extra-arg=--ctx-checkpoints=", err)
        self.assertIn("raising --n-cpu-moe does not help", err)
        # The suggested count must actually close the gap.
        suggested = int(err.split("--ctx-checkpoints=")[1].split(" ")[0])
        rc2, _, err2 = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", int(18.18 * GIB),
            ["--ctx", "8192", f"--extra-arg=--ctx-checkpoints={suggested}"],
            zero_checkpoints=False, server=server,
        )
        self.assertEqual(rc2, 0, err2)

    def test_force_keeps_numeric_limits_and_warns_loudly(self) -> None:
        rc, plan, err = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", int(12.5 * GIB), ["--force"]
        )
        self.assertEqual(rc, 0, err)
        self.assertNotIn("MemoryHigh=infinity", plan["argv"])
        high = next(a for a in plan["argv"] if a.startswith("MemoryHigh="))
        mx = next(a for a in plan["argv"] if a.startswith("MemoryMax="))
        self.assertTrue(high[11:].isdigit(), high)
        self.assertTrue(mx[10:].isdigit(), mx)
        # A non-GTT scope sized from MemAvailable and the floor, not the 18.25 GiB UMA budget.
        self.assertLess(int(mx[10:]), 9 * GIB)
        self.assertGreater(int(mx[10:]), int(high[11:]))
        guard = plan["guard"]
        self.assertTrue(guard["forced"])
        self.assertGreater(guard["forced_shortfall_bytes"], 0)
        self.assertFalse(guard["memory_high_unbounded"])
        self.assertIn("launch guard gate missed", err)
        self.assertIn("numeric limits", err)
        self.assertTrue(any("launch guard gate missed" in n for n in plan["notices"]), plan["notices"])

    def test_force_with_unreadable_mem_available_stays_numeric(self) -> None:
        rc, plan, err = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", None, ["--force"]  # type: ignore[arg-type]
        )
        self.assertEqual(rc, 0, err)
        self.assertNotIn("MemoryHigh=infinity", plan["argv"])
        self.assertTrue(plan["guard"]["forced"])
        self.assertIn("unreadable", err)

    def test_guard_calibrate_stays_unbounded_but_says_so(self) -> None:
        rc, plan, err = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", int(17.5 * GIB), ["--guard-calibrate"]
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("MemoryHigh=infinity", plan["argv"])
        self.assertTrue(plan["guard"]["memory_high_unbounded"])
        self.assertFalse(plan["guard"]["forced"])
        self.assertIn("MemoryHigh=infinity", err)

    # ---- n-gram speculation (run 20; default reverted to off after row 24, opt-in via --ngram-spec) ----

    NGRAM_ARGV = [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "24",
        "--spec-ngram-mod-n-min", "48",
        "--spec-ngram-mod-n-max", "64",
    ]

    def _ngram_dry_run(self, *extra: str, server: Path | None = None, mem_gib: float = 20.0):
        self.coh._NGRAM_SPEC_SUPPORT_CACHE.clear()
        self.addCleanup(self.coh._NGRAM_SPEC_SUPPORT_CACHE.clear)
        return self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", int(mem_gib * GIB), list(extra),
            server=server or self._qwen4_server_tree(),
        )

    def _spec_tokens(self, argv: list[str]) -> list[str]:
        return [a for a in argv if a.startswith("--spec") ]

    def test_ngram_spec_default_is_off_for_qwen4(self) -> None:
        # Row 24 (2026-12-13): 6 vs 1 clear non-argmax tokens, default reverted.
        self.assertFalse(self.coh.PRESETS["qwen4-35b"]["ngram_spec"])
        rc, plan, err = self._ngram_dry_run()
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._spec_tokens(plan["argv"]), [])
        self.assertNotIn("ngram-mod", plan["argv"])
        ng = plan["ngram_spec"]
        self.assertFalse(ng["enabled"])
        self.assertEqual(ng["source"], "none")
        self.assertEqual(ng["emitted_args"], [])
        self.assertEqual(ng["charged_bytes"], 0)
        self.assertEqual(plan["moe_preflight"]["spec_total_bytes"], 0)
        self.assertNotIn("n-gram speculation", " ".join(plan["notices"]))

    def test_ngram_spec_opt_in_for_qwen4_emits_the_run20_flags(self) -> None:
        rc, plan, err = self._ngram_dry_run("--ngram-spec")
        self.assertEqual(rc, 0, err)
        argv = plan["argv"]
        start = argv.index("--spec-type")
        self.assertEqual(argv[start:start + 8], self.NGRAM_ARGV)
        ng = plan["ngram_spec"]
        self.assertTrue(ng["enabled"])
        self.assertEqual(ng["source"], "cli")
        self.assertTrue(ng["supported"])
        self.assertEqual((ng["n_match"], ng["n_min"], ng["n_max"]), (24, 48, 64))
        self.assertEqual(ng["emitted_args"], self.NGRAM_ARGV)
        self.assertEqual(ng["pool_bytes"], 16 * MIB)
        notices = " ".join(plan["notices"])
        self.assertIn("n-gram speculation", notices)
        self.assertIn("row 24", notices)

    def test_ngram_spec_charges_pool_and_rollback_checkpoint_in_preflight(self) -> None:
        # Even with --ctx-checkpoints=0 the slot keeps one rollback checkpoint.
        _, on, err_on = self._ngram_dry_run("--extra-arg=--ctx-checkpoints=0", "--ngram-spec")
        _, off, err_off = self._ngram_dry_run("--extra-arg=--ctx-checkpoints=0")
        self.assertEqual(on["moe_preflight"]["spec_host_bytes"], 16 * MIB, err_on)
        spec_total = on["moe_preflight"]["spec_total_bytes"]
        self.assertGreater(spec_total, 16 * MIB)
        self.assertEqual(on["moe_preflight"]["spec_checkpoint_bytes"], spec_total - 16 * MIB)
        self.assertEqual(off["moe_preflight"]["spec_total_bytes"], 0, err_off)
        self.assertEqual(
            on["guard"]["anon_need_bytes"] - off["guard"]["anon_need_bytes"], spec_total
        )

    def test_ngram_spec_is_off_for_every_preset_by_default(self) -> None:
        server = self._qwen4_server_tree()
        for name, preset in self.coh.PRESETS.items():
            with self.subTest(preset=name):
                plan = self.coh.resolve_ngram_spec(
                    preset, None, None, llama_server=server, extra_args=[], env={}
                )
                self.assertFalse(plan.enabled)
                self.assertEqual(plan.emit_args, ())
                self.assertEqual(plan.pool_bytes, 0)
        # An explicit request still works on a non-qwen4 preset.
        plan = self.coh.resolve_ngram_spec(
            self.coh.PRESETS["27b"], True, None, llama_server=server, extra_args=[], env={}
        )
        self.assertEqual(plan.emit_args, tuple(self.NGRAM_ARGV))

    def test_no_ngram_spec_overrides_a_default_on_preset(self) -> None:
        # The qwen4 default is off now, but a preset with ngram_spec=True (or
        # --no-ngram-spec on top of it) must still be switchable off.
        server = self._qwen4_server_tree()
        on_preset = dict(self.coh.PRESETS["qwen4-35b"], ngram_spec=True)
        plan = self.coh.resolve_ngram_spec(on_preset, None, None, llama_server=server, extra_args=[], env={})
        self.assertTrue(plan.enabled)
        self.assertEqual(plan.source, "preset")
        self.assertEqual(plan.emit_args, tuple(self.NGRAM_ARGV))
        plan = self.coh.resolve_ngram_spec(on_preset, False, None, llama_server=server, extra_args=[], env={})
        self.assertFalse(plan.enabled)
        self.assertEqual(plan.source, "off-cli")

    def test_no_ngram_spec_removes_the_flags_and_the_charge(self) -> None:
        rc, plan, err = self._ngram_dry_run("--ngram-spec", "--no-ngram-spec")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._spec_tokens(plan["argv"]), [])
        self.assertNotIn("ngram-mod", plan["argv"])
        ng = plan["ngram_spec"]
        self.assertFalse(ng["enabled"])
        self.assertEqual(ng["source"], "off-cli")
        self.assertEqual(ng["charged_bytes"], 0)
        self.assertEqual(ng["emitted_args"], [])

    def test_ngram_spec_conflicts_with_mtp(self) -> None:
        rc, _, err = self._ngram_dry_run("--ngram-spec", "--mtp")
        self.assertEqual(rc, 1)
        self.assertIn("mutually exclusive", err)
        rc, _, err = self._ngram_dry_run("--ngram-spec", "--extra-arg=--spec-type=draft-mtp")
        self.assertEqual(rc, 1)
        self.assertIn("mutually exclusive", err)
        # An explicit MTP request only switches the preset default off.
        server = self._qwen4_server_tree()
        preset = dict(self.coh.PRESETS["qwen4-35b"], ngram_spec=True)  # hypothetical default-on preset
        plan = self.coh.resolve_ngram_spec(preset, None, True, llama_server=server, extra_args=[], env={})
        self.assertFalse(plan.enabled)
        self.assertEqual(plan.source, "mtp")
        self.assertEqual(plan.emit_args, ())
        self.assertIn("MTP", plan.notice or "")
        # A preset that turns MTP on gets the same treatment, and so does a
        # passthrough draft-mtp type.
        mtp_preset = dict(preset, mtp_experts_cpu=True)
        plan = self.coh.resolve_ngram_spec(mtp_preset, None, None, llama_server=server, extra_args=[], env={})
        self.assertFalse(plan.enabled)
        plan = self.coh.resolve_ngram_spec(
            preset, None, None, llama_server=server, extra_args=["--spec-type", "draft-mtp"], env={}
        )
        self.assertFalse(plan.enabled)
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_ngram_spec(
                preset, True, None, llama_server=server, extra_args=[], env={"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}
            )

    def test_passthrough_ngram_and_mtp_together_is_rejected(self) -> None:
        # Review P2: --spec-type=ngram-mod,draft-mtp would run both modes.
        server = self._qwen4_server_tree()
        preset = self.coh.PRESETS["qwen4-35b"]
        for extra, env in (
            (["--spec-type=ngram-mod,draft-mtp"], {}),
            (["--spec-type", "ngram-mod", "--spec-type", "draft-mtp"], {}),
            (["--spec-default"], {"LLAMA_ARG_SPEC_TYPE": "draft-mtp"}),
        ):
            for cli_ngram in (None, False):
                with self.subTest(extra=extra, env=env, cli_ngram=cli_ngram):
                    with self.assertRaises(self.coh.CohercerError) as cm:
                        self.coh.resolve_ngram_spec(
                            preset, cli_ngram, None, llama_server=server, extra_args=extra, env=env
                        )
                    self.assertIn("mutually exclusive", str(cm.exception))
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_ngram_spec(
                preset, None, True, llama_server=server, extra_args=["--spec-type", "ngram-mod"], env={}
            )

    def test_ngram_spec_adds_no_recurrent_gtt_charge(self) -> None:
        # Review P2: llama.cpp enables n_rs_seq only for draft-model types, so
        # ngram-mod's draft depth must not grow the recurrent-state GTT need.
        _, on, err_on = self._ngram_dry_run("--ngram-spec")
        _, off, err_off = self._ngram_dry_run()
        self.assertEqual(
            on["guard"]["gtt_need_bytes"], off["guard"]["gtt_need_bytes"], err_on + err_off
        )

    def test_user_spec_arguments_win_and_nothing_is_duplicated(self) -> None:
        # Any passthrough --spec-* turns the default off entirely.
        rc, plan, err = self._ngram_dry_run("--extra-arg=--spec-type", "--extra-arg=ngram-simple")
        self.assertEqual(rc, 0, err)
        self.assertEqual(plan["argv"].count("--spec-type"), 1)
        self.assertNotIn("--spec-ngram-mod-n-match", plan["argv"])
        self.assertEqual(plan["ngram_spec"]["source"], "none")  # default is off now
        self.assertFalse(plan["ngram_spec"]["enabled"])
        self.assertEqual(plan["ngram_spec"]["user_spec_flags"], ["--spec-type"])
        # Same through the environment (upstream LLAMA_ARG_SPEC_TYPE).
        with mock.patch.dict(os.environ, {"LLAMA_ARG_SPEC_TYPE": "ngram-simple"}):
            rc, plan, err = self._ngram_dry_run()
        self.assertEqual(rc, 0, err)
        self.assertNotIn("--spec-type", plan["argv"])
        self.assertEqual(plan["ngram_spec"]["source"], "none")
        # A default-on preset still yields to user --spec-* arguments.
        on_preset = dict(self.coh.PRESETS["qwen4-35b"], ngram_spec=True)
        up = self.coh.resolve_ngram_spec(
            on_preset, None, None, llama_server=self._qwen4_server_tree(),
            extra_args=["--spec-type", "ngram-simple"], env={},
        )
        self.assertEqual(up.source, "user-spec")
        self.assertFalse(up.enabled)

        # A user ngram-mod request is theirs: nothing of ours is emitted, but the
        # memory it needs is still charged (and their n-max is the one reported).
        rc, plan, err = self._ngram_dry_run(
            "--extra-arg=--spec-type=ngram-mod", "--extra-arg=--spec-ngram-mod-n-max=32"
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(plan["argv"].count("--spec-type=ngram-mod"), 1)
        self.assertEqual(plan["argv"].count("--spec-ngram-mod-n-max=32"), 1)
        self.assertNotIn("--spec-type", plan["argv"])
        self.assertNotIn("--spec-ngram-mod-n-max", plan["argv"])
        self.assertTrue(plan["ngram_spec"]["enabled"])
        self.assertEqual(plan["ngram_spec"]["emitted_args"], [])
        self.assertEqual(plan["ngram_spec"]["n_max"], 32)
        self.assertGreater(plan["moe_preflight"]["spec_total_bytes"], 0)

        # Explicit --ngram-spec fills in only what the user left out.
        rc, plan, err = self._ngram_dry_run(
            "--ngram-spec", "--extra-arg=--spec-ngram-mod-n-max", "--extra-arg=32"
        )
        self.assertEqual(rc, 0, err)
        argv = plan["argv"]
        self.assertEqual(argv.count("--spec-ngram-mod-n-max"), 1)
        self.assertEqual(argv[argv.index("--spec-ngram-mod-n-max") + 1], "32")
        self.assertEqual(argv.count("--spec-type"), 1)
        self.assertEqual(argv.count("--spec-ngram-mod-n-match"), 1)
        self.assertEqual(argv.count("--spec-ngram-mod-n-min"), 1)
        self.assertEqual(plan["ngram_spec"]["n_max"], 32)

        # --spec-default already is ngram-mod 24/48/64: add nothing.
        rc, plan, err = self._ngram_dry_run("--ngram-spec", "--extra-arg=--spec-default")
        self.assertEqual(rc, 0, err)
        self.assertEqual(plan["ngram_spec"]["emitted_args"], [])
        self.assertTrue(plan["ngram_spec"]["enabled"])
        self.assertEqual(plan["argv"].count("--spec-default"), 1)
        self.assertNotIn("--spec-type", plan["argv"])

    def test_ngram_spec_is_skipped_with_a_notice_on_an_unsupported_build(self) -> None:
        server = self._qwen4_server_tree(ngram=False)
        # qwen4 default is off: an old build changes nothing and prints nothing.
        rc, plan, err = self._ngram_dry_run(server=server)
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._spec_tokens(plan["argv"]), [])
        self.assertEqual(plan["ngram_spec"]["source"], "none")
        # A default-on preset on an old build is skipped with a notice.
        self.coh._NGRAM_SPEC_SUPPORT_CACHE.clear()
        self.addCleanup(self.coh._NGRAM_SPEC_SUPPORT_CACHE.clear)
        on_preset = dict(self.coh.PRESETS["qwen4-35b"], ngram_spec=True)
        ng = self.coh.resolve_ngram_spec(on_preset, None, None, llama_server=server, extra_args=[], env={})
        self.assertFalse(ng.enabled)
        self.assertFalse(ng.supported)
        self.assertEqual(ng.source, "unsupported")
        self.assertIn("n-gram speculation skipped", ng.notice or "")
        self.assertEqual(ng.emit_args, ())
        # Asking for it explicitly is an error, not a silent skip.
        rc, _, err = self._ngram_dry_run("--ngram-spec", server=server)
        self.assertEqual(rc, 1)
        self.assertIn("--spec-ngram-mod-n-match", err)

    def test_ngram_detection_needs_both_source_and_build(self) -> None:
        coh = self.coh
        server = self._qwen4_server_tree()  # source and build both carry the flag
        coh._NGRAM_SPEC_SUPPORT_CACHE.clear()
        self.addCleanup(coh._NGRAM_SPEC_SUPPORT_CACHE.clear)
        self.assertTrue(coh.detect_ngram_spec_support(server))
        # A source tree newer than a stale build does not count.
        stale = self._qwen4_server_tree()
        (stale.parent / "libllama-common.so").write_bytes(b"ELF {--cache-ram}")
        coh._NGRAM_SPEC_SUPPORT_CACHE.clear()
        self.assertFalse(coh.detect_ngram_spec_support(stale))
        # Without sources only the build is scanned.
        no_src = self._qwen4_server_tree()
        (no_src.parent.parent.parent / "common" / "arg.cpp").unlink()
        coh._NGRAM_SPEC_SUPPORT_CACHE.clear()
        self.assertTrue(coh.detect_ngram_spec_support(no_src))
        # Injected --help runner.
        coh._NGRAM_SPEC_SUPPORT_CACHE.clear()
        self.assertTrue(coh.detect_ngram_spec_support(
            "/x/llama-server", runner=lambda argv: (0, "--spec-ngram-mod-n-match N", "")
        ))
        coh._NGRAM_SPEC_SUPPORT_CACHE.clear()
        self.assertFalse(coh.detect_ngram_spec_support("/x/llama-server", runner=lambda argv: (0, "", "")))
        self.assertFalse(coh.detect_ngram_spec_support(None))

    def test_calibrate_does_not_bypass_moe_live_gate(self) -> None:
        argv = ["--guard-calibrate", "--guard-swap", "0"]
        rc, _, err = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json", mem_available_bytes=int(12.5 * GIB), extra_cli=argv
        )
        self.assertEqual(rc, 1, err)
        self.assertIn("calibrate", err)
        rc, _, err = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json",
            mem_available_bytes=int(12.5 * GIB),
            extra_cli=argv + ["--force"],
        )
        self.assertEqual(rc, 0, err)

    def test_guard_calibrate_swap_and_systemd_fallback(self) -> None:
        rc_cal, plan_cal, err_cal = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json",
            mem_available_bytes=int(17.5 * GIB),
            extra_cli=["--guard-calibrate", "--guard-swap", "0"],
        )
        self.assertEqual(rc_cal, 0, err_cal)
        self.assertIn("MemoryHigh=infinity", plan_cal["argv"])
        self.assertIn("MemorySwapMax=0", plan_cal["argv"])
        self.assertTrue(plan_cal["guard"]["calibrate"])

        rc_fb, plan_fb, err_fb = self._run_qwen4_dry_run(
            "qwen4_35b_a3b_iq2_m.header.json",
            mem_available_bytes=int(17.5 * GIB),
            systemd_available=False,
        )
        self.assertEqual(rc_fb, 0, err_fb)
        self.assertFalse(plan_fb["guard"]["systemd_used"])
        self.assertNotIn("systemd-run", plan_fb["argv"])
        self.assertEqual(plan_fb["argv"][:2], ["sh", "-c"])
        self.assertTrue(
            any("systemd-run --user is unavailable" in n for n in plan_fb.get("notices", [])),
            plan_fb.get("notices"),
        )

    def test_rule6_guard_blocks_forbidden_flags_and_env_unless_forced(self) -> None:
        flag_cases: list[list[str]] = [
            ["--extra-arg=--no-mmap"],
            ["--extra-arg=--mlock"],
            ["--extra-arg=-dio"],
            ["--extra-arg=--direct-io"],
            ["--extra-arg=-lm", "--extra-arg=none"],
            ["--extra-arg=-lm", "--extra-arg=mlock"],
            ["--extra-arg=-lm", "--extra-arg=mmap+mlock"],
            ["--extra-arg=-lm", "--extra-arg=dio"],
            ["--extra-arg=--load-mode=none"],
            ["--extra-arg=-lzm", "--extra-arg=off"],
            ["--extra-arg=--lazy-mode", "--extra-arg=off"],
            ["--extra-arg=--lazy-mode=off"],
        ]
        for extra in flag_cases:
            with self.subTest(extra=extra):
                rc, _, err = self._run_qwen4_dry_run(
                    "qwen4_35b_a3b_iq2_m.header.json",
                    mem_available_bytes=int(17.5 * GIB),
                    extra_cli=extra,
                )
                self.assertEqual(rc, 1)
                self.assertIn("Rule 6", err)

                rc_f, _, err_f = self._run_qwen4_dry_run(
                    "qwen4_35b_a3b_iq2_m.header.json",
                    mem_available_bytes=int(17.5 * GIB),
                    extra_cli=[*extra, "--force"],
                )
                self.assertEqual(rc_f, 0, err_f)

        env_cases: list[dict[str, str]] = [
            {"LLAMA_ARG_LOAD_MODE": "none"},
            {"LLAMA_ARG_LAZY_MODE": "off"},
            {"LLAMA_ARG_MLOCK": "1"},
            {"LLAMA_ARG_MMAP": "0"},
            {"LLAMA_ARG_DIO": "1"},
            {"GGML_XDNA_CLAIM_MUL_MAT_ID": "1"},
        ]
        for env_patch in env_cases:
            with self.subTest(env=env_patch):
                with mock.patch.dict(os.environ, env_patch):
                    rc, _, err = self._run_qwen4_dry_run(
                        "qwen4_35b_a3b_iq2_m.header.json",
                        mem_available_bytes=int(17.5 * GIB),
                    )
                    self.assertEqual(rc, 1)
                    self.assertIn("Rule 6", err)

                    rc_f, _, err_f = self._run_qwen4_dry_run(
                        "qwen4_35b_a3b_iq2_m.header.json",
                        mem_available_bytes=int(17.5 * GIB),
                        extra_cli=["--force"],
                    )
                    self.assertEqual(rc_f, 0, err_f)

    def test_qwen4_globs_exclude_qwen3_and_sidecars_and_prefer_iq3_xxs(self) -> None:
        preset = self.coh.PRESETS["qwen4-35b"]
        with tempfile.TemporaryDirectory(prefix="cohercer_q4_glob_") as td:
            mdir = Path(td)
            (mdir / "Qwen3.6-35B-A3B-Q4_K_M.gguf").write_bytes(b"x")
            (mdir / "mtp-Qwen4-35B-A3B-Q4_0.gguf").write_bytes(b"x")
            (mdir / "mmproj-Qwen4-35B-A3B-f16.gguf").write_bytes(b"x")
            self.assertIsNone(self.coh._find_preset_gguf(preset, [mdir]))

            iq2 = mdir / "Qwen4-35B-A3B-IQ2_M.gguf"
            iq2.write_bytes(b"x")
            self.assertEqual(self.coh._find_preset_gguf(preset, [mdir]), iq2)

            iq3 = mdir / "Qwen4-35B-A3B-IQ3_XXS.gguf"
            iq3.write_bytes(b"x")
            # D3: IQ2_M stays preferred; IQ3_XXS is gated behind Q6.
            self.assertEqual(self.coh._find_preset_gguf(preset, [mdir]), iq2)


class CohercerMoeCacheCliTests(unittest.TestCase):
    """WP-O1: ``--moe-cache-mib`` / ``--moe-cache-cpu-share`` wiring."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def test_presets_default_the_cache_off(self) -> None:
        for name, preset in self.coh.PRESETS.items():
            self.assertEqual(preset["moe_cache_mib"], 0, name)
            self.assertIsNone(preset["moe_cache_cpu_share"], name)

    def _argv(self, **kw) -> list[str]:
        return self.coh.build_serve_command(
            "llama-server", "m.gguf", "b.so", Path("/tmp/state"), 99, 1024, **kw
        )["argv"]

    def test_argv_carries_cache_flags_only_when_set(self) -> None:
        self.assertNotIn("--moe-cache-mib", self._argv())
        self.assertNotIn("--moe-cache-cpu-share", self._argv())
        # A share without a size emits nothing: the cache is off at mib 0.
        self.assertNotIn("--moe-cache-cpu-share", self._argv(moe_cache_cpu_share=0.5))

        argv = self._argv(moe_cache_mib=960)
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "960")
        self.assertNotIn("--moe-cache-cpu-share", argv)

        argv = self._argv(moe_cache_mib=960, moe_cache_cpu_share=0.5)
        self.assertTrue(_has_pair(argv, "--moe-cache-mib", "960"))
        self.assertTrue(_has_pair(argv, "--moe-cache-cpu-share", "0.5"))
        self.assertTrue(_has_pair(self._argv(moe_cache_mib=400, moe_cache_cpu_share=1), "--moe-cache-cpu-share", "1"))
        self.assertTrue(_has_pair(self._argv(moe_cache_mib=400, moe_cache_cpu_share=0), "--moe-cache-cpu-share", "0"))

    def test_passthrough_cache_flag_wins(self) -> None:
        argv = self._argv(moe_cache_mib=960, extra_args=["--moe-cache-mib", "1200"])
        self.assertEqual(argv.count("--moe-cache-mib"), 1)
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "1200")

    def test_cli_overrides_preset(self) -> None:
        preset = dict(self.coh.PRESETS["qwen4-35b"], moe_cache_mib=400, moe_cache_cpu_share=0.25)
        self.assertEqual(self.coh.resolve_moe_cache(preset, None, None), (400, 0.25))
        self.assertEqual(self.coh.resolve_moe_cache(preset, 960, 0.5), (960, 0.5))
        self.assertEqual(self.coh.resolve_moe_cache(preset, 960, None), (960, 0.25))
        # A preset override of the share also wins over the preset default.
        self.assertEqual(self.coh.resolve_moe_cache(preset, None, 1.0), (400, 1.0))
        self.assertEqual(self.coh.resolve_moe_cache(None, None, None, env={}), (0, None))
        # Passthrough 0 overrides preset and env; env overrides inactive preset (0).
        self.assertEqual(
            self.coh.resolve_moe_cache(preset, None, None, extra_args=["--moe-cache-mib=0"], env={}),
            (0, 0.25),
        )
        self.assertEqual(
            self.coh.resolve_moe_cache(
                None, None, None,
                env={"LLAMA_ARG_MOE_CACHE_MIB": "1920", "LLAMA_ARG_MOE_CACHE_CPU_SHARE": "0.75"},
            ),
            (1920, 0.75),
        )
        self.assertEqual(
            self.coh.resolve_moe_cache(
                None, 960, 0.25,
                extra_args=["--moe-cache-mib", "1200", "--moe-cache-cpu-share=0.5"],
                env={"LLAMA_ARG_MOE_CACHE_MIB": "400", "LLAMA_ARG_MOE_CACHE_CPU_SHARE": "0.1"},
            ),
            (1200, 0.5),
        )

    def test_invalid_cpu_share_is_rejected(self) -> None:
        for bad in (-0.1, 1.5, 2, "x"):
            with self.subTest(bad=bad):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh.resolve_moe_cache(None, 960, bad)
        self.assertEqual(self.coh._coerce_moe_cache_cpu_share(None), None)
        self.assertEqual(self.coh._coerce_moe_cache_cpu_share("0.5"), 0.5)

    def test_negative_mib_is_rejected(self) -> None:
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_moe_cache(None, -960, None)

    def test_parser_accepts_the_cache_flags(self) -> None:
        parser = self.coh.build_parser()
        for sub in ("serve", "preflight"):
            args = parser.parse_args([sub, "--moe-cache-mib", "960", "--moe-cache-cpu-share", "0.5"])
            self.assertEqual((args.moe_cache_mib, args.moe_cache_cpu_share), (960, 0.5), sub)
        self.assertTrue(parser.parse_args(["preflight", "--pair-search"]).pair_search)


class CohercerMtpCliTests(unittest.TestCase):
    """WP-L1a: ``mtp_experts_cpu`` presets and ``--mtp`` serve argv."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def _argv(self, **kw) -> list[str]:
        return self.coh.build_serve_command(
            "llama-server", "m.gguf", "b.so", Path("/tmp/state"), 99, 1024, **kw
        )["argv"]

    def test_presets_default_mtp_off(self) -> None:
        for name, preset in self.coh.PRESETS.items():
            self.assertFalse(preset.get("mtp_experts_cpu", False), name)

    def test_argv_emits_mtp_flags_at_default_k(self) -> None:
        argv = self._argv(mtp_experts_cpu=True, mtp_layer=40)
        self.assertTrue(_has_pair(argv, "--spec-type", "draft-mtp"))
        # Upstream default is speculative.draft.n_max = 3 (common/common.h:346).
        self.assertTrue(_has_pair(argv, "--spec-draft-n-max", "3"))
        self.assertTrue(
            _has_pair(argv, "-ot", r"blk\.40\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU")
        )
        # --nextn is IMATRIX-only and --mtp is download-only upstream.
        self.assertNotIn("--nextn", argv)
        self.assertNotIn("--mtp", argv)

    def test_argv_absent_when_mtp_off(self) -> None:
        argv = self._argv()
        for flag in ("--spec-type", "--spec-draft-n-max", "-ot", "--nextn"):
            self.assertNotIn(flag, argv)
        # A stray K without the feature stays a no-op at the builder level.
        argv = self._argv(spec_draft_n_max=3)
        self.assertNotIn("--spec-draft-n-max", argv)
        self.assertNotIn("--spec-type", argv)

    def test_mtp_layer_index_is_not_hard_coded(self) -> None:
        argv = self._argv(mtp_experts_cpu=True, mtp_layer=4, spec_draft_n_max=2)
        self.assertTrue(_has_pair(argv, "--spec-draft-n-max", "2"))
        self.assertTrue(
            _has_pair(argv, "-ot", r"blk\.4\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU")
        )

    def test_user_spec_flags_win_and_draft_mtp_is_still_loaded(self) -> None:
        # --spec-type accumulates upstream: keeping "ngram" alone would leave
        # load_mtp false while preflight counted the MTP block (review P1).
        argv = self._argv(
            mtp_experts_cpu=True,
            mtp_layer=40,
            spec_draft_n_max=2,
            extra_args=["--spec-type", "ngram", "--spec-draft-n-max", "3"],
        )
        spec_type_values = [argv[i + 1] for i, part in enumerate(argv) if part == "--spec-type"]
        self.assertIn("ngram", spec_type_values)
        self.assertIn("draft-mtp", spec_type_values)
        self.assertEqual(argv.count("--spec-type"), 2)
        # The passthrough K wins and is not duplicated by the builder.
        self.assertEqual(argv.count("--spec-draft-n-max"), 1)
        self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "3")
        # The CPU placement override is still required for the MTP block.
        self.assertIn(r"blk\.40\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU", argv)

    def test_draft_mtp_from_extra_or_env_is_not_duplicated(self) -> None:
        argv = self._argv(
            mtp_experts_cpu=True,
            mtp_layer=40,
            extra_args=["--spec-type=draft-mtp,ngram"],
        )
        self.assertIn("--spec-type=draft-mtp,ngram", argv)
        self.assertNotIn("--spec-type", argv)
        argv = self._argv(
            mtp_experts_cpu=True,
            mtp_layer=40,
            env={"LLAMA_ARG_SPEC_TYPE": "draft-mtp"},
        )
        self.assertNotIn("--spec-type", argv)
        argv = self._argv(
            mtp_experts_cpu=True,
            mtp_layer=40,
            env={"LLAMA_ARG_SPEC_TYPE": "ngram"},
        )
        self.assertTrue(_has_pair(argv, "--spec-type", "draft-mtp"))

    def test_missing_layer_is_rejected(self) -> None:
        with self.assertRaises(self.coh.CohercerError):
            self._argv(mtp_experts_cpu=True)

    def test_regex_matches_exactly_the_mtp_experts(self) -> None:
        pattern = re.compile(self.coh.mtp_expert_pattern(40))
        for name in (
            "blk.40.ffn_up_exps.weight",
            "blk.40.ffn_down_exps.weight",
            "blk.40.ffn_gate_exps.weight",
            "blk.40.ffn_gate_up_exps.weight",
            "blk.40.ffn_up_exps.scale",
            # Upstream LLM_FFN_EXPS_REGEX accepts the channelized spelling.
            "blk.40.ffn_up_chexps.weight",
            "blk.40.ffn_down_chexps.weight",
            "blk.40.ffn_gate_chexps.weight",
            "blk.40.ffn_gate_up_chexps.weight",
            "blk.40.ffn_up_chexps.scale",
        ):
            self.assertIsNotNone(pattern.search(name), name)
        for name in (
            "blk.39.ffn_up_exps.weight",
            "blk.4.ffn_up_exps.weight",
            "blk.40.attn_q.weight",
            "blk.40.ffn_gate_inp.weight",
            "blk.40.ffn_gate_inp_shexp.weight",
            "blk.40.ffn_up_shexp.weight",
            "blk.40.ffn_norm.weight",
        ):
            self.assertIsNone(pattern.search(name), name)
        self.assertEqual(
            self.coh.mtp_expert_override(40),
            r"blk\.40\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU",
        )

    def test_resolve_mtp_settings(self) -> None:
        resolve = self.coh.resolve_mtp_settings
        plan = resolve(None, False, None)
        self.assertEqual((plan.enabled, plan.n_max, plan.spec_types), (False, 3, ()))
        self.assertFalse(plan.load_mtp)
        self.assertEqual(resolve({}, True, None).enabled, True)
        self.assertEqual(resolve({"mtp_experts_cpu": True}, False, 3).n_max, 3)
        self.assertEqual(resolve(None, True, 2).n_max, 2)
        # Upstream precedence: passthrough argv > cohercer CLI > env > default.
        self.assertEqual(
            resolve(None, True, 2, extra_args=["--spec-draft-n-max", "5"]).n_max, 5
        )
        self.assertEqual(
            resolve(None, True, 2, env={"LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"}).n_max, 2
        )
        self.assertEqual(
            resolve(None, True, None, env={"LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"}).n_max, 4
        )
        self.assertEqual(
            resolve(
                None, True, None,
                extra_args=["--spec-draft-n-max", "5"],
                env={"LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"},
            ).n_max,
            5,
        )
        # Upstream allows 0 (it only rejects negatives).
        self.assertEqual(resolve(None, True, 0).n_max, 0)
        for bad in (-1, "x"):
            with self.assertRaises(self.coh.CohercerError):
                resolve(None, True, bad)
        with self.assertRaises(self.coh.CohercerError):
            resolve(None, True, None, env={"LLAMA_ARG_SPEC_DRAFT_N_MAX": "-2"})

    def test_effective_spec_types_accumulates_env_and_argv(self) -> None:
        types = self.coh.effective_spec_types(
            ["--spec-type", "ngram", "--spec_type=greedy"],
            {"LLAMA_ARG_SPEC_TYPE": "draft-mtp, ngram"},
        )
        self.assertEqual(types, ("draft-mtp", "ngram", "greedy"))

    def test_resolve_mtp_kv_type_follows_the_draft_flags(self) -> None:
        resolve = self.coh.resolve_mtp_kv_type
        self.assertEqual(resolve(None, {}), "f16")
        # -ctk/-ctv (target) must not leak into the draft context estimate.
        self.assertEqual(resolve(["-ctk", "q8_0", "-ctv", "q8_0"], {}), "f16")
        # Only when both draft sides are narrowed does the estimate narrow.
        self.assertEqual(
            resolve(["--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"], {}),
            "q8_0",
        )
        self.assertEqual(
            resolve(
                [], {
                    "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "q4_0",
                    "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V": "q4_0",
                },
            ),
            "q4_0",
        )
        self.assertEqual(
            resolve(["-ctkd", "q4_0", "-ctvd", "q8_0"], {}), "q8_0"
        )
        self.assertEqual(resolve(["-ctkd", "q4_0"], {}), "f16")

    def test_parser_accepts_the_mtp_flags(self) -> None:
        parser = self.coh.build_parser()
        for sub in ("serve", "preflight"):
            args = parser.parse_args([sub, "--mtp", "--spec-draft-n-max", "2"])
            self.assertTrue(args.mtp, sub)
            self.assertEqual(args.spec_draft_n_max, 2, sub)


if __name__ == "__main__":
    unittest.main()
