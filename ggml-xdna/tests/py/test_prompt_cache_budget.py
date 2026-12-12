"""Tests for the llama-server host prompt cache and context-checkpoint budget.

Prompt-cache bug (2026-12-12, results 16-MTP-DM1): a qwen4-35b llama-server
served ~16 /completion requests plus hundreds of teacher-forced requests and
grew anonymous RAM to 9.886 GiB (smaps) until xdna-memguard killed it on
MemAvailable < 1.5 GiB. Upstream defaults to an 8192 MiB ``--cache-ram`` prompt
cache plus 32 context checkpoints per slot, and cohercer budgeted neither.

Covers:
  * ``resolve_cache_ram``: preset defaults, CLI flag, passthrough
    ``-cram``/``--cache-ram`` and ``LLAMA_ARG_CACHE_RAM`` (never duplicated),
    and unsupported trees (no flag emitted, nothing charged).
  * ``build_serve_command``: exactly one ``--cache-ram`` in argv, from the
    preset, the CLI, or the user passthrough.
  * ``hybrid_kv.estimate_checkpoint`` and ``resolve_ctx_checkpoints``.
  * ``compute_moe_preflight`` / ``_dense_guard_needs``: anon need grows by the
    prompt cache and the checkpoint total.
  * ``serve --dry-run --json`` plan fields (``cache_ram_bytes``,
    ``ctx_checkpoint_bytes``).

Synthetic GGUF headers only, stdlib only, and no subprocess: the tree
capability probe reads ``common/arg.cpp`` or an injected runner.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
REPO_ROOT = GGML_XDNA_ROOT.parent
COHERCER_SCRIPT = GGML_XDNA_ROOT / "scripts" / "cohercer.py"
HYBRID_KV_SCRIPT = GGML_XDNA_ROOT / "scripts" / "hybrid_kv.py"

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
F32, Q8_0 = 0, 8


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _coh():
    return _load_module("cohercer_cli", COHERCER_SCRIPT)


def _hybrid_kv():
    return _load_module("hybrid_kv", HYBRID_KV_SCRIPT)


def _str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(val: object) -> tuple[int, bytes]:
    if isinstance(val, bool):
        return 7, struct.pack("<?", val)
    if isinstance(val, int):
        return 4, struct.pack("<I", val)
    if isinstance(val, str):
        return 8, _str(val)
    if isinstance(val, list):
        elem_type = _value(val[0])[0]
        body = b"".join(_value(item)[1] for item in val)
        return 9, struct.pack("<IQ", elem_type, len(val)) + body
    raise TypeError(type(val))


def _write_gguf(path: Path, metadata: dict, tensors: list[tuple[str, int, list[int]]]) -> Path:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, val in metadata.items():
        vtype, body = _value(val)
        out += _str(key) + struct.pack("<I", vtype) + body
    for name, type_id, dims in tensors:
        out += _str(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", type_id, 0)
    path.write_bytes(bytes(out))
    return path


def _qwen35_metadata(blocks: int = 32) -> dict:
    """qwen35 hybrid: 3 of every 4 block layers are recurrent (GDN)."""
    a = "qwen35"
    return {
        "general.architecture": a,
        "general.name": "Synthetic-Qwen35",
        f"{a}.context_length": 32768,
        f"{a}.block_count": blocks,
        f"{a}.embedding_length": 4096,
        f"{a}.attention.head_count": 32,
        f"{a}.attention.head_count_kv": 8,
        f"{a}.attention.key_length": 128,
        f"{a}.attention.value_length": 128,
        f"{a}.full_attention_interval": 4,
        f"{a}.ssm.conv_kernel": 4,
        f"{a}.ssm.inner_size": 4096,
        f"{a}.ssm.state_size": 128,
        f"{a}.ssm.group_count": 16,
        f"{a}.ssm.time_step_rank": 32,
    }


def _plain_metadata(blocks: int = 8) -> dict:
    """Plain full-attention model: llama-server never creates checkpoints."""
    a = "llama"
    return {
        "general.architecture": a,
        "general.name": "Synthetic-Dense",
        f"{a}.context_length": 32768,
        f"{a}.block_count": blocks,
        f"{a}.embedding_length": 1024,
        f"{a}.attention.head_count": 8,
        f"{a}.attention.head_count_kv": 8,
        f"{a}.attention.key_length": 128,
        f"{a}.attention.value_length": 128,
    }


def _moe_metadata(blocks: int = 4) -> dict:
    return {
        "general.architecture": "synthmoe",
        "general.name": "Synthetic-MoE",
        "synthmoe.context_length": 32768,
        "synthmoe.block_count": blocks,
        "synthmoe.embedding_length": 1024,
        "synthmoe.attention.head_count": 8,
        "synthmoe.attention.head_count_kv": 4,
        "synthmoe.attention.key_length": 128,
        "synthmoe.attention.value_length": 128,
    }


def _moe_tensors(blocks: int = 4) -> list[tuple[str, int, list[int]]]:
    tensors = [("token_embd.weight", F32, [1024, 256])]
    for i in range(blocks):
        tensors.append((f"blk.{i}.ffn_up_exps.weight", F32, [1024, 1024, 64]))
    return tensors


def _has_pair(argv: list[str], flag: str, value: str) -> bool:
    for idx in range(len(argv) - 1):
        if argv[idx] == flag and argv[idx + 1] == value:
            return True
    return False


class PromptCacheResolutionTests(unittest.TestCase):
    """``resolve_cache_ram`` precedence, tree support, and validation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _coh()

    def setUp(self) -> None:
        self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()

    def _supported(self, _argv):
        return 0, "  -cram, --cache-ram N    set the maximum cache size in MiB\n", ""

    def _unsupported(self, _argv):
        return 0, "  -c, --ctx-size N\n", ""

    def test_preset_defaults(self) -> None:
        for key, expected in (
            ("qwen4-35b", 1024),
            ("inkling", 1024),
            ("27b", 0),
            ("9b", 512),
            ("9b-npu", 512),
        ):
            with self.subTest(preset=key):
                self.assertEqual(self.coh.PRESETS[key]["cache_ram_mib"], expected)
                plan = self.coh.resolve_cache_ram(
                    self.coh.PRESETS[key], None, llama_server=Path("llama-server"),
                    extra_args=[], env={}, runner=self._supported,
                )
                self.assertEqual(plan.mib, expected)
                self.assertEqual(plan.source, "preset")
                self.assertTrue(plan.emit)
                self.assertEqual(plan.bytes, expected * MIB)

    def test_no_preset_uses_cohercer_default(self) -> None:
        plan = self.coh.resolve_cache_ram(
            None, None, llama_server=Path("llama-server"), extra_args=[], env={},
            runner=self._supported,
        )
        self.assertEqual(plan.mib, self.coh.CACHE_RAM_DEFAULT_MIB)
        self.assertEqual(plan.source, "default")
        self.assertTrue(plan.emit)

    def test_unsupported_tree_emits_nothing(self) -> None:
        plan = self.coh.resolve_cache_ram(
            self.coh.PRESETS["qwen4-35b"], None, llama_server=Path("llama-server"),
            extra_args=[], env={}, runner=self._unsupported,
        )
        self.assertIsNone(plan.mib)
        self.assertEqual(plan.source, "unsupported")
        self.assertFalse(plan.emit)
        self.assertEqual(plan.bytes, 0)

    def test_missing_server_emits_nothing(self) -> None:
        plan = self.coh.resolve_cache_ram(
            self.coh.PRESETS["inkling"], None, llama_server=None, extra_args=[], env={}
        )
        self.assertFalse(plan.emit)
        self.assertEqual(plan.bytes, 0)

    def test_passthrough_short_and_long_flags_are_not_duplicated(self) -> None:
        for extra in (["-cram", "256"], ["--cache-ram", "256"], ["--cache_ram=256"]):
            with self.subTest(extra=extra):
                self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()
                plan = self.coh.resolve_cache_ram(
                    self.coh.PRESETS["qwen4-35b"], None, llama_server=Path("llama-server"),
                    extra_args=list(extra), env={}, runner=self._supported,
                )
                self.assertEqual(plan.mib, 256)
                self.assertEqual(plan.source, "extra_arg")
                self.assertFalse(plan.emit)
                self.assertEqual(plan.bytes, 256 * MIB)

    def test_env_value_is_used_but_not_duplicated(self) -> None:
        plan = self.coh.resolve_cache_ram(
            self.coh.PRESETS["qwen4-35b"], None, llama_server=Path("llama-server"),
            extra_args=[], env={"LLAMA_ARG_CACHE_RAM": "384"}, runner=self._supported,
        )
        self.assertEqual(plan.mib, 384)
        self.assertEqual(plan.source, "env")
        self.assertFalse(plan.emit)
        self.assertEqual(plan.bytes, 384 * MIB)

    def test_passthrough_wins_over_env_and_cli(self) -> None:
        plan = self.coh.resolve_cache_ram(
            self.coh.PRESETS["inkling"], 768, llama_server=Path("llama-server"),
            extra_args=["-cram", "128"], env={"LLAMA_ARG_CACHE_RAM": "384"},
            runner=self._supported,
        )
        self.assertEqual(plan.mib, 128)
        self.assertEqual(plan.source, "extra_arg")
        self.assertFalse(plan.emit)

    def test_cli_flag_is_emitted_and_overrides_env(self) -> None:
        plan = self.coh.resolve_cache_ram(
            self.coh.PRESETS["inkling"], 768, llama_server=Path("llama-server"),
            extra_args=[], env={"LLAMA_ARG_CACHE_RAM": "384"}, runner=self._supported,
        )
        self.assertEqual(plan.mib, 768)
        self.assertEqual(plan.source, "cli")
        self.assertTrue(plan.emit)

    def test_negative_and_garbage_values_are_refused(self) -> None:
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_cache_ram(
                None, -1, llama_server=Path("llama-server"), extra_args=[], env={},
                runner=self._supported,
            )
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_cache_ram(
                None, None, llama_server=Path("llama-server"), extra_args=["-cram", "lots"],
                env={}, runner=self._supported,
            )

    def test_source_tree_probe_reads_common_arg_cpp(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_tree_") as td:
            tree = Path(td) / "llama.cpp-qwen4"
            (tree / "common").mkdir(parents=True)
            (tree / "build" / "bin").mkdir(parents=True)
            server = tree / "build" / "bin" / "llama-server"
            server.write_text("", encoding="utf-8")
            (tree / "common" / "arg.cpp").write_text(
                '{"-cram", "--cache-ram"}, "N",\n', encoding="utf-8"
            )
            # Source has the flag but the built binary/libs do not: stale build.
            self.assertFalse(self.coh.detect_cache_ram_flag(server))
            self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()
            (tree / "build" / "bin" / "libllama-common.so").write_bytes(b"ELF {--cache-ram} stub")
            self.assertTrue(self.coh.detect_cache_ram_flag(server))
            self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()
            (tree / "common" / "arg.cpp").write_text('{"-c", "--ctx-size"}, "N",\n', encoding="utf-8")
            self.assertFalse(self.coh.detect_cache_ram_flag(server))

    def test_binary_without_sources_is_scanned_for_the_flag(self) -> None:
        binary = self._make_binary()
        self.assertTrue(self.coh.detect_cache_ram_flag(binary))
        self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()
        binary.write_bytes(b"ELF stub with -c and --ctx-size only" * 1000)
        self.assertFalse(self.coh.detect_cache_ram_flag(binary))

    def _make_binary(self) -> Path:
        td = tempfile.TemporaryDirectory(prefix="cohercer_bin_")
        self.addCleanup(td.cleanup)
        path = Path(td.name) / "bin" / "llama-server"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"ELF stub\x00-cram, --cache-ram N\x00" * 1000)
        return path

    def test_detection_is_cached_per_binary(self) -> None:
        calls: list[list[str]] = []

        def runner(argv):
            calls.append(argv)
            return self._supported(argv)

        server = Path("/opt/none/llama-server")
        self.assertTrue(self.coh.detect_cache_ram_flag(server, runner))
        self.assertTrue(self.coh.detect_cache_ram_flag(server, runner))
        self.assertEqual(len(calls), 1)

    def test_ctx_checkpoints_resolution(self) -> None:
        self.assertEqual(self.coh.resolve_ctx_checkpoints(None, extra_args=[], env={}), 32)
        preset = dict(self.coh.PRESETS["qwen4-35b"], ctx_checkpoints=8)
        self.assertEqual(self.coh.resolve_ctx_checkpoints(preset, extra_args=[], env={}), 8)
        self.assertEqual(
            self.coh.resolve_ctx_checkpoints(
                preset, extra_args=["--ctx-checkpoints=0"], env={}
            ),
            0,
        )
        self.assertEqual(
            self.coh.resolve_ctx_checkpoints(
                None, extra_args=["-ctxcp", "4"], env={}
            ),
            4,
        )
        self.assertEqual(
            self.coh.resolve_ctx_checkpoints(
                None, extra_args=[], env={"LLAMA_ARG_CTX_CHECKPOINTS": "6"}
            ),
            6,
        )
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_ctx_checkpoints(None, extra_args=["-ctxcp", "-2"], env={})


class ServeCommandCacheRamTests(unittest.TestCase):
    """``build_serve_command`` emits exactly one ``--cache-ram``."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _coh()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _argv(self, **kw) -> list[str]:
        env = kw.pop("env", None)
        return self.coh.build_serve_command(
            "llama-server", "m.gguf", "b.so", self.tmp, 99, 1024, env=env, **kw
        )["argv"]

    def test_preset_value_is_emitted(self) -> None:
        argv = self._argv(cache_ram_mib=1024, env={})
        self.assertTrue(_has_pair(argv, "--cache-ram", "1024"))
        self.assertEqual(argv.count("--cache-ram"), 1)

    def test_zero_is_emitted_explicitly(self) -> None:
        argv = self._argv(cache_ram_mib=0, env={})
        self.assertTrue(_has_pair(argv, "--cache-ram", "0"))

    def test_absent_value_emits_nothing(self) -> None:
        self.assertNotIn("--cache-ram", self._argv(env={}))

    def test_passthrough_short_and_long_flags_are_not_duplicated(self) -> None:
        for extra in (["-cram", "256"], ["--cache-ram", "256"], ["--cache-ram=256"]):
            with self.subTest(extra=extra):
                argv = self._argv(cache_ram_mib=1024, extra_args=list(extra), env={})
                hits = sum(
                    1 for token in argv
                    for flag in ("-cram", "--cache-ram")
                    if token == flag or token.startswith(flag + "=")
                )
                self.assertEqual(hits, 1, argv)

    def test_env_setting_is_not_overridden(self) -> None:
        argv = self._argv(cache_ram_mib=1024, env={"LLAMA_ARG_CACHE_RAM": "384"})
        self.assertNotIn("--cache-ram", argv)


class CheckpointEstimatorTests(unittest.TestCase):
    """``hybrid_kv.estimate_checkpoint`` mirrors the PARTIAL_ONLY state layout."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _coh()
        cls.hk = _hybrid_kv()

    def test_qwen35_recurrent_state_is_sized_per_layer(self) -> None:
        meta = _qwen35_metadata(32)
        est = self.hk.estimate_checkpoint(meta, "q8_0")
        # 24 recurrent layers: conv 3*(4096 + 2*16*128) + ssm 128*4096, F32.
        per_layer = (3 * (4096 + 2 * 16 * 128) + 128 * 4096) * 4
        self.assertEqual(est["recurrent_layers"], 24)
        self.assertEqual(est["recurrent_bytes"], 24 * per_layer)
        self.assertEqual(est["swa_bytes"], 0)
        self.assertEqual(est["total_bytes"], 24 * per_layer)
        self.assertEqual(self.coh.estimate_ctx_checkpoint_bytes(meta, "q8_0"), 24 * per_layer)

    def test_plain_attention_has_no_checkpoints(self) -> None:
        meta = _plain_metadata()
        self.assertEqual(self.hk.estimate_checkpoint(meta)["total_bytes"], 0)
        self.assertEqual(self.coh.estimate_ctx_checkpoint_bytes(meta), 0)

    def test_swa_window_kv_is_sized(self) -> None:
        meta = {
            "general.architecture": "swa",
            "swa.block_count": 4,
            "swa.embedding_length": 512,
            "swa.attention.head_count": 8,
            "swa.attention.head_count_kv": 2,
            "swa.attention.key_length": 64,
            "swa.attention.value_length": 64,
            "swa.attention.sliding_window": 256,
            "swa.attention.sliding_window_pattern": [True, False, True, False],
        }
        est = self.hk.estimate_checkpoint(meta, "q8_0")
        expected = 2 * int(math.ceil(256 * 2 * (64 + 64) * 34.0 / 32.0))
        self.assertEqual(est["swa_layers"], 2)
        self.assertEqual(est["swa_bytes"], expected)
        self.assertEqual(est["total_bytes"], expected)

    def test_unreadable_state_falls_back_to_the_constant(self) -> None:
        # Recurrent layers but no ssm dimensions: the estimator refuses and the
        # caller charges the documented conservative constant.
        meta = dict(_qwen35_metadata(8))
        for key in list(meta):
            if ".ssm." in key:
                del meta[key]
        self.assertEqual(
            self.coh.estimate_ctx_checkpoint_bytes(meta),
            self.coh.CTX_CHECKPOINT_FALLBACK_BYTES,
        )


class AnonymousNeedTests(unittest.TestCase):
    """The preflight and guard charge the cache and checkpoints to anon RAM."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _coh()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_moe_preflight_anon_need_grows_by_cache_and_checkpoints(self) -> None:
        gguf = self.coh.read_gguf_model_tensors(
            _write_gguf(self.tmp / "m.gguf", _moe_metadata(4), _moe_tensors(4))
        )
        base = self.coh.compute_moe_preflight(
            gguf, 4096, "q8_0", 64 * GIB, 64 * GIB, no_host=True,
        )
        charged = self.coh.compute_moe_preflight(
            gguf, 4096, "q8_0", 64 * GIB, 64 * GIB, no_host=True,
            cache_ram_bytes=1024 * MIB, ctx_checkpoints=0,
        )
        self.assertEqual(base["cache_ram_bytes"], 0)
        self.assertEqual(base["ctx_checkpoint_bytes"], 0)
        self.assertEqual(charged["cache_ram_bytes"], 1024 * MIB)
        self.assertEqual(charged["cache_ram_mib"], 1024)
        for key in ("rows",):
            for lo, hi in zip(base["rows"], charged["rows"]):
                self.assertEqual(hi["anon_need_bytes"] - lo["anon_need_bytes"], 1024 * MIB)
                self.assertEqual(hi["gtt_need_bytes"], lo["gtt_need_bytes"])

    def test_moe_preflight_sizes_checkpoints_from_the_header(self) -> None:
        gguf = self.coh.read_gguf_model_tensors(
            _write_gguf(self.tmp / "m.gguf", _moe_metadata(4), _moe_tensors(4))
        )
        report = self.coh.compute_moe_preflight(
            gguf, 4096, "q8_0", 64 * GIB, 64 * GIB, no_host=True, ctx_checkpoints=32,
        )
        # The synthetic MoE arch has no recurrent/SWA state, so checkpoints are 0.
        self.assertEqual(report["ctx_checkpoints"], 32)
        self.assertEqual(report["ctx_checkpoint_bytes"], 0)
        self.assertEqual(report["ctx_checkpoint_each_bytes"], 0)

    def test_moe_checkpoint_budget_scales_with_parallel_slots(self) -> None:
        gguf = self.coh.read_gguf_model_tensors(
            _write_gguf(self.tmp / "p.gguf", _moe_metadata(4), _moe_tensors(4))
        )
        reports = {}
        with mock.patch.object(self.coh, "estimate_ctx_checkpoint_bytes", return_value=10 * MIB):
            for slots in (1, 3):
                reports[slots] = self.coh.compute_moe_preflight(
                    gguf, 4096, "q8_0", 64 * GIB, 64 * GIB, no_host=True,
                    ctx_checkpoints=4, parallel=slots,
                )
        self.assertEqual(reports[1]["ctx_checkpoint_bytes"], 4 * 10 * MIB)
        self.assertEqual(reports[3]["ctx_checkpoint_bytes"], 3 * 4 * 10 * MIB)
        self.assertEqual(reports[3]["ctx_checkpoints"], 4)  # per-slot count

    def test_dense_guard_need_grows_by_cache_ram(self) -> None:
        model = _write_gguf(self.tmp / "d.gguf", _plain_metadata(8), [])
        gtt_base, anon_base = self.coh._dense_guard_needs(
            model, ngl=99, ctx=1024, kv_type="q8_0", mem_avail=64 * GIB,
        )
        gtt_chg, anon_chg = self.coh._dense_guard_needs(
            model, ngl=99, ctx=1024, kv_type="q8_0", mem_avail=64 * GIB,
            prompt_cache_bytes=512 * MIB, ctx_checkpoint_bytes=64 * MIB,
        )
        self.assertEqual(gtt_base, gtt_chg)
        self.assertEqual(anon_chg - anon_base, (512 + 64) * MIB)


class ServePlanCacheFieldsTests(unittest.TestCase):
    """``serve --dry-run --json`` reports and emits the prompt-cache budget."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _coh()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.model = _write_gguf(
            self.tmp / "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf", _qwen35_metadata(32), []
        )
        tree = self.tmp / "llama.cpp-inkling"
        (tree / "common").mkdir(parents=True)
        (tree / "build" / "bin").mkdir(parents=True)
        self.server = tree / "build" / "bin" / "llama-server"
        self.server.write_text("", encoding="utf-8")
        # Shared builds keep the option table in libllama-common beside the exe.
        (tree / "build" / "bin" / "libllama-common.so").write_bytes(b"ELF {--cache-ram} stub")
        (tree / "common" / "arg.cpp").write_text(
            '{"-cram", "--cache-ram"}, "N",\n', encoding="utf-8"
        )
        self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()
        self.addCleanup(self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear)
        self.addCleanup(os.environ.pop, "LLAMA_ARG_CACHE_RAM", None)
        self.addCleanup(os.environ.pop, "LLAMA_ARG_CTX_CHECKPOINTS", None)
        self.addCleanup(os.environ.pop, "LLAMA_ARG_N_CPU_MOE", None)
        self.addCleanup(os.environ.pop, "LLAMA_ARG_CPU_MOE", None)

    def _plan(self, *extra: str) -> tuple[int, dict, str]:
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(self.server, Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "read_mem_available_bytes", return_value=20 * GIB),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = self.coh.main([
                "serve", "--preset", "9b", "--model", str(self.model),
                "--dry-run", "--json", *extra,
            ])
        return rc, (json.loads(out.getvalue()) if rc == 0 else {}), err.getvalue()

    def test_plan_checkpoint_bytes_scale_with_parallel(self) -> None:
        rc1, one, err1 = self._plan()
        rc2, two, err2 = self._plan("--parallel", "2")
        self.assertEqual((rc1, rc2), (0, 0), err1 + err2)
        self.assertGreater(one["ctx_checkpoint_bytes"], 0)
        self.assertEqual(two["ctx_checkpoint_bytes"], 2 * one["ctx_checkpoint_bytes"])
        rc3, three, err3 = self._plan("--extra-arg=-np", "--extra-arg=3")
        if rc3 == 0:
            self.assertEqual(three["ctx_checkpoint_bytes"], 3 * one["ctx_checkpoint_bytes"])

    def test_plan_reports_cache_and_checkpoint_bytes(self) -> None:
        rc, plan, err = self._plan()
        self.assertEqual(rc, 0, err)
        self.assertTrue(_has_pair(plan["argv"], "--cache-ram", "512"))
        self.assertEqual(plan["cache_ram_mib"], 512)
        self.assertEqual(plan["cache_ram_bytes"], 512 * MIB)
        self.assertEqual(plan["cache_ram_source"], "preset")
        each = self.coh.estimate_ctx_checkpoint_bytes(_qwen35_metadata(32), "q8_0")
        self.assertGreater(each, 0)
        # The 9b preset pins 8 checkpoints and emits the flag.
        self.assertEqual(plan["ctx_checkpoints"], 8)
        self.assertTrue(_has_pair(plan["argv"], "--ctx-checkpoints", "8"))
        self.assertEqual(plan["ctx_checkpoint_each_bytes"], each)
        self.assertEqual(plan["ctx_checkpoint_bytes"], 8 * each)
        self.assertTrue(any("host prompt cache" in n for n in plan["notices"]), plan["notices"])

    def test_guard_anon_need_includes_the_cache_budget(self) -> None:
        rc, plan, err = self._plan()
        self.assertEqual(rc, 0, err)
        charged = plan["guard"]["anon_need_bytes"]
        rc0, plan0, err0 = self._plan("--cache-ram", "0", "--extra-arg=--ctx-checkpoints=0")
        self.assertEqual(rc0, 0, err0)
        bare = plan0["guard"]["anon_need_bytes"]
        self.assertEqual(charged - bare, 512 * MIB + plan["ctx_checkpoint_bytes"])
        self.assertTrue(_has_pair(plan0["argv"], "--cache-ram", "0"))
        self.assertEqual(plan0["ctx_checkpoints"], 0)
        self.assertEqual(plan0["ctx_checkpoint_bytes"], 0)

    def test_passthrough_cache_is_used_in_the_budget_and_not_duplicated(self) -> None:
        rc, plan, err = self._plan("--extra-arg=-cram", "--extra-arg", "256")
        self.assertEqual(rc, 0, err)
        self.assertEqual(plan["argv"].count("--cache-ram") + plan["argv"].count("-cram"), 1)
        self.assertTrue(_has_pair(plan["argv"], "-cram", "256"))
        self.assertEqual(plan["cache_ram_mib"], 256)
        self.assertEqual(plan["cache_ram_source"], "extra_arg")
        self.assertEqual(plan["cache_ram_bytes"], 256 * MIB)

    def test_env_cache_is_used_in_the_budget_and_not_duplicated(self) -> None:
        with mock.patch.dict(os.environ, {"LLAMA_ARG_CACHE_RAM": "320"}):
            rc, plan, err = self._plan()
        self.assertEqual(rc, 0, err)
        self.assertNotIn("--cache-ram", plan["argv"])
        self.assertEqual(plan["cache_ram_mib"], 320)
        self.assertEqual(plan["cache_ram_source"], "env")
        self.assertEqual(plan["cache_ram_bytes"], 320 * MIB)

    def test_unsupported_tree_gets_no_flag(self) -> None:
        (self.tmp / "llama.cpp-inkling" / "common" / "arg.cpp").write_text(
            '{"-c", "--ctx-size"}, "N",\n', encoding="utf-8"
        )
        self.coh._CACHE_RAM_FLAG_SUPPORT_CACHE.clear()
        rc, plan, err = self._plan()
        self.assertEqual(rc, 0, err)
        self.assertNotIn("--cache-ram", plan["argv"])
        self.assertIsNone(plan["cache_ram_mib"])
        self.assertEqual(plan["cache_ram_bytes"], 0)
        self.assertEqual(plan["cache_ram_source"], "unsupported")


if __name__ == "__main__":
    unittest.main()
