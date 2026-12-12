"""Tests for the cohercer MoE ``--n-cpu-moe`` memory preflight.

Uses tiny synthetic GGUF headers (tensor infos only, no weight data) plus a fake
amdgpu sysfs tree and fake /proc/meminfo. Never starts llama-server.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

GGML_XDNA_ROOT = Path(__file__).resolve().parents[2]
COHERCER_SCRIPT = GGML_XDNA_ROOT / "scripts" / "cohercer.py"

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
F32, Q8_0, Q5_K, NVFP4 = 0, 8, 13, 40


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


def _moe_metadata(blocks: int = 4) -> dict:
    return {
        "general.architecture": "synthmoe",
        "general.name": "Synth-MoE",
        "synthmoe.block_count": blocks,
        "synthmoe.embedding_length": 256,
        "synthmoe.attention.head_count": 4,
        "synthmoe.attention.head_count_kv": 2,
        "synthmoe.attention.key_length": 64,
        "synthmoe.attention.value_length": 64,
    }


def _inkling_kv_metadata() -> dict:
    a = "inkling2_loop"
    return {
        "general.architecture": a,
        f"{a}.block_count": 24,
        f"{a}.embedding_length": 2304,
        f"{a}.attention.head_count": [24] * 24,
        f"{a}.attention.head_count_kv": [8] * 24,
        f"{a}.attention.key_length": 128,
        f"{a}.attention.value_length": 128,
        f"{a}.attention.sliding_window": 1024,
        f"{a}.attention.sliding_window_pattern": [i % 6 != 5 for i in range(24)],
        f"{a}.loop.start": 6,
        f"{a}.loop.end": 18,
        f"{a}.loop.count": 3,
    }


def _moe_tensors(blocks: int = 4) -> list[tuple[str, int, list[int]]]:
    """1 GiB of dense weights plus exactly 1 GiB of f32 experts per block (header only)."""
    tensors = [("token_embd.weight", F32, [1024, GIB // 4096])]
    for i in range(blocks):
        tensors.append((f"blk.{i}.ffn_up_exps.weight", F32, [1024, 1024, 256]))
    return tensors


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        env = mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": str(self.tmp / "state")})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("LLAMA_ARG_N_CPU_MOE", None)
        os.environ.pop("LLAMA_ARG_CPU_MOE", None)

    def _model(self, blocks: int = 4) -> Path:
        return _write_gguf(self.tmp / "synth-moe.gguf", _moe_metadata(blocks), _moe_tensors(blocks))

    def _gguf(self, blocks: int = 4) -> dict:
        return self.coh.read_gguf_model_tensors(self._model(blocks))

    def _fake_host(self, gtt_free: int, mem_available: int):
        """Patch live readers to use a fake amdgpu sysfs card and meminfo file."""
        dev = self.tmp / "drm" / "card0" / "device"
        dev.mkdir(parents=True, exist_ok=True)
        (dev / "vendor").write_text("0x1002\n")
        (dev / "mem_info_gtt_total").write_text(f"{gtt_free + GIB}\n")
        (dev / "mem_info_gtt_used").write_text(f"{GIB}\n")
        meminfo = self.tmp / "meminfo"
        meminfo.write_text(f"MemTotal: {64 * MIB} kB\nMemAvailable: {mem_available // 1024} kB\n")
        found = self.coh.find_amdgpu_drm_device(self.tmp / "drm")
        real_meminfo = self.coh.read_proc_meminfo
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(self.coh, "find_amdgpu_drm_device", return_value=found))
        stack.enter_context(
            mock.patch.object(self.coh, "read_proc_meminfo", lambda: real_meminfo(meminfo))
        )
        return stack

    def _main(self, argv: list[str], *, systemd_available: bool = True) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(self.coh.subprocess, "Popen", side_effect=AssertionError("must not launch")),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=systemd_available),
        ):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = self.coh.main(argv)
        return rc, out.getvalue(), err.getvalue()


class GgufTensorReaderTests(_Base):
    def test_block_quantized_byte_sizes(self) -> None:
        size = self.coh.ggml_tensor_nbytes
        self.assertEqual(size(NVFP4, [64]), 36)
        self.assertEqual(size(NVFP4, [128, 3, 2]), 2 * 36 * 6)
        self.assertEqual(size(Q8_0, [32]), 34)
        for type_id, expected in ((12, 144), (13, 176), (14, 210)):  # Q4_K, Q5_K, Q6_K
            self.assertEqual(size(type_id, [256]), expected)
        for type_id, expected in ((0, 40), (1, 20), (30, 20)):  # F32, F16, BF16
            self.assertEqual(size(type_id, [10]), expected)

    def test_unknown_type_and_partial_block_raise(self) -> None:
        with self.assertRaises(self.coh.GgufMetadataError):
            self.coh.ggml_tensor_nbytes(99, [64])
        with self.assertRaises(self.coh.GgufMetadataError):
            self.coh.ggml_tensor_nbytes(NVFP4, [65])

    def test_tensor_table_is_opt_in(self) -> None:
        path = _write_gguf(self.tmp / "m.gguf", _moe_metadata(), [("blk.0.x.weight", NVFP4, [128, 2])])
        self.assertNotIn("tensors", self.coh.parse_gguf_metadata(path))
        tensor = self.coh.parse_gguf_metadata(path, with_tensors=True)["tensors"][0]
        self.assertEqual(
            (tensor["name"], tensor["type"], tensor["dims"], tensor["nbytes"]),
            ("blk.0.x.weight", "nvfp4", [128, 2], 144),
        )

    def test_long_per_layer_arrays_are_kept(self) -> None:
        meta = _moe_metadata(80)
        meta["synthmoe.attention.head_count_kv"] = [2] * 80
        meta["synthmoe.attention.sliding_window_pattern"] = [True] * 80
        parsed = self.coh.parse_gguf_metadata(_write_gguf(self.tmp / "long.gguf", meta, []))
        self.assertEqual(len(parsed["metadata"]["synthmoe.attention.head_count_kv"]), 80)
        self.assertEqual(len(parsed["metadata"]["synthmoe.attention.sliding_window_pattern"]), 80)

    def test_split_files_merge_tensor_tables(self) -> None:
        _write_gguf(self.tmp / "s-00001-of-00002.gguf", _moe_metadata(), [("a", F32, [8])])
        _write_gguf(self.tmp / "s-00002-of-00002.gguf", {}, [("b", F32, [16])])
        merged = self.coh.read_gguf_model_tensors(self.tmp / "s-00001-of-00002.gguf")
        self.assertEqual([t["nbytes"] for t in merged["tensors"]], [32, 64])

    def test_expert_matching_follows_llama_regex(self) -> None:
        names = {
            "blk.1.ffn_up_exps.weight": 1,
            "blk.1.ffn_gate_up_exps.scale": 2,
            "blk.11.ffn_down_exps.weight": 4,
            "blk.1.ffn_gate_chexps.weight": 8,
            "blk.1.ffn_gate_inp.weight": 16,
            "blk.1.attn_q.weight": 32,
        }
        got = self.coh.moe_expert_bytes_by_layer([{"name": n, "nbytes": s} for n, s in names.items()])
        self.assertEqual(got, {1: 11, 11: 4})


class KvEstimateTests(_Base):
    def test_dense_kv_formula(self) -> None:
        meta = _moe_metadata()
        kv = self.coh.compute_kv_cache_bytes(meta, ctx=1000, kv_type="f16")
        # llama.cpp pads the cell count to 256.
        self.assertEqual(kv["bytes"], 1024 * 4 * 2 * (64 + 64) * 2)
        q8 = self.coh.compute_kv_cache_bytes(meta, ctx=1000, kv_type="q8_0")
        self.assertEqual(q8["bytes"], math.ceil(1024 * 4 * 2 * 128 * 34 / 32))

    def test_sliding_window_cells_follow_llama(self) -> None:
        meta = _moe_metadata()
        meta["synthmoe.attention.sliding_window"] = 100
        meta["synthmoe.attention.sliding_window_pattern"] = [True, True, True, False]
        per_cell = 2 * 128 * 2
        run = self.coh.compute_kv_cache_bytes
        # pad(min(4096, 100 + 512), 256) = 768
        kv = run(meta, ctx=4096, kv_type="f16")
        self.assertEqual(kv["bytes"], (3 * 768 + 4096) * per_cell)
        self.assertEqual((kv["swa_slots"], kv["full_slots"], kv["swa_tokens"]), (3, 1, 768))
        # Split streams: 2 x 2048 base cells, 2 x 768 window cells.
        split = run(meta, ctx=4096, kv_type="f16", parallel=2)
        self.assertEqual(split["bytes"], 2 * (3 * 768 + 2048) * per_cell)
        # Unified: one stream, window x sequences + ubatch.
        uni = run(meta, ctx=4096, kv_type="f16", parallel=8, kv_unified=True)
        self.assertEqual(uni["bytes"], (3 * 1536 + 4096) * per_cell)
        full = run(meta, ctx=4096, kv_type="f16", swa_full=True)
        self.assertEqual(full["bytes"], 4 * 4096 * per_cell)

    def test_inkling_kv_matches_logged_buffers(self) -> None:
        meta = _inkling_kv_metadata()
        run = self.coh.compute_kv_cache_bytes
        # "KV buffer size" lines, bench/inkling/logs/diag_*.log, ctx 32768 q8_0.
        np4 = run(meta, ctx=32768, kv_type="q8_0", parallel=4, kv_unified=True)
        self.assertEqual((np4["slots"], np4["full_slots"], np4["swa_slots"]), (48, 8, 40))
        self.assertEqual((np4["full_bytes"], np4["swa_bytes"]), (544 * MIB, int(382.5 * MIB)))
        np1 = run(meta, ctx=32768, kv_type="q8_0")
        self.assertEqual((np1["full_bytes"], np1["swa_bytes"]), (544 * MIB, int(127.5 * MIB)))
        part = run(meta, ctx=32768, kv_type="q8_0", ngl=32)
        # diag_sched2_ngl32.log: CPU 136.00 + 47.81 MiB.
        self.assertAlmostEqual(part["cpu_bytes"] / MIB, 136.0 + 47.81, delta=0.01)

    def test_missing_pattern_assumes_full_context(self) -> None:
        meta = _moe_metadata()
        meta["synthmoe.attention.sliding_window"] = 100
        kv = self.coh.compute_kv_cache_bytes(meta, ctx=1000, kv_type="f16")
        self.assertEqual(kv["swa_slots"], 0)

    def test_inkling_loop_counts_one_cache_per_layer_visit(self) -> None:
        meta = {k.replace("synthmoe", "inkling2_loop"): v for k, v in _moe_metadata().items()}
        meta.update({
            "general.architecture": "inkling2_loop",
            "inkling2_loop.loop.start": 1,
            "inkling2_loop.loop.end": 3,
            "inkling2_loop.loop.count": 3,
            "inkling2_loop.attention.head_count_kv": [2, 2, 4, 2],
            "inkling2_loop.attention.sliding_window": 10,
            "inkling2_loop.attention.sliding_window_pattern": [True, False, True, True],
        })
        kv = self.coh.compute_kv_cache_bytes(meta, ctx=1024, kv_type="f16", ubatch=246)
        # Slots: 0,1,2,3 then (1,2) twice more. Layer 1 is the only full-context layer.
        expected = (256 * 2 + 1024 * 2 + 256 * 4 + 256 * 2 + 2 * (1024 * 2 + 256 * 4)) * 128 * 2
        self.assertEqual((kv["slots"], kv["full_slots"], kv["swa_slots"]), (8, 3, 5))
        self.assertEqual(kv["bytes"], expected)

    def test_ctx_budget_accepts_per_layer_head_arrays(self) -> None:
        meta = _moe_metadata()
        meta["synthmoe.attention.head_count"] = [4, 4, 4, 4]
        meta["synthmoe.attention.head_count_kv"] = [2, 2, 2, 2]
        budget = self.coh.compute_ctx_budget(
            meta, gtt_total_bytes=GIB, mem_total_bytes=GIB, mem_available_bytes=GIB, file_size_bytes=MIB
        )
        self.assertEqual(budget["model"]["head_count_kv"], 2)


class MoeSelectionTests(_Base):
    """``no_host`` experts leave GTT for RAM, so the selected N depends on free GTT."""

    def _run(self, gtt: int | None, ram: int | None, **kw) -> dict:
        kw.setdefault("no_host", True)
        return self.coh.compute_moe_preflight(
            self._gguf(), ctx=1024, kv_type="q8_0", gtt_free_bytes=gtt, mem_available_bytes=ram, **kw
        )

    def test_need_formulas(self) -> None:
        report = self._run(64 * GIB, 64 * GIB)
        row = report["rows"][3]
        self.assertEqual(len(report["rows"]), 5)
        self.assertEqual(row["expert_override_bytes"], 3 * GIB)
        self.assertEqual((row["vulkan0_bytes"], row["vulkan_host_bytes"], row["cpu_bytes"]), (GIB, 0, 4 * GIB))
        # 4 GiB weights minus 3 overridden experts = 1 GiB Vulkan0, plus KV and the
        # 1 GiB compute margin (Q6/Q7 raised it from 0.5 GiB; see the header comment
        # on MOE_COMPUTE_MARGIN_BYTES).
        self.assertEqual(row["gtt_need_bytes"], GIB + report["kv"]["bytes"] + report["compute_margin_bytes"])
        self.assertEqual(
            row["gtt_need_bytes"], GIB + report["kv"]["bytes"] + GIB,
            "GTT need = Vulkan0 1 GiB + KV + 1 GiB compute margin",
        )
        self.assertEqual(row["ram_need_bytes"], 4 * GIB + GIB // 2)
        self.assertEqual(report["selected_n"], 0)

    def test_host_buffer_keeps_overridden_experts_in_gtt(self) -> None:
        report = self._run(64 * GIB, 64 * GIB, no_host=False)
        # Q1 places input layer token_embd (1 GiB) on CPU; 3 overridden experts (3 GiB) sit in Vulkan_Host.
        self.assertEqual(report["rows"][3]["vulkan_host_bytes"], 3 * GIB)
        self.assertEqual(report["rows"][3]["cpu_bytes"], 1 * GIB)
        self.assertEqual(len({r["gtt_need_bytes"] for r in report["rows"]}), 1)
        self.assertTrue(any("frees no memory" in n for n in report["notes"]))

    def test_picks_smallest_fitting_n(self) -> None:
        report = self._run(3 * GIB, 8 * GIB)
        # Each N frees exactly 1 GiB of experts from Vulkan0. GTT need at N = (4-N) GiB
        # Vulkan0 + ~1 MiB KV + 1 GiB compute margin, so N=2 asks for 3.001 GiB > 3 GiB
        # and N=3 (1 GiB + 1 GiB + KV) is the smallest that fits the 3 GiB free GTT.
        self.assertEqual(report["selected_n"], 3)
        self.assertTrue(report["fits"])
        self.assertFalse(report["rows"][2]["fits"])
        self.assertTrue(report["rows"][3]["fits"])
        self.assertIn("Selected: --n-cpu-moe 3", self.coh.format_moe_preflight(report))

    def test_no_fit_reports_closest(self) -> None:
        report = self._run(2 * GIB, 2 * GIB)
        self.assertIsNone(report["selected_n"])
        self.assertFalse(report["fits"])
        self.assertIn(report["best_effort_n"], range(5))
        text = self.coh.format_moe_preflight(report)
        self.assertIn("NO N FITS", text)
        self.assertIn("GTT+RAM short", text)

    def test_explicit_override_wins_and_warns(self) -> None:
        report = self._run(3 * GIB, 8 * GIB, explicit_n=0)
        self.assertFalse(report["fits"])
        self.assertEqual(report["explicit"]["n_cpu_moe"], 0)
        self.assertTrue(any("does not fit" in w for w in report["warnings"]))
        every = self._run(3 * GIB, 8 * GIB, explicit_n=self.coh.CPU_MOE_ALL)
        self.assertEqual(every["explicit"]["n_cpu_moe"], 4)
        self.assertTrue(every["fits"])

    def test_gtt_and_ram_share_physical_memory(self) -> None:
        # Each limit holds alone, but the sum exceeds MemAvailable.
        # Row 0: GTT need = 4 GiB Vulkan0 + 1 GiB compute margin + KV (~5.001 GiB) <= 6 GiB,
        # RAM need = 1 GiB CPU token_embd + 0.5 GiB RAM margin = 1.5 GiB <= 6 GiB, but
        # GTT + RAM = ~6.5 GiB > 6 GiB MemAvailable.
        report = self._run(6 * GIB, 6 * GIB)
        self.assertIsNone(report["selected_n"])
        row = report["rows"][0]
        self.assertEqual((row["gtt_short_bytes"], row["ram_short_bytes"]), (0, 0))
        self.assertGreater(row["shared_short_bytes"], 0)

    def test_mmap_weights_are_not_hard_ram(self) -> None:
        report = self._run(64 * GIB, 3 * GIB, mmap=True, explicit_n=2)
        row = report["explicit"]
        self.assertEqual(row["file_backed_bytes"], 3 * GIB)
        self.assertEqual(row["ram_need_bytes"], GIB // 2)
        self.assertTrue(any("page cache" in w for w in report["warnings"]))

    def test_unreadable_limits_are_reported(self) -> None:
        report = self._run(None, None)
        self.assertEqual(report["selected_n"], 0)
        self.assertEqual(len(report["warnings"]), 2)

    def test_dense_model_not_applicable(self) -> None:
        path = _write_gguf(self.tmp / "dense.gguf", _moe_metadata(), [("blk.0.ffn_up.weight", F32, [8])])
        report = self.coh.compute_moe_preflight(
            self.coh.read_gguf_model_tensors(path), 1024, "q8_0", GIB, GIB
        )
        self.assertEqual(report, {"applicable": False})


class PlacementTests(_Base):
    TENSORS = [
        {"name": "token_embd.weight", "type": "q8_0", "nbytes": 1},
        {"name": "output.weight", "type": "q8_0", "nbytes": 2},
        {"name": "blk.0.ffn_up_exps.weight", "type": "nvfp4", "nbytes": 100},
        {"name": "blk.0.ffn_up_exps.scale", "type": "f32", "nbytes": 4},
        {"name": "blk.1.ffn_up_exps.weight", "type": "q5_k", "nbytes": 1000},
        {"name": "blk.1.attn_q.weight", "type": "q8_0", "nbytes": 10},
    ]

    def _place(self, n: int, **kw) -> tuple[int, int, int]:
        out = self.coh.place_moe_tensors(self.TENSORS, n, n_slots=2, **kw)
        return out["vulkan0"], out["vulkan_host"], out["cpu"]

    def test_stock_build_keeps_scaled_nvfp4_on_cpu(self) -> None:
        self.assertEqual(self._place(0), (1012, 1, 104))
        self.assertEqual(self._place(1), (1012, 1, 104))
        self.assertEqual(self._place(2), (12, 1001, 104))

    def test_patched_build_offloads_scaled_nvfp4(self) -> None:
        self.assertEqual(self._place(0, vulkan_nvfp4_scale=True), (1116, 1, 0))
        self.assertEqual(self._place(2, vulkan_nvfp4_scale=True), (12, 1105, 0))
        self.assertEqual(self._place(2, vulkan_nvfp4_scale=True, no_host=True), (12, 0, 1105))

    def test_partial_offload_and_mmap(self) -> None:
        # ngl=2 of 2 slots: slot 0 stays on the CPU list, slot 1 and output offload.
        self.assertEqual(self._place(0, ngl=2), (1012, 1, 104))
        self.assertEqual(self._place(0, ngl=0), (0, 1013, 104))
        self.assertEqual(self._place(0, ngl=0, mmap=True), (0, 0, 1117))

    def test_xdna_takes_supported_cpu_list_weights_first(self) -> None:
        kw = {"xdna_types": self.coh.XDNA_WEIGHT_TYPES}
        keys = ("vulkan0", "vulkan_host", "xdna_host", "cpu")

        def place(n: int, **extra) -> tuple[int, ...]:
            out = self.coh.place_moe_tensors(self.TENSORS, n, n_slots=2, **kw, **extra)
            return tuple(out[k] for k in keys)

        self.assertEqual(place(0), (1012, 1, 0, 104))
        # q5_k experts leave GTT; q8_0 token_embd stays; scaled NVFP4 stays on CPU.
        self.assertEqual(place(2), (12, 1, 1000, 104))
        self.assertEqual(place(2, no_host=True), (12, 0, 1000, 105))
        self.assertEqual(place(2, mmap=True), (12, 0, 1000, 105))

    def test_xdna_bytes_count_as_ram_not_gtt(self) -> None:
        meta = _moe_metadata(2)
        tensors = [(f"blk.{i}.ffn_up_exps.weight", Q5_K, [256, 1024, 4096]) for i in range(2)]
        gguf = self.coh.read_gguf_model_tensors(_write_gguf(self.tmp / "q5.gguf", meta, tensors))
        size = gguf["tensors"][0]["nbytes"]
        off = self.coh.compute_moe_preflight(gguf, 1024, "q8_0", 64 * GIB, 64 * GIB)
        # D5=0 default: ACCEL does not claim MUL_MAT_ID unless claim_mul_mat_id=True.
        on_default = self.coh.compute_moe_preflight(gguf, 1024, "q8_0", 64 * GIB, 64 * GIB, xdna=True)
        self.assertEqual(on_default["rows"][2]["xdna_host_bytes"], 0)
        self.assertEqual(on_default["rows"][2]["vulkan_host_bytes"], 2 * size)
        on = self.coh.compute_moe_preflight(
            gguf, 1024, "q8_0", 64 * GIB, 64 * GIB, xdna=True, claim_mul_mat_id=True,
        )
        row, base = on["rows"][2], off["rows"][2]
        self.assertEqual((row["xdna_host_bytes"], row["vulkan_host_bytes"]), (2 * size, 0))
        self.assertEqual(base["gtt_need_bytes"] - row["gtt_need_bytes"], 2 * size)
        self.assertEqual(row["ram_need_bytes"] - base["ram_need_bytes"], 2 * size)
        self.assertTrue(any("XDNA_Host" in n for n in on["notes"]))
        # N=1 moves one expert to XDNA_Host (RAM), leaving one expert on Vulkan0:
        # GTT need = size (one expert) + 1 GiB compute margin + KV. Free GTT is set
        # just above that, so N=1 is the smallest fit; N=0 keeps both experts on
        # Vulkan0 (2 * size + 1 GiB margin) and does not fit.
        tight = self.coh.compute_moe_preflight(
            gguf, 1024, "q8_0", GIB + size + MIB * 4, 64 * GIB, xdna=True, claim_mul_mat_id=True,
        )
        self.assertEqual(tight["selected_n"], 1)
        self.assertLessEqual(tight["rows"][1]["gtt_need_bytes"], tight["gtt_free_bytes"])
        self.assertGreater(tight["rows"][0]["gtt_need_bytes"], tight["gtt_free_bytes"])

    def test_xdna_active_needs_an_enabled_plugin(self) -> None:
        so = self.tmp / "libggml-xdna.so"
        self.assertFalse(self.coh.xdna_backend_active(so))
        so.write_text("")
        with mock.patch.dict(os.environ, {"GGML_XDNA_DISABLE": "0"}):
            self.assertTrue(self.coh.xdna_backend_active(so))
        with mock.patch.dict(os.environ, {"GGML_XDNA_DISABLE": "1"}):
            self.assertFalse(self.coh.xdna_backend_active(so))

    def test_probe_checks_the_source_marker(self) -> None:
        tree = self.tmp / "llama"
        (tree / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders").mkdir(parents=True)
        (tree / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").write_text("")
        # A real build tree has its own ggml/src/ggml-vulkan output directory.
        (tree / "build" / "ggml" / "src" / "ggml-vulkan").mkdir(parents=True)
        server = tree / "build" / "bin" / "llama-server"
        self.assertFalse(self.coh.probe_vulkan_nvfp4_scale(server)[0])
        (tree / self.coh.VULKAN_NVFP4_SCALE_MARKER).write_text("")
        self.assertTrue(self.coh.probe_vulkan_nvfp4_scale(server)[0])
        self.assertFalse(self.coh.probe_vulkan_nvfp4_scale(None)[0])
        self.assertFalse(self.coh.probe_vulkan_nvfp4_scale(self.tmp / "bin" / "llama-server")[0])


INKLING = Path.home() / "models" / "Inkling-2-Mini-UD-Q4_K_M.gguf"


@unittest.skipUnless(INKLING.is_file(), "local Inkling-2-Mini GGUF not present")
class InklingCalibrationTests(_Base):
    """Header-only check against ``model buffer size`` lines in bench/inkling/logs."""

    def _place(self, n: int, **kw) -> list[float]:
        tensors = self.coh.read_gguf_model_tensors(INKLING)["tensors"]
        out = self.coh.place_moe_tensors(tensors, n, n_slots=48, **kw)
        return [out[key] / MIB for key in ("vulkan0", "vulkan_host", "cpu")]

    def _assert_mib(self, got: list[float], want: tuple[float, float, float], delta: float = 0.02) -> None:
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, delta=delta)

    def test_serve_buffers_with_xdna(self) -> None:
        def place(n: int, types: frozenset) -> tuple[list[float], float]:
            tensors = self.coh.read_gguf_model_tensors(INKLING)["tensors"]
            out = self.coh.place_moe_tensors(tensors, n, n_slots=48, ngl=99, xdna_types=types)
            return [out[k] / MIB for k in ("vulkan0", "vulkan_host", "cpu")], out["xdna_host"] / MIB

        # diag_cohercer_ncmoe24.log: that plugin build also claimed q8_0 experts.
        logged = self.coh.XDNA_WEIGHT_TYPES | {"q8_0"}
        got, xdna = place(24, logged)
        self._assert_mib(got, (1266.30, 469.31, 10935.02))
        self.assertAlmostEqual(xdna, 3159.00, delta=0.02)
        # Current source rejects q8_0: ffn_down (4 x 344.25) falls through to Vulkan_Host.
        got, xdna = place(24, self.coh.XDNA_WEIGHT_TYPES)
        self._assert_mib(got, (1266.30, 469.31 + 1377.00, 10935.02))
        self.assertAlmostEqual(xdna, 1782.00, delta=0.02)
        for n in (0, 14):
            got, xdna = place(n, self.coh.XDNA_WEIGHT_TYPES)
            self._assert_mib(got, (4425.30, 469.31, 10935.02))
            self.assertEqual(xdna, 0)

    def test_stock_buffers(self) -> None:
        """Without ggml-xdna (the llama-bench runs)."""
        for n in (0, 7, 14):
            self._assert_mib(self._place(n, ngl=99), (4425.30, 469.31, 10935.02))
        self._assert_mib(self._place(24, ngl=99), (1266.30, 469.31 + 3159.00, 10935.02))
        # The split run logs 0.35 MiB more Vulkan_Host than the GGUF tensors hold.
        self._assert_mib(self._place(0, ngl=32), (3838.45, 1056.50, 10935.02), delta=0.4)


class HostReaderTests(_Base):
    def test_picks_amdgpu_card_and_skips_others(self) -> None:
        root = self.tmp / "drm"
        for name, vendor, total in (
            ("card0", "0x10de", 99), ("card1", "0x1002", 10), ("card2", "0x1002", 20),
        ):
            dev = root / name / "device"
            dev.mkdir(parents=True)
            (dev / "vendor").write_text(vendor + "\n")
            (dev / "mem_info_gtt_total").write_text(f"{total}\n")
        (root / "card1-DP-1" / "device").mkdir(parents=True)
        self.assertEqual(self.coh.find_amdgpu_drm_device(root), root / "card2" / "device")
        self.assertIsNone(self.coh.find_amdgpu_drm_device(self.tmp / "absent"))

    def test_run_preflight_uses_free_gtt_and_mem_available(self) -> None:
        model = self._model()
        with self._fake_host(3 * GIB, 8 * GIB):
            report = self.coh.run_moe_preflight(model, ctx=1024, kv_type="q8_0", no_host=True)
        self.assertEqual(report["gtt_free_bytes"], 3 * GIB)
        self.assertEqual(report["mem_available_bytes"], 8 * GIB)
        # Same arithmetic as test_picks_smallest_fitting_n: with a 1 GiB compute margin
        # N=2 needs 3.001 GiB GTT (> the 3 GiB free) and N=3 is the smallest fit.
        self.assertEqual(report["selected_n"], 3)

    def test_run_preflight_caps_gtt_at_memguard_stop_line(self) -> None:
        # _fake_host reports total = free + 1 GiB used. 11 GiB free means a 12 GiB GTT pool,
        # but the fit must use the 10.88 GiB stop line: 10.88 - 1 = 9.88 GiB usable.
        model = self._model()
        with self._fake_host(11 * GIB, 8 * GIB):
            report = self.coh.run_moe_preflight(model, ctx=1024, kv_type="q8_0", no_host=True)
        self.assertEqual(report["gtt_free_bytes"], self.coh.GTT_STOP_BYTES - GIB)
        self.assertEqual(self.coh.GTT_STOP_BYTES, int(10.88 * GIB))


class CpuMoeArgumentTests(_Base):
    def test_parse_user_flags(self) -> None:
        parse = self.coh.parse_user_cpu_moe
        self.assertIsNone(parse(["--threads", "8"]))
        self.assertEqual(parse(["--n-cpu-moe", "3"]), 3)
        self.assertEqual(parse(["-ncmoe", "2", "--n_cpu_moe=5"]), 5)
        self.assertEqual(parse(["--cpu-moe"]), self.coh.CPU_MOE_ALL)
        self.assertEqual(parse([], env={"LLAMA_ARG_N_CPU_MOE": "7"}), 7)
        for bad in (["--n-cpu-moe"], ["--n-cpu-moe", "x"], ["--n-cpu-moe", "-2"]):
            with self.assertRaises(self.coh.CohercerError):
                parse(bad)

    def _argv(self, **kw) -> list[str]:
        return self.coh.build_serve_command("llama-server", "m.gguf", "b.so", self.tmp, 99, 1024, **kw)["argv"]

    def test_build_serve_command(self) -> None:
        self.assertNotIn("--n-cpu-moe", self._argv())
        argv = self._argv(n_cpu_moe=4)
        self.assertEqual(argv[argv.index("--n-cpu-moe") + 1], "4")
        argv = self._argv(n_cpu_moe=4, extra_args=["--n-cpu-moe", "1"])
        self.assertEqual(argv.count("--n-cpu-moe"), 1)
        self.assertEqual(argv[argv.index("--n-cpu-moe") + 1], "1")
        self.assertNotIn("--n-cpu-moe", self._argv(n_cpu_moe=4, extra_args=["--cpu-moe"]))

    def test_op_offload_false_emits_no_op_offload(self) -> None:
        # Q7: --no-op-offload lifts pp512 228.6 vs 197.4 t/s at N=8 with equal tg, so
        # qwen4-35b declares op_offload=False. The flag is emitted only for False.
        self.assertNotIn("--no-op-offload", self._argv())
        self.assertNotIn("--no-op-offload", self._argv(op_offload=True))
        self.assertIn("--no-op-offload", self._argv(op_offload=False))
        self.assertIn("--no-op-offload", self._argv(op_offload=self.coh.PRESETS["qwen4-35b"]["op_offload"]))
        # Only qwen4-35b opts into it; every other preset leaves op-offload on.
        self.assertIs(self.coh.PRESETS["qwen4-35b"]["op_offload"], False)
        for key in ("27b", "9b", "9b-npu", "inkling"):
            self.assertIsNot(self.coh.PRESETS[key].get("op_offload"), False, key)


class PreflightCliTests(_Base):
    def _serve(self, *extra: str) -> tuple[int, dict, str]:
        model = self._model()
        with self._fake_host(3 * GIB, 8 * GIB):
            rc, out, err = self._main(
                ["serve", "--model", str(model), "--ctx", "1024", "--dry-run", "--json",
                 "--extra-arg=--no-host", *extra]
            )
        return rc, json.loads(out) if rc == 0 else {}, err

    def test_preflight_exit_codes(self) -> None:
        model = str(self._model())
        with self._fake_host(3 * GIB, 8 * GIB):
            rc, out, _ = self._main(["preflight", "--model", model, "--no-host"])
            self.assertEqual(rc, 0)
            self.assertIn("Selected: --n-cpu-moe 3", out)
            self.assertIn("probe:", out)
            rc, out, _ = self._main(["preflight", "--model", model, "--no-host", "--n-cpu-moe", "0", "--json"])
            self.assertEqual(rc, 2)
            self.assertEqual(json.loads(out)["explicit_n"], 0)
        with self._fake_host(GIB, GIB):
            rc, out, _ = self._main(["preflight", "--model", model])
        self.assertEqual(rc, 2)
        self.assertIn("NO N FITS", out)

    def test_preflight_json_carries_toolchain_notices(self) -> None:
        model = str(self._model())
        notice = "llama_tree=qwen4: fallback notice"

        def fake_select(preset, repo_root, notices=None, load_xdna=None):
            if notices is not None:
                notices.append(notice)
            return Path("llama-server"), Path("libggml-xdna.so")

        with self._fake_host(3 * GIB, 8 * GIB), mock.patch.object(
            self.coh, "select_serve_toolchain", side_effect=fake_select
        ):
            rc, out, _ = self._main(["preflight", "--model", model, "--no-host", "--json"])
        self.assertEqual(rc, 0)
        report = json.loads(out)
        self.assertEqual(report["toolchain_notices"], [notice])
        self.assertEqual(report["llama_server"], "llama-server")

    def test_serve_dry_run_adds_selected_n(self) -> None:
        rc, plan, err = self._serve()
        self.assertEqual(rc, 0, err)
        argv = plan["argv"]
        self.assertEqual(argv[argv.index("--n-cpu-moe") + 1], "3")
        self.assertEqual(plan["moe_preflight"]["selected_n"], 3)
        self.assertIn("MoE preflight", err)
        self.assertFalse((self.tmp / "state").exists())

    def test_serve_explicit_flag_and_passthrough_override(self) -> None:
        for extra in (["--n-cpu-moe", "1"], ["--", "--n-cpu-moe", "1"]):
            rc, plan, err = self._serve(*extra)
            self.assertEqual(rc, 0, err)
            self.assertEqual(plan["argv"].count("--n-cpu-moe"), 1)
            self.assertEqual(plan["argv"][plan["argv"].index("--n-cpu-moe") + 1], "1")
            self.assertIn("does not fit", err)

    def test_serve_rejects_duplicate_override(self) -> None:
        rc, _, err = self._serve("--n-cpu-moe", "1", "--", "--n-cpu-moe", "2")
        self.assertEqual(rc, 1)
        self.assertIn("once", err)

    def test_passthrough_context_changes_estimate(self) -> None:
        rc, plan, err = self._serve("--", "-c", "2048")
        self.assertEqual(rc, 0, err)
        self.assertEqual(plan["moe_preflight"]["ctx"], 2048)

    def _resolve(self, **kw) -> tuple[int | None, dict, str]:
        model = self._model()
        values = dict(
            n_cpu_moe=None, extra_arg=["--no-host"], parallel=1, ubatch=512, force=False,
            dry_run=False, strict_preflight=False, assume_vulkan_nvfp4_scale=False,
        )
        values.update(kw)
        err = io.StringIO()
        with self._fake_host(GIB, GIB), contextlib.redirect_stderr(err):
            n, report = self.coh._resolve_serve_cpu_moe(
                argparse.Namespace(**values), model, ngl=99, ctx=1024, kv_type="q8_0"
            )
        return n, report, err.getvalue()

    def test_serve_warns_and_proceeds_when_nothing_fits(self) -> None:
        n, report, err = self._resolve()
        self.assertFalse(report["fits"])
        self.assertEqual(n, report["best_effort_n"] or None)
        self.assertIn("may still work", err)

    def test_explicit_n_is_kept_when_it_does_not_fit(self) -> None:
        n, report, _ = self._resolve(n_cpu_moe=1)
        self.assertEqual((n, report["explicit_n"]), (1, 1))

    def test_strict_preflight_refuses_unless_forced(self) -> None:
        for kw in ({}, {"n_cpu_moe": 1}):
            with self.assertRaisesRegex(self.coh.CohercerError, "strict-preflight"):
                self._resolve(strict_preflight=True, **kw)
        self.assertIn("may still work", self._resolve(strict_preflight=True, force=True)[2])
        self.assertIn("would refuse", self._resolve(strict_preflight=True, dry_run=True)[2])

    def test_strict_serve_exits_nonzero(self) -> None:
        model = str(self._model())
        with self._fake_host(GIB, GIB):
            rc, _, err = self._main(["serve", "--model", model, "--strict-preflight"])
        self.assertEqual(rc, 1)
        self.assertIn("Preflight MoE memory check failed", err)

    def test_passthrough_offload_settings_reach_the_estimate(self) -> None:
        rc, plan, err = self._serve(
            "--assume-vulkan-nvfp4-scale",
            "--extra-arg=-ngl", "--extra-arg=2", "--extra-arg=-np", "--extra-arg=-1",
            "--extra-arg=--load-mode", "--extra-arg=mmap",
        )
        self.assertEqual(rc, 0, err)
        report = plan["moe_preflight"]
        self.assertEqual(
            (report["ngl"], report["parallel"], report["mmap"], report["no_host"], report["vulkan_nvfp4_scale"]),
            (2, 4, True, True, True),
        )

    def test_passthrough_cache_types_are_sized(self) -> None:
        for flag_value, sized in (("bf16", "bf16"), ("f32", "f32"), ("iq4_nl", "f16")):
            rc, plan, err = self._serve("--", "-ctk", flag_value)
            self.assertEqual(rc, 0, err)
            self.assertEqual(plan["moe_preflight"]["kv_type"], sized)

    def test_inkling_preset_selects_matching_binary_and_backend(self) -> None:
        for name in ("llama.cpp", "llama.cpp-inkling"):
            bin_dir = self.tmp / name / "build" / "bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "llama-server").write_text("")
        os.environ.pop("LLAMA_CPP_DIR", None)
        os.environ.pop("GGML_BACKEND_PATH", None)
        os.environ["HOME"] = str(self.tmp)
        repo = self.coh.get_repo_root()
        select = self.coh.select_serve_toolchain
        server, backend = select(self.coh.PRESETS["inkling"], repo)
        self.assertEqual(server, self.tmp / "llama.cpp-inkling" / "build" / "bin" / "llama-server")
        self.assertEqual(backend, repo / "ggml-xdna" / "build-v3" / "libggml-xdna.so")
        server, backend = select(self.coh.PRESETS["9b"], repo)
        self.assertEqual(server, self.tmp / "llama.cpp" / "build" / "bin" / "llama-server")
        self.assertEqual(backend, repo / "ggml-xdna" / "build" / "libggml-xdna.so")

        model = str(self._model())
        with self._fake_host(5 * GIB, 9 * GIB):
            rc, out, err = self._main(
                ["serve", "--preset", "inkling", "--model", model, "--dry-run", "--json"]
            )
        self.assertEqual(rc, 0, err)
        plan = json.loads(out)
        self.assertTrue(any("llama.cpp-inkling" in arg for arg in plan["argv"]))
        self.assertIn("build-v3", plan["env"]["GGML_BACKEND_PATH"])
        self.assertEqual(plan["env"]["GGML_XDNA_CLAIM_MUL_MAT_ID"], "0")
        self.assertIn("-fit", plan["argv"])
        self.assertEqual(plan["argv"][plan["argv"].index("-fit") + 1], "off")

        os.environ["LLAMA_CPP_DIR"] = str(self.tmp / "llama.cpp")
        os.environ["GGML_BACKEND_PATH"] = "/custom/backend.so"
        server, backend = select(self.coh.PRESETS["inkling"], repo)
        self.assertEqual(server, self.tmp / "llama.cpp" / "build" / "bin" / "llama-server")
        self.assertEqual(backend, Path("/custom/backend.so"))

    def test_preset_glob_ignores_mmproj(self) -> None:
        (self.tmp / "mmproj-Inkling-2-Mini-F16.gguf").write_bytes(b"x")
        self.assertIsNone(self.coh._find_preset_gguf(self.coh.PRESETS["inkling"], [self.tmp]))


class ServeModeRoutingTests(_Base):
    """Unknown ``--model`` GGUFs pick the memory check from their header."""

    def _dense_model(self) -> Path:
        meta = {k.replace("synthmoe", "llama"): v for k, v in _moe_metadata().items()}
        meta["general.architecture"] = "llama"
        return _write_gguf(
            self.tmp / "dense.gguf", meta, [("blk.0.ffn_up.weight", F32, [8])]
        )

    def test_unknown_moe_gguf_uses_moe_preflight(self) -> None:
        model = self._model()
        report = {"applicable": True, "fits": True, "selected_n": 2, "best_effort_n": 2}
        with (
            mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=(2, report)) as moe,
            mock.patch.object(
                self.coh, "check_serve_memory_preflight",
                side_effect=AssertionError("dense check must not run for a MoE GGUF"),
            ),
            self._fake_host(3 * GIB, 8 * GIB),
        ):
            rc, out, err = self._main(["serve", "--model", str(model), "--ctx", "1024", "--dry-run", "--json"])
        self.assertEqual(rc, 0, err)
        moe.assert_called_once()
        self.assertEqual(json.loads(out)["moe_preflight"]["selected_n"], 2)

    def test_unknown_dense_gguf_uses_dense_check(self) -> None:
        model = self._dense_model()
        with (
            mock.patch.object(
                self.coh, "check_serve_memory_preflight",
                side_effect=self.coh.CohercerError("dense-check-called"),
            ) as dense,
            mock.patch.object(
                self.coh, "_resolve_serve_cpu_moe",
                side_effect=AssertionError("MoE preflight must not run for a dense GGUF"),
            ),
        ):
            rc, _, err = self._main(["serve", "--model", str(model), "--ctx", "1024"])
        self.assertEqual(rc, 1)
        dense.assert_called_once()
        self.assertIn("dense-check-called", err)

    def test_is_moe_model_mode_follows_preset_then_header(self) -> None:
        self.assertFalse(self.coh.is_moe_model_mode(self.coh.PRESETS["9b"], self._model()))
        self.assertTrue(self.coh.is_moe_model_mode(self.coh.PRESETS["inkling"], self._dense_model()))
        self.assertTrue(self.coh.is_moe_model_mode(None, self._model()))
        self.assertFalse(self.coh.is_moe_model_mode(None, self._dense_model()))
        self.assertFalse(self.coh.is_moe_model_mode(None, None))


class InklingMmapPresetTests(_Base):
    """V3-P2: the inkling preset carries the Qwen4 load-mode block."""

    QWEN4_LOAD_KEYS = ("load_mode", "lazy_mode", "no_repack", "fit", "requires_mmap")

    def test_preset_declares_the_qwen4_load_mode_block(self) -> None:
        inkling = self.coh.PRESETS["inkling"]
        self.assertEqual(inkling["load_mode"], "mmap")
        self.assertEqual(inkling["lazy_mode"], "on")
        self.assertIs(inkling["no_repack"], True)
        self.assertEqual(inkling["fit"], "off")
        self.assertIs(inkling["requires_mmap"], True)
        # Same keys, same values as the Qwen4 preset block.
        qwen4 = self.coh.PRESETS["qwen4-35b"]
        for key in self.QWEN4_LOAD_KEYS:
            self.assertEqual(inkling[key], qwen4[key], key)

    def test_preflight_and_serve_both_use_mmap_placement(self) -> None:
        preset = self.coh.PRESETS["inkling"]
        captured: dict = {}

        def _fake_run(model_path, **kwargs):
            captured.update(kwargs)
            return {
                "applicable": True, "fits": True, "selected_n": 0, "best_effort_n": 0,
                "notes": [], "warnings": [],
            }

        with (
            mock.patch.object(
                self.coh, "resolve_model_and_preset",
                return_value=(self.tmp / "fake.gguf", preset),
            ),
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(Path("llama-server"), Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "run_moe_preflight", side_effect=_fake_run),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc = self.coh.main(["preflight", "--preset", "inkling", "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(captured["mmap"])
        self.assertEqual(captured["lazy_mode"], "on")
        self.assertFalse(captured["repack"])

        argv = self.coh.build_serve_command(
            "llama-server", "m.gguf", "b.so", self.tmp, 99, 32768,
            moe=True,
            load_mode=preset["load_mode"],
            lazy_mode=preset["lazy_mode"],
            no_repack=preset["no_repack"],
            fit=preset["fit"],
        )["argv"]
        for flag, val in (("-lm", "mmap"), ("-lzm", "on"), ("-fit", "off")):
            self.assertEqual(argv[argv.index(flag) + 1], val)
        self.assertIn("-nr", argv)

    def test_mmap_placement_moves_experts_out_of_gtt(self) -> None:
        model = str(self._model())
        with self._fake_host(64 * GIB, 64 * GIB):
            mmap = self.coh.compute_moe_preflight(
                self.coh.read_gguf_model_tensors(model), 1024, "q8_0", 64 * GIB, 64 * GIB,
                mmap=True, no_host=True, lazy_mode="on", repack=False, explicit_n=2,
            )
            anon = self.coh.compute_moe_preflight(
                self.coh.read_gguf_model_tensors(model), 1024, "q8_0", 64 * GIB, 64 * GIB,
                mmap=False, no_host=False, explicit_n=2,
            )
        self.assertGreater(mmap["explicit"]["file_backed_bytes"], 0)
        self.assertEqual(mmap["explicit"]["vulkan_host_bytes"], 0)
        self.assertEqual(mmap["explicit"]["cpu_repack_anon_bytes"], 0)
        self.assertEqual(anon["explicit"]["vulkan_host_bytes"], 2 * GIB)
        self.assertLess(mmap["explicit"]["gtt_need_bytes"], anon["explicit"]["gtt_need_bytes"])

    def test_serve_refuses_a_no_fit_inkling_launch_unless_forced(self) -> None:
        model = str(self._model())
        for extra in ([], ["--force"]):
            with self.subTest(extra=extra):
                with self._fake_host(GIB, GIB):
                    rc, _, err = self._main(
                        ["serve", "--preset", "inkling", "--model", model, "--dry-run", *extra]
                    )
                self.assertEqual(rc, 1 if not extra else 0, err)
                if not extra:
                    self.assertIn("shortfall", err)

    def test_requires_mmap_preset_keeps_rule6_guard(self) -> None:
        for extra in (["--extra-arg=--no-mmap"], ["--extra-arg=-lm", "--extra-arg=none"]):
            with self.subTest(extra=extra):
                with self._fake_host(64 * GIB, 64 * GIB):
                    rc, _, err = self._main(
                        ["serve", "--preset", "inkling", "--model", str(self._model()),
                         "--dry-run", *extra]
                    )
                self.assertEqual(rc, 1)
                self.assertIn("Rule 6", err)


class Qwen4PreflightTests(_Base):
    """WP-W1: Q1/Q2 preflight routing on Q0 Qwen4 fixtures + MoE preset no-fit refusals."""

    FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

    def _load_fixture(self, filename: str) -> dict:
        data = json.loads((self.FIXTURES_DIR / filename).read_text(encoding="utf-8"))
        data["path"] = str(self.tmp / filename.replace(".header.json", ".gguf"))
        return data

    def test_per_layer_suffixes_preserve_qwen4_arrays_over_64_items(self) -> None:
        meta = _moe_metadata(80)
        meta["synthmoe.attention.recurrent_layers"] = [i % 4 != 3 for i in range(80)]
        meta["synthmoe.attention.compress_ratios"] = [0 if i % 4 != 3 else 4 for i in range(80)]
        parsed = self.coh.parse_gguf_metadata(_write_gguf(self.tmp / "q4_arr.gguf", meta, []))
        self.assertEqual(len(parsed["metadata"]["synthmoe.attention.recurrent_layers"]), 80)
        self.assertEqual(len(parsed["metadata"]["synthmoe.attention.compress_ratios"]), 80)

    def test_qwen4_iq2_m_and_iq3_xxs_preflight_through_q1_and_q2(self) -> None:
        try:
            iq2_m = self._load_fixture("qwen4_35b_a3b_iq2_m.header.json")
            r_iq2 = self.coh.compute_moe_preflight(
                iq2_m,
                ctx=32768,
                kv_type="q8_0",
                gtt_free_bytes=int(10.0 * GIB),
                mem_available_bytes=int(17.5 * GIB),
                ngl=99,
                ubatch=512,
                parallel=1,
                mmap=True,
                lazy_mode="on",
                load_mtp=False,
                repack=False,
                xdna=False,
            )
            self.assertTrue(r_iq2["applicable"])
            self.assertTrue(r_iq2["fits"])
            # With the Q6/Q7 1 GiB compute margin, N=13 needs 10.02 GiB GTT (> the
            # 10 GiB free) and N=14 needs 9.78 GiB (experts + KV + 1 GiB margin <= cap).
            # Measured safe region from WP-Q7 is N>=8 at 4k ctx; the estimate sits above it.
            self.assertEqual(r_iq2["selected_n"], 14)
            self.assertGreaterEqual(r_iq2["selected_n"], 8)
            self.assertEqual(r_iq2["compute_margin_bytes"], GIB)
            self.assertLessEqual(
                r_iq2["rows"][r_iq2["selected_n"]]["gtt_need_bytes"], r_iq2["gtt_free_bytes"],
                "selected N's GTT need (weights + KV + margin) must fit the free GTT cap",
            )
            self.assertGreater(
                r_iq2["rows"][r_iq2["selected_n"] - 1]["gtt_need_bytes"], r_iq2["gtt_free_bytes"],
                "the next smaller N must not fit, so the selection is the smallest",
            )
            self.assertEqual(r_iq2["kv"]["attn_layers"], 10)
            self.assertEqual(r_iq2["kv"]["recurrent_layers"], 30)
            self.assertGreater(r_iq2["kv"]["indexer_bytes"], 0)
            self.assertGreater(r_iq2["kv"]["ple_conv_bytes"], 0)
            row = r_iq2["rows"][r_iq2["selected_n"]]
            self.assertGreater(row["lazy_file_bytes"], 10 * GIB)
            self.assertGreater(row["hot_cpu_file_bytes"], 3 * GIB)
            self.assertEqual(row["xdna_host_bytes"], 0)
            del iq2_m, r_iq2

            iq3_xxs = self._load_fixture("qwen4_35b_a3b_iq3_xxs.header.json")
            r_iq3 = self.coh.compute_moe_preflight(
                iq3_xxs,
                ctx=32768,
                kv_type="q8_0",
                gtt_free_bytes=int(10.0 * GIB),
                mem_available_bytes=int(18.5 * GIB),
                ngl=99,
                ubatch=512,
                parallel=1,
                mmap=True,
                lazy_mode="on",
                load_mtp=False,
                repack=False,
                xdna=False,
            )
            self.assertTrue(r_iq3["fits"])
            # Same 1 GiB margin: N=18 needs 10.06 GiB GTT (> 10 GiB free), N=19 needs
            # 9.77 GiB, so 19 is the smallest fit.
            self.assertEqual(r_iq3["selected_n"], 19)
            self.assertLessEqual(
                r_iq3["rows"][r_iq3["selected_n"]]["gtt_need_bytes"], r_iq3["gtt_free_bytes"]
            )
            self.assertGreater(
                r_iq3["rows"][r_iq3["selected_n"] - 1]["gtt_need_bytes"], r_iq3["gtt_free_bytes"]
            )
            row3 = r_iq3["rows"][r_iq3["selected_n"]]
            self.assertLessEqual(
                row3["gtt_need_bytes"] + row3["anon_need_bytes"] + row3["hot_cpu_file_bytes"],
                int(18.25 * GIB),
            )
            del iq3_xxs, r_iq3
        finally:
            gc.collect()

    def test_inkling_and_qwen4_refuse_no_fit_unless_forced(self) -> None:
        model = str(self._model())
        for preset_key in ("inkling", "qwen4-35b"):
            with self.subTest(preset=preset_key):
                with self._fake_host(GIB, GIB):
                    rc, _, err = self._main(["serve", "--preset", preset_key, "--model", model, "--dry-run"])
                    self.assertEqual(rc, 1)
                    self.assertIn("shortfall", err)
                    # With --force, preflight/guard no-fit is bypassed cleanly in dry-run.
                    rc_force, out_force, err_force = self._main(
                        ["serve", "--preset", preset_key, "--model", model, "--dry-run", "--json", "--force"]
                    )
                    self.assertEqual(rc_force, 0, err_force)
                    self.assertIn("argv", json.loads(out_force))


class MoeCachePreflightTests(_Base):
    """WP-O1: the upstream moe-cache arena is counted in GTT need."""

    def setUp(self) -> None:
        super().setUp()
        self.coh._MOE_CACHE_FLAG_SUPPORT_CACHE.clear()
        self.addCleanup(self.coh._MOE_CACHE_FLAG_SUPPORT_CACHE.clear)

    def _report(self, cache_mib: int, **kw) -> dict:
        kw.setdefault("no_host", True)
        return self.coh.compute_moe_preflight(
            self._gguf(),
            ctx=1024,
            kv_type="q8_0",
            gtt_free_bytes=64 * GIB,
            mem_available_bytes=64 * GIB,
            moe_cache_mib=cache_mib,
            **kw,
        )

    def test_cache_adds_exact_bytes_to_every_row(self) -> None:
        base = self._report(0)
        cached = self._report(960)
        extra = 960 * MIB + 64 * MIB
        self.assertEqual(base["moe_cache_bytes"], 0)
        self.assertEqual(cached["moe_cache_bytes"], extra)
        self.assertEqual(cached["moe_cache_mib"], 960)
        for base_row, cached_row in zip(base["rows"], cached["rows"]):
            self.assertEqual(base_row["moe_cache_bytes"], 0)
            self.assertEqual(cached_row["moe_cache_bytes"], extra)
            self.assertEqual(
                cached_row["gtt_need_bytes"] - base_row["gtt_need_bytes"], extra,
                "the cache adds exactly mib MiB + 64 MiB slack to GTT need",
            )

    def test_cache_shifts_the_selected_n(self) -> None:
        # N=3 needs 1 GiB Vulkan0 + a 1 GiB margin (~2.001 GiB) and fits 2.4 GiB of
        # free GTT. A 400 MiB cache adds 464 MiB, pushing N=3 over the line.
        free = int(2.4 * GIB)
        plain = self.coh.compute_moe_preflight(
            self._gguf(), 1024, "q8_0", free, 8 * GIB, no_host=True,
        )
        cached = self.coh.compute_moe_preflight(
            self._gguf(), 1024, "q8_0", free, 8 * GIB, no_host=True, moe_cache_mib=400,
        )
        self.assertTrue(plain["rows"][3]["fits"])
        self.assertFalse(cached["rows"][3]["fits"])
        self.assertEqual(cached["selected_n"], 4)

    def test_negative_cache_is_rejected(self) -> None:
        with self.assertRaises(self.coh.CohercerError):
            self._report(-1)

    def test_detect_runs_help_once_per_binary(self) -> None:
        server = str(self.tmp / "llama-server")
        calls: list[list[str]] = []

        def runner(argv):
            calls.append(argv)
            return 0, "  --moe-cache-mib N\n  --moe-cache-cpu-share F\n", ""

        self.assertTrue(self.coh.detect_moe_cache_flags(server, runner))
        self.assertTrue(self.coh.detect_moe_cache_flags(server, runner))
        self.assertEqual(calls, [[server, "--help"]])

    def test_detect_requires_both_flags(self) -> None:
        server = str(self.tmp / "llama-server")
        self.assertFalse(
            self.coh.detect_moe_cache_flags(server, lambda _argv: (0, "  --moe-cache-mib N\n", ""))
        )
        self.coh._MOE_CACHE_FLAG_SUPPORT_CACHE.clear()
        self.assertFalse(self.coh.detect_moe_cache_flags(server, lambda _argv: (1, "", "")))
        self.assertFalse(self.coh.detect_moe_cache_flags(None, lambda _argv: (0, "", "")))

    def test_require_refuses_a_tree_without_the_flags(self) -> None:
        preset = self.coh.PRESETS["inkling"]
        server = Path("/home/test/llama.cpp-inkling/build/bin/llama-server")
        with mock.patch.object(
            self.coh, "_moe_cache_flags_from_help", return_value=frozenset()
        ) as detect:
            with self.assertRaises(self.coh.CohercerError) as ctx:
                self.coh.require_moe_cache_flags(server, 960, preset=preset)
            detect.assert_called_once_with(server)
        message = str(ctx.exception)
        self.assertIn("--moe-cache-mib", message)
        self.assertIn("inkling", message)
        # A share request needs the second flag too.
        with mock.patch.object(
            self.coh, "_moe_cache_flags_from_help", return_value=frozenset({"--moe-cache-mib"})
        ):
            with self.assertRaises(self.coh.CohercerError) as ctx_share:
                self.coh.require_moe_cache_flags(server, 960, preset=preset, cpu_share=0.5)
            self.assertIn("--moe-cache-cpu-share", str(ctx_share.exception))
        # mib 0 never probes the binary.
        with mock.patch.object(
            self.coh, "_moe_cache_flags_from_help", side_effect=AssertionError("must not probe")
        ):
            self.coh.require_moe_cache_flags(server, 0, preset=preset)

    def _big_gguf(self, blocks: int = 20) -> dict:
        path = _write_gguf(self.tmp / "big-moe.gguf", _moe_metadata(blocks), _moe_tensors(blocks))
        return self.coh.read_gguf_model_tensors(path)

    def test_pair_search_shape(self) -> None:
        pairs = self.coh.compute_moe_pair_search(
            self._big_gguf(), ctx=1024, kv_type="q8_0", gtt_target_bytes=100 * GIB, no_host=True,
        )
        self.assertTrue(pairs)
        for pair in pairs:
            self.assertEqual(
                set(pair), {"n_cpu_moe", "moe_cache_mib", "gtt_need_bytes", "moe_cache_bytes"}
            )
            self.assertIn(pair["n_cpu_moe"], (10, 14, 18))
            self.assertIn(pair["moe_cache_mib"], (0, 400, 960, 1920))
            self.assertLessEqual(pair["gtt_need_bytes"], 100 * GIB)
        self.assertEqual(
            {pair["moe_cache_mib"] for pair in pairs}, {0, 400, 960, 1920}
        )
        # A tighter target returns a subset of the feasible pairs.
        tight = self.coh.compute_moe_pair_search(
            self._big_gguf(), ctx=1024, kv_type="q8_0", gtt_target_bytes=8 * GIB, no_host=True,
        )
        self.assertLessEqual(len(tight), len(pairs))
        tight_keys = {(p["n_cpu_moe"], p["moe_cache_mib"]) for p in tight}
        for pair in tight:
            self.assertLessEqual(pair["gtt_need_bytes"], 8 * GIB)
        self.assertTrue(tight_keys)

    def test_pair_search_dense_model_is_empty(self) -> None:
        path = _write_gguf(self.tmp / "dense.gguf", _moe_metadata(), [("blk.0.ffn_up.weight", F32, [8])])
        pairs = self.coh.compute_moe_pair_search(
            self.coh.read_gguf_model_tensors(path), ctx=1024, kv_type="q8_0", gtt_target_bytes=GIB,
        )
        self.assertEqual(pairs, [])


class MoeCacheCliTests(_Base):
    """WP-O1: ``--moe-cache-mib`` on the serve/preflight dry-run paths."""

    def setUp(self) -> None:
        super().setUp()
        self.coh._MOE_CACHE_FLAG_SUPPORT_CACHE.clear()
        self.addCleanup(self.coh._MOE_CACHE_FLAG_SUPPORT_CACHE.clear)

    def _serve(self, *extra: str) -> tuple[int, dict, str]:
        model = self._model()
        with (
            self._fake_host(64 * GIB, 64 * GIB),
            mock.patch.object(
                self.coh, "_moe_cache_flags_from_help", return_value=frozenset(self.coh.MOE_CACHE_FLAGS)
            ),
        ):
            rc, out, err = self._main(
                ["serve", "--model", str(model), "--ctx", "1024", "--dry-run", "--json",
                 "--extra-arg=--no-host", *extra]
            )
        return rc, json.loads(out) if rc == 0 else {}, err

    def _argv(self, plan: dict) -> list[str]:
        return plan["argv"]

    def test_serve_argv_carries_cache_flags_only_when_set(self) -> None:
        rc, plan, err = self._serve()
        self.assertEqual(rc, 0, err)
        self.assertNotIn("--moe-cache-mib", self._argv(plan))
        self.assertNotIn("--moe-cache-cpu-share", self._argv(plan))
        self.assertEqual(plan["moe_preflight"]["moe_cache_bytes"], 0)

        rc, plan, err = self._serve("--moe-cache-mib", "960", "--moe-cache-cpu-share", "0.5")
        self.assertEqual(rc, 0, err)
        argv = self._argv(plan)
        self.assertEqual(argv[argv.index("--moe-cache-mib") + 1], "960")
        self.assertEqual(argv[argv.index("--moe-cache-cpu-share") + 1], "0.5")
        self.assertEqual(plan["moe_preflight"]["moe_cache_bytes"], 960 * MIB + 64 * MIB)

    def test_serve_refuses_unsupported_tree(self) -> None:
        model = self._model()
        with (
            self._fake_host(64 * GIB, 64 * GIB),
            mock.patch.object(self.coh, "_moe_cache_flags_from_help", return_value=frozenset()),
        ):
            rc, _, err = self._main(
                ["serve", "--preset", "inkling", "--model", str(model),
                 "--ctx", "1024", "--dry-run", "--moe-cache-mib", "960"]
            )
        self.assertEqual(rc, 1)
        self.assertIn("--moe-cache-mib", err)
        self.assertIn("inkling", err)

    def test_preflight_pair_search_json(self) -> None:
        model = _write_gguf(self.tmp / "big-moe.gguf", _moe_metadata(20), _moe_tensors(20))
        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, err = self._main(
                ["preflight", "--model", str(model), "--no-host", "--json", "--pair-search"]
            )
        self.assertEqual(rc, 0, err)
        pairs = json.loads(out)["pair_search"]
        self.assertTrue(pairs)
        for pair in pairs:
            self.assertIn(pair["n_cpu_moe"], (10, 14, 18))
            self.assertIn(pair["moe_cache_mib"], (0, 400, 960, 1920))
            self.assertLessEqual(pair["gtt_need_bytes"], self.coh.GTT_STOP_BYTES)

    def test_preflight_without_pair_search_has_no_key(self) -> None:
        model = self._model()
        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, err = self._main(["preflight", "--model", str(model), "--no-host", "--json"])
        self.assertEqual(rc, 0, err)
        self.assertNotIn("pair_search", json.loads(out))

    def test_passthrough_cache_equals_and_split_counted_in_gtt_need(self) -> None:
        expected_extra = 1920 * MIB + 64 * MIB
        rc_base, base, err = self._serve()
        self.assertEqual(rc_base, 0, err)
        base_gtt = base["guard"]["gtt_need_bytes"]

        for extra in (
            ("--extra-arg=--moe-cache-mib=1920",),
            ("--extra-arg=--moe-cache-mib", "--extra-arg=1920"),
            ("--", "--moe-cache-mib", "1920"),
        ):
            with self.subTest(extra=extra):
                rc, plan, err = self._serve(*extra)
                self.assertEqual(rc, 0, err)
                self.assertEqual(plan["moe_preflight"]["moe_cache_bytes"], expected_extra)
                self.assertEqual(plan["guard"]["gtt_need_bytes"], base_gtt + expected_extra)

    def test_passthrough_cache_counted_with_explicit_n_and_calibrate(self) -> None:
        expected_extra = 1920 * MIB + 64 * MIB
        _, base_exp, _ = self._serve("--n-cpu-moe", "3")
        rc, plan_exp, err = self._serve("--n-cpu-moe", "3", "--extra-arg=--moe-cache-mib=1920")
        self.assertEqual(rc, 0, err)
        self.assertEqual(plan_exp["moe_preflight"]["moe_cache_bytes"], expected_extra)
        self.assertEqual(
            plan_exp["guard"]["gtt_need_bytes"],
            base_exp["guard"]["gtt_need_bytes"] + expected_extra,
        )

        _, base_cal, _ = self._serve("--guard-calibrate")
        rc, plan_cal, err = self._serve("--guard-calibrate", "--extra-arg=--moe-cache-mib=1920")
        self.assertEqual(rc, 0, err)
        self.assertEqual(plan_cal["moe_preflight"]["moe_cache_bytes"], expected_extra)
        self.assertEqual(
            plan_cal["guard"]["gtt_need_bytes"],
            base_cal["guard"]["gtt_need_bytes"] + expected_extra,
        )

    def test_env_cache_mib_counted_and_argv_overrides_env(self) -> None:
        with mock.patch.dict(os.environ, {"LLAMA_ARG_MOE_CACHE_MIB": "1920"}):
            rc, plan, err = self._serve()
            self.assertEqual(rc, 0, err)
            self.assertEqual(plan["moe_preflight"]["moe_cache_bytes"], 1920 * MIB + 64 * MIB)

            rc, plan_cli, err = self._serve("--moe-cache-mib", "400")
            self.assertEqual(rc, 0, err)
            self.assertEqual(plan_cli["moe_preflight"]["moe_cache_bytes"], 400 * MIB + 64 * MIB)

            rc, plan_extra, err = self._serve("--extra-arg=--moe-cache-mib=400")
            self.assertEqual(rc, 0, err)
            self.assertEqual(plan_extra["moe_preflight"]["moe_cache_bytes"], 400 * MIB + 64 * MIB)

            rc, plan_zero, err = self._serve("--extra-arg=--moe-cache-mib=0")
            self.assertEqual(rc, 0, err)
            self.assertEqual(plan_zero["moe_preflight"]["moe_cache_bytes"], 0)

    def test_passthrough_zero_overrides_preset_and_disables_refusal(self) -> None:
        model = self._model()
        preset_with_cache = dict(self.coh.PRESETS["inkling"], moe_cache_mib=960)
        with (
            self._fake_host(64 * GIB, 64 * GIB),
            mock.patch.dict(self.coh.PRESETS, {"inkling": preset_with_cache}),
            mock.patch.object(self.coh, "_moe_cache_flags_from_help", return_value=frozenset()),
        ):
            rc, out, err = self._main(
                ["serve", "--preset", "inkling", "--model", str(model),
                 "--ctx", "1024", "--dry-run", "--json", "--extra-arg=--moe-cache-mib=0"]
            )
        self.assertEqual(rc, 0, err)
        plan = json.loads(out)
        self.assertEqual(plan["moe_preflight"]["moe_cache_bytes"], 0)

    def test_inkling_refuses_passthrough_only_cache(self) -> None:
        model = self._model()
        for extra in (
            ("--extra-arg=--moe-cache-mib=960",),
            ("--extra-arg=--moe-cache-mib", "--extra-arg=960"),
            ("--", "--moe-cache-mib", "960"),
        ):
            with self.subTest(extra=extra):
                with (
                    self._fake_host(64 * GIB, 64 * GIB),
                    mock.patch.object(self.coh, "_moe_cache_flags_from_help", return_value=frozenset()),
                ):
                    rc, _, err = self._main(
                        ["serve", "--preset", "inkling", "--model", str(model),
                         "--ctx", "1024", "--dry-run", *extra]
                    )
                self.assertEqual(rc, 1)
                self.assertIn("--moe-cache-mib", err)
                self.assertIn("inkling", err)

        with (
            self._fake_host(64 * GIB, 64 * GIB),
            mock.patch.dict(os.environ, {"LLAMA_ARG_MOE_CACHE_MIB": "960"}),
            mock.patch.object(self.coh, "_moe_cache_flags_from_help", return_value=frozenset()),
        ):
            rc, _, err = self._main(
                ["serve", "--preset", "inkling", "--model", str(model), "--ctx", "1024", "--dry-run"]
            )
        self.assertEqual(rc, 1)
        self.assertIn("--moe-cache-mib", err)


class EffectiveResolverTests(_Base):
    """Tests for ``effective_server_setting`` and ``effective_n_cpu_moe``."""

    def test_effective_server_setting_precedence(self) -> None:
        eff = self.coh.effective_server_setting
        # extra_args last wins over cli, preset, and env; supports =V, split, and _ -> -.
        res = eff(
            ("--moe-cache-mib",), ("LLAMA_ARG_MOE_CACHE_MIB",),
            extra_args=["--moe-cache-mib=400", "--moe_cache_mib", "1920"],
            env={"LLAMA_ARG_MOE_CACHE_MIB": "960"},
            cli_value=800,
            preset_value=200,
        )
        self.assertEqual(res, {"value": "1920", "source": "extra_arg"})

        res = eff(
            ("--moe-cache-mib",), ("LLAMA_ARG_MOE_CACHE_MIB",),
            extra_args=[],
            env={"LLAMA_ARG_MOE_CACHE_MIB": "960"},
            cli_value=800,
            preset_value=200,
        )
        self.assertEqual(res, {"value": 800, "source": "cli"})

        res = eff(
            ("--moe-cache-mib",), ("LLAMA_ARG_MOE_CACHE_MIB",),
            extra_args=[],
            env={"LLAMA_ARG_MOE_CACHE_MIB": "960"},
            cli_value=None,
            preset_value=200,
        )
        self.assertEqual(res, {"value": 200, "source": "preset"})

        res = eff(
            ("--moe-cache-mib",), ("LLAMA_ARG_MOE_CACHE_MIB",),
            extra_args=[],
            env={"LLAMA_ARG_MOE_CACHE_MIB": "960"},
            cli_value=None,
            preset_value=None,
        )
        self.assertEqual(res, {"value": "960", "source": "env"})

    def test_effective_n_cpu_moe_cases(self) -> None:
        eff = self.coh.effective_n_cpu_moe
        self.assertIsNone(eff([], {}))
        self.assertEqual(eff(["--n-cpu-moe=5"], {}), 5)
        self.assertEqual(eff(["-ncmoe", "2", "--n_cpu_moe=6"], {}), 6)
        self.assertEqual(eff(["--n-cpu-moe", "3"], {"LLAMA_ARG_N_CPU_MOE": "7"}), 3)
        self.assertEqual(eff([], {"LLAMA_ARG_N_CPU_MOE": "7"}, cli_value=4), 4)
        self.assertEqual(eff([], {"LLAMA_ARG_N_CPU_MOE": "7"}, preset_value=2), 2)
        self.assertEqual(eff([], {"LLAMA_ARG_N_CPU_MOE": "7"}), 7)
        self.assertEqual(eff(["--cpu-moe"], {}), self.coh.CPU_MOE_ALL)
        self.assertEqual(eff(["-cmoe"], {}), self.coh.CPU_MOE_ALL)
        self.assertEqual(eff([], {"LLAMA_ARG_CPU_MOE": "1"}), self.coh.CPU_MOE_ALL)
        self.assertIsNone(eff([], {"LLAMA_ARG_CPU_MOE": "0"}))
        for bad in (["--n-cpu-moe"], ["--n-cpu-moe", "x"], ["--n-cpu-moe", "-1"]):
            with self.assertRaises(self.coh.CohercerError):
                eff(bad, {})


class CpuMoeLayersTests(_Base):
    """WP-L4a: explicit expert-layer sets via ``--cpu-moe-layers`` (``-ot``)."""

    BLOCKS = 22
    EXPERT_BYTES = 256 * 256 * 256 * 4  # 64 MiB per synthetic expert layer

    def _small_model(self, blocks: int = BLOCKS) -> Path:
        tensors = [("token_embd.weight", F32, [64, 64])]
        for layer in range(blocks):
            tensors.append((f"blk.{layer}.ffn_up_exps.weight", F32, [256, 256, 256]))
        return _write_gguf(
            self.tmp / f"small-moe-{blocks}.gguf", _moe_metadata(blocks), tensors
        )

    def _report(self, blocks: int = BLOCKS, **kw) -> dict:
        kw.setdefault("ngl", 99)
        kw.setdefault("mmap", True)
        kw.setdefault("no_host", True)
        return self.coh.compute_moe_preflight(
            self.coh.read_gguf_model_tensors(self._small_model(blocks)),
            ctx=1024,
            kv_type="q8_0",
            gtt_free_bytes=64 * GIB,
            mem_available_bytes=64 * GIB,
            **kw,
        )

    def _serve(self, *extra: str) -> tuple[int, dict, str]:
        model = self._small_model()
        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, err = self._main(
                ["serve", "--model", str(model), "--ctx", "1024", "--dry-run", "--json", *extra]
            )
        return rc, json.loads(out) if rc == 0 else {}, err

    def test_parser_accepts_ranges_and_dedupes(self) -> None:
        parse = self.coh.parse_cpu_moe_layers
        self.assertEqual(parse("10-21"), frozenset(range(10, 22)))
        self.assertEqual(parse("3,5,10-12"), frozenset({3, 5, 10, 11, 12}))
        self.assertEqual(parse("5,5,10-10"), frozenset({5, 10}))
        self.assertEqual(parse(" 3 , 5 "), frozenset({3, 5}))
        self.assertEqual(parse("0-2", max_layer=2), frozenset({0, 1, 2}))

    def test_parser_rejects_bad_specs(self) -> None:
        parse = self.coh.parse_cpu_moe_layers
        for bad in ("", "   ", "a", "10-", "-5", "5-3", "3,,5", "3.5", "1;2"):
            with self.subTest(spec=bad):
                with self.assertRaises(self.coh.CohercerError):
                    parse(bad)
        with self.assertRaises(self.coh.CohercerError):
            parse("0-3", max_layer=2)

    def test_huge_range_is_rejected_before_expansion(self) -> None:
        """WP-L4a review: bounds are validated before any set materialization."""
        started = time.monotonic()
        with self.assertRaises(self.coh.CohercerError) as ctx:
            self.coh.parse_cpu_moe_layers("0-999999999")
        self.assertIn("more than", str(ctx.exception))
        with self.assertRaises(self.coh.CohercerError) as ctx:
            self.coh.parse_cpu_moe_layers("0-999999999999")
        self.assertIn("more than", str(ctx.exception))
        # Model-bounded callers get the out-of-range message instead.
        with self.assertRaises(self.coh.CohercerError) as ctx:
            self.coh.parse_cpu_moe_layers("0-999999999", max_layer=22)
        self.assertIn("out of range", str(ctx.exception))
        self.assertLess(time.monotonic() - started, 2.0)

    def test_serve_rejects_a_huge_layer_range(self) -> None:
        rc, _, err = self._serve("--cpu-moe-layers", "0-999999999")
        self.assertEqual(rc, 1, err)
        self.assertIn("more than", err)

    def test_regex_matches_exactly_the_layer_set(self) -> None:
        pattern = re.compile(
            self.coh.cpu_moe_layers_regex(self.coh.parse_cpu_moe_layers("10-21"))
        )
        for layer in range(22):
            for kind in ("up", "down", "gate"):
                name = f"blk.{layer}.ffn_{kind}_exps.weight"
                self.assertEqual(bool(pattern.fullmatch(name)), 10 <= layer <= 21, name)
        self.assertTrue(pattern.fullmatch("blk.15.ffn_gate_up_exps.weight"))
        for name in (
            "blk.15.ffn_gate_chexps.weight",
            "blk.15.ffn_down_chexps.weight",
            "blk.15.ffn_up_chexps.weight",
        ):
            self.assertTrue(pattern.fullmatch(name), name)
        for name in (
            "blk.9.ffn_up_exps.weight",
            "blk.22.ffn_up_exps.weight",
            "blk.15.ffn_gate_inp.weight",
            "blk.15.ffn_norm_exps.weight",
            "blk.15.ffn_norm_chexps.weight",
            "blk.15.attn_q.weight",
        ):
            self.assertFalse(pattern.fullmatch(name), name)

    def test_layer_set_frees_at_least_the_first_n(self) -> None:
        report = self._report(cpu_moe_layers=frozenset(range(10, 22)))
        self.assertEqual(report["cpu_moe_layers"], list(range(10, 22)))
        row = report["layer_set"]
        self.assertIsNotNone(row)
        self.assertEqual(row["layers"], list(range(10, 22)))
        self.assertEqual(row["expert_override_bytes"], 12 * self.EXPERT_BYTES)
        # 12 explicit iq2_s-style layers free more than the first-N=10 set here.
        self.assertLessEqual(row["gtt_need_bytes"], report["rows"][10]["gtt_need_bytes"])
        self.assertEqual(report["fits"], row["fits"])
        self.assertTrue(report["fits"])
        text = self.coh.format_moe_preflight(report)
        self.assertIn("--cpu-moe-layers 10-21", text)
        self.assertIn("set", text)

    def test_out_of_range_layer_set_is_rejected(self) -> None:
        with self.assertRaises(self.coh.CohercerError):
            self._report(blocks=4, cpu_moe_layers=frozenset({0, 4}))

    def test_serve_emits_ot_and_no_n_cpu_moe(self) -> None:
        rc, plan, err = self._serve("--cpu-moe-layers", "10-21")
        self.assertEqual(rc, 0, err)
        argv = plan["argv"]
        self.assertNotIn("--n-cpu-moe", argv)
        self.assertEqual(argv.count("-ot"), 1)
        pattern = re.compile(argv[argv.index("-ot") + 1].rsplit("=", 1)[0])
        self.assertTrue(pattern.fullmatch("blk.10.ffn_up_exps.weight"))
        self.assertTrue(pattern.fullmatch("blk.21.ffn_down_exps.weight"))
        self.assertFalse(pattern.fullmatch("blk.9.ffn_up_exps.weight"))
        self.assertFalse(pattern.fullmatch("blk.22.ffn_up_exps.weight"))
        self.assertEqual(plan["moe_preflight"]["layer_set"]["layers"], list(range(10, 22)))

    def test_serve_refuses_extra_ot_passthrough(self) -> None:
        """WP-L4a review: another -ot wins in llama.cpp and invalidates the estimate."""
        for extra in (
            ("--extra-arg=-ot", "--extra-arg=blk.0.ffn_up_exps.weight=Vulkan0"),
            ("--extra-arg=--override-tensor=blk.0.ffn_up_exps.weight=Vulkan0",),
            ("--extra-arg=--override_tensor", "--extra-arg=blk.0.attn_q.weight=CPU"),
        ):
            with self.subTest(extra=extra):
                rc, _, err = self._serve("--cpu-moe-layers", "10-21", *extra)
                self.assertEqual(rc, 1, err)
                self.assertIn("tensor overrides", err)

    def test_serve_refuses_override_tensor_env(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"LLAMA_ARG_OVERRIDE_TENSOR": "blk.0.ffn_up_exps.weight=Vulkan0"},
        ):
            rc, _, err = self._serve("--cpu-moe-layers", "10-21")
        self.assertEqual(rc, 1, err)
        self.assertIn("LLAMA_ARG_OVERRIDE_TENSOR", err)

    def test_preflight_refuses_override_tensor_env(self) -> None:
        model = str(self._small_model(22))
        with self._fake_host(64 * GIB, 64 * GIB), mock.patch.dict(
            os.environ, {"LLAMA_ARG_OVERRIDE_TENSOR": "blk.0.ffn_up_exps.weight=CPU"}
        ):
            rc, _, err = self._main(
                ["preflight", "--model", model, "--cpu-moe-layers", "10-21", "--json"]
            )
        self.assertEqual(rc, 1, err)
        self.assertIn("tensor overrides", err)

    def test_serve_rejects_layer_set_with_n_cpu_moe(self) -> None:
        for extra in (("--n-cpu-moe", "1"), ("--", "--n-cpu-moe", "1")):
            with self.subTest(extra=extra):
                rc, _, err = self._serve("--cpu-moe-layers", "10-21", *extra)
                self.assertEqual(rc, 1, err)
                self.assertIn("mutually exclusive", err)

    def test_preflight_cli_reports_the_layer_set(self) -> None:
        model = str(self._small_model(22))
        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, err = self._main(
                ["preflight", "--model", model, "--cpu-moe-layers", "10-21", "--json"]
            )
        self.assertEqual(rc, 0, err)
        report = json.loads(out)
        self.assertEqual(report["cpu_moe_layers"], list(range(10, 22)))
        self.assertLessEqual(
            report["layer_set"]["gtt_need_bytes"], report["rows"][10]["gtt_need_bytes"]
        )

    @staticmethod
    def _warm_script(plan: dict) -> str | None:
        argv = plan["argv"]
        for idx in range(len(argv) - 2):
            if argv[idx] == "sh" and argv[idx + 1] == "-c" and "warm_ranges.py" in argv[idx + 2]:
                return argv[idx + 2]
        return None

    def test_warm_experts_warms_the_served_layer_set(self) -> None:
        """WP-L4a review: --warm-experts follows --cpu-moe-layers exactly."""
        rc, plan, err = self._serve("--cpu-moe-layers", "10-21", "--warm-experts")
        self.assertEqual(rc, 0, err)
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--layers 10-21", script)
        self.assertNotIn("--n-cpu-moe", script)
        self.assertNotIn("--mtp-layer", script)

    def test_warm_experts_without_a_layer_set_is_unchanged(self) -> None:
        rc, plan, err = self._serve("--n-cpu-moe", "6", "--warm-experts")
        self.assertEqual(rc, 0, err)
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--n-cpu-moe 6", script)
        self.assertNotIn("--layers", script)


class MtpExpertPreflightTests(_Base):
    """WP-L1a: MTP expert CPU placement and GTT accounting."""

    FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

    # qwen4exp: block_count 41, nextn_predict_layers 1 -> MTP layer blk.40.
    MTP_EXPERT_BYTES = 452_984_832
    MTP_NONEXPERT_BYTES = 33_807_360

    def _fixture(self) -> dict:
        data = json.loads(
            (self.FIXTURES_DIR / "qwen4_35b_a3b_iq2_m.header.json").read_text(encoding="utf-8")
        )
        data["path"] = str(self.tmp / "qwen4-35b.gguf")
        return data

    def _report(self, mtp: bool, *, load_mtp: bool = False, explicit_n: int = 14,
                spec_n_max: int | None = None, repack: bool = False,
                repack_types: frozenset[str] | None = None,
                ctx: int = 32768, ngl: int = 99) -> dict:
        if spec_n_max is None:
            spec_n_max = 1 if mtp else 0
        return self.coh.compute_moe_preflight(
            self._fixture(),
            ctx=ctx,
            kv_type="q8_0",
            gtt_free_bytes=int(10.0 * GIB),
            mem_available_bytes=int(17.5 * GIB),
            explicit_n=explicit_n,
            ngl=ngl,
            ubatch=512,
            parallel=1,
            mmap=True,
            lazy_mode="on",
            load_mtp=load_mtp,
            mtp_experts_cpu=mtp,
            spec_n_max=spec_n_max,
            repack=repack,
            repack_types=repack_types,
            xdna=False,
        )

    def test_gtt_increase_is_bounded_and_experts_are_host_bytes(self) -> None:
        base = self._report(False, spec_n_max=1)
        mtp = self._report(True, spec_n_max=1)
        self.assertEqual(mtp["mtp_layer"], 40)
        self.assertEqual(mtp["mtp_expert_bytes"], self.MTP_EXPERT_BYTES)
        self.assertEqual(mtp["mtp_nonexpert_bytes"], self.MTP_NONEXPERT_BYTES)
        self.assertTrue(mtp["load_mtp"])

        row_base = base["rows"][14]
        row_mtp = mtp["rows"][14]
        delta = row_mtp["gtt_need_bytes"] - row_base["gtt_need_bytes"]
        self.assertGreater(delta, 0, "loading the MTP block must raise GTT need")
        self.assertLessEqual(delta, int(0.35 * GIB), "MTP GTT increase must stay <= 0.35 GiB")
        # Only the non-expert part (plus the MTP draft context's KV) reaches
        # Vulkan0; the expert bulk does not.
        self.assertLess(delta, self.MTP_EXPERT_BYTES)
        self.assertEqual(delta, self.MTP_NONEXPERT_BYTES + mtp["mtp_kv_gpu_bytes"])
        self.assertGreaterEqual(
            row_mtp["hot_cpu_file_bytes"] - row_base["hot_cpu_file_bytes"],
            self.MTP_EXPERT_BYTES,
            "MTP expert bytes must be file-backed host bytes with --no-repack",
        )
        self.assertEqual(
            row_mtp["hot_cpu_file_bytes"] - row_base["hot_cpu_file_bytes"],
            self.MTP_EXPERT_BYTES,
        )

    def test_mtp_draft_context_kv_is_counted_in_gtt(self) -> None:
        # llama.cpp gives the MTP draft context its own attention + indexer
        # cache for blk.40 (llama-model.cpp:3489-3498), at F16 because the
        # draft KV type has its own default (common/common.h:344-345).
        mtp = self._report(True, spec_n_max=1)
        kv = mtp["mtp_kv"]
        self.assertEqual(mtp["mtp_kv_type"], "f16")
        self.assertEqual(kv["attn_layers"], 1)
        self.assertEqual(kv["indexer_layers"], 1)
        self.assertEqual(kv["recurrent_bytes"], 0)
        self.assertEqual(kv["ple_conv_bytes"], 0)
        # ctx 32768 * 2 KV heads * 512 dims * f16 = 64 MiB attention,
        # ctx 32768 * indexer head 256 * f16 = 16 MiB K-only indexer.
        self.assertEqual(kv["kv_bytes"], 64 * MIB)
        self.assertEqual(kv["indexer_bytes"], 16 * MIB)
        self.assertEqual(kv["total_bytes"], 80 * MIB)
        self.assertEqual(mtp["mtp_kv_gpu_bytes"], 80 * MIB)
        self.assertEqual(mtp["mtp_kv_cpu_bytes"], 0)
        row = mtp["rows"][14]
        self.assertEqual(row["mtp_kv_gpu_bytes"], 80 * MIB)
        self.assertEqual(row["mtp_kv_cpu_bytes"], 0)

    def test_mtp_kv_delta_is_k_independent_and_context_scaled(self) -> None:
        # No recurrent state: K changes only the trunk, not the MTP context.
        base1 = self._report(False, spec_n_max=1)
        mtp1 = self._report(True, spec_n_max=1)
        delta1 = mtp1["rows"][14]["gtt_need_bytes"] - base1["rows"][14]["gtt_need_bytes"]
        base3 = self._report(False, spec_n_max=3)
        mtp3 = self._report(True, spec_n_max=3)
        delta3 = mtp3["rows"][14]["gtt_need_bytes"] - base3["rows"][14]["gtt_need_bytes"]
        self.assertEqual(delta3, delta1, "MTP KV must not depend on draft K")
        self.assertGreater(
            mtp3["kv"]["recurrent_bytes"], mtp1["kv"]["recurrent_bytes"],
            "the trunk recurrent state should still grow with K",
        )

        half = self._report(True, spec_n_max=1, ctx=16384)
        self.assertEqual(half["mtp_kv"]["total_bytes"], 40 * MIB)
        delta_half = half["rows"][14]["gtt_need_bytes"] - self._report(
            False, spec_n_max=1, ctx=16384
        )["rows"][14]["gtt_need_bytes"]
        self.assertLess(delta_half, delta1)

    def test_mtp_kv_follows_the_mtp_layer_device(self) -> None:
        # ngl=1 leaves blk.40 on the CPU, so its cache must move to host RAM.
        report = self._report(True, spec_n_max=1, ngl=1)
        self.assertEqual(report["mtp_kv_gpu_bytes"], 0)
        self.assertEqual(report["mtp_kv_cpu_bytes"], 80 * MIB)
        row = report["rows"][14]
        self.assertEqual(row["mtp_kv_gpu_bytes"], 0)
        self.assertEqual(row["mtp_kv_cpu_bytes"], 80 * MIB)
        base = self._report(False, spec_n_max=1, ngl=1)
        self.assertEqual(
            row["anon_need_bytes"] - base["rows"][14]["anon_need_bytes"],
            80 * MIB,
            "only the MTP draft KV moves to anonymous RAM with ngl=1",
        )
        self.assertEqual(
            row["hot_cpu_file_bytes"] - base["rows"][14]["hot_cpu_file_bytes"],
            report["mtp_bytes"],
            "with mmap and --no-repack the whole MTP block stays file-backed",
        )

    def test_repack_on_counts_mtp_experts_as_anonymous_ram(self) -> None:
        # Default serving repacks q4_0 CPU weights (x86 AVX2): the MTP experts
        # become anonymous CPU_REPACK buffers (RAM), never file-backed pages.
        mtp = self._report(True, spec_n_max=1, repack=True, repack_types=frozenset({"q4_0"}))
        base = self._report(False, spec_n_max=1, repack=True, repack_types=frozenset({"q4_0"}))
        self.assertTrue(mtp["mtp_expert_repacked"])
        self.assertEqual(mtp["mtp_expert_file_bytes"], 0)
        self.assertEqual(
            mtp["mtp_expert_pools"]["cpu_repack_anon"], self.MTP_EXPERT_BYTES
        )
        row_mtp, row_base = mtp["rows"][14], base["rows"][14]
        self.assertEqual(
            row_mtp["hot_cpu_file_bytes"], row_base["hot_cpu_file_bytes"],
            "repacked MTP experts are not file-backed",
        )
        self.assertEqual(
            row_mtp["cpu_repack_anon_bytes"] - row_base["cpu_repack_anon_bytes"],
            self.MTP_EXPERT_BYTES,
        )
        self.assertEqual(
            row_mtp["anon_need_bytes"] - row_base["anon_need_bytes"],
            self.MTP_EXPERT_BYTES + row_mtp["mtp_kv_cpu_bytes"],
        )
        # GTT is unaffected by the host repack choice.
        self.assertEqual(
            row_mtp["gtt_need_bytes"] - row_base["gtt_need_bytes"],
            self.MTP_NONEXPERT_BYTES + mtp["mtp_kv_gpu_bytes"],
        )

    def test_repack_off_counts_mtp_experts_as_file_backed(self) -> None:
        mtp = self._report(True, spec_n_max=1, repack=False)
        self.assertFalse(mtp["mtp_expert_repacked"])
        self.assertEqual(mtp["mtp_expert_file_bytes"], self.MTP_EXPERT_BYTES)
        self.assertEqual(mtp["mtp_expert_pools"]["cpu_repack_anon"], 0)
        self.assertEqual(
            mtp["mtp_expert_pools"]["cpu_file"], self.MTP_EXPERT_BYTES
        )

    def test_n_cpu_moe_41_does_not_double_count_mtp_experts(self) -> None:
        # N=41 already keeps blk.40 experts on the CPU; the override must not
        # add their bytes a second time.
        plain = self._report(False, load_mtp=True, explicit_n=41, spec_n_max=1)
        overriding = self._report(True, explicit_n=41)
        row_plain, row_mtp = plain["rows"][41], overriding["rows"][41]
        for key in ("gtt_need_bytes", "cpu_bytes", "hot_cpu_file_bytes", "anon_need_bytes"):
            self.assertEqual(row_mtp[key], row_plain[key], key)
        self.assertEqual(row_mtp["expert_override_bytes"], row_plain["expert_override_bytes"])
        self.assertGreaterEqual(row_mtp["expert_override_bytes"], self.MTP_EXPERT_BYTES)

    def test_mtp_experts_cpu_implies_loading_the_mtp_block(self) -> None:
        report = self._report(True, load_mtp=False)
        self.assertTrue(report["load_mtp"])
        # 41 trunk layers + the MTP slot.
        self.assertEqual(len(report["rows"]), 42)

    def test_cli_preflight_and_serve_emit_mtp_flags(self) -> None:
        meta = _moe_metadata(5)
        meta["synthmoe.nextn_predict_layers"] = 1
        tensors = _moe_tensors(5) + [("blk.4.attn_q.weight", F32, [64, 64])]
        model = str(_write_gguf(self.tmp / "synth-mtp.gguf", meta, tensors))

        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, err = self._main(
                ["preflight", "--model", model, "--no-host", "--json", "--mtp"]
            )
            self.assertEqual(rc, 0, err)
            report = json.loads(out)
            self.assertEqual(report["mtp_layer"], 4)
            self.assertTrue(report["mtp_experts_cpu"])
            self.assertTrue(report["load_mtp"])

            base = ["serve", "--model", model, "--ctx", "1024", "--dry-run", "--json",
                    "--extra-arg=--no-host"]
            rc, out, err = self._main([*base, "--mtp", "--spec-draft-n-max", "2"])
            self.assertEqual(rc, 0, err)
            plan = json.loads(out)
            argv = plan["argv"]
            self.assertEqual(argv[argv.index("--spec-type") + 1], "draft-mtp")
            self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "2")
            self.assertEqual(
                argv[argv.index("-ot") + 1],
                r"blk\.4\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU",
            )
            self.assertNotIn("--nextn", argv)
            self.assertEqual(plan["mtp"], {
                "enabled": True, "layer": 4, "spec_type": "draft-mtp",
                "spec_draft_n_max": 2, "spec_types": [],
            })

            rc, out, err = self._main(base)
            self.assertEqual(rc, 0, err)
            argv = json.loads(out)["argv"]
            for flag in ("--spec-type", "--spec-draft-n-max", "-ot", "--nextn"):
                self.assertNotIn(flag, argv)
            self.assertFalse(json.loads(out)["mtp"]["enabled"])

    def _synth_mtp_model(self) -> str:
        meta = _moe_metadata(5)
        meta["synthmoe.nextn_predict_layers"] = 1
        tensors = _moe_tensors(5) + [
            ("blk.4.attn_q.weight", F32, [64, 64]),
            ("blk.4.ffn_up_chexps.weight", F32, [64, 64]),
        ]
        return str(_write_gguf(self.tmp / "synth-mtp-cli.gguf", meta, tensors))

    def test_cli_passthrough_spec_type_keeps_mtp_loaded_and_consistent(self) -> None:
        # Finding P1: --spec-type ngram used to drop draft-mtp from argv while
        # preflight kept counting the MTP block.
        model = self._synth_mtp_model()
        with self._fake_host(64 * GIB, 64 * GIB), mock.patch.dict(
            os.environ, {"LLAMA_ARG_SPEC_TYPE": "ngram"}
        ):
            rc, out, err = self._main(
                ["preflight", "--model", model, "--no-host", "--json", "--mtp"]
            )
            self.assertEqual(rc, 0, err)
            report = json.loads(out)
            self.assertTrue(report["load_mtp"])
            self.assertEqual(report["mtp_kv_type"], "f16")
            self.assertGreater(report["mtp_kv"]["total_bytes"], 0)

        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, err = self._main(
                ["serve", "--model", model, "--ctx", "1024", "--dry-run", "--json",
                 "--extra-arg=--no-host", "--mtp",
                 "--extra-arg=--spec-type", "--extra-arg=ngram"]
            )
            self.assertEqual(rc, 0, err)
            plan = json.loads(out)
            argv = plan["argv"]
            spec_values = [argv[i + 1] for i, part in enumerate(argv) if part == "--spec-type"]
            self.assertIn("ngram", spec_values)
            self.assertIn("draft-mtp", spec_values, "MTP must actually load")
            self.assertEqual(plan["mtp"]["spec_types"], ["ngram"])
            # The serve preflight saw the same effective spec types as argv.
            self.assertTrue(plan["moe_preflight"]["load_mtp"])
            self.assertGreater(plan["moe_preflight"]["mtp_kv"]["total_bytes"], 0)

    def test_cli_effective_k_matches_env_and_passthrough(self) -> None:
        model = self._synth_mtp_model()
        base = ["serve", "--model", model, "--ctx", "1024", "--dry-run", "--json",
                "--extra-arg=--no-host", "--mtp"]
        with self._fake_host(64 * GIB, 64 * GIB), mock.patch.dict(
            os.environ, {"LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"}
        ):
            rc, out, err = self._main(
                ["preflight", "--model", model, "--no-host", "--json", "--mtp"]
            )
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["spec_n_max"], 4)

            rc, out, err = self._main(base)
            self.assertEqual(rc, 0, err)
            plan = json.loads(out)
            argv = plan["argv"]
            self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "4")
            self.assertEqual(plan["moe_preflight"]["spec_n_max"], 4)

            # Passthrough wins over env, and preflight agrees with argv.
            rc, out, err = self._main(
                [*base, "--extra-arg=--spec-draft-n-max", "--extra-arg=5"]
            )
            self.assertEqual(rc, 0, err)
            plan = json.loads(out)
            argv = plan["argv"]
            self.assertEqual(argv.count("--spec-draft-n-max"), 1)
            self.assertEqual(argv[argv.index("--spec-draft-n-max") + 1], "5")
            self.assertEqual(plan["mtp"]["spec_draft_n_max"], 5)
            self.assertEqual(plan["moe_preflight"]["spec_n_max"], 5)

    def test_regex_override_covers_channelized_experts(self) -> None:
        pattern = self.coh.mtp_expert_pattern(40)
        self.assertIsNotNone(re.search(pattern, "blk.40.ffn_up_chexps.weight"))
        self.assertIsNone(re.search(pattern, "blk.40.ffn_up_shexp.weight"))

    @staticmethod
    def _warm_script(plan: dict) -> str | None:
        argv = plan["argv"]
        for idx in range(len(argv) - 2):
            if argv[idx] == "sh" and argv[idx + 1] == "-c" and "warm_ranges.py" in argv[idx + 2]:
                return argv[idx + 2]
        return None

    def test_cpu_moe_layers_and_mtp_place_both_sets(self) -> None:
        """WP-L4a + WP-L1a: the layer set and the MTP block coexist, counted once."""
        model = self._synth_mtp_model()  # 5 blocks, nextn=1 -> MTP is blk.4
        parsed = self.coh.read_gguf_model_tensors(model)
        common = dict(
            ctx=1024,
            kv_type="q8_0",
            gtt_free_bytes=64 * GIB,
            mem_available_bytes=64 * GIB,
            ngl=99,
            mmap=True,
            no_host=True,
            load_mtp=True,
        )
        report = self.coh.compute_moe_preflight(
            parsed,
            mtp_experts_cpu=True,
            cpu_moe_layers=frozenset({1, 2}),
            **common,
        )
        row = report["layer_set"]
        self.assertEqual(row["layers"], [1, 2])
        self.assertEqual(row["expert_override_bytes"], 2 * GIB)
        self.assertEqual(report["mtp_layer"], 4)
        self.assertGreaterEqual(report["mtp_expert_bytes"], GIB)

        # Placing blk.4 through the layer set instead must produce the same
        # pools: the union is counted once per tensor, never twice.
        union = self.coh.compute_moe_preflight(
            parsed,
            mtp_experts_cpu=False,
            cpu_moe_layers=frozenset({1, 2, 4}),
            **common,
        )
        union_row = union["layer_set"]
        for key in (
            "gtt_need_bytes", "cpu_bytes", "hot_cpu_file_bytes",
            "anon_need_bytes", "vulkan0_bytes",
        ):
            self.assertEqual(row[key], union_row[key], key)

        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, err = self._main(
                ["preflight", "--model", model, "--no-host", "--json",
                 "--cpu-moe-layers", "1-2", "--mtp"]
            )
            self.assertEqual(rc, 0, err)
            cli_report = json.loads(out)
            self.assertEqual(cli_report["layer_set"]["layers"], [1, 2])
            self.assertEqual(cli_report["cpu_moe_layers"], [1, 2])
            self.assertEqual(cli_report["mtp_layer"], 4)
            self.assertTrue(cli_report["mtp_experts_cpu"])

            rc, out, err = self._main(
                ["serve", "--model", model, "--ctx", "1024", "--dry-run", "--json",
                 "--extra-arg=--no-host", "--cpu-moe-layers", "1-2", "--mtp",
                 "--warm-experts"]
            )
        self.assertEqual(rc, 0, err)
        plan = json.loads(out)
        argv = plan["argv"]
        self.assertEqual(argv.count("-ot"), 2, argv)
        values = [argv[i + 1] for i, part in enumerate(argv) if part == "-ot"]
        set_pattern = re.compile(values[0].rsplit("=", 1)[0])
        mtp_pattern = re.compile(values[1].rsplit("=", 1)[0])
        self.assertTrue(set_pattern.fullmatch("blk.1.ffn_up_exps.weight"))
        self.assertTrue(set_pattern.fullmatch("blk.2.ffn_down_exps.weight"))
        self.assertFalse(set_pattern.fullmatch("blk.4.ffn_up_exps.weight"))
        self.assertIsNotNone(mtp_pattern.search("blk.4.ffn_up_exps.weight"))
        self.assertIsNone(mtp_pattern.search("blk.1.ffn_up_exps.weight"))
        # warm-up covers both -ot placements, and neither was refused.
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--layers 1-2", script)
        self.assertIn("--mtp-layer 4", script)


class ComputeMarginScalingTests(_Base):
    """WP-L3: the GTT compute/scratch margin follows ``-ub`` and ``-b``.

    The old fixed 1 GiB margin selected N=11 for ``-ub 2048``, but the run was
    guard-killed at 10.92 GiB. The margin now grows with the micro-batch using
    the measured slope and, more conservatively, with any logical batch above
    the micro-batch.
    """

    FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

    def test_default_margin_stays_one_gib(self) -> None:
        self.assertEqual(self.coh.compute_moe_compute_margin_bytes(), GIB)
        self.assertEqual(self.coh.compute_moe_compute_margin_bytes(ubatch=512, batch=2048), GIB)

    def test_margin_scales_with_ubatch_and_batch(self) -> None:
        base = GIB
        ub = self.coh.MOE_COMPUTE_UBATCH_SLOPE_BYTES
        ba = self.coh.MOE_COMPUTE_BATCH_SLOPE_BYTES
        self.assertEqual(self.coh.compute_moe_compute_margin_bytes(ubatch=1024), base + 512 * ub)
        self.assertEqual(self.coh.compute_moe_compute_margin_bytes(ubatch=2048), base + 1536 * ub)
        # The logical batch term starts above max(ubatch, 2048), so at -ub 2048 a
        # -b 4096 adds another 2048 tokens of headroom on top of the ubatch slope.
        self.assertEqual(
            self.coh.compute_moe_compute_margin_bytes(ubatch=2048, batch=4096),
            base + 1536 * ub + (4096 - 2048) * ba,
        )
        self.assertEqual(
            self.coh.compute_moe_compute_margin_bytes(ubatch=2048, batch=8192),
            base + 1536 * ub + (8192 - 2048) * ba,
        )
        # A logical batch no larger than max(ubatch, 2048) adds nothing beyond ubatch.
        self.assertEqual(
            self.coh.compute_moe_compute_margin_bytes(ubatch=2048, batch=2048), base + 1536 * ub
        )
        # A larger logical batch alone grows the margin from the 2048 baseline.
        self.assertEqual(
            self.coh.compute_moe_compute_margin_bytes(ubatch=512, batch=4096), base + 2048 * ba
        )

    def _qwen4(self) -> dict:
        data = json.loads(
            (self.FIXTURES_DIR / "qwen4_35b_a3b_iq2_m.header.json").read_text(encoding="utf-8")
        )
        data["path"] = str(self.tmp / "qwen4.gguf")
        return data

    def _run(self, ubatch: int, batch: int = 2048) -> dict:
        return self.coh.compute_moe_preflight(
            self._qwen4(),
            ctx=32768,
            kv_type="q8_0",
            gtt_free_bytes=int(10.0 * GIB),
            mem_available_bytes=int(17.5 * GIB),
            ngl=99,
            ubatch=ubatch,
            batch=batch,
            parallel=1,
            mmap=True,
            lazy_mode="on",
            load_mtp=False,
            repack=False,
            xdna=False,
        )

    def test_ub2048_predicts_the_kill_point_and_picks_a_smaller_n(self) -> None:
        base = self._run(512)
        wide = self._run(2048)
        self.assertEqual(base["compute_margin_bytes"], GIB)
        self.assertGreater(wide["compute_margin_bytes"], base["compute_margin_bytes"])
        # -ub 512/N=11 measured 9.97 GiB and -ub 1024 10.77 GiB; scaling that slope
        # puts -ub 2048/N=11 above the 10.88 GiB stop line, matching the guard kill.
        self.assertGreaterEqual(wide["rows"][11]["gtt_need_bytes"], self.coh.GTT_STOP_BYTES)
        self.assertFalse(wide["rows"][11]["fits"])
        self.assertIsNotNone(wide["selected_n"])
        self.assertGreater(wide["selected_n"], base["selected_n"])
        self.assertTrue(any("WP-L3" in note for note in wide["notes"]))

    def test_batch_alone_raises_the_estimate_and_note(self) -> None:
        report = self._run(512, batch=4096)
        self.assertEqual(report["batch"], 4096)
        self.assertEqual(
            report["compute_margin_bytes"], GIB + 2048 * self.coh.MOE_COMPUTE_BATCH_SLOPE_BYTES
        )
        self.assertTrue(any("WP-L3" in note for note in report["notes"]))

    def test_preflight_cli_threads_ubatch_and_batch(self) -> None:
        model = str(self._model())
        with self._fake_host(64 * GIB, 64 * GIB):
            rc, out, _ = self._main(
                ["preflight", "--model", model, "--no-host", "--json",
                 "--ubatch", "512", "--batch", "4096"]
            )
        self.assertEqual(rc, 0)
        report = json.loads(out)
        self.assertEqual((report["ubatch"], report["batch"]), (512, 4096))
        self.assertEqual(
            report["compute_margin_bytes"], GIB + 2048 * self.coh.MOE_COMPUTE_BATCH_SLOPE_BYTES
        )


if __name__ == "__main__":
    unittest.main()
