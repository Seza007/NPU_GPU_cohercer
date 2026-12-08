"""Offline unit tests for WP-O3: ``scripts/warm_ranges.py`` and ``cohercer --warm-experts``."""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

PY_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = PY_DIR.parents[1] / "scripts"
COHERCER_PATH = SCRIPTS_DIR / "cohercer.py"
WARM_RANGES_PATH = SCRIPTS_DIR / "warm_ranges.py"

F32 = 0


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_val(val: object) -> tuple[int, bytes]:
    if isinstance(val, bool):
        return 7, struct.pack("<?", val)
    if isinstance(val, int):
        return 4, struct.pack("<I", val)
    if isinstance(val, str):
        return 8, _gguf_str(val)
    raise TypeError(type(val))


def _write_synthetic_gguf_with_data(
    path: Path,
    metadata: dict[str, object],
    tensors: list[tuple[str, int, list[int], int]],
    *,
    alignment: int = 32,
) -> tuple[Path, int, dict[str, tuple[int, int]]]:
    """Write a GGUF v3 file with tensor offsets and backing zero/pattern data.

    ``tensors`` is ``[(name, type_id, dims, rel_offset), ...]``.
    Returns ``(path, data_offset, {name: (abs_start, abs_end)})``.
    """
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, val in metadata.items():
        vtype, body = _gguf_val(val)
        out += _gguf_str(key) + struct.pack("<I", vtype) + body
    for name, type_id, dims, rel_offset in tensors:
        out += _gguf_str(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", type_id, rel_offset)

    data_offset = (len(out) + alignment - 1) // alignment * alignment
    out.extend(b"\x00" * (data_offset - len(out)))

    extents: dict[str, tuple[int, int]] = {}
    max_end = 0
    for name, type_id, dims, rel_offset in tensors:
        assert type_id == F32
        nbytes = 4
        for d in dims:
            nbytes *= d
        extents[name] = (data_offset + rel_offset, data_offset + rel_offset + nbytes)
        max_end = max(max_end, rel_offset + nbytes)

    out.extend(b"\xab" * max_end)
    path.write_bytes(bytes(out))
    return path, data_offset, extents


class TestWarmRanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_module("cohercer", COHERCER_PATH)
        cls.warm = _load_module("warm_ranges", WARM_RANGES_PATH)

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _build_fixture(self) -> tuple[Path, int, dict[str, tuple[int, int]]]:
        # Tensor sizes in bytes (F32): [8] -> 32B, [16] -> 64B, [32] -> 128B
        # Layout:
        #   0..32:    blk.0.ffn_gate_exps.weight  (32B)
        #   32..96:   blk.0.ffn_up_exps.weight    (64B)  <- adjacent to gate
        #   96..128:  blk.0.attn_q.weight         (32B)  <- non-expert gap
        #   128..192: blk.0.ffn_down_exps.weight  (64B)  <- separate range
        #   192..224: blk.1.ffn_gate_exps.weight  (32B)  <- adjacent to blk.0 down
        #   224..256: blk.2.ffn_up_exps.weight    (32B)  <- excluded when n_cpu_moe=2
        #   256..320: blk.40.ffn_gate_exps.weight (64B)  <- MTP layer
        meta = {
            "general.architecture": "qwen3moe",
            "general.alignment": 32,
            "qwen3moe.block_count": 3,
        }
        tensors = [
            ("blk.0.ffn_gate_exps.weight", F32, [8], 0),
            ("blk.0.ffn_up_exps.weight", F32, [16], 32),
            ("blk.0.attn_q.weight", F32, [8], 96),
            ("blk.0.ffn_down_exps.weight", F32, [16], 128),
            ("blk.1.ffn_gate_exps.weight", F32, [8], 192),
            ("blk.2.ffn_up_exps.weight", F32, [8], 224),
            ("blk.40.ffn_gate_exps.weight", F32, [16], 256),
        ]
        return _write_synthetic_gguf_with_data(self.tmp / "synth.gguf", meta, tensors)

    def test_ranges_equal_tensor_extents_and_merge_adjacent(self) -> None:
        gguf_path, _data_offset, ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)
        self.assertEqual(
            ranges,
            [
                {
                    "path": str(gguf_path),
                    "start": ext["blk.0.ffn_gate_exps.weight"][0],
                    "end": ext["blk.0.ffn_up_exps.weight"][1],
                    "bytes": 96,
                },
                {
                    "path": str(gguf_path),
                    "start": ext["blk.0.ffn_down_exps.weight"][0],
                    "end": ext["blk.1.ffn_gate_exps.weight"][1],
                    "bytes": 96,
                },
            ],
        )

    def test_mtp_layer_included_when_requested(self) -> None:
        gguf_path, _data_offset, ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=1, mtp_layer=40)
        self.assertEqual(
            [(r["start"], r["end"]) for r in ranges],
            [
                (ext["blk.0.ffn_gate_exps.weight"][0], ext["blk.0.ffn_up_exps.weight"][1]),
                ext["blk.0.ffn_down_exps.weight"],
                ext["blk.40.ffn_gate_exps.weight"],
            ],
        )

    def test_file_opened_rdonly_only_and_no_fadvise(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)

        real_open = os.open
        seen_flags: list[int] = []

        def spy_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch("os.open", side_effect=spy_open):
            bytes_read, reason = self.warm.warm_ranges(ranges)

        self.assertEqual(reason, "complete")
        self.assertEqual(bytes_read, 192)
        self.assertTrue(seen_flags)
        for flags in seen_flags:
            self.assertEqual(flags, os.O_RDONLY)
            self.assertEqual(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT), 0)

        source = WARM_RANGES_PATH.read_text(encoding="utf-8")
        self.assertNotIn("posix_fadvise", source)

    def test_cgroup_budget_stop_logic(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)

        proc_cg = self.tmp / "proc_cgroup"
        cg_root = self.tmp / "sys_fs_cgroup"
        cg_dir = cg_root / "user.slice" / "test.scope"
        cg_dir.mkdir(parents=True)
        proc_cg.write_text("0::/user.slice/test.scope\n", encoding="utf-8")

        headroom = 256 * 1024 * 1024
        # Allow exactly one 64-byte chunk, then block on the next chunk.
        mem_high = headroom + 1000
        (cg_dir / "memory.high").write_text(f"{mem_high}\n", encoding="utf-8")
        mem_cur_file = cg_dir / "memory.current"
        mem_cur_file.write_text("900\n", encoding="utf-8")

        real_pread = os.pread

        def advancing_pread(fd: int, length: int, offset: int) -> bytes:
            data = real_pread(fd, length, offset)
            # Push memory.current up so the next 32B chunk exceeds memory.high - headroom (1000)
            mem_cur_file.write_text("970\n", encoding="utf-8")
            return data

        with mock.patch("os.pread", side_effect=advancing_pread):
            bytes_read, reason = self.warm.warm_ranges(
                ranges,
                chunk_bytes=64,
                headroom_bytes=headroom,
                proc_cgroup=proc_cg,
                cgroup_root=cg_root,
            )
        self.assertEqual(reason, "budget_high")
        self.assertEqual(bytes_read, 64)

        # memory.high == "max" skips the check and reads all ranges.
        (cg_dir / "memory.high").write_text("max\n", encoding="utf-8")
        bytes_read_max, reason_max = self.warm.warm_ranges(
            ranges,
            chunk_bytes=64,
            headroom_bytes=headroom,
            proc_cgroup=proc_cg,
            cgroup_root=cg_root,
        )
        self.assertEqual(reason_max, "complete")
        self.assertEqual(bytes_read_max, 192)

    def test_cli_dry_run_and_stderr_json_log(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        out = io.StringIO()
        err = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            rc = self.warm.main([str(gguf_path), "--n-cpu-moe", "2", "--dry-run"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["total_bytes"], 192)
        self.assertEqual(len(payload["ranges"]), 2)

        out2 = io.StringIO()
        err2 = io.StringIO()
        with mock.patch("sys.stdout", out2), mock.patch("sys.stderr", err2):
            rc2 = self.warm.main([str(gguf_path), "--n-cpu-moe", "2"])
        self.assertEqual(rc2, 0)
        log_lines = [line for line in err2.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(log_lines), 1)
        logged = json.loads(log_lines[0])
        self.assertEqual(logged["bytes_read"], 192)
        self.assertEqual(logged["stop_reason"], "complete")
        self.assertIsInstance(logged["seconds"], float)


class TestCohercerWarmExpertsWrapper(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_module("cohercer", COHERCER_PATH)

    def _run_dry_run(self, root: Path, extra_flags: list[str]) -> dict:
        model = root / "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"
        if not model.exists():
            _write_synthetic_gguf_with_data(
                model,
                {
                    "general.architecture": "qwen35",
                    "qwen35.block_count": 32,
                    "qwen35.context_length": 32768,
                    "qwen35.embedding_length": 4096,
                    "qwen35.attention.head_count": 32,
                    "qwen35.attention.head_count_kv": 8,
                },
                [],
            )
        fake_server = root / "llama-server"
        if not fake_server.exists():
            fake_server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_server.chmod(0o755)
        fake_so = root / "libggml-xdna.so"
        if not fake_so.exists():
            fake_so.write_bytes(b"")

        out = io.StringIO()
        with (
            mock.patch.object(self.coh, "select_serve_toolchain", return_value=(fake_server, fake_so)),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
            mock.patch.object(self.coh, "read_mem_available_bytes", return_value=24 * 1024**3),
            mock.patch.object(self.coh, "read_gpu_memory_info", return_value={"gtt_total_bytes": 16 * 1024**3}),
            mock.patch("sys.stdout", out),
        ):
            rc = self.coh.main([
                "serve",
                "--model", str(model),
                "--n-cpu-moe", "10",
                "--dry-run",
                "--json",
                *extra_flags,
            ])
        self.assertEqual(rc, 0)
        return json.loads(out.getvalue())

    def test_warm_experts_off_keeps_wrapper_unchanged_and_on_adds_helper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            off_plan = self._run_dry_run(root, [])
            on_plan = self._run_dry_run(root, ["--warm-experts"])

        off_argv = off_plan["argv"]
        on_argv = on_plan["argv"]

        sh_idx = off_argv.index("sh")
        self.assertEqual(off_argv[sh_idx + 1], "-c")
        self.assertEqual(off_argv[sh_idx + 2], 'echo 1000 > /proc/self/oom_score_adj && exec "$@"')

        # With --warm-experts on, everything outside the sh -c script is identical.
        self.assertEqual(off_argv[: sh_idx + 2], on_argv[: sh_idx + 2])
        self.assertEqual(off_argv[sh_idx + 3 :], on_argv[sh_idx + 3 :])

        script_on = on_argv[sh_idx + 2]
        self.assertIn(str(WARM_RANGES_PATH.resolve()), script_on)
        self.assertIn("--n-cpu-moe 10", script_on)
        self.assertIn("--wait-health http://127.0.0.1:8080/health", script_on)
        self.assertIn("& exec \"$@\"", script_on)
        self.assertLess(script_on.index("warm_ranges.py"), script_on.index("exec \"$@\""))


if __name__ == "__main__":
    unittest.main()
