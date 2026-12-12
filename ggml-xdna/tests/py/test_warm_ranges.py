"""Offline unit tests for WP-O3: ``scripts/warm_ranges.py`` and ``cohercer --warm-experts``."""

from __future__ import annotations

import builtins
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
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

    def test_explicit_layer_set_warms_exactly_that_set(self) -> None:
        """WP-L4a review: --layers warms the -ot set, never the first N blocks."""
        gguf_path, _data_offset, ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, layers=frozenset({2}))
        self.assertEqual(
            [(r["start"], r["end"]) for r in ranges],
            [ext["blk.2.ffn_up_exps.weight"]],
        )
        # A layer set is not widened by a stray first-N value; the MTP block is
        # the one addition, because cohercer emits a separate -ot for it.
        same = self.warm.compute_expert_ranges(
            gguf_path, n_cpu_moe=0, mtp_layer=40, layers=frozenset({1})
        )
        self.assertEqual(
            [(r["start"], r["end"]) for r in same],
            [
                ext["blk.1.ffn_gate_exps.weight"],
                ext["blk.40.ffn_gate_exps.weight"],
            ],
        )

    def test_explicit_layer_set_includes_chexps_branching_tensors(self) -> None:
        """The -ot regex covers ``*_chexps``; the warm-up must page those in too."""
        meta = {
            "general.architecture": "qwen35moe",
            "general.alignment": 32,
            "qwen35moe.block_count": 4,
        }
        tensors = [
            ("blk.0.ffn_up_exps.weight", F32, [8], 0),
            ("blk.3.ffn_gate_chexps.weight", F32, [8], 32),
            ("blk.3.ffn_up_chexps.weight", F32, [8], 64),
        ]
        path, _offset, ext = _write_synthetic_gguf_with_data(
            self.tmp / "chexps.gguf", meta, tensors
        )
        ranges = self.warm.compute_expert_ranges(path, layers=frozenset({3}))
        self.assertEqual(
            [(r["start"], r["end"]) for r in ranges],
            [(ext["blk.3.ffn_gate_chexps.weight"][0], ext["blk.3.ffn_up_chexps.weight"][1])],
        )

    def test_selection_is_required(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        with self.assertRaises(ValueError):
            self.warm.compute_expert_ranges(gguf_path)

    def test_cli_layers_dry_run(self) -> None:
        gguf_path, _data_offset, ext = self._build_fixture()
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            rc = self.warm.main([str(gguf_path), "--layers", "1,40", "--dry-run"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["layers"], [1, 40])
        self.assertIsNone(payload["n_cpu_moe"])
        self.assertEqual(payload["total_bytes"], 96)

    def test_cli_rejects_huge_layer_specs(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        err = io.StringIO()
        with mock.patch("sys.stderr", err), self.assertRaises(SystemExit):
            self.warm.main([str(gguf_path), "--layers", "0-999999999", "--dry-run"])
        self.assertIn("more than", err.getvalue())

    def test_cli_layers_plus_mtp_layer_warms_both(self) -> None:
        gguf_path, _data_offset, ext = self._build_fixture()
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            rc = self.warm.main(
                [str(gguf_path), "--layers", "1", "--mtp-layer", "40", "--dry-run"]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["layers"], [1])
        self.assertEqual(payload["mtp_layer"], 40)
        self.assertEqual(
            [(r["start"], r["end"]) for r in payload["ranges"]],
            [
                ext["blk.1.ffn_gate_exps.weight"],
                ext["blk.40.ffn_gate_exps.weight"],
            ],
        )

    def test_file_opened_rdonly_only_and_no_writes_or_fadvise(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        resolved_model = str(gguf_path.resolve())

        real_os_open = os.open
        real_builtins_open = builtins.open
        real_io_open = io.open
        real_path_open = Path.open

        opened_os: list[tuple[str, int]] = []
        opened_py: list[tuple[str, str]] = []
        write_calls: list[str] = []

        def spy_os_open(path, flags, *args, **kwargs):
            opened_os.append((str(Path(path).resolve()), flags))
            return real_os_open(path, flags, *args, **kwargs)

        def spy_builtins_open(file, mode="r", *args, **kwargs):
            opened_py.append((str(Path(file).resolve()), mode))
            return real_builtins_open(file, mode, *args, **kwargs)

        def spy_io_open(file, mode="r", *args, **kwargs):
            opened_py.append((str(Path(file).resolve()), mode))
            return real_io_open(file, mode, *args, **kwargs)

        def spy_path_open(self_path, mode="r", *args, **kwargs):
            opened_py.append((str(self_path.resolve()), mode))
            return real_path_open(self_path, mode, *args, **kwargs)

        def fail_write(*args, **kwargs):
            write_calls.append("write")
            raise AssertionError("unexpected write call")

        with (
            mock.patch.object(self.warm, "resolve_cgroup_dir", return_value=Path("/sys/fs/cgroup/test.scope")),
            mock.patch.object(self.warm, "check_cgroup_budget", return_value=(True, None)),
            mock.patch.object(self.warm, "read_cgroup_budget", return_value=None),
            mock.patch("os.open", side_effect=spy_os_open),
            mock.patch("builtins.open", side_effect=spy_builtins_open),
            mock.patch("io.open", side_effect=spy_io_open),
            mock.patch("os.write", side_effect=fail_write),
            mock.patch("os.pwrite", side_effect=fail_write),
            mock.patch.object(Path, "write_bytes", side_effect=fail_write),
            mock.patch.object(Path, "write_text", side_effect=fail_write),
            mock.patch.object(Path, "open", side_effect=spy_path_open),
        ):
            ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)
            bytes_read, reason = self.warm.warm_ranges(ranges)

        self.assertEqual(reason, "complete")
        self.assertEqual(bytes_read, 192)
        self.assertEqual(write_calls, [])
        self.assertTrue(opened_os)
        for path_str, flags in opened_os:
            self.assertEqual(path_str, resolved_model)
            self.assertEqual(flags, os.O_RDONLY)
            self.assertEqual(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND), 0)
        for path_str, mode in opened_py:
            self.assertEqual(path_str, resolved_model)
            self.assertEqual(mode, "rb")

        source = WARM_RANGES_PATH.read_text(encoding="utf-8")
        # K-W1: the helper may only ask the kernel to read ahead; it must never
        # issue an eviction hint against the model's resident pages.
        self.assertNotIn("POSIX_FADV_DONTNEED", source)
        self.assertIn("POSIX_FADV_WILLNEED", source)

    def _make_fake_cgroup(
        self,
        name: str,
        *,
        high: str,
        max_val: str,
        current: str | None,
    ) -> tuple[Path, Path, Path]:
        proc_cg = self.tmp / f"{name}_proc_cgroup"
        cg_root = self.tmp / f"{name}_sys_fs_cgroup"
        cg_dir = cg_root / "user.slice" / "test.scope"
        cg_dir.mkdir(parents=True)
        proc_cg.write_text("0::/user.slice/test.scope\n", encoding="utf-8")
        (cg_dir / "memory.high").write_text(f"{high}\n", encoding="utf-8")
        (cg_dir / "memory.max").write_text(f"{max_val}\n", encoding="utf-8")
        if current is not None:
            (cg_dir / "memory.current").write_text(f"{current}\n", encoding="utf-8")
        return proc_cg, cg_root, cg_dir

    def test_cgroup_budget_stop_logic(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)

        headroom = 256 * 1024 * 1024
        # Allow exactly one 64-byte chunk, then block on the next chunk.
        proc_cg, cg_root, cg_dir = self._make_fake_cgroup(
            "high_cap",
            high=str(headroom + 1000),
            max_val="max",
            current="900",
        )
        mem_cur_file = cg_dir / "memory.current"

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

    def test_cgroup_unknown_fails_closed(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)

        # Missing /proc/self/cgroup
        bytes_read, reason = self.warm.warm_ranges(
            ranges,
            proc_cgroup=self.tmp / "nonexistent_proc_cgroup",
            cgroup_root=self.tmp / "nonexistent_cg_root",
        )
        self.assertEqual(reason, "cgroup_unknown")
        self.assertEqual(bytes_read, 0)

        # Unreadable/missing memory.current
        proc_cg, cg_root, _cg_dir = self._make_fake_cgroup(
            "missing_cur",
            high="1073741824",
            max_val="max",
            current=None,
        )
        bytes_read2, reason2 = self.warm.warm_ranges(
            ranges,
            proc_cgroup=proc_cg,
            cgroup_root=cg_root,
        )
        self.assertEqual(reason2, "cgroup_unknown")
        self.assertEqual(bytes_read2, 0)

    def test_no_scope_limit_fails_closed(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)

        proc_cg, cg_root, _cg_dir = self._make_fake_cgroup(
            "both_max",
            high="max",
            max_val="max",
            current="900",
        )
        bytes_read, reason = self.warm.warm_ranges(
            ranges,
            proc_cgroup=proc_cg,
            cgroup_root=cg_root,
        )
        self.assertEqual(reason, "no_scope_limit")
        self.assertEqual(bytes_read, 0)

    def test_memory_max_cap_enforced(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)

        headroom = 256 * 1024 * 1024
        # memory.high is "max" (e.g. calibration scope), memory.max is finite.
        proc_cg, cg_root, cg_dir = self._make_fake_cgroup(
            "max_cap",
            high="max",
            max_val=str(headroom + 1000),
            current="900",
        )
        mem_cur_file = cg_dir / "memory.current"
        real_pread = os.pread

        def advancing_pread(fd: int, length: int, offset: int) -> bytes:
            data = real_pread(fd, length, offset)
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

        # When both are finite, min(memory.high, memory.max) is used.
        (cg_dir / "memory.high").write_text(f"{headroom + 5000}\n", encoding="utf-8")
        mem_cur_file.write_text("900\n", encoding="utf-8")
        with mock.patch("os.pread", side_effect=advancing_pread):
            bytes_read2, reason2 = self.warm.warm_ranges(
                ranges,
                chunk_bytes=64,
                headroom_bytes=headroom,
                proc_cgroup=proc_cg,
                cgroup_root=cg_root,
            )
        self.assertEqual(reason2, "budget_high")
        self.assertEqual(bytes_read2, 64)

    def test_scope_limit_uses_the_smaller_of_high_and_max(self) -> None:
        _proc, _root, cg_dir = self._make_fake_cgroup(
            "limit_min", high="4000", max_val="9000", current="1000"
        )
        self.assertEqual(self.warm._scope_limit_bytes(cg_dir), (4000, 1000, None))
        # A pathological high > max still caps at max so the scope cannot OOM.
        (cg_dir / "memory.high").write_text("9000\n", encoding="utf-8")
        (cg_dir / "memory.max").write_text("4000\n", encoding="utf-8")
        self.assertEqual(self.warm._scope_limit_bytes(cg_dir), (4000, 1000, None))
        (cg_dir / "memory.high").write_text("max\n", encoding="utf-8")
        self.assertEqual(self.warm._scope_limit_bytes(cg_dir), (4000, 1000, None))
        (cg_dir / "memory.max").write_text("max\n", encoding="utf-8")
        self.assertEqual(self.warm._scope_limit_bytes(cg_dir), (None, 1000, "no_scope_limit"))
        self.assertIsNone(self.warm.read_cgroup_budget(None))

    def test_initial_headroom_snapshot_does_not_cap_total_read(self) -> None:
        """K-W1: pages the model already holds must not freeze the warm-up cap.

        The old code snapped ``max_bytes`` to ``high - headroom - memory.current``
        once at startup, so a server whose resident GGUF pages sat near
        ``memory.high`` blocked the whole read even when reclaim freed room a
        moment later. The live per-chunk check is now the only ceiling.
        """
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)
        headroom = 256 * 1024 * 1024
        proc_cg, cg_root, cg_dir = self._make_fake_cgroup(
            "snapshot", high=str(headroom + 1000), max_val="max", current="900"
        )
        mem_cur_file = cg_dir / "memory.current"
        real_pread = os.pread

        def reclaiming_pread(fd: int, length: int, offset: int) -> bytes:
            data = real_pread(fd, length, offset)
            # Reclaim drops memory.current after every chunk, so the live budget
            # stays clear even though the startup snapshot had only 100 bytes.
            mem_cur_file.write_text("800\n", encoding="utf-8")
            return data

        with mock.patch("os.pread", side_effect=reclaiming_pread):
            bytes_read, reason = self.warm.warm_ranges(
                ranges,
                chunk_bytes=64,
                headroom_bytes=headroom,
                proc_cgroup=proc_cg,
                cgroup_root=cg_root,
            )
        self.assertEqual(reason, "complete")
        self.assertEqual(bytes_read, 192)

    def test_skip_resident_reads_only_missing_pieces(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)
        proc_cg, cg_root, _cg_dir = self._make_fake_cgroup(
            "skip_resident", high=str(1 << 40), max_val="max", current="0"
        )

        cases = {
            "all resident": (lambda fd, s, e, **kw: [(s, e)], 0, 192),
            "none resident": (lambda fd, s, e, **kw: [], 192, 0),
            "middle resident": (lambda fd, s, e, **kw: [(s + 16, e - 16)], 64, 128),
        }
        for label, (resident, expected_read, expected_skipped) in cases.items():
            with self.subTest(label):
                stats = {"read_bytes": 0, "planned_bytes": 0, "resident_skipped_bytes": 0}
                with mock.patch.object(self.warm, "_resident_subranges", side_effect=resident):
                    bytes_read, reason = self.warm.warm_ranges(
                        ranges,
                        skip_resident=True,
                        stats=stats,
                        proc_cgroup=proc_cg,
                        cgroup_root=cg_root,
                    )
                self.assertEqual(reason, "complete")
                self.assertEqual(bytes_read, expected_read)
                self.assertEqual(stats["resident_skipped_bytes"], expected_skipped)
                self.assertEqual(stats["read_bytes"], expected_read)

    def test_missing_subranges_is_the_complement(self) -> None:
        missing = self.warm._missing_subranges
        self.assertEqual(missing((0, 100), []), [(0, 100)])
        self.assertEqual(missing((0, 100), [(0, 100)]), [])
        self.assertEqual(missing((0, 100), [(10, 20), (30, 40)]), [(0, 10), (20, 30), (40, 100)])
        self.assertEqual(missing((0, 100), [(0, 10), (90, 100)]), [(10, 90)])

    def test_readahead_hint_requests_willneed(self) -> None:
        if not hasattr(os, "posix_fadvise"):
            self.skipTest("posix_fadvise unavailable")
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)
        proc_cg, cg_root, _cg_dir = self._make_fake_cgroup(
            "readahead", high=str(1 << 40), max_val="max", current="0"
        )
        with mock.patch("os.posix_fadvise") as advice:
            bytes_read, reason = self.warm.warm_ranges(
                ranges, proc_cgroup=proc_cg, cgroup_root=cg_root
            )
        self.assertEqual((bytes_read, reason), (192, "complete"))
        self.assertTrue(advice.called)
        for call in advice.call_args_list:
            self.assertEqual(call.args[3], os.POSIX_FADV_WILLNEED)

    def test_budget_check_covers_whole_readahead_window(self) -> None:
        """Delayed page-cache charging: each check must budget the advised window."""
        if not hasattr(os, "posix_fadvise"):
            self.skipTest("posix_fadvise unavailable")
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)
        proc_cg, cg_root, _cg_dir = self._make_fake_cgroup(
            "window", high=str(1 << 40), max_val="max", current="0"
        )
        needs: list[int] = []
        advised: list[int] = []
        real_check = self.warm.check_cgroup_budget

        def spy_check(cgroup_dir, need, **kw):
            needs.append(need)
            return real_check(cgroup_dir, need, **kw)

        with (
            mock.patch.object(self.warm, "check_cgroup_budget", side_effect=spy_check),
            mock.patch("os.posix_fadvise", side_effect=lambda fd, off, ln, adv: advised.append(ln)),
        ):
            bytes_read, reason = self.warm.warm_ranges(
                ranges, chunk_bytes=16, proc_cgroup=proc_cg, cgroup_root=cg_root
            )
        self.assertEqual(reason, "complete")
        self.assertTrue(advised)
        chunk_needs = [n for n in needs if n > 0]
        self.assertEqual(len(chunk_needs), len(advised))
        for need, ln in zip(chunk_needs, advised):
            self.assertGreaterEqual(need, ln)

    def test_defaults_read_in_large_chunks_with_small_headroom(self) -> None:
        self.assertGreaterEqual(self.warm.CHUNK_BYTES, 16 * 1024 * 1024)
        self.assertGreaterEqual(self.warm.READAHEAD_BYTES, self.warm.CHUNK_BYTES)
        self.assertLessEqual(self.warm.HEADROOM_BYTES, 128 * 1024 * 1024)

    def test_parent_exit_stops_health_poll_and_warm_ranges(self) -> None:
        gguf_path, _data_offset, _ext = self._build_fixture()
        ranges = self.warm.compute_expert_ranges(gguf_path, n_cpu_moe=2)

        # Parent exit during warm_ranges (simulated getppid change after first chunk).
        ppid_seq = iter([1234, 1])
        with (
            mock.patch.object(self.warm, "resolve_cgroup_dir", return_value=Path("/sys/fs/cgroup/test.scope")),
            mock.patch.object(self.warm, "check_cgroup_budget", return_value=(True, None)),
            mock.patch("os.getppid", side_effect=lambda: next(ppid_seq)),
        ):
            bytes_read, reason = self.warm.warm_ranges(
                ranges,
                chunk_bytes=64,
                parent_pid=1234,
            )
        self.assertEqual(reason, "parent_exited")
        self.assertEqual(bytes_read, 64)

        # Parent exit during wait_for_health stops polling immediately.
        health_ppids = iter([1234, 1])
        with (
            mock.patch("os.getppid", side_effect=lambda: next(health_ppids)),
            mock.patch("urllib.request.urlopen", side_effect=OSError("refused")) as m_urlopen,
            mock.patch("time.sleep"),
        ):
            ok = self.warm.wait_for_health(
                "http://127.0.0.1:8080/health",
                timeout_s=60.0,
                poll_interval_s=0.01,
                parent_pid=1234,
            )
        self.assertFalse(ok)
        self.assertEqual(m_urlopen.call_count, 1)

        # CLI main with --wait-health exits with parent_exited and does not warm.
        err = io.StringIO()
        cli_ppids = iter([1234, 1, 1])
        with (
            mock.patch("os.getppid", side_effect=lambda: next(cli_ppids)),
            mock.patch.object(self.warm, "_set_pdeathsig"),
            mock.patch.object(self.warm, "wait_for_health", return_value=False),
            mock.patch.object(self.warm, "warm_ranges") as m_warm,
            mock.patch("sys.stderr", err),
        ):
            rc = self.warm.main([str(gguf_path), "--n-cpu-moe", "2", "--wait-health", "http://127.0.0.1:8080/health"])
        self.assertEqual(rc, 0)
        m_warm.assert_not_called()
        logged = json.loads(err.getvalue().strip())
        self.assertEqual(logged["stop_reason"], "parent_exited")
        self.assertEqual(logged["bytes_read"], 0)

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
        with (
            mock.patch.object(self.warm, "resolve_cgroup_dir", return_value=Path("/sys/fs/cgroup/test.scope")),
            mock.patch.object(self.warm, "check_cgroup_budget", return_value=(True, None)),
            mock.patch("sys.stdout", out2),
            mock.patch("sys.stderr", err2),
        ):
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

    @staticmethod
    @contextlib.contextmanager
    def _llama_arg_env(env: dict[str, str] | None = None):
        """Run with the CPU-MoE LLAMA_ARG_* vars cleared, then the given overrides."""
        cpu_moe_keys = ("LLAMA_ARG_N_CPU_MOE", "LLAMA_ARG_CPU_MOE")
        saved = {key: os.environ.pop(key) for key in cpu_moe_keys if key in os.environ}
        try:
            with mock.patch.dict(os.environ, env or {}):
                yield
        finally:
            os.environ.update(saved)

    def _model(self, root: Path, *, moe: bool = False) -> Path:
        name = "synth-moe.gguf" if moe else "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"
        model = root / name
        if model.exists():
            return model
        arch = "qwen35moe" if moe else "qwen35"
        metadata = {
            "general.architecture": arch,
            f"{arch}.block_count": 32,
            f"{arch}.context_length": 32768,
            f"{arch}.embedding_length": 4096,
            f"{arch}.attention.head_count": 32,
            f"{arch}.attention.head_count_kv": 8,
        }
        if moe:
            # MoE mode needs the header to declare experts; the preflight itself is stubbed.
            metadata[f"{arch}.expert_count"] = 8
        _write_synthetic_gguf_with_data(model, metadata, [])
        return model

    def _run_dry_run(
        self,
        root: Path,
        extra_flags: list[str],
        *,
        n_cpu_moe: str | None = "10",
        moe: bool = False,
        env: dict[str, str] | None = None,
        resolve_cpu_moe: tuple[int | None, dict | None] | None = None,
    ) -> dict:
        model = self._model(root, moe=moe)
        fake_server = root / "llama-server"
        if not fake_server.exists():
            fake_server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_server.chmod(0o755)
        fake_so = root / "libggml-xdna.so"
        if not fake_so.exists():
            fake_so.write_bytes(b"")

        cli = ["serve", "--model", str(model), "--dry-run", "--json"]
        if n_cpu_moe is not None:
            cli.extend(["--n-cpu-moe", str(n_cpu_moe)])
        cli.extend(extra_flags)

        out = io.StringIO()
        with self._llama_arg_env(env), contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(self.coh, "select_serve_toolchain", return_value=(fake_server, fake_so))
            )
            stack.enter_context(mock.patch.object(self.coh, "probe_systemd_run", return_value=True))
            stack.enter_context(
                mock.patch.object(self.coh, "read_mem_available_bytes", return_value=24 * 1024**3)
            )
            stack.enter_context(
                mock.patch.object(
                    self.coh, "read_gpu_memory_info", return_value={"gtt_total_bytes": 16 * 1024**3}
                )
            )
            if resolve_cpu_moe is not None:
                stack.enter_context(
                    mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=resolve_cpu_moe)
                )
            stack.enter_context(mock.patch("sys.stdout", out))
            rc = self.coh.main(cli)
        self.assertEqual(rc, 0)
        return json.loads(out.getvalue())

    @staticmethod
    def _warm_script(plan: dict) -> str | None:
        argv = plan["argv"]
        for idx in range(len(argv) - 2):
            if argv[idx] == "sh" and argv[idx + 1] == "-c" and "warm_ranges.py" in argv[idx + 2]:
                return argv[idx + 2]
        return None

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

    def test_warm_experts_command_skips_resident_pages(self) -> None:
        """K-W1: cohercer's warm-up must not re-read pages the server already has."""
        by_n = self.coh.warm_experts_command("model.gguf", n_cpu_moe=11)
        by_set = self.coh.warm_experts_command("model.gguf", layer_spec="10-21")
        for cmd in (by_n, by_set):
            self.assertIn("--skip-resident", cmd)

    def test_warm_n_follows_extra_arg_n_cpu_moe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = self._run_dry_run(
                root, ["--warm-experts", "--extra-arg=--n-cpu-moe=12"], n_cpu_moe=None
            )
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--n-cpu-moe 12", script)
        self.assertIn("--n-cpu-moe=12", plan["argv"])

    def test_warm_n_follows_llama_arg_n_cpu_moe_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = self._run_dry_run(
                root, ["--warm-experts"], n_cpu_moe=None, env={"LLAMA_ARG_N_CPU_MOE": "7"}
            )
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--n-cpu-moe 7", script)

    def test_cpu_moe_warms_all_model_moe_layers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = self._run_dry_run(
                root,
                ["--warm-experts", "--extra-arg=--cpu-moe"],
                n_cpu_moe=None,
                moe=True,
                resolve_cpu_moe=(None, None),
            )
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--n-cpu-moe 32", script)

    def test_preflight_picked_n_is_used_when_nothing_overrides(self) -> None:
        report = {
            "applicable": True,
            "fits": True,
            "rows": [],
            "selected_n": 14,
            "best_effort_n": 14,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = self._run_dry_run(
                root, ["--warm-experts"], n_cpu_moe=None, moe=True, resolve_cpu_moe=(14, report)
            )
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--n-cpu-moe 14", script)

    def test_warm_experts_warms_the_explicit_layer_set(self) -> None:
        """WP-L4a review: --warm-experts must warm the -ot set, not first-N."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = self._run_dry_run(
                root,
                ["--warm-experts", "--cpu-moe-layers", "10-12,15"],
                n_cpu_moe=None,
            )
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--layers 10-12,15", script)
        self.assertNotIn("--n-cpu-moe", script)
        self.assertNotIn("--mtp-layer", script)

    def test_warm_experts_layer_set_comes_from_the_preflight_report(self) -> None:
        report = {
            "applicable": True,
            "fits": True,
            "rows": [],
            "selected_n": 8,
            "best_effort_n": 8,
            "cpu_moe_layers": [3, 4, 5, 9],
            "n_layer": 32,
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            plan = self._run_dry_run(
                root,
                ["--warm-experts", "--cpu-moe-layers", "3-5"],
                n_cpu_moe=None,
                moe=True,
                resolve_cpu_moe=(None, report),
            )
        script = self._warm_script(plan)
        self.assertIsNotNone(script)
        self.assertIn("--layers 3-5,9", script)
        self.assertNotIn("--n-cpu-moe", script)

    def test_zero_n_cpu_moe_skips_the_warm_up(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            off_plan = self._run_dry_run(root, [], n_cpu_moe="0")
            on_plan = self._run_dry_run(root, ["--warm-experts"], n_cpu_moe="0")
        self.assertIsNone(self._warm_script(on_plan))
        self.assertEqual(off_plan["argv"], on_plan["argv"])

    def test_stop_sigterms_scope_warm_ranges_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc_root = root / "proc"
            cg_root = root / "cgroup"
            cg_dir = cg_root / "user.slice" / "cohercer.scope"
            cg_dir.mkdir(parents=True)
            (cg_dir / "cgroup.procs").write_text("4001\n4002\n4003\n", encoding="utf-8")

            for pid, cmdline in (
                (4001, b"/usr/bin/llama-server\x00--port\x008080\x00"),
                (4002, b"python3\x00/opt/scripts/warm_ranges.py\x00model.gguf\x00"),
                (4003, b"/bin/bash\x00-c\x00sleep 10\x00"),
            ):
                pdir = proc_root / str(pid)
                pdir.mkdir(parents=True)
                (pdir / "cmdline").write_bytes(cmdline)
            (proc_root / "4001" / "cgroup").write_text("0::/user.slice/cohercer.scope\n", encoding="utf-8")

            with mock.patch("os.kill") as m_kill:
                killed = self.coh._terminate_scope_warm_ranges(
                    4001, proc_root=proc_root, cgroup_root=cg_root
                )
        self.assertEqual(killed, [4002])
        m_kill.assert_called_once_with(4002, signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
