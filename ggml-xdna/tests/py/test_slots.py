"""WP-O5 (T3 KV persistence) tests for ggml-xdna/scripts/cohercer.py.

Covers:
  * `slot_fstype` (the mockable ``findmnt -n -o FSTYPE -T`` probe).
  * `check_slot_dir` / `ensure_slot_dir` safety refusals: ntfs3/ntfs/fuseblk/
    exfat/vfat and the ADATA /run/media mount, with the directory created only
    after the check passes.
  * `prune_slot_dir` quota: only ``cohercer-*.bin`` files are deleted, oldest
    mtime first, and nothing else in the directory is touched.
  * `build_serve_command` argv: ``--slot-save-path`` and the qwen4exp
    ``--ctx-checkpoints`` appear only while slot persistence is enabled.
  * `cohercer slot save|restore <name>`: URL/body construction and CLI wiring.

Stdlib-only, mocked findmnt/urllib, and tmp dirs for the filesystem.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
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


def _has_pair(argv: list[str], flag: str, value: str) -> bool:
    for idx in range(len(argv) - 1):
        if argv[idx] == flag and argv[idx + 1] == value:
            return True
    return False


class _FakeResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc) -> bool:
        return False


class SlotDirSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def test_presets_default_slot_dir_off(self) -> None:
        for key, preset in self.coh.PRESETS.items():
            self.assertIn("slot_dir", preset, key)
            self.assertIsNone(preset["slot_dir"], key)
        # 8, not upstream's 32: see docs/notes/2026-12-13-guard-refusals.md.
        self.assertEqual(self.coh.PRESETS["qwen4-35b"]["ctx_checkpoints"], 8)
        self.assertEqual(self.coh.PRESETS["27b"]["ctx_checkpoints"], 1)
        for key in ("9b", "9b-npu"):
            self.assertEqual(self.coh.PRESETS[key]["ctx_checkpoints"], 8, key)
        self.assertIsNone(self.coh.PRESETS["inkling"].get("ctx_checkpoints"))

    def test_slot_fstype_probes_findmnt_on_nearest_ancestor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_probe_") as td:
            missing = Path(td) / "nested" / "slots"
            with mock.patch.object(
                self.coh, "_run_bounded", return_value=(0, "ext4\n", "")
            ) as run:
                self.assertEqual(self.coh.slot_fstype(missing), "ext4")
            argv = run.call_args.args[0]
            self.assertEqual(argv[:4], ["findmnt", "-n", "-o", "FSTYPE"])
            self.assertEqual(argv[4], "-T")
            self.assertEqual(argv[5], str(Path(td)))

    def test_slot_fstype_returns_none_when_findmnt_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_probe_fail_") as td:
            with mock.patch.object(self.coh, "_run_bounded", return_value=(1, "", "boom")):
                self.assertIsNone(self.coh.slot_fstype(Path(td)))

    def test_ntfs_style_filesystems_are_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_fs_") as td:
            target = Path(td) / "slots"
            for fstype in sorted(self.coh.SLOT_REFUSED_FSTYPES):
                with self.subTest(fstype=fstype):
                    with mock.patch.object(self.coh, "slot_fstype", return_value=fstype):
                        with self.assertRaises(self.coh.CohercerError) as ctx:
                            self.coh.check_slot_dir(target)
                    self.assertIn(fstype, str(ctx.exception))
            self.assertFalse(target.exists(), "refused slot dir must not be created")

    def test_adata_run_media_path_is_refused_without_findmnt(self) -> None:
        for path in (
            "/run/media/eternal_whisker/ADATA SC610/slots",
            "/run/media/eternal_whisker/ADATA SC610",
            "/run/media",
        ):
            with self.subTest(path=path):
                with mock.patch.object(
                    self.coh, "slot_fstype",
                    side_effect=AssertionError("findmnt must not run for /run/media"),
                ):
                    with self.assertRaises(self.coh.CohercerError) as ctx:
                        self.coh.check_slot_dir(path)
                self.assertIn("/run/media", str(ctx.exception))

    def test_adata_symlink_relative_and_home_paths_are_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_alias_") as td:
            root = Path(td)
            alias = root / "media-alias"
            alias.symlink_to("/run/media/eternal_whisker/ADATA SC610", target_is_directory=True)
            paths = [alias / "slots", Path("media-alias/slots"), Path("~/media-alias/slots")]
            cwd = Path.cwd()
            try:
                os.chdir(root)
                with mock.patch.dict(os.environ, {"HOME": td}):
                    for path in paths:
                        with self.subTest(path=str(path)):
                            with mock.patch.object(
                                self.coh, "slot_fstype",
                                side_effect=AssertionError("resolved ADATA path must be refused first"),
                            ):
                                with self.assertRaises(self.coh.CohercerError) as ctx:
                                    self.coh.check_slot_dir(path)
                            self.assertIn("/run/media", str(ctx.exception))
            finally:
                os.chdir(cwd)

    def test_allowed_filesystems_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_ok_") as td:
            target = Path(td) / "slots"
            for fstype in ("ext4", "xfs", "btrfs"):
                with self.subTest(fstype=fstype):
                    with mock.patch.object(self.coh, "slot_fstype", return_value=fstype):
                        self.assertEqual(self.coh.check_slot_dir(target), Path(os.path.realpath(target)))

    def test_unknown_or_unlisted_filesystems_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_fail_closed_") as td:
            target = Path(td) / "slots"
            for fstype in (None, "", "   ", "tmpfs", "nfs", "nfs4", "overlay"):
                with self.subTest(fstype=fstype):
                    with mock.patch.object(self.coh, "slot_fstype", return_value=fstype):
                        with self.assertRaises(self.coh.CohercerError):
                            self.coh.check_slot_dir(target)
                    self.assertFalse(target.exists(), "refused slot dir must not be created")

    def test_findmnt_failure_timeout_or_empty_refuses_slot_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_findmnt_err_") as td:
            target = Path(td) / "slots"
            for run_result in ((1, "", "boom"), (None, "", "timed out"), (0, "\n  \n", "")):
                with self.subTest(run_result=run_result):
                    with mock.patch.object(self.coh, "_run_bounded", return_value=run_result):
                        with self.assertRaises(self.coh.CohercerError):
                            self.coh.ensure_slot_dir(target, 1 * MIB)
                    self.assertFalse(target.exists())

    def test_ensure_slot_dir_creates_only_after_check_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_ensure_") as td:
            refused = Path(td) / "refused"
            with mock.patch.object(self.coh, "slot_fstype", return_value="ntfs3"):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh.ensure_slot_dir(refused, 1 * MIB)
            self.assertFalse(refused.exists())

            allowed = Path(td) / "allowed" / "nested"
            with mock.patch.object(self.coh, "slot_fstype", return_value="ext4"):
                created, pruned = self.coh.ensure_slot_dir(allowed, 1 * MIB)
            self.assertEqual(created, Path(os.path.realpath(allowed)))
            self.assertTrue(allowed.is_dir())
            self.assertEqual(stat.S_IMODE(os.lstat(created).st_mode), 0o700)
            self.assertEqual(pruned, [])

    def test_ensure_slot_dir_rechecks_realpath_and_fstype_after_mkdir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_recheck_") as td:
            root = Path(td)
            real_base = root / "real"
            real_base.mkdir()
            alias = root / "alias"
            alias.symlink_to(real_base, target_is_directory=True)
            target = alias / "slots"

            # fstype flips to disallowed after mkdir
            with mock.patch.object(self.coh, "slot_fstype", side_effect=["ext4", "tmpfs"]):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh.ensure_slot_dir(target, 1 * MIB)

            # Returns realpath (not symlink alias) when both checks pass
            with mock.patch.object(self.coh, "slot_fstype", return_value="xfs"):
                created, _ = self.coh.ensure_slot_dir(target, 1 * MIB)
            self.assertEqual(created, Path(os.path.realpath(real_base / "slots")))

            # realpath under /run/media/ after mkdir is refused
            with mock.patch.object(self.coh, "slot_fstype", return_value="ext4"):
                with mock.patch.object(
                    self.coh.os.path,
                    "realpath",
                    side_effect=[str(target), "/run/media/user/ADATA/slots"],
                ):
                    with self.assertRaises(self.coh.CohercerError):
                        self.coh.ensure_slot_dir(target, 1 * MIB)


class SlotQuotaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def _file(self, path: Path, size: int, mtime: float) -> Path:
        path.write_bytes(b"\0" * size)
        os.utime(path, (mtime, mtime))
        return path

    def test_quota_deletes_only_cohercer_bins_oldest_first(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_quota_") as td:
            root = Path(td)
            old = self._file(root / "cohercer-old.bin", 3 * MIB, 1_000_000)
            mid = self._file(root / "cohercer-mid.bin", 3 * MIB, 2_000_000)
            new = self._file(root / "cohercer-new.bin", 3 * MIB, 3_000_000)
            others = [
                self._file(root / "other.bin", 4 * MIB, 500),
                self._file(root / "cohercer-notes.txt", 4 * MIB, 500),
                self._file(root / "cohercer-thing.bin.bak", 4 * MIB, 500),
            ]
            (root / "cohercer-dir.bin").mkdir()

            # 9 MiB of cohercer slots: a 5 MiB quota deletes the two oldest.
            removed = self.coh.prune_slot_dir(root, 5 * MIB)
            self.assertEqual([p.name for p in removed], [old.name, mid.name])
            self.assertFalse(old.exists())
            self.assertFalse(mid.exists())
            self.assertTrue(new.exists())
            for path in others:
                self.assertTrue(path.exists(), f"{path} was touched")
            self.assertTrue((root / "cohercer-dir.bin").is_dir())

    def test_quota_never_follows_or_deletes_symlinks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_symlinks_") as td:
            root = Path(td)
            external = root / "outside.bin"
            external.write_bytes(b"external data")
            slot_link = root / "cohercer-linked.bin"
            slot_link.symlink_to(external)
            dir_link = root / "cohercer-dir-link.bin"
            dir_link.symlink_to(root, target_is_directory=True)
            self._file(root / "cohercer-real.bin", 2 * MIB, 1_000_000)

            removed = self.coh.prune_slot_dir(root, 0)
            self.assertEqual([path.name for path in removed], ["cohercer-real.bin"])
            self.assertTrue(slot_link.is_symlink())
            self.assertTrue(dir_link.is_symlink())
            self.assertEqual(external.read_bytes(), b"external data")

    def test_quota_is_a_no_op_under_the_limit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_quota_ok_") as td:
            root = Path(td)
            keep = self._file(root / "cohercer-keep.bin", 1 * MIB, 1_000_000)
            self.assertEqual(self.coh.prune_slot_dir(root, 4 * MIB), [])
            self.assertTrue(keep.exists())

    def test_quota_counts_only_cohercer_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_quota_foreign_") as td:
            root = Path(td)
            keep = self._file(root / "cohercer-keep.bin", 1 * MIB, 1_000_000)
            self._file(root / "huge-foreign.bin", 100 * MIB, 500)
            self.assertEqual(self.coh.prune_slot_dir(root, 2 * MIB), [])
            self.assertTrue(keep.exists())

    def test_prune_missing_dir_is_a_no_op(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_quota_missing_") as td:
            self.assertEqual(self.coh.prune_slot_dir(Path(td) / "absent", 1 * MIB), [])

    def test_quota_skips_recently_modified_files_and_never_recurses(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_recent_") as td:
            root = Path(td)
            now = time.time()
            old = self._file(root / "cohercer-old.bin", 3 * MIB, now - 300)
            fresh = self._file(root / "cohercer-fresh.bin", 3 * MIB, now - 10)
            nested_dir = root / "nested"
            nested_dir.mkdir()
            nested_file = self._file(nested_dir / "cohercer-nested.bin", 3 * MIB, 1_000_000)

            removed = self.coh.prune_slot_dir(root, 1 * MIB)
            self.assertEqual([p.name for p in removed], [old.name])
            self.assertFalse(old.exists())
            self.assertTrue(fresh.exists(), "file modified in last 60s must not be pruned")
            self.assertTrue(nested_file.exists(), "prune must never recurse into subdirectories")


class SlotArgvAndServeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def setUp(self) -> None:
        # Other suites set these at process scope; clear them so serve behaves stock.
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

    def test_build_serve_command_slot_flags_only_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_argv_") as td:
            state_dir = Path(td) / "state"
            base = dict(
                llama_server="/opt/llama/llama-server",
                model_path="/models/m.gguf",
                backend_so="/repo/libggml-xdna.so",
                state_dir=state_dir,
                ngl=99,
                ctx=32768,
                profile=None,
                xdna=False,
            )
            off = self.coh.build_serve_command(**base)["argv"]
            self.assertNotIn("--slot-save-path", off)
            self.assertNotIn("--ctx-checkpoints", off)

            slot_dir = Path(td) / "slots"
            on = self.coh.build_serve_command(
                **base, slot_save_path=slot_dir, ctx_checkpoints=32
            )["argv"]
            self.assertTrue(_has_pair(on, "--slot-save-path", str(slot_dir)))
            self.assertTrue(_has_pair(on, "--ctx-checkpoints", "32"))

    def test_resolve_slot_dir_cli_preset_and_default(self) -> None:
        self.assertIsNone(self.coh.resolve_slot_dir(None, None))
        self.assertIsNone(self.coh.resolve_slot_dir(None, self.coh.PRESETS["qwen4-35b"]))
        self.assertEqual(
            self.coh.resolve_slot_dir("", None), Path("~/.cache/cohercer/slots").expanduser()
        )
        self.assertEqual(self.coh.resolve_slot_dir("/srv/slots", None), Path("/srv/slots"))
        preset = dict(self.coh.PRESETS["27b"], slot_dir="/preset/slots")
        self.assertEqual(self.coh.resolve_slot_dir(None, preset), Path("/preset/slots"))
        # The CLI flag wins over the preset key.
        self.assertEqual(self.coh.resolve_slot_dir("/cli/slots", preset), Path("/cli/slots"))

    def test_parser_slot_dir_and_quota_defaults(self) -> None:
        parser = self.coh.build_parser()
        self.assertIsNone(parser.parse_args(["serve"]).slot_dir)
        self.assertEqual(parser.parse_args(["serve"]).slot_quota_mib, 4096)
        self.assertEqual(parser.parse_args(["serve", "--slot-dir"]).slot_dir, "")
        self.assertEqual(
            parser.parse_args(["serve", "--slot-dir", "/x/slots"]).slot_dir, "/x/slots"
        )
        self.assertEqual(
            parser.parse_args(["serve", "--slot-quota-mib", "512"]).slot_quota_mib, 512
        )

    def _serve_dry_run(
        self, extra_cli: list[str], slot_fstype: str = "ext4"
    ) -> tuple[int, dict, str]:
        preset = self.coh.PRESETS["qwen4-35b"]
        report = {
            "applicable": True,
            "fits": True,
            "selected_n": 10,
            "best_effort_n": 10,
            "rows": [{"gtt_need_bytes": 0, "anon_need_bytes": 0, "hot_cpu_file_bytes": 0}],
        }
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(
                self.coh, "resolve_model_and_preset",
                return_value=(Path("/models/fake.gguf"), preset),
            ),
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(Path("/opt/llama-qwen4/llama-server"), Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=(10, report)),
            mock.patch.object(self.coh, "read_mem_available_bytes", return_value=20 * GIB),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=False),
            mock.patch.object(self.coh, "derive_physical_core_affinity", return_value=None),
            mock.patch.object(self.coh, "slot_fstype", return_value=slot_fstype),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = self.coh.main(
                ["serve", "--preset", "qwen4-35b", "--dry-run", "--json", *extra_cli]
            )
        return rc, (json.loads(out.getvalue()) if rc == 0 else {}), err.getvalue()

    def test_qwen4_dry_run_pins_ctx_checkpoints_and_adds_slot_dir_on_request(self) -> None:
        rc, plan, err = self._serve_dry_run([])
        self.assertEqual(rc, 0, err)
        self.assertNotIn("--slot-save-path", plan["argv"])
        # The preset's 8 differs from upstream's 32, so it is always emitted
        # (the launch guard budgets exactly what the server will keep).
        self.assertTrue(_has_pair(plan["argv"], "--ctx-checkpoints", "8"))
        self.assertEqual(plan["ctx_checkpoints"], 8)
        self.assertIsNone(plan["slot"]["dir"])

        with tempfile.TemporaryDirectory(prefix="cohercer_slot_dry_") as td:
            target = Path(td) / "slots"
            expected = str(target.resolve())
            rc, plan, err = self._serve_dry_run(["--slot-dir", str(target)])
            self.assertEqual(rc, 0, err)
            self.assertTrue(_has_pair(plan["argv"], "--slot-save-path", expected))
            self.assertTrue(_has_pair(plan["argv"], "--ctx-checkpoints", "8"))
            self.assertEqual(plan["slot"]["dir"], expected)
            self.assertEqual(plan["slot"]["ctx_checkpoints"], 8)
            self.assertEqual(plan["slot"]["quota_mib"], 4096)
            self.assertFalse(target.exists(), "dry-run must not create the slot dir")

    def test_serve_dry_run_refuses_ntfs_slot_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_dry_ntfs_") as td:
            target = Path(td) / "slots"
            rc, _, err = self._serve_dry_run(
                ["--slot-dir", str(target)], slot_fstype="ntfs3"
            )
            self.assertFalse(target.exists())
        self.assertEqual(rc, 1)
        self.assertIn("ntfs3", err)

    def test_non_qwen_preset_gets_no_ctx_checkpoints(self) -> None:
        preset = self.coh.PRESETS["27b"]
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_27b_") as td:
            target = Path(td) / "slots"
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
                mock.patch.object(self.coh, "probe_systemd_run", return_value=False),
                mock.patch.object(self.coh, "slot_fstype", return_value="ext4"),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
            ):
                rc = self.coh.main(
                    ["serve", "--preset", "27b", "--dry-run", "--json",
                     "--slot-dir", str(target)]
                )
        self.assertEqual(rc, 0, err.getvalue())
        plan = json.loads(out.getvalue())
        self.assertTrue(_has_pair(plan["argv"], "--slot-save-path", str(target.resolve())))
        # 27b pins a small checkpoint count (each ~150 MiB) and always emits it.
        self.assertEqual(plan["argv"].count("--ctx-checkpoints"), 1)
        self.assertTrue(_has_pair(plan["argv"], "--ctx-checkpoints", "1"))


class SlotSaveRestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def test_build_slot_request_url_and_body(self) -> None:
        url, body = self.coh.build_slot_request("save", "agent-prefix")
        self.assertEqual(url, "http://127.0.0.1:8080/slots/0?action=save")
        self.assertEqual(body, {"filename": "cohercer-agent-prefix.bin"})

        url, body = self.coh.build_slot_request("restore", "agent_1", host="10.0.0.5", port=9090)
        self.assertEqual(url, "http://10.0.0.5:9090/slots/0?action=restore")
        self.assertEqual(body, {"filename": "cohercer-agent_1.bin"})

        with self.assertRaises(self.coh.CohercerError):
            self.coh.build_slot_request("erase", "ok")

    def test_slot_name_validation(self) -> None:
        for good in ("a", "agent-prefix_1", "A" * 64):
            self.assertEqual(self.coh.validate_slot_name(good), good)
        for bad in (
            "", "has space", "../escape", "a/b", "x" * 65, "dot.name", "semi;colon", "name\n"
        ):
            with self.subTest(name=bad):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh.validate_slot_name(bad)

    def test_cmd_slot_posts_save_and_restore(self) -> None:
        calls: list[tuple[str, dict]] = []

        def _fake_post(url, payload, timeout=30.0):
            calls.append((url, payload))
            return 200, {"id_slot": 0}

        with tempfile.TemporaryDirectory(prefix="cohercer_slot_state_") as td:
            for action in ("save", "restore"):
                out = io.StringIO()
                with (
                    mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": td}),
                    mock.patch.object(self.coh, "_http_post_json", side_effect=_fake_post),
                    contextlib.redirect_stdout(out),
                ):
                    rc = self.coh.main(
                        ["slot", action, "agent", "--host", "127.0.0.1", "--port", "8081"]
                    )
                self.assertEqual(rc, 0)
                self.assertIn(f"slot {action} ok", out.getvalue())
        self.assertEqual(
            [call[0] for call in calls],
            [
                "http://127.0.0.1:8081/slots/0?action=save",
                "http://127.0.0.1:8081/slots/0?action=restore",
            ],
        )
        for _url, payload in calls:
            self.assertEqual(payload, {"filename": "cohercer-agent.bin"})

    def test_cmd_slot_uses_tracked_state_endpoint(self) -> None:
        captured: dict[str, str] = {}

        def _fake_post(url, payload, timeout=30.0):
            captured["url"] = url
            return 200, {}

        with tempfile.TemporaryDirectory(prefix="cohercer_slot_state2_") as td:
            (Path(td) / "server.json").write_text(
                json.dumps({"host": "127.0.0.2", "port": 9123}), encoding="utf-8"
            )
            with (
                mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": td}),
                mock.patch.object(self.coh, "_http_post_json", side_effect=_fake_post),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.coh.main(["slot", "save", "agent"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["url"], "http://127.0.0.2:9123/slots/0?action=save")

    def test_cmd_slot_uses_urllib_post_request(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_urllib_") as td:
            captured = {}

            def _fake_urlopen(req, timeout=30.0):
                captured["url"] = req.full_url
                captured["method"] = req.get_method()
                captured["body"] = json.loads(req.data.decode("utf-8"))
                captured["content_type"] = req.get_header("Content-type")
                return _FakeResponse(200, b'{"id_slot": 0}')

            with (
                mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": td}),
                mock.patch.object(self.coh.urllib.request, "urlopen", side_effect=_fake_urlopen),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.coh.main(["slot", "restore", "agent-prefix"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["url"], "http://127.0.0.1:8080/slots/0?action=restore")
        self.assertEqual(captured["body"], {"filename": "cohercer-agent-prefix.bin"})
        self.assertEqual(captured["content_type"], "application/json")

    def test_bad_slot_name_is_rejected_before_any_request(self) -> None:
        err = io.StringIO()
        with (
            mock.patch.object(self.coh, "_http_post_json") as post,
            contextlib.redirect_stderr(err),
        ):
            rc = self.coh.main(["slot", "save", "../etc/passwd"])
        self.assertEqual(rc, 1)
        self.assertIn("invalid slot name", err.getvalue())
        post.assert_not_called()

    def test_cmd_slot_reports_unreachable_server(self) -> None:
        err = io.StringIO()
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_none_") as td:
            with (
                mock.patch.object(self.coh, "_http_post_json", return_value=(None, None)),
                mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": td}),
                contextlib.redirect_stderr(err),
            ):
                rc = self.coh.main(["slot", "save", "agent"])
        self.assertEqual(rc, 1)
        self.assertIn("cannot reach llama-server", err.getvalue())

    def test_cmd_serve_refuses_before_pruning_when_server_is_running(self) -> None:
        preset = self.coh.PRESETS["qwen4-35b"]
        report = {
            "applicable": True,
            "fits": True,
            "selected_n": 10,
            "best_effort_n": 10,
            "rows": [{"gtt_need_bytes": 0, "anon_need_bytes": 0, "hot_cpu_file_bytes": 0}],
        }
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_running_") as td:
            root = Path(td)
            state_dir = root / "state"
            state_dir.mkdir()
            (state_dir / "server.pid").write_text("999999\n", encoding="utf-8")
            (state_dir / "server.json").write_text(json.dumps({"port": 8080}), encoding="utf-8")
            slot_dir = root / "slots"
            slot_dir.mkdir()
            old = slot_dir / "cohercer-old.bin"
            old.write_bytes(b"\0" * (2 * MIB))
            os.utime(old, (1_000_000, 1_000_000))

            err = io.StringIO()
            with (
                mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": str(state_dir)}),
                mock.patch.object(
                    self.coh, "resolve_model_and_preset",
                    return_value=(Path("/models/fake.gguf"), preset),
                ),
                mock.patch.object(
                    self.coh, "select_serve_toolchain",
                    return_value=(Path("/opt/llama-qwen4/llama-server"), Path("/repo/libggml-xdna.so")),
                ),
                mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=(10, report)),
                mock.patch.object(self.coh, "read_mem_available_bytes", return_value=20 * GIB),
                mock.patch.object(self.coh, "probe_systemd_run", return_value=False),
                mock.patch.object(self.coh, "derive_physical_core_affinity", return_value=None),
                mock.patch.object(self.coh, "_pid_is_alive", return_value=True),
                mock.patch.object(self.coh, "slot_fstype", return_value="ext4"),
                contextlib.redirect_stderr(err),
            ):
                rc = self.coh.main(
                    ["serve", "--preset", "qwen4-35b", "--slot-dir", str(slot_dir), "--slot-quota-mib", "0"]
                )
            self.assertEqual(rc, 1)
            self.assertIn("already running", err.getvalue())
            self.assertTrue(old.exists(), "must not prune slot_dir while server is running")

    def test_cmd_slot_acquires_slot_dir_lock_when_tracked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cohercer_slot_lock_") as td:
            root = Path(td)
            state_dir = root / "state"
            state_dir.mkdir()
            slot_dir = root / "slots"
            slot_dir.mkdir()
            (state_dir / "server.json").write_text(
                json.dumps({"host": "127.0.0.1", "port": 8080, "slot_dir": str(slot_dir)}),
                encoding="utf-8",
            )
            with (
                mock.patch.dict(os.environ, {"COHERCER_STATE_DIR": str(state_dir)}),
                mock.patch.object(self.coh, "_http_post_json", return_value=(200, {"id_slot": 0})),
                mock.patch.object(self.coh, "_slot_dir_lock", wraps=self.coh._slot_dir_lock) as lock_spy,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = self.coh.main(["slot", "save", "agent"])
            self.assertEqual(rc, 0)
            lock_spy.assert_called_once_with(Path(os.path.realpath(slot_dir)))


if __name__ == "__main__":
    unittest.main()
