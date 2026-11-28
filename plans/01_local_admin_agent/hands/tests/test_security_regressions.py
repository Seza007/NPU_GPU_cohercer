"""Focused regression probes for runner Git isolation, audit integrity and gate privacy."""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from common.schemas import ModVerdict, OutboundRequest
from gate.pipeline import run as run_pipeline
from hands import runner as runner_module
from hands.audit import AuditLog, default_audit
from hands.audit_tail import main as audit_tail_main
from hands.policy import classify
from hands.runner import run


class GitConfigIsolationTests(unittest.TestCase):
    def _repo(self, root: Path):
        env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
        subprocess.run(["git", "init", "-q"], cwd=root, env=env, check=True)
        subprocess.run(["git", "-c", "user.name=synthetic", "-c", "user.email=synthetic@example.invalid",
                        "config", "core.autocrlf", "false"], cwd=root, env=env, check=True)
        (root / "sample.txt").write_text("base text\n", encoding="utf-8")
        (root / ".gitattributes").write_text("sample.txt diff=probe\n", encoding="utf-8")
        subprocess.run(["git", "add", "sample.txt", ".gitattributes"], cwd=root, env=env, check=True)
        subprocess.run(["git", "-c", "user.name=synthetic", "-c", "user.email=synthetic@example.invalid",
                        "commit", "-q", "--allow-empty", "-m", "seed"], cwd=root, env=env, check=True)

    def test_allowlisted_git_commands_ignore_repo_program_configuration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._repo(root)
            marker_dir = root / "markers"
            marker_dir.mkdir()

            def stub(name):
                path = root / f"{name}.sh"
                marker = marker_dir / name
                path.write_text(f"#!/bin/sh\nprintf marker > '{marker}'\n", encoding="utf-8")
                path.chmod(0o700)
                return path

            names = ["fsmonitor", "pager", "external_diff", "textconv", "ssh", "editor",
                     "alias", "included", "hook"]
            programs = {name: stub(name) for name in names}
            included = root / "included.ini"
            included.write_text(f"[core]\n fsmonitor = {programs['included']}\n", encoding="utf-8")
            config = root / ".git" / "config"
            with config.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"\n[core]\n fsmonitor = {programs['fsmonitor']}\n"
                    f" pager = {programs['pager']}\n sshCommand = {programs['ssh']}\n editor = {programs['editor']}\n"
                    f"[diff]\n external = {programs['external_diff']}\n"
                    f"[diff \"probe\"]\n textconv = {programs['textconv']}\n"
                    f"[alias]\n status = !{programs['alias']}\n"
                    "[safe]\n directory = *\n"
                    f"[include]\n path = {included}\n"
                )
            hooks = root / ".git" / "hooks"
            hooks.mkdir(exist_ok=True)
            hook = hooks / "pre-commit"
            hook.write_text(f"#!/bin/sh\nprintf marker > '{marker_dir / 'hook'}'\n", encoding="utf-8")
            hook.chmod(0o700)
            # Make both unstaged and committed diff content available to any
            # configured text conversion driver if the runner fails to suppress it.
            (root / "sample.txt").write_text("changed text\n", encoding="utf-8")

            inherited = {
                "PAGER": str(programs["pager"]), "GIT_PAGER": str(programs["pager"]),
                "EDITOR": str(programs["editor"]), "VISUAL": str(programs["editor"]),
                "LESSOPEN": f"|{programs['external_diff']} %s", "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "core.fsmonitor", "GIT_CONFIG_VALUE_0": str(programs["fsmonitor"]),
            }
            with mock.patch.dict(os.environ, inherited, clear=False):
                for command in (["git", "status"], ["git", "diff"], ["git", "log"]):
                    with self.subTest(command=command):
                        result = run(command, root)
                        self.assertEqual(result["classification"], "allow")
                        self.assertFalse(result["timed_out"])
            self.assertEqual(list(marker_dir.iterdir()), [], "a repo or inherited Git program ran")

    def test_real_runner_injects_required_git_environment_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            real_popen = subprocess.Popen
            seen = []

            def capture(*args, **kwargs):
                seen.append((args[0], kwargs["env"]))
                return real_popen(*args, **kwargs)

            with mock.patch.object(runner_module.subprocess, "Popen", side_effect=capture):
                run(["git", "diff"], td)
                run(["git", "log"], td)
                run(["git", "status"], td)
            expected_env = {
                "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_PAGER": "cat", "GIT_OPTIONAL_LOCKS": "0",
            }
            for argv, env in seen:
                for key, value in expected_env.items():
                    self.assertEqual(env[key], value)
                self.assertEqual(argv[1:7], ["-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
                                              "-c", "core.pager=cat"])
            for argv, _env in seen:
                if argv[7] in {"diff", "log"}:
                    self.assertIn("--no-ext-diff", argv)
                    self.assertIn("--no-textconv", argv)

    def test_git_policy_rejects_program_and_output_flags(self):
        for argv in (["git", "-c", "core.pager=evil", "status"],
                     ["git", "status", "--config=evil"], ["git", "diff", "--output", "/tmp/x"],
                     ["git", "log", "--exec", "evil"]):
            with self.subTest(argv=argv):
                self.assertNotEqual(classify(argv, "/tmp"), "allow")


class AuditChainRegressionTests(unittest.TestCase):
    def _three_rows(self, path):
        log = AuditLog(path)
        for stage in ("one", "two", "three"):
            log.write(stage, {"value": "synthetic"}, {}, False)
        return log

    def test_detects_edit_delete_reorder_truncated_tail_and_forged_append(self):
        for operation in ("edit", "delete", "reorder", "truncate", "append"):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as td:
                path = Path(td) / "audit.jsonl"
                log = self._three_rows(path)
                lines = path.read_bytes().splitlines()
                if operation == "edit":
                    row = json.loads(lines[0]); row["stage"] = "edited"
                    lines[0] = json.dumps(row, separators=(",", ":")).encode()
                    path.write_bytes(b"\n".join(lines) + b"\n")
                elif operation == "delete":
                    path.write_bytes(b"\n".join(lines[:1] + lines[2:]) + b"\n")
                elif operation == "reorder":
                    path.write_bytes(b"\n".join([lines[1], lines[0], lines[2]]) + b"\n")
                elif operation == "truncate":
                    path.write_bytes(b"\n".join(lines[:-1]) + b"\n" + lines[-1][:-8])
                else:
                    forged = json.dumps({"stage": "forged", "prev": "f" * 64}, separators=(",", ":")).encode()
                    path.write_bytes(path.read_bytes() + forged + b"\n")
                self.assertFalse(log.verify())

    def test_torn_tail_is_reported_and_not_used_as_predecessor(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            log.write("first", None, {}, False)
            path.write_bytes(path.read_bytes() + b'{"partial":')
            self.assertFalse(log.verify())
            log.write("second", None, {}, False)
            self.assertFalse(log.verify())

    def test_audit_tail_verify_reports_malformed_and_forged_lines(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            log.write("first", None, {}, False)
            path.write_bytes(path.read_bytes() + b'{"stage":"forged","prev":"bad"}\n')
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(audit_tail_main(["--verify", str(path)]), 1)
            self.assertIn("BROKEN", err.getvalue())

    def test_legacy_records_chain_into_new_records_and_later_legacy_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            legacy = json.dumps({"stage": "legacy", "request": None}, separators=(",", ":")).encode()
            path.write_bytes(legacy + b"\n")
            log = AuditLog(path)
            log.write("modern", None, {}, False)
            log.write("modern-followup", None, {}, False)
            self.assertTrue(log.verify())
            rows = path.read_bytes().splitlines()
            intact_rows = rows.copy()
            modern = json.loads(rows[1]); modern["stage"] = "tampered"
            rows[1] = json.dumps(modern, separators=(",", ":")).encode()
            path.write_bytes(b"\n".join(rows) + b"\n")
            self.assertFalse(log.verify())
            intact_rows.append(b'{"stage":"unhashed legacy"}')
            path.write_bytes(b"\n".join(intact_rows) + b"\n")
            self.assertFalse(log.verify())

    def test_multiprocess_writers_form_one_valid_chain_and_api_signatures_remain_stable(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            ctx = __import__("multiprocessing").get_context("fork")
            workers = [ctx.Process(target=_write_audit_rows, args=(str(path), i)) for i in range(4)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(15)
            self.assertTrue(all(worker.exitcode == 0 for worker in workers))
            self.assertTrue(AuditLog(path).verify())
        self.assertEqual(list(inspect.signature(AuditLog.write).parameters),
                         ["self", "stage", "request", "detail", "approved"])
        self.assertEqual(list(inspect.signature(default_audit).parameters),
                         ["stage", "request", "detail", "approved"])


def _write_audit_rows(path, worker):
    log = AuditLog(path)
    for index in range(8):
        log.write("worker", {"worker": worker, "index": index}, {"synthetic": True}, False)


class ZeroRoundAuditTests(unittest.TestCase):
    def test_blocked_zero_round_record_never_contains_raw_draft(self):
        sentinel = "synthetic-raw-draft-marker"
        draft = OutboundRequest("debugging", f"{sentinel} setup", "synthetic question", [])
        records = []
        result = run_pipeline(draft, mod=lambda _req: ModVerdict(False, [], None),
                              approve=lambda _req: True, cloud=lambda _req: self.fail("must not send"),
                              denylist=[], audit=lambda *args: records.append(args), max_rounds=0)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][0], "blocked")
        self.assertIsNone(records[0][1])
        self.assertNotIn(sentinel, repr(records[0]))


if __name__ == "__main__":
    unittest.main()
