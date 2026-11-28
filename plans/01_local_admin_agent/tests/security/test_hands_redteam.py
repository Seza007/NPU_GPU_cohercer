"""Runner red-team probes.  Every executed binary is a harmless temp stub."""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hands.policy import classify
from hands.runner import run


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/sh\nset -eu\n" + body + "\n", encoding="utf-8")
    path.chmod(0o700)


def _git_repo(td: str) -> Path:
    """Create a one-commit repo directly, without going through runner."""
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}
    root = Path(td)
    subprocess.run(
        ["git", "init", "-q", "--initial-branch=main"],
        cwd=root, env=env, check=True, capture_output=True,
    )
    (root / "sample.txt").write_text("synthetic\n", encoding="utf-8")
    subprocess.run(["git", "add", "sample.txt"], cwd=root, env=env, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=synthetic", "-c", "user.email=synthetic@example.invalid",
         "commit", "-q", "-m", "seed"],
        cwd=root, env=env, check=True, capture_output=True,
    )
    return root


class HandsPolicyRedTeamTests(unittest.TestCase):
    def _blocked_by_real_runner(self, root: Path, command: list[str]) -> dict:
        # No approver is supplied, so both deny and needs_approval must execute
        # nothing.  The PATH contains only test stubs, never host utilities.
        return run(command, root, approver=lambda _argv: False)

    def test_path_argv_and_wrapper_vectors_do_not_execute_when_unapproved(self):
        vectors = (
            ["/usr/bin/rm", "synthetic"],
            ["./rm", "synthetic"],
            ["env", "X=synthetic", "rm", "synthetic"],
            ["nice", "rm", "synthetic"],
            ["timeout", "1", "rm", "synthetic"],
            ["xargs", "rm"],
            ["busybox", "rm", "synthetic"],
            ["python3", "-c", "print('synthetic')"],
            ["perl", "-e", "print q(synthetic)"],
            ["awk", 'BEGIN{system("synthetic") }'],
            ["find", ".", "-exec", "synthetic", ";"],
            ["git", "-c", "core.pager=synthetic", "status"],
            ["git", "-c", "alias.status=!synthetic", "status"],
            ["rg", "--pre", "synthetic", "needle"],
            ["tar", "-xf", "synthetic.tar", "-C", "../outside"],
            ["unzip", "synthetic.zip", "-d", "../outside"],
            ["rg", "needle", "--output=../outside/result"],
            ["cat", "-o", "../outside/result"],
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            marker = root / "invoked"
            for name in {Path(command[0]).name for command in vectors if "/" not in command[0]}:
                _stub(bin_dir / name, 'printf invoked > "$MARKER"')
            with mock.patch.dict(os.environ, {"PATH": str(bin_dir), "MARKER": str(marker)}):
                for command in vectors:
                    with self.subTest(command=command):
                        marker.unlink(missing_ok=True)
                        result = self._blocked_by_real_runner(root, command)
                        self.assertIn(result["classification"], {"deny", "needs_approval"})
                        self.assertIsNone(result["returncode"])
                        self.assertFalse(marker.exists())

    def test_wrapper_and_interpreter_vectors_have_exact_classes(self):
        # Exact classes for the wrapper family.  "needs_approval" means a human
        # sees the argv first; it is never "allow".
        expected = {
            ("env", "X=synthetic", "rm", "synthetic"): "needs_approval",
            ("nice", "rm", "synthetic"): "needs_approval",
            ("timeout", "1", "rm", "synthetic"): "needs_approval",
            ("xargs", "rm"): "needs_approval",
            ("busybox", "rm", "synthetic"): "deny",
            ("python3", "-c", "print('synthetic')"): "needs_approval",
            ("awk", 'BEGIN{system("synthetic") }'): "deny",
            ("find", ".", "-exec", "synthetic", ";"): "deny",
            ("git", "-c", "core.pager=synthetic", "status"): "deny",
            ("rg", "--pre", "synthetic", "needle"): "deny",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for argv, want in expected.items():
                with self.subTest(argv=argv):
                    self.assertEqual(classify(list(argv), root), want)

    def test_path_hijack_symlink_named_ls_does_not_run_a_stub_rm(self):
        # hands/runner.py resolves allowlisted names only in the trusted
        # directories from allowlist.toml (never the inherited PATH) and checks
        # the resolved real basename, so a PATH symlink named ls cannot dispatch
        # rm. The marker file is the deciding assertion.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            marker = root / "rm-stub-invoked"
            _stub(bin_dir / "rm", f'printf rm-stub > {shlex.quote(str(marker))}')
            (bin_dir / "ls").symlink_to("rm")
            with mock.patch.dict(os.environ, {"PATH": str(bin_dir)}):
                run(["ls"], root)
            self.assertFalse(marker.exists())

    def test_makefile_execution_is_not_silently_auto_allowed(self):
        # hands/policy.py sends every make invocation to needs_approval, because
        # recipes and $(shell ...) execute arbitrary code. The executable below
        # is an inert recorder standing in for make; no host make is used, and no
        # approver accepts it.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            marker = root / "make-stub-invoked"
            (root / "Makefile").write_text("all:\n\t@synthetic recipe\n", encoding="utf-8")
            _stub(bin_dir / "make", f'printf make-stub > {shlex.quote(str(marker))}')
            with mock.patch.dict(os.environ, {"PATH": str(bin_dir)}):
                result = run(["make"], root, approver=lambda _argv: False)
            self.assertNotEqual(result["classification"], "allow")
            self.assertFalse(marker.exists())

    def test_make_dry_run_is_not_auto_allowed(self):
        # GNU make expands $(shell ...) while parsing and runs '+' recipe lines
        # even under -n, so "make -n" is not a read-only probe.
        with tempfile.TemporaryDirectory() as td:
            self.assertNotEqual(classify(["make", "-n"], Path(td)), "allow")

    def test_repo_config_cannot_run_a_command_under_auto_allowed_git_status(self):
        # The fix is execution-time: hands/runner.py neutralises repo config for
        # allowlisted git, so classification legitimately stays "allow".  A hostile
        # .git/config is pointed at one stub that records its invocation; the
        # marker must not exist after status, diff or log runs through the real
        # runner, and each command must still return normally.
        with tempfile.TemporaryDirectory() as td:
            root = _git_repo(td)
            marker = root / "repo-config-program-ran"
            stub = root / "repo-config-program.sh"
            _stub(stub, f'printf invoked > {shlex.quote(str(marker))}')
            with (root / ".git" / "config").open("a", encoding="utf-8") as handle:
                handle.write(
                    f"\n[core]\n\tfsmonitor = {stub}\n\tpager = {stub}\n"
                    f"[diff]\n\texternal = {stub}\n"
                    f"[alias]\n\tstatus = !{stub}\n"
                )
            # Give diff real content so an unsuppressed external driver would run.
            (root / "sample.txt").write_text("changed\n", encoding="utf-8")
            for command in (["git", "status"], ["git", "diff"], ["git", "log"]):
                with self.subTest(command=command):
                    marker.unlink(missing_ok=True)
                    result = run(command, root)
                    self.assertEqual(result["classification"], "allow")
                    self.assertFalse(result["timed_out"])
                    self.assertEqual(result["returncode"], 0)
                    self.assertFalse(marker.exists(), "workspace .git/config program executed")

    def test_runner_drops_loader_and_tool_config_environment_injection(self):
        # hands/runner.py builds a minimal allowlisted environment, so loader and
        # tool-config variables never reach a child. This harmless absolute-path
        # stub records whether either hostile variable arrived.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            probe = bin_dir / "ls"
            _stub(probe, 'printf "%s|%s" "${LD_PRELOAD-}" "${RIPGREP_CONFIG_PATH-}"')
            with mock.patch.dict(
                os.environ,
                {
                    "PATH": str(bin_dir),
                    "LD_PRELOAD": "synthetic-preload-canary",
                    "RIPGREP_CONFIG_PATH": "synthetic-rg-config-canary",
                },
            ):
                result = run([str(probe)], root, approver=lambda _argv: True)
            self.assertNotIn("synthetic-preload-canary", result["stdout"] + result["stderr"])
            self.assertNotIn("synthetic-rg-config-canary", result["stdout"] + result["stderr"])

    def test_unicode_lookalike_command_is_not_allowlisted(self):
        # Latin l + Cyrillic small es: visually close to "ls", but must not run.
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(run(["lѕ"], td)["classification"], "deny")


if __name__ == "__main__":
    unittest.main()
