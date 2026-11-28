"""Execute policy-approved argv without a shell, with bounded output and runtime.

Security properties:
- Programs are resolved in the trusted directories from allowlist.toml, never the
  inherited PATH, and the resolved real path must still be the named program.
- The child environment is built from an allowlist. Loader, interpreter, tool
  config and credential variables are never passed on.
- Every exit path (normal, timeout, exception) SIGKILLs the child's process
  group. Limitation: a child that calls setsid(2) or setpgid(2) leaves the group
  and is not killed.
- Allowlisted git subcommands (status, diff, log) are executed with repository
  config neutralised: GIT_CONFIG_NOSYSTEM=1, GIT_CONFIG_GLOBAL=/dev/null,
  GIT_PAGER=cat, GIT_OPTIONAL_LOCKS=0, and inline -c flags that suppress
  fsmonitor, hooks, and pager. diff/log also receive --no-ext-diff and
  --no-textconv to suppress external diff drivers and textconv filters.
  User-supplied "git -c ..." is classified deny by policy before reaching here.
"""
import errno
import os
import re
import selectors
import shutil
import signal
import subprocess
import time
from pathlib import Path

from .policy import classify, parse, trusted_path

# Exact names and prefixes that may reach the child. Anything else is dropped.
_ENV_KEYS = frozenset({"HOME", "LANG", "TERM", "TZ", "USER", "LOGNAME", "TMPDIR"})
_ENV_PREFIXES = ("LC_",)

# Safe -c overrides injected for every allowlisted git invocation.
_GIT_SAFE_C_FLAGS = [
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.pager=cat",
]
# Additional flags for subcommands that support them.
_GIT_DIFF_LOG_EXTRA = ["--no-ext-diff", "--no-textconv"]
# Subcommands that accept --no-ext-diff / --no-textconv.
_GIT_DIFF_LOG_SUBCMDS = {"diff", "log", "show"}


def terminal_approver(argv):
    import sys
    if not sys.stdin.isatty():
        return False
    return input(f"Approve command {argv!r}? Type yes: ").strip() == "yes"


def _child_env(*, git_safe=False):
    """Allowlist only. Does not read configuration, so a config failure cannot widen it.

    When *git_safe* is True, additional variables that neutralise git's system
    and global config layers are injected.
    """
    env = {}
    for key, value in os.environ.items():
        if key in _ENV_KEYS or key.startswith(_ENV_PREFIXES):
            env[key] = value
    env["PATH"] = trusted_path()
    if git_safe:
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = "/dev/null"
        env["GIT_PAGER"] = "cat"
        env["GIT_OPTIONAL_LOCKS"] = "0"
    return env


def _same_program(name, real_basename):
    # Allow a version suffix (/usr/bin/python3 -> python3.14) but never another name (ls -> rm).
    return re.fullmatch(re.escape(name) + r"(?:[0-9.]+)?", real_basename) is not None


def _resolve_executable(argv, root):
    """Return the real path of the program to exec, or raise OSError."""
    prog = argv[0]
    name = os.path.basename(prog)
    if "/" in prog:
        candidate = prog if os.path.isabs(prog) else os.path.join(root, prog)
    else:
        candidate = shutil.which(prog, path=trusted_path())
        if candidate is None:
            raise OSError(errno.ENOENT, "program not found in trusted PATH", prog)
    real = os.path.realpath(candidate)
    if not os.path.isfile(real) or not os.access(real, os.X_OK):
        raise OSError(errno.ENOENT, "program is not an executable file", prog)
    if not _same_program(name, os.path.basename(real)):
        raise OSError(errno.EPERM, "resolved program name does not match the requested name", prog)
    return real


def _kill_group(pgid):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _leader_exited(pid):
    # WNOWAIT leaves the zombie in place, so the pid (and the process group id) cannot
    # be reused before the group is killed. Popen reaps it later.
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return True


def _collect(p, timeout, output_cap):
    selector = selectors.DefaultSelector()
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    captured = 0
    truncated = False
    timed_out = False
    try:
        selector.register(p.stdout, selectors.EVENT_READ, "stdout")
        selector.register(p.stderr, selectors.EVENT_READ, "stderr")
        deadline = time.monotonic() + max(0, timeout)
        while selector.get_map() or not _leader_exited(p.pid):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            for key, _ in selector.select(min(remaining, 0.1)):
                chunk = os.read(key.fileobj.fileno(), 8192)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                keep = max(0, min(len(chunk), output_cap - captured))
                if keep:
                    buffers[key.data].extend(chunk[:keep])
                    captured += keep
                if keep < len(chunk):
                    truncated = True
    finally:
        # Runs on every exit path. Kill the group first, while the leader is still an
        # unreaped zombie, then reap it and close every descriptor.
        _kill_group(p.pid)
        p.wait()
        selector.close()
        p.stdout.close()
        p.stderr.close()
    return {
        "returncode": p.returncode,
        "stdout": bytes(buffers["stdout"]).decode(errors="replace"),
        "stderr": bytes(buffers["stderr"]).decode(errors="replace"),
        "timed_out": timed_out,
        "truncated": truncated,
    }


def _harden_git_argv(argv):
    """Return (hardened_argv, is_git_safe) for an allowlisted git command.

    Injects -c overrides immediately after 'git' and, for diff/log/show,
    appends --no-ext-diff and --no-textconv.  Returns (argv, False) unchanged
    for non-git commands.
    """
    if not argv or os.path.basename(argv[0]) != "git":
        return argv, False
    # argv[0] = "git" (possibly a path form), argv[1] = subcommand
    # Policy has already accepted the shape; splice in safe -c flags.
    hardened = [argv[0]] + _GIT_SAFE_C_FLAGS + argv[1:]
    # Append --no-ext-diff / --no-textconv for diff and log subcommands.
    # The subcommand is at argv[1] in the original (index 1 of hardened after
    # the injected flags, but we can read argv[1] directly).
    if len(argv) >= 2 and argv[1] in _GIT_DIFF_LOG_SUBCMDS:
        hardened = hardened + _GIT_DIFF_LOG_EXTRA
    return hardened, True


def run(command, workspace, timeout=30, output_cap=65536, approver=None, logger=None):
    root = Path(workspace).resolve()
    try:
        argv = parse(command) if isinstance(command, str) else list(command)
    except (ValueError, TypeError) as e:
        result = {"classification":"deny","returncode":None,"stdout":"","stderr":str(e),"timed_out":False,"truncated":False}
        if logger: logger(result)
        return result
    cls = classify(argv, root)
    if cls == "needs_approval" and not (approver or terminal_approver)(argv):
        cls = "deny"
    if cls not in {"allow", "needs_approval"}:
        result = {"classification":cls,"returncode":None,"stdout":"","stderr":"command denied","timed_out":False,"truncated":False}
    else:
        try:
            if not argv:
                raise OSError(errno.EINVAL, "empty argv")
            exe = _resolve_executable(argv, str(root))
            # Harden git: inject config-neutralising flags and env vars.
            exec_argv, git_safe = _harden_git_argv(argv)
            env = _child_env(git_safe=git_safe)
            p = subprocess.Popen(exec_argv, executable=exe, cwd=root, env=env,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, shell=False, start_new_session=True)
            result = {"classification": cls, **_collect(p, timeout, output_cap)}
        except OSError as e:
            result = {"classification":cls,"returncode":None,"stdout":"","stderr":str(e),"timed_out":False,"truncated":False}
    if logger: logger(result)
    return result
