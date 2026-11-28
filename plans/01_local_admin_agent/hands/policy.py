"""Conservative argv command policy. No command is executed by this module."""
import os
import re
import shlex
import tomllib
from pathlib import Path

_META = re.compile(r"[|;&<>`\n\r]|\$\(|\$\{|\$[A-Za-z_][A-Za-z0-9_]*|[*?\[]")
_DEFAULT_TRUSTED_PATH = "/usr/bin:/bin:/usr/local/bin"
_BUILTIN = {
    "ls": {"subcommands": [], "flags": ["-l", "-a", "-h", "-la", "-al", "--help", "--version"]},
    "cat": {"subcommands": [], "flags": ["--help", "--version"]},
    "rg": {"subcommands": [], "flags": ["--help", "--version", "--hidden", "--files", "--line-number", "--no-heading"]},
    "make": {"subcommands": [], "flags": [], "targets": []},
    "git": {"subcommands": ["status", "diff", "log"], "flags": []},
}
# Commands that can run arbitrary code or modify the system: never automatic.
_DESTRUCTIVE = {"rm", "mv", "dd", "mkfs", "chmod", "chown", "systemctl", "sudo", "doas", "pkexec", "pacman", "yay",
                "pip", "pip3", "curl", "wget", "scp", "rsync", "nc", "netcat", "tee", "sed", "find", "xargs",
                "nice", "timeout", "env", "bash", "sh", "python"}
# Interpreters and wrappers that run another program or script: approval only, and only with arguments.
_WRAPPERS = {"bash", "sh", "dash", "zsh", "ksh", "fish", "env", "xargs", "nice", "timeout", "busybox", "perl",
             "ruby", "node", "awk", "gawk", "mawk", "nawk", "lua", "php", "exec", "command", "eval", "stdbuf",
             "ionice", "setsid", "nohup", "chroot", "unshare", "flock", "watch", "script", "su", "runuser"}
_GIT_APPROVAL = {"push", "reset", "clean"}
# Flags that load code, filters or external programs from the argument list. Never automatic.
_NEVER_FLAGS = {"--pre", "--pre-glob", "-z", "--search-zip", "--ext-diff", "--textconv", "--exec", "--exec-batch",
                "--upload-pack", "--receive-pack", "-c", "--config"}
# Flags whose value names an output or input path; the value must stay inside the workspace.
_PATH_FLAGS = {"-o", "-O", "-d", "-C", "-f", "--file", "--output", "--out", "--outfile", "--output-file",
               "--directory", "--dir", "--git-dir", "--work-tree"}
_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_ALLOWLIST_PATH = Path(__file__).with_name("allowlist.toml")


def parse(command):
    if not isinstance(command, str) or _META.search(command):
        raise ValueError("shell syntax is not allowed")
    try:
        argv = shlex.split(command, posix=True)
    except ValueError as e:
        raise ValueError("invalid command quoting") from e
    if not argv:
        raise ValueError("empty command")
    return argv


def _load():
    """Return (commands, trusted_dirs) from allowlist.toml, falling back to built-ins."""
    commands, security = _BUILTIN, {}
    try:
        with _ALLOWLIST_PATH.open("rb") as f:
            data = tomllib.load(f)
        if isinstance(data.get("commands", {}), dict):
            commands = data.get("commands", {})
        if isinstance(data.get("security", {}), dict):
            security = data.get("security", {})
    except (OSError, tomllib.TOMLDecodeError):
        pass
    dirs = []
    for entry in str(security.get("trusted_path", _DEFAULT_TRUSTED_PATH)).split(":"):
        if os.path.isabs(entry):
            dirs.append(os.path.normpath(entry))
    return commands, (dirs or _default_dirs())


def _default_dirs():
    return [os.path.normpath(p) for p in _DEFAULT_TRUSTED_PATH.split(":")]


def _allowlist():
    return _load()[0]


def trusted_dirs():
    """Directories from which allowlisted executables are resolved (never the inherited PATH)."""
    return _load()[1]


def trusted_path():
    return ":".join(trusted_dirs())


def _within_workspace(token, workspace):
    # Only interpret plausible path arguments; reject traversal even when the
    # target does not yet exist, and resolve existing symlinks before checking.
    if token == "~" or token.startswith("~/"):
        return False
    pathpart = token.split("=", 1)[-1] if token.startswith("-") and "=" in token else token
    if pathpart == ".." or pathpart.startswith("../") or "/../" in pathpart or pathpart.endswith("/.."):
        return False
    if pathpart.startswith("~"):
        return False
    if not pathpart.startswith("/") and "/" not in pathpart and pathpart not in {".", ".."}:
        return True
    root = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
    candidate = Path(pathpart)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=False)
        resolved.relative_to(root)
        return True
    except (OSError, ValueError):
        return False


def _in_trusted_dir(prog, workspace):
    root = str(Path(workspace).resolve()) if workspace is not None else os.getcwd()
    full = prog if os.path.isabs(prog) else os.path.join(root, prog)
    return os.path.dirname(os.path.normpath(full)) in trusted_dirs()


def _classify_make(args, policy):
    # Makefile recipes and $(shell) are arbitrary code: always approval, unless the
    # user has named exact targets in allowlist.toml (default: none).
    if isinstance(policy, dict) and policy.get("enabled", True) is False:
        return "deny"
    targets = policy.get("targets", []) if isinstance(policy, dict) else []
    if (args and isinstance(targets, list) and all(isinstance(t, str) for t in targets)
            and all(a in targets and _TARGET.fullmatch(a) for a in args)):
        return "allow"
    return "needs_approval"


def _classify_name(name, args, workspace):
    if name == "python3":
        # Inline code, a -m module (e.g. unittest discovery imports workspace code), or any
        # other interpreter flag runs code: approval only. A bare script path stays denied.
        if not args:
            return "deny"
        return "needs_approval" if any(a.startswith("-") for a in args) else "deny"
    if name == "busybox":
        # A multi-call binary: any applet (rm, dd, sh, ...) runs under one allowlisted
        # name, so approval of the wrapper says nothing about what it will do. Deny.
        return "deny"
    if name in ("awk", "gawk", "mawk", "nawk"):
        # awk programs can run arbitrary commands via system() or pipes to a command.
        program = " ".join(args)
        if "system(" in program.replace(" ", "") or "|" in program or "getline" in program:
            return "deny"
        return "needs_approval" if args else "deny"
    if name in _WRAPPERS:
        return "needs_approval" if args else "deny"
    if name in _DESTRUCTIVE:
        return "needs_approval"
    if name == "git" and args and args[0] in _GIT_APPROVAL:
        return "needs_approval"
    policy = _allowlist().get(name)
    if name == "make":
        return _classify_make(args, policy)
    if not isinstance(policy, dict) or policy.get("enabled", True) is False:
        return "deny"
    subcommands = policy.get("subcommands", [])
    allowed_flags = policy.get("flags", [])
    if (not isinstance(subcommands, list) or not all(isinstance(x, str) for x in subcommands)
            or not isinstance(allowed_flags, list) or not all(isinstance(x, str) for x in allowed_flags)):
        return "deny"
    for i, arg in enumerate(args):
        if not arg.startswith("-"):
            continue
        flag = arg.split("=", 1)[0]
        if flag in _NEVER_FLAGS:
            return "deny"
        if flag in _PATH_FLAGS or flag.startswith("--out"):
            value = arg.split("=", 1)[1] if "=" in arg else (args[i + 1] if i + 1 < len(args) else None)
            if value is None or not _within_workspace(value, workspace):
                return "deny"
    if name == "git":
        if not args or args[0] not in subcommands:
            return "deny"
        rest = args[1:]
    else:
        rest = args
    for arg in rest:
        if arg.startswith("-"):
            if arg not in allowed_flags and not any(arg.startswith(flag + "=") for flag in allowed_flags if flag.startswith("--")):
                return "deny"
        elif not _within_workspace(arg, workspace):
            return "deny"
    return "allow"


def classify(command, workspace=None):
    try:
        argv = parse(command) if isinstance(command, str) else list(command)
    except (ValueError, TypeError):
        return "deny"
    if not argv or not all(isinstance(x, str) and x and "\x00" not in x for x in argv):
        return "deny"
    prog = argv[0]
    # Path-form programs are classified by basename, so /usr/bin/rm and ./rm need approval.
    name = os.path.basename(prog)
    if not name or name in {".", ".."}:
        return "deny"
    # Interpreter flags (python3 -c / -m) are approval-only. Argv has no shell, so metacharacters
    # inside inline code do not change that decision.
    if name == "python3":
        return _classify_name(name, argv[1:], workspace)
    # argv callers cannot smuggle shell syntax either.
    if any(_META.search(x) for x in argv):
        return "deny"
    cls = _classify_name(name, argv[1:], workspace)
    # A path-form program outside the trusted directories is never automatic.
    if "/" in prog and cls == "allow" and not _in_trusted_dir(prog, workspace):
        return "needs_approval"
    return cls


def decision(command, workspace=None):
    return classify(command, workspace)
