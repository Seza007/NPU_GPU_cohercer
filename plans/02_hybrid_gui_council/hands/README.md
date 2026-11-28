# Hands: local execution controls

Phase 6 package for conservative command classification, explicit approval of
potentially destructive commands, no-shell execution, and append-only outbound
audit storage. `allowlist.toml` defines the automatically permitted commands,
subcommands, and flags. If that file is missing or invalid, `policy.py` uses a
small built-in allowlist. Dangerous commands and interpreter `-c` invocations
are never automatically allowed. Paths are checked against the selected
workspace, including existing symlinks.

Run the package tests from the project root:

```sh
python3 -m unittest discover -s hands/tests -t .
```

`hands.runner.run(command, workspace, ...)` executes classified argv commands
without a shell, in the resolved workspace, with bounded output and timeout.
Commands needing approval are denied when no approver accepts them; the
interactive approver denies by default when stdin is not a TTY. Child
processes do not inherit the configured cloud API key environment variable.

`AuditLog(path).write(stage, request, detail, approved)` appends UTF-8 JSONL
records, serializes concurrent process writes, applies private file and parent
directory permissions, and calls `fsync`. `python3 -m hands.audit_tail`
displays the configured log; `--stage NAME`, `--limit N`, or a path filter the
output. `hands.failures.append_failure(text, path)` adds an ISO timestamped
entry under `## Failures`, in the format parsed by `memory.state`.

This covers the Plan Phase 6 tool allowlist, destructive-command approval, and
local outbound audit log. The user must conduct the plan's one-week daily-use
exit test and record failures in project state. No hardware run is needed for
the package tests.
