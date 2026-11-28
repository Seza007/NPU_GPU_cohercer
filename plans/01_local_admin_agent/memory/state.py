"""Append-only project_state.md API with stable summary."""
from __future__ import annotations

import collections
import fcntl
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from common.config import load as _load_config


_SECTIONS = {
    "decisions": "## Decisions",
    "facts": "## Facts",
    "failures": "## Failures",
    "questions": "## Open questions",
}


def _state_path(path: str | Path | None) -> Path:
    if path is None:
        path = _load_config()["paths"]["project_state"]
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _fsync_directory(path: Path) -> None:
    """Best-effort fsync of a directory so a completed rename is durable."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write(target: Path, content: str) -> None:
    """Write ``content`` via a unique temp file, then atomically replace ``target``."""
    fd: int | None = None
    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent), prefix=f".{target.name}.tmp.", suffix=""
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = None
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            except OSError:
                pass
    _fsync_directory(target.parent)


def _ensure_template(path: Path) -> None:
    target = path.resolve()
    if target.exists():
        return
    _atomic_write(target, "## Decisions\n\n## Facts\n\n## Failures\n\n## Open questions\n")


def _append_to_section(path: Path, heading: str, text: str) -> None:
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(target.suffix + ".lock")
    with open(lock_path, "a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            _ensure_template(target)
            lines = target.read_text(encoding="utf-8").splitlines()
            idx = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].strip() == heading), -1)
            if idx < 0:
                if lines and lines[-1].strip():
                    lines.append("")
                lines.append(heading)
                idx = len(lines) - 1
            next_idx = next((j for j in range(idx + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
            ts = datetime.now(timezone.utc).isoformat()
            lines.insert(next_idx, f"- {ts} {text}")
            content = "\n".join(lines) + "\n"
            _atomic_write(target, content)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _iter_bounded_lines(path: Path, max_line_len: int = 65536) -> Iterable[str]:
    """Yield lines from path without loading whole file or giant lines into memory."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            buf: list[str] = []
            buf_len = 0
            while True:
                chunk = f.read(65536)
                if not chunk:
                    if buf:
                        yield "".join(buf)
                    break
                lines = chunk.splitlines(keepends=True)
                for i, part in enumerate(lines):
                    if i == 0 and buf:
                        if buf_len < max_line_len:
                            buf.append(part[: max_line_len - buf_len])
                            buf_len += len(buf[-1])
                        if part.endswith(("\n", "\r")):
                            yield "".join(buf)
                            buf = []
                            buf_len = 0
                    elif part.endswith(("\n", "\r")):
                        if buf:
                            if buf_len < max_line_len:
                                buf.append(part[: max_line_len - buf_len])
                            yield "".join(buf)
                            buf = []
                            buf_len = 0
                        else:
                            yield part[:max_line_len]
                    else:
                        buf = [part[:max_line_len]]
                        buf_len = len(buf[0])
    except OSError:
        return


def _entries_for_section(path: Path, heading: str) -> list[str]:
    target = path.resolve()
    if not target.exists():
        return []
    entries: list[str] = []
    active = False
    for line in _iter_bounded_lines(target):
        stripped = line.strip()
        if stripped == heading:
            active = True
            continue
        if active:
            if stripped.startswith("## "):
                active = False
                continue
            if re.match(r"^\s*-\s", line):
                entries.append(stripped)
    return entries


def append_decision(text: str, path: str | Path | None = None) -> None:
    _append_to_section(_state_path(path), _SECTIONS["decisions"], text)


def append_fact(text: str, path: str | Path | None = None) -> None:
    _append_to_section(_state_path(path), _SECTIONS["facts"], text)


def append_failure(text: str, path: str | Path | None = None) -> None:
    _append_to_section(_state_path(path), _SECTIONS["failures"], text)


def append_open_question(text: str, path: str | Path | None = None) -> None:
    _append_to_section(_state_path(path), _SECTIONS["questions"], text)


def summary(path: str | Path | None = None, *, max_chars: int = 12000, max_entries: int = 30) -> str:
    p = _state_path(path).resolve()
    max_chars = max(0, max_chars)
    max_entries = max(0, max_entries)
    if max_chars == 0 or not p.exists():
        return ""

    section_entries: dict[str, collections.deque[str]] = {
        heading: collections.deque(maxlen=max_entries if max_entries > 0 else 0)
        for heading in _SECTIONS.values()
    }
    known_headings = set(_SECTIONS.values())
    active_heading: str | None = None

    for line in _iter_bounded_lines(p):
        stripped = line.strip()
        if stripped in known_headings:
            active_heading = stripped
            continue
        elif stripped.startswith("## "):
            active_heading = None
            continue
        if active_heading is not None and max_entries > 0 and re.match(r"^\s*-\s", line):
            section_entries[active_heading].append(stripped)

    parts: list[str] = []
    for heading in _SECTIONS.values():
        parts.append(heading)
        entries = section_entries[heading]
        if entries:
            parts.extend(entries)
        parts.append("")

    result = "\n".join(parts).rstrip() + "\n"
    if len(result) > max_chars:
        result = result[-max_chars:]
        # retain a section boundary after clipping
        result = result[result.find("## "):] if "## " in result else result
    return result


def state_writer(section: str) -> Callable[[str], None]:
    """Return an append function for a state section (decisions/facts/failures/questions)."""
    writers = {
        "decisions": append_decision,
        "facts": append_fact,
        "failures": append_failure,
        "questions": append_open_question,
    }
    return writers[section]
