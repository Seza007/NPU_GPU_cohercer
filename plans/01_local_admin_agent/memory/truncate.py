"""Truncate tool/build-log output while keeping the most informative parts."""
from __future__ import annotations

import re


DEFAULT_PATTERNS = [
    re.compile(r"\b(error|errors)\b", re.I),
    re.compile(r"\b(warning|warnings)\b", re.I),
    re.compile(r"\b(fail|failed|failure)\b", re.I),
    re.compile(r"\b(exception|traceback)\b", re.I),
]
ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")


def _fit_bytes(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    data = text.encode("utf-8")
    if len(data) <= budget:
        return text
    # Preserve both ends around a marker, then trim only at UTF-8 boundaries.
    marker = "\n...\n"
    marker_bytes = marker.encode()
    if budget <= len(marker_bytes):
        return data[:budget].decode("utf-8", "ignore")
    room = budget - len(marker_bytes)
    left_size = (room + 1) // 2
    right_size = room - left_size
    left = data[:left_size].decode("utf-8", "ignore")
    right = data[len(data) - right_size:].decode("utf-8", "ignore") if right_size else ""
    result = left + marker + right
    while len(result.encode("utf-8")) > budget:
        if len(left.encode("utf-8")) >= len(right.encode("utf-8")) and left:
            left = left[:-1]
        elif right:
            right = right[1:]
        else:
            return ""
        result = left + marker + right
    return result


def truncate(
    text: str | bytes,
    byte_budget: int = 2000,
    *,
    head_lines: int = 5,
    tail_lines: int = 5,
    context_lines: int = 2,
    patterns: list[re.Pattern] | None = None,
) -> str:
    """Keep head/tail and lines matching error/warning patterns, dedup repeats."""
    if byte_budget <= 0:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    text = ANSI_RE.sub("", text)
    if not text:
        return ""
    lines = text.splitlines()
    kept: set[int] = set()
    # Head and tail
    kept.update(range(min(head_lines, len(lines))))
    kept.update(range(max(0, len(lines) - tail_lines), len(lines)))
    # Pattern matches with context
    pats = patterns if patterns is not None else DEFAULT_PATTERNS
    for i, line in enumerate(lines):
        for pat in pats:
            if pat.search(line):
                start = max(0, i - context_lines)
                end = min(len(lines), i + context_lines + 1)
                kept.update(range(start, end))
                break
    # Collapse consecutive repeats while retaining the exact count.
    out: list[str] = []
    seen_runs: set[int] = set()
    for line_no in sorted(kept):
        start = line_no
        while start > 0 and lines[start - 1] == lines[line_no]:
            start -= 1
        if start in seen_runs:
            continue
        end = line_no + 1
        while end < len(lines) and lines[end] == lines[line_no]:
            end += 1
        seen_runs.add(start)
        count = end - start
        out.append(lines[line_no] if count == 1 else f"{lines[line_no]} [repeated {count}x]")
    result = "\n".join(out)
    return _fit_bytes(result, byte_budget)
