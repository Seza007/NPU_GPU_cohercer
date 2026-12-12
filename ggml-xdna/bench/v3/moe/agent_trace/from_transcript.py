#!/usr/bin/env python3
"""Convert Claude Code session transcripts into ``replay.py`` trace rows.

Each assistant event that follows prior conversation becomes one replay
request.  The prompt is the rendered prior conversation window (the last
``--window-chars`` characters, with role headers and tool results inlined);
the target is the assistant's actual text plus its tool-use inputs rendered as
text.  Rows are ranked by a repeated 24-gram overlap score between the prompt
and the *recorded* reply (``overlap_score``).  This is a reference-output
proxy only: replay.py sends just the prompt and the model writes its own
continuation, so the score does not measure replay-time n-gram reuse. Judge
an n-gram speculation run by the server's draft/acceptance counters.
Prompts are a raw textual transcript (role labels inline), not structured
chat messages. Sidechain (subagent) events are skipped.

Input transcripts are the JSONL files under
``~/.claude/projects/<project>/*.jsonl``.  Each line is a JSON event with a
``type`` of ``user`` or ``assistant`` and a ``message.content`` that is either
a string or a list of blocks (``text``, ``tool_use``, ``tool_result``).

The script is stdlib-only and never sends data anywhere.  Redaction is on by
default (``--no-redact`` disables it), and ``--out`` is required.  The output
is refused inside a git work tree unless ``--allow-in-repo`` is passed, so a
trace with local session data is not accidentally committed.

Trace row fields consumed by ``replay.py``:
  * ``prompt``: the rendered conversation window.  ``replay.py`` sends it to
    ``/completion`` (or wraps it as a user message for chat).
  * ``id``: a stable label.
  * ``n_predict``: ``min(estimated target tokens, 256)``.  ``replay.py``
    currently takes ``--n-predict`` globally; this per-row value is retained
    for a consumer that honours request-level caps.

Additional fields (``target``, ``overlap_score``, ``repeated_ngrams``,
``target_ngrams``, ``source``, ``event_uuid``) are ignored by the loader and
record why the turn was selected.

Usage:
  python3 from_transcript.py \\
      --transcripts '~/.claude/projects/*/*.jsonl' \\
      --out /tmp/agent_trace.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NGRAM_SIZE = 24
MAX_N_PREDICT = 256
DEFAULT_WINDOW_CHARS = 12000
DEFAULT_TOOL_RESULT_CHARS = 4000
DEFAULT_MAX_ROWS = 40

# Redaction keeps local transcript content out of a shared trace.  Patterns are
# intentionally broad: a false positive costs a placeholder, a miss leaks data.
_EMAIL_RE = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])"
)
_SECRET_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"),
    re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9_])"),
    re.compile(r"(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9-])xox[baprs]-[A-Za-z0-9-]{10,}(?![A-Za-z0-9-])"),
)
# PEM blocks (any "-----BEGIN ... KEY/CERTIFICATE-----" through its END line),
# redacted before line-level patterns so short body lines cannot leak.
_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+-----.*?(?:-----END [A-Z0-9 ]+-----|\Z)", re.DOTALL
)
_BEARER_RE = re.compile(
    r"(?i)\b(bearer|authorization:(?:\s*bearer)?)\s+[A-Za-z0-9._~+/=-]{8,}"
)
# Env-style names (API_KEY=..., GITHUB_TOKEN: ...) redact any value; ordinary
# lowercase identifiers (tokens = tokenize(x), password_hash(...)) only when
# assigned a quoted string literal, so code the n-gram test needs survives.
_ENV_SECRET_RE = re.compile(
    r"\b([A-Z0-9_]*(?:API_?KEY|SECRET|PASSWORD|PASSWD|TOKEN)[A-Z0-9_]*)(\s*[:=]\s*)[^\s,;]{6,}"
)
# Config-style unquoted values (``password: p4ss!x``, ``api_key=ab12cd34``):
# the value must contain a digit or symbol and no call/punctuation, so
# ``tokens = tokenize(x)`` and ``n = len(tokens)`` are left alone.
_CONFIG_SECRET_RE = re.compile(
    r"(?i)\b([a-z0-9_]*(?:api_?key|secret|password|passwd|token)[a-z0-9_]*)"
    r"(\s*[:=]\s*)(?=[^\s(),;]*[0-9!@#$%^&*])[^\s(),;\"']{6,}(?![\w(])"
)
_LITERAL_SECRET_RE = re.compile(
    r"(?i)\b([a-z0-9_]*(?:api_?key|secret|password|passwd|token)[a-z0-9_]*)"
    r"(\s*[:=]\s*)(\"[^\"\n]{6,}\"|'[^'\n]{6,}')"
)
_HEX_RE = re.compile(r"(?<![A-Za-z0-9])[0-9A-Fa-f]{33,}(?![A-Za-z0-9])")
_BASE64_RE = re.compile(
    r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{33,}={0,2}(?![A-Za-z0-9+/=])"
)


class ConverterError(RuntimeError):
    """Raised on transcript, output-path, or configuration errors."""


@dataclass
class TranscriptEvent:
    """One ``user`` or ``assistant`` event from a session transcript."""

    source: Path
    lineno: int
    kind: str
    role: str
    content: Any
    uuid: str | None = None


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    """Normalise a ``message.content`` value to a list of typed blocks."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, dict):
                blocks.append(item)
            elif item is not None:
                blocks.append({"type": "text", "text": str(item)})
        return blocks
    if isinstance(content, dict):
        return [content]
    return [{"type": "text", "text": str(content)}]


def _block_text(block: dict[str, Any]) -> str:
    """Return the ``text`` field of a text-like block."""
    text = block.get("text")
    return text if isinstance(text, str) else ""


_FLATTEN_CAP_CHARS = 1 << 20  # bound memory before per-result truncation


def _tool_result_text(block: dict[str, Any]) -> str:
    """Flatten a ``tool_result`` block's content to text (capped at 1 MiB chars)."""
    content = block.get("content")
    if isinstance(content, str):
        return content[:_FLATTEN_CAP_CHARS]
    if isinstance(content, list):
        parts: list[str] = []
        used = 0
        for item in content:
            if used >= _FLATTEN_CAP_CHARS:
                break
            if isinstance(item, dict) and item.get("type") not in (None, "text"):
                # Images and other non-text blocks are omitted; mark the gap.
                parts.append(f"[{item.get('type')} omitted]")
                continue
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
            used = sum(len(part) for part in parts)
        return "\n".join(parts)[:_FLATTEN_CAP_CHARS]
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"][:_FLATTEN_CAP_CHARS]
        return json.dumps(content, ensure_ascii=False, sort_keys=True)[:_FLATTEN_CAP_CHARS]
    return "" if content is None else str(content)[:_FLATTEN_CAP_CHARS]


def _truncate(text: str, limit: int) -> str:
    """Truncate ``text`` to ``limit`` characters with a visible marker."""
    if limit > 0 and len(text) > limit:
        return text[:limit] + "\n...[truncated]"
    return text


def _render_value(value: Any, *, raw_strings: bool) -> str:
    """Render tool input as plain text.

    ``raw_strings`` preserves real newlines and quotes in string values, which
    keeps code in ``old_string``/``new_string`` aligned with the prompt for
    n-gram scoring.  Otherwise the whole value is JSON-encoded.
    """
    if isinstance(value, dict):
        return "\n".join(
            f"{key}: {_render_value(item, raw_strings=raw_strings)}"
            for key, item in value.items()
        )
    if isinstance(value, list):
        return "\n".join(
            _render_value(item, raw_strings=raw_strings) for item in value
        )
    if isinstance(value, str) and raw_strings:
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def render_event(
    event: TranscriptEvent, *, tool_result_chars: int = DEFAULT_TOOL_RESULT_CHARS
) -> str:
    """Render one transcript event as a plain-text segment with role headers."""
    segments: list[str] = []
    for block in _content_blocks(event.content):
        block_type = block.get("type")
        if block_type == "text":
            text = _block_text(block)
            if text:
                segments.append(f"{event.role}:\n{text}")
        elif block_type == "tool_use":
            name = str(block.get("name") or "tool")
            rendered = _render_value(block.get("input", {}), raw_strings=True)
            segments.append(f"{event.role} tool_use {name}:\n{rendered}")
        elif block_type == "tool_result":
            text = _truncate(_tool_result_text(block), tool_result_chars)
            if text:
                segments.append(f"tool:\n{text}")
    return "\n\n".join(segments)


def render_target(event: TranscriptEvent, *, raw_strings: bool = False) -> str:
    """Render an assistant event's expected output.

    The stored target uses JSON for tool inputs; the scoring target keeps
    string values raw so code extracted from a prior Read result can match.
    """
    parts: list[str] = []
    for block in _content_blocks(event.content):
        block_type = block.get("type")
        if block_type == "text":
            text = _block_text(block)
            if text:
                parts.append(text)
        elif block_type == "tool_use":
            name = str(block.get("name") or "tool")
            if raw_strings:
                rendered = _render_value(block.get("input", {}), raw_strings=True)
            else:
                rendered = json.dumps(
                    block.get("input", {}), ensure_ascii=False, sort_keys=True
                )
            parts.append(f"{name}\n{rendered}")
    return "\n".join(parts)


def render_prompt(
    events: list[TranscriptEvent],
    *,
    window_chars: int = DEFAULT_WINDOW_CHARS,
    tool_result_chars: int = DEFAULT_TOOL_RESULT_CHARS,
) -> str:
    """Render prior events and keep the last ``window_chars`` characters."""
    segments = [
        render_event(event, tool_result_chars=tool_result_chars) for event in events
    ]
    text = "\n\n".join(segment for segment in segments if segment)
    if window_chars > 0 and len(text) > window_chars:
        text = text[-window_chars:]
    return text


def ngram_overlap(prompt: str, target: str, size: int = NGRAM_SIZE) -> tuple[float, int, int]:
    """Return ``(fraction of target n-grams repeated in prompt, repeated, total)``.

    Tokens are whitespace-separated.  A target shorter than ``size`` tokens has
    no n-grams and therefore a zero score.
    """
    prompt_tokens = prompt.split()
    target_tokens = target.split()
    if len(target_tokens) < size:
        return 0.0, 0, 0
    prompt_grams = {
        tuple(prompt_tokens[index : index + size])
        for index in range(len(prompt_tokens) - size + 1)
    }
    target_grams = [
        tuple(target_tokens[index : index + size])
        for index in range(len(target_tokens) - size + 1)
    ]
    repeated = sum(1 for gram in target_grams if gram in prompt_grams)
    return repeated / len(target_grams), repeated, len(target_grams)


def estimate_n_predict(target: str, cap: int = MAX_N_PREDICT) -> int:
    """Estimate target tokens at four characters per token, capped at ``cap``."""
    estimate = max(1, (len(target) + 3) // 4)
    return min(estimate, cap)


def redact_text(text: str, *, home: str | None = None) -> str:
    """Replace emails, common secrets, long hex/base64, and the home path."""
    if not text:
        return text
    home_path = home if home is not None else str(Path.home())
    if home_path:
        text = text.replace(home_path, "<HOME>")
    text = _PEM_RE.sub("<PRIVATE-KEY-BLOCK>", text)
    text = _EMAIL_RE.sub("<EMAIL>", text)
    text = _BEARER_RE.sub(lambda m: f"{m.group(1)} <SECRET>", text)
    text = _ENV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<SECRET>", text)
    text = _CONFIG_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<SECRET>", text)
    text = _LITERAL_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}<SECRET>", text)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("<SECRET>", text)
    text = _HEX_RE.sub("<SECRET>", text)
    text = _BASE64_RE.sub("<SECRET>", text)
    return text


def parse_transcript(path: Path) -> tuple[list[TranscriptEvent], int]:
    """Read one transcript, returning its events and the skipped-line count."""
    events: list[TranscriptEvent] = []
    skipped = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ConverterError(f"cannot read transcript {path}: {exc}") from exc

    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if not isinstance(event, dict):
            skipped += 1
            continue
        kind = event.get("type")
        if kind not in ("user", "assistant", "system"):
            continue
        if event.get("isSidechain") is True:
            # Subagent events lack their originating context in this file.
            continue
        message = event.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            role = message.get("role") or kind
        else:
            content = event.get("content")
            role = kind
        if content is None:
            continue
        events.append(
            TranscriptEvent(
                source=path,
                lineno=lineno,
                kind=str(kind),
                role=str(role),
                content=content,
                uuid=event.get("uuid") if isinstance(event.get("uuid"), str) else None,
            )
        )
    return events, skipped


def build_rows(
    events: list[TranscriptEvent],
    *,
    window_chars: int = DEFAULT_WINDOW_CHARS,
    tool_result_chars: int = DEFAULT_TOOL_RESULT_CHARS,
    redact: bool = True,
    home: str | None = None,
) -> list[dict[str, Any]]:
    """Turn every assistant turn with prior context into a ranked row."""
    rows: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        if event.kind != "assistant":
            continue
        target = render_target(event)
        if not target.strip():
            continue
        scoring_target = render_target(event, raw_strings=True)
        prompt = render_prompt(
            events[:index],
            window_chars=window_chars,
            tool_result_chars=tool_result_chars,
        )
        if not prompt.strip():
            continue
        if redact:
            prompt = redact_text(prompt, home=home)
            target = redact_text(target, home=home)
            scoring_target = redact_text(scoring_target, home=home)
        score, repeated, total = ngram_overlap(prompt, scoring_target)

        row: dict[str, Any] = {
            "id": f"{event.source.stem}:{event.lineno}",
            "prompt": prompt,
            "target": target,
            "n_predict": estimate_n_predict(target),
            "overlap_score": round(score, 6),
            "repeated_ngrams": repeated,
            "target_ngrams": total,
            "source": str(event.source),
            "event_uuid": event.uuid,
        }
        if redact:
            row["id"] = redact_text(row["id"], home=home)
            row["source"] = redact_text(row["source"], home=home)
            if row["event_uuid"]:
                row["event_uuid"] = redact_text(row["event_uuid"], home=home)
        rows.append(row)
    return rows


def select_rows(rows: list[dict[str, Any]], max_rows: int) -> list[dict[str, Any]]:
    """Keep the top ``max_rows`` rows by overlap score, highest first."""
    ranked = sorted(
        rows,
        key=lambda row: (
            -float(row["overlap_score"]),
            -int(row["repeated_ngrams"]),
            str(row["source"]),
            str(row["id"]),
        ),
    )
    return ranked[:max_rows]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * percentile / 100.0))
    return ordered[index]


def expand_transcripts(pattern: str) -> list[Path]:
    """Expand a glob (or a directory of ``*.jsonl`` files) to sorted paths."""
    expanded = str(Path(pattern).expanduser())
    if any(character in expanded for character in "*?["):
        paths = [Path(item) for item in glob.glob(expanded, recursive=True)]
    else:
        candidate = Path(expanded)
        paths = sorted(candidate.glob("*.jsonl")) if candidate.is_dir() else [candidate]
    files = sorted({path for path in paths if path.is_file()}, key=str)
    if not files:
        raise ConverterError(f"no transcript files matched {pattern!r}")
    return files


def check_output_path(path: Path, *, allow_in_repo: bool) -> Path:
    """Resolve the output path and refuse a git work tree unless allowed."""
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        raise ConverterError(f"output path is a directory: {resolved}")
    if allow_in_repo:
        return resolved
    current = resolved.parent
    while True:
        if (current / ".git").exists():
            raise ConverterError(
                f"refusing to write inside a git work tree: {resolved} "
                "(use --allow-in-repo)"
            )
        if current.parent == current:
            break
        current = current.parent
    return resolved


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as compact JSONL, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def convert(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read transcripts, build rows, and return the selected rows plus stats."""
    if args.max_rows <= 0:
        raise ConverterError("--max-rows must be a positive integer")
    if args.window_chars <= 0:
        raise ConverterError("--window-chars must be a positive integer")
    if args.tool_result_chars <= 0:
        raise ConverterError("--tool-result-chars must be a positive integer")

    output_path = check_output_path(
        Path(args.out), allow_in_repo=bool(args.allow_in_repo)
    )
    files = expand_transcripts(args.transcripts)
    home = str(Path.home())

    candidates: list[dict[str, Any]] = []
    event_count = 0
    skipped = 0
    for path in files:
        events, skipped_lines = parse_transcript(path)
        event_count += len(events)
        skipped += skipped_lines
        candidates.extend(
            build_rows(
                events,
                window_chars=args.window_chars,
                tool_result_chars=args.tool_result_chars,
                redact=bool(args.redact),
                home=home,
            )
        )

    if not candidates:
        raise ConverterError(
            "no assistant turns with prior context were found in the transcripts"
        )

    selected = select_rows(candidates, args.max_rows)
    scores = [float(row["overlap_score"]) for row in selected]
    repeated_rows = sum(1 for row in selected if int(row["repeated_ngrams"]) > 0)
    stats = {
        "files": len(files),
        "events": event_count,
        "skipped_lines": skipped,
        "candidates": len(candidates),
        "rows": len(selected),
        "mean_overlap_score": statistics.fmean(scores) if scores else 0.0,
        "repeated_rows": repeated_rows,
        "repeated_pct": (100.0 * repeated_rows / len(selected)) if selected else 0.0,
        "min_score": _percentile(scores, 0),
        "p50_score": _percentile(scores, 50),
        "p90_score": _percentile(scores, 90),
        "max_score": _percentile(scores, 100),
        "redact": bool(args.redact),
    }
    return selected, {"stats": stats, "output_path": output_path}


def print_summary(
    stats: dict[str, Any], *, output_path: Path, redact: bool
) -> None:
    """Print the run summary required by the bench note."""
    print(
        f"transcripts: {stats['files']} file(s), "
        f"{stats['events']} event(s), {stats['skipped_lines']} malformed line(s) skipped"
    )
    print(f"candidate assistant turns: {stats['candidates']}")
    print(f"rows: {stats['rows']}")
    print(f"mean overlap score: {stats['mean_overlap_score']:.4f}")
    print(
        f"rows with >=1 repeated {NGRAM_SIZE}-gram: "
        f"{stats['repeated_rows']}/{stats['rows']} ({stats['repeated_pct']:.1f}%)"
    )
    print(
        "overlap distribution: "
        f"min={stats['min_score']:.4f} "
        f"p50={stats['p50_score']:.4f} "
        f"p90={stats['p90_score']:.4f} "
        f"max={stats['max_score']:.4f}"
    )
    print(f"redaction: {'on' if redact else 'off'}")
    print(f"wrote {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--transcripts", required=True,
        help="Glob for Claude Code session transcripts (e.g. "
        "'~/.claude/projects/*/*.jsonl') or a directory of *.jsonl files.",
    )
    parser.add_argument(
        "--out", required=True,
        help="Output JSONL path (required; refused inside a git work tree "
        "unless --allow-in-repo).",
    )
    parser.add_argument(
        "--max-rows", type=int, default=DEFAULT_MAX_ROWS,
        help=f"Keep the top N turns by overlap score (default: {DEFAULT_MAX_ROWS}).",
    )
    parser.add_argument(
        "--window-chars", type=int, default=DEFAULT_WINDOW_CHARS,
        help=f"Prompt window size in characters (default: {DEFAULT_WINDOW_CHARS}).",
    )
    parser.add_argument(
        "--tool-result-chars", type=int, default=DEFAULT_TOOL_RESULT_CHARS,
        help="Truncate each tool result to this many characters "
        f"(default: {DEFAULT_TOOL_RESULT_CHARS}).",
    )
    parser.add_argument(
        "--allow-in-repo", action="store_true",
        help="Allow writing the trace inside a git work tree.",
    )
    parser.add_argument(
        "--redact", dest="redact", action="store_true", default=True,
        help="Redact emails, secrets, long hex/base64, and the home path "
        "(default: on).",
    )
    parser.add_argument(
        "--no-redact", dest="redact", action="store_false",
        help="Disable redaction.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rows, result = convert(args)
    except ConverterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        write_rows(result["output_path"], rows)
    except OSError as exc:
        print(f"error: cannot write {result['output_path']}: {exc}", file=sys.stderr)
        return 1
    print_summary(
        result["stats"], output_path=result["output_path"], redact=bool(args.redact)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
