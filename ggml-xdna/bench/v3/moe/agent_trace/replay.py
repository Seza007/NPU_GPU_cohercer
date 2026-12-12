#!/usr/bin/env python3
"""Deterministic agent-trace replay for llama-server (WP-L2a).

Replays a JSONL trace of coding-agent conversations against a running
``llama-server`` with ``temperature 0`` and a fixed seed, then reports
per-request and aggregate prompt/generation tokens, generation throughput,
time to first token (TTFT), the generated text/token IDs (for the WP-L2b greedy
quality comparison), and draft acceptance when the server returns the
speculative-decode timing fields (``timings.draft_n`` /
``timings.draft_n_accepted``).

Metrics follow the server's own definitions (``tools/server/server-common.h``):
the first generated token comes from the logits of the last prompt batch, so it
is not a decode step. Throughput is ``(gen_tokens - 1) / predicted_ms`` and TTFT
is the prompt completion time (``prompt_ms``), not an extra decode step.

The script is stdlib-only. It never loads a model; the server must already be
running. ``--dry-run`` prints the planned HTTP requests without any network.

Trace format (one JSON object per line):
  * ``id``       optional label.
  * ``messages`` optional chat messages: ``[{"role": ..., "content": ...}]``.
  * ``prompt``   optional raw prompt.

The chat endpoint sends ``messages``; the completion endpoint sends ``prompt``.
A missing form is derived from the other (``messages`` are rendered as a
``role: content`` transcript for ``/completion``; a bare prompt becomes one
user message for chat).

Usage:
  python3 replay.py --trace sample_trace.jsonl --output trace_result.json
  python3 replay.py --trace sample_trace.jsonl --endpoint completion --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any
import urllib.error
import urllib.request

SCHEMA = "cohercer/agent-trace-replay/v2"
DEFAULT_TRACE = Path(__file__).resolve().parent / "sample_trace.jsonl"
# Server timing fields a report needs, mapped to the row keys that carry them.
REQUIRED_TIMING_FIELDS = {
    "prompt_n": "prompt_tokens",
    "predicted_n": "gen_tokens",
    "prompt_ms": "prompt_ms",
    "predicted_ms": "gen_ms",
}
DRAFT_TIMING_FIELDS = ("draft_n", "draft_n_accepted")
# The server is local by design; never route it through environment proxies.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ReplayError(RuntimeError):
    """Raised on trace, HTTP, or server-response errors."""


def load_trace(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate a JSONL trace, skipping blank and ``#`` lines."""
    trace_path = Path(path)
    try:
        lines = trace_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ReplayError(f"cannot read trace {trace_path}: {exc}") from exc

    entries: list[dict[str, Any]] = []
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReplayError(f"{trace_path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(entry, dict):
            raise ReplayError(f"{trace_path}:{lineno}: trace lines must be JSON objects")
        if "messages" not in entry and "prompt" not in entry:
            raise ReplayError(f"{trace_path}:{lineno}: entry needs 'messages' or 'prompt'")
        if "messages" in entry:
            messages = entry["messages"]
            if not isinstance(messages, list) or not messages:
                raise ReplayError(f"{trace_path}:{lineno}: 'messages' must be a non-empty list")
            for message in messages:
                if not isinstance(message, dict) or "role" not in message or "content" not in message:
                    raise ReplayError(
                        f"{trace_path}:{lineno}: each message needs 'role' and 'content'"
                    )
        entries.append(entry)
    if not entries:
        raise ReplayError(f"{trace_path}: trace has no requests")
    return entries


def render_transcript(messages: list[dict[str, Any]]) -> str:
    """Render chat messages as a plain text transcript for ``/completion``."""
    parts = [f"{message['role']}: {message['content']}" for message in messages]
    return "\n\n".join(parts) + "\n\nassistant:"


def build_request_body(
    entry: dict[str, Any],
    *,
    endpoint: str,
    seed: int,
    n_predict: int,
    extra_json: dict[str, Any] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Build one deterministic request body.

    ``extra_json`` is merged first (for speculative or sampler parameters), and
    the temperature/seed/stream/n-predict fields are applied last so a replay
    stays reproducible.
    """
    if endpoint == "chat":
        messages = entry.get("messages")
        if messages is None:
            messages = [{"role": "user", "content": str(entry.get("prompt", ""))}]
        body: dict[str, Any] = {"messages": messages}
    else:
        prompt = entry.get("prompt")
        if prompt is None:
            prompt = render_transcript(entry["messages"])
        body = {"prompt": str(prompt)}

    if extra_json:
        body.update(extra_json)
    if endpoint == "chat" and model:
        body["model"] = str(model)
    body["temperature"] = 0.0
    body["seed"] = int(seed)
    body["stream"] = False
    if endpoint == "chat":
        body["max_tokens"] = int(n_predict)
    else:
        body["n_predict"] = int(n_predict)
    return body


def endpoint_url(base_url: str, endpoint: str) -> str:
    """Return the full URL for ``endpoint`` under ``base_url``."""
    base = str(base_url).rstrip("/")
    if endpoint == "chat":
        if base.endswith("/v1"):
            return base + "/chat/completions"
        return base + "/v1/chat/completions"
    return base + "/completion"


def post_json(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST ``body`` as JSON and return the parsed response object."""
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise ReplayError(f"HTTP {exc.code} from {url}: {detail[:500]}") from exc
    except urllib.error.URLError as exc:
        raise ReplayError(f"cannot reach {url}: {exc.reason}") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReplayError(f"{url} returned non-JSON: {raw[:200]!r}") from exc
    if not isinstance(payload, dict):
        raise ReplayError(f"{url} returned a JSON {type(payload).__name__}, expected an object")
    return payload


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _integer(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_tokens(tokens: list[int]) -> str:
    return hashlib.sha256(",".join(str(tok) for tok in tokens).encode("utf-8")).hexdigest()


def extract_output(payload: dict[str, Any]) -> tuple[str | None, list[int] | None, str | None]:
    """Return ``(text, token_ids, finish_reason)`` from a completion or chat response.

    llama-server returns ``content``/``tokens`` for ``/completion`` and
    ``choices[0].message.content`` for chat; token IDs are optional in both.
    """
    text: Any = None
    tokens: Any = None
    finish_reason: Any = None
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        message = choice.get("message")
        if isinstance(message, dict):
            text = message.get("content")
        if text is None:
            text = choice.get("text")
        tokens = choice.get("tokens")
        finish_reason = choice.get("finish_reason")
    if text is None:
        text = payload.get("content")
    if tokens is None:
        tokens = payload.get("tokens")
    if isinstance(tokens, list):
        ids: list[int] | None = []
        for token in tokens:
            value = _integer(token)
            if value is None:
                ids = None
                break
            ids.append(value)
    else:
        ids = None
    return (str(text) if text is not None else None), ids, (
        str(finish_reason) if finish_reason is not None else None
    )


def apply_completeness(row: dict[str, Any], *, require_draft: bool = False) -> None:
    """Mark ``row`` with the server fields it is missing and a ``complete`` flag."""
    missing = [
        field for field, key in REQUIRED_TIMING_FIELDS.items() if row.get(key) is None
    ]
    if require_draft:
        missing.extend(field for field in DRAFT_TIMING_FIELDS if row.get(field) is None)
    row["missing"] = missing
    row["complete"] = not missing


def summarize_response(
    payload: dict[str, Any],
    *,
    index: int,
    entry_id: str | None,
    wall_ms: float,
    require_draft: bool = False,
) -> dict[str, Any]:
    """Turn one server response into a per-request result row.

    Throughput and TTFT follow ``tools/server/server-common.h``: the first
    generated token is free (it comes from the last prompt batch's logits), so
    decode steps are ``predicted_n - 1`` and TTFT is the prompt completion time.
    """
    timings = payload.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    prompt_tokens = _integer(timings.get("prompt_n"))
    if prompt_tokens is None:
        prompt_tokens = _integer(usage.get("prompt_tokens"))
    gen_tokens = _integer(timings.get("predicted_n"))
    if gen_tokens is None:
        gen_tokens = _integer(usage.get("completion_tokens"))

    prompt_ms = _number(timings.get("prompt_ms"))
    gen_ms = _number(timings.get("predicted_ms"))
    # The server counts only real decode steps; the first token is free.
    decode_steps = max(gen_tokens - 1, 0) if gen_tokens is not None else None

    tg = _number(timings.get("predicted_per_second"))
    tg_source = "server" if tg is not None else None
    if tg is None and gen_ms and gen_ms > 0 and decode_steps:
        tg = decode_steps * 1000.0 / gen_ms
        tg_source = "decode_steps/predicted_ms"
    if tg is None and decode_steps:
        # Wall-clock fallback; without prompt_ms the window includes prompt eval,
        # so this is a lower bound rather than an inflated rate.
        if prompt_ms is not None and wall_ms > prompt_ms:
            tg = decode_steps * 1000.0 / (wall_ms - prompt_ms)
            tg_source = "decode_steps/wall_ms"
        elif wall_ms > 0:
            tg = decode_steps * 1000.0 / wall_ms
            tg_source = "decode_steps/wall_ms_includes_prompt"

    # Server semantics: the first token falls out of the final prompt batch, so
    # the prompt completion time is the TTFT (non-streaming mode cannot measure
    # a wall-clock first token separately).
    ttft_ms = prompt_ms
    ttft_source = "prompt_ms" if prompt_ms is not None else None

    draft_n = _integer(timings.get("draft_n"))
    draft_accepted = _integer(timings.get("draft_n_accepted"))
    draft_rate = None
    if draft_n is not None and draft_accepted is not None and draft_n > 0:
        draft_rate = draft_accepted / draft_n

    text, tokens, finish_reason = extract_output(payload)

    row: dict[str, Any] = {
        "index": index,
        "id": entry_id,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "decode_steps": decode_steps,
        "tg_tokens_per_s": _round(tg),
        "tg_source": tg_source,
        "ttft_ms": _round(ttft_ms),
        "ttft_source": ttft_source,
        "prompt_ms": _round(prompt_ms),
        "gen_ms": _round(gen_ms),
        "wall_ms": _round(wall_ms),
        "draft_n": draft_n,
        "draft_n_accepted": draft_accepted,
        "draft_accept_rate": _round(draft_rate, 4),
        # WP-L2b: greedy output comparison needs the actual generated text.
        "output_text": text,
        "output_tokens": tokens,
        "output_sha256": _sha256_text(text) if text is not None else None,
        "output_tokens_sha256": _sha256_tokens(tokens) if tokens is not None else None,
        "finish_reason": finish_reason,
    }
    apply_completeness(row, require_draft=require_draft)
    return row


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-request rows into the run summary.

    Throughput recomputes from the same decode-step definition the server uses,
    so a run never reports more tokens per second than it decoded.
    """
    prompt_tokens = sum(int(row["prompt_tokens"] or 0) for row in rows)
    gen_tokens = sum(int(row["gen_tokens"] or 0) for row in rows)
    decode_steps = sum(int(row["decode_steps"] or 0) for row in rows)
    prompt_ms = sum(float(row["prompt_ms"] or 0.0) for row in rows)
    gen_ms = sum(float(row["gen_ms"] or 0.0) for row in rows)
    wall_decode_ms = sum(
        max(
            float(row["wall_ms"] or 0.0) - float(row["prompt_ms"])
            if row["prompt_ms"] is not None
            else float(row["wall_ms"] or 0.0),
            0.0,
        )
        for row in rows
    )
    ttfts = [float(row["ttft_ms"]) for row in rows if row["ttft_ms"] is not None]
    draft_n = sum(int(row["draft_n"] or 0) for row in rows)
    draft_accepted = sum(int(row["draft_n_accepted"] or 0) for row in rows)

    tg: float | None = None
    tg_source: str | None = None
    if decode_steps and gen_ms > 0:
        tg = decode_steps * 1000.0 / gen_ms
        tg_source = "decode_steps/predicted_ms"
    elif decode_steps and wall_decode_ms > 0:
        tg = decode_steps * 1000.0 / wall_decode_ms
        tg_source = "decode_steps/wall_ms"

    missing_fields = sorted({field for row in rows for field in row.get("missing", [])})
    incomplete = [row["index"] for row in rows if not row.get("complete", True)]
    return {
        "requests": len(rows),
        "complete": not incomplete,
        "incomplete_requests": incomplete,
        "missing_fields": missing_fields,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "decode_steps": decode_steps,
        "prompt_ms": _round(prompt_ms),
        "gen_ms": _round(gen_ms),
        "tg_tokens_per_s": _round(tg),
        "tg_source": tg_source,
        "ttft_ms_mean": _round(statistics.fmean(ttfts) if ttfts else None),
        "ttft_ms_median": _round(statistics.median(ttfts) if ttfts else None),
        "draft_n": draft_n,
        "draft_n_accepted": draft_accepted,
        "draft_accept_rate": _round(draft_accepted / draft_n, 4) if draft_n > 0 else None,
    }


def output_digests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a compact per-request output artifact for baseline vs speculative diffs."""
    return [
        {
            "index": row["index"],
            "id": row["id"],
            "gen_tokens": row["gen_tokens"],
            "output_sha256": row["output_sha256"],
            "output_tokens_sha256": row["output_tokens_sha256"],
            "finish_reason": row["finish_reason"],
        }
        for row in rows
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load the trace, replay ``args.requests`` entries, and return the report."""
    entries = load_trace(args.trace)
    count = args.requests if args.requests is not None else len(entries)
    if count <= 0:
        raise ReplayError("--requests must be a positive integer")
    selected = [entries[index % len(entries)] for index in range(count)]

    extra: dict[str, Any] = {}
    if args.extra_json:
        try:
            extra = json.loads(args.extra_json)
        except json.JSONDecodeError as exc:
            raise ReplayError(f"--extra-json is not valid JSON: {exc}") from exc
        if not isinstance(extra, dict):
            raise ReplayError("--extra-json must be a JSON object")

    url = endpoint_url(args.base_url, args.endpoint)
    bodies = [
        build_request_body(
            entry,
            endpoint=args.endpoint,
            seed=args.seed,
            n_predict=args.n_predict,
            extra_json=extra,
            model=args.model,
        )
        for entry in selected
    ]

    if args.dry_run:
        return {
            "schema": SCHEMA,
            "dry_run": True,
            "endpoint": url,
            "requests": [
                {
                    "index": index,
                    "id": entry.get("id"),
                    "url": url,
                    "body": body,
                }
                for index, (entry, body) in enumerate(zip(selected, bodies))
            ],
        }

    rows: list[dict[str, Any]] = []
    for index, (entry, body) in enumerate(zip(selected, bodies)):
        started = time.perf_counter()
        payload = post_json(url, body, args.timeout)
        wall_ms = (time.perf_counter() - started) * 1000.0
        row = summarize_response(
            payload,
            index=index,
            entry_id=entry.get("id"),
            wall_ms=wall_ms,
            require_draft=bool(getattr(args, "require_draft", False)),
        )
        rows.append(row)
        if not args.quiet:
            print(
                f"[{index + 1}/{count}] {row['id'] or '<trace>'}: "
                f"prompt {row['prompt_tokens'] or 0} tok, gen {row['gen_tokens'] or 0} tok, "
                f"{row['tg_tokens_per_s'] or 0:.1f} tok/s, ttft {row['ttft_ms'] or 0:.1f} ms"
                + (f" (incomplete: {', '.join(row['missing'])})" if row["missing"] else ""),
                file=sys.stderr,
            )

    # Draft stats are either required by the requested mode or expected once any
    # response carries them; silence in the rest of the run is reported, not zeroed.
    require_draft = bool(getattr(args, "require_draft", False)) or any(
        row["draft_n"] is not None for row in rows
    )
    if require_draft:
        for row in rows:
            apply_completeness(row, require_draft=True)

    return {
        "schema": SCHEMA,
        "dry_run": False,
        "endpoint": url,
        "temperature": 0.0,
        "seed": args.seed,
        "n_predict": args.n_predict,
        "require_draft": require_draft,
        "requests": rows,
        "outputs": output_digests(rows),
        "aggregate": aggregate_rows(rows),
    }


def write_report(result: dict[str, Any], path: str | None) -> None:
    """Print the report and optionally write it to ``path``."""
    text = json.dumps(result, indent=2) + "\n"
    if path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--trace", default=str(DEFAULT_TRACE),
        help=f"JSONL trace file (default: {DEFAULT_TRACE.name}).",
    )
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8080",
        help="llama-server base URL (default: http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--endpoint", choices=("chat", "completion"), default="chat",
        help="chat -> /v1/chat/completions, completion -> /completion (default: chat).",
    )
    parser.add_argument(
        "--requests", type=int, default=None,
        help="Number of requests to replay, cycling the trace if larger (default: one per line).",
    )
    parser.add_argument(
        "--n-predict", type=int, default=128,
        help="Generation cap (completion n_predict / chat max_tokens; default: 128).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed (default: 0).")
    parser.add_argument(
        "--model", default=None,
        help="Optional chat model id sent in the request body.",
    )
    parser.add_argument(
        "--extra-json", default=None,
        help="JSON object merged into every request body (e.g. speculative sampler params).",
    )
    parser.add_argument(
        "--timeout", type=float, default=600.0,
        help="Per-request HTTP timeout in seconds (default: 600).",
    )
    parser.add_argument("--output", default=None, help="Write the JSON report to this path.")
    parser.add_argument(
        "--require-draft", action="store_true",
        help="Mark a request incomplete when the server omits draft_n/draft_n_accepted "
        "(speculative runs). Also implied once any response reports draft stats.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the planned requests as JSON without sending them.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-request progress on stderr.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(args)
    except ReplayError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write_report(result, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
