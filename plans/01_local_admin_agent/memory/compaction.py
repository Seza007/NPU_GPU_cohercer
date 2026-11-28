"""Context compaction: summarize and extract durable facts when context fills up."""
from __future__ import annotations

import json
from typing import Callable
from urllib.request import Request, urlopen

from common.config import load as _load_config


SUMMARY_PROMPT = (
    "The conversation is getting long. Produce a concise summary and a list of durable facts.\n"
    'Return JSON: {"summary": "...", "facts": ["..."]}.'
)


def endpoint_tokenizer(base_url: str, transport: Callable[[str, bytes, float], bytes] | None = None) -> Callable[[list[dict]], int]:
    """Create a llama-server /tokenize callable; transport is injectable for tests."""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    url += "/tokenize"

    def tokenize(messages: list[dict]) -> int:
        content = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        data = json.dumps({"content": content, "add_special": False, "parse_special": True}).encode()
        if transport is not None:
            payload = transport(url, data, 30.0)
        else:
            request = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, timeout=30.0) as response:
                payload = response.read()
        decoded = json.loads(payload)
        if not isinstance(decoded.get("tokens"), list):
            raise ValueError("invalid /tokenize response")
        return len(decoded["tokens"])

    return tokenize


def estimate_tokens(messages: list[dict], tokenize: Callable[[list[dict]], int] | None = None) -> int:
    """Estimate token count.

    Uses the injected /tokenize callable when available; otherwise a chars/4 heuristic.
    """
    if tokenize is not None:
        try:
            return tokenize(messages)
        except Exception:
            pass
    return sum(len(m.get("content", "")) for m in messages) // 4


def compact(
    prefix_messages: list[dict],
    conversation: list[dict],
    ctx_size: int | None = None,
    brain: Callable[[list[dict]], tuple[str, list[str]]] | None = None,
    *,
    tokenize: Callable[[list[dict]], int] | None = None,
    write_fact: Callable[[str], None] | None = None,
    state_path: str | None = None,
) -> list[dict]:
    """If the total context exceeds ~70 %, ask the brain to summarize.

    Durable facts are written to the state file via write_fact, and the
    conversation is reset to the prefix plus the summary.
    """
    if ctx_size is None:
        ctx_size = load_ctx_size()
    if brain is None:
        raise ValueError("brain summarizer is required")
    all_messages = [dict(message) for message in prefix_messages + conversation]
    if estimate_tokens(all_messages, tokenize) < ctx_size * 0.7:
        return all_messages

    summary, facts = brain(all_messages)
    if write_fact is None:
        from memory.state import append_fact
        if state_path is None:
            write_fact = append_fact
        else:
            write_fact = lambda fact: append_fact(fact, state_path)
    if write_fact is not None and facts:
        for fact in facts:
            write_fact(fact)

    summary_message = {
        "role": "system",
        "content": f"Summary of prior conversation:\n{summary}",
    }
    return prefix_messages + [summary_message]


def load_ctx_size() -> int:
    return int(_load_config().get("brain", {}).get("ctx_size", 32768))
