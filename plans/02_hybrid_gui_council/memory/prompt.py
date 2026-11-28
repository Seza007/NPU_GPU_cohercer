"""Build a stable prompt prefix and full message list."""
from __future__ import annotations


SYSTEM_PROMPT = (
    "You are a local admin agent. You have access to a retrieval index and a project state file. "
    "Answer concisely and safely."
)


def build_prefix(system_prompt: str, state_summary: str = "") -> str:
    """Return the stable prefix used for prompt caching.

    The output is byte-identical across calls whenever the inputs are unchanged.
    """
    if state_summary:
        return f"{system_prompt}\n\n{state_summary}"
    return system_prompt


def _format_chunks(chunks: list[dict]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        parts.append(
            f"Source: {chunk['path']}:{chunk['line_start']}-{chunk['line_end']}\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def build_messages(
    system_prompt: str,
    state_summary: str,
    retrieved_chunks: list[dict],
    conversation: list[dict],
) -> list[dict]:
    """Build message list: stable prefix, retrieved context, then conversation."""
    prefix = build_prefix(system_prompt, state_summary)
    messages: list[dict] = [{"role": "system", "content": prefix}]
    if retrieved_chunks:
        messages.append({"role": "system", "content": _format_chunks(retrieved_chunks)})
    messages.extend(conversation)
    return messages
