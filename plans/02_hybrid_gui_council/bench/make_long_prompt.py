"""Generate deterministic synthetic text for long-prompt prefill benchmarks.

The text is invented: neutral words, no names, no project data. Use it for the
plan's "Prefill, 8K prompt" rows, where both engines must see the same input.

    python3 -m bench.make_long_prompt                        # ~8192 tokens to stdout
    python3 -m bench.make_long_prompt -o /tmp/long_prompt.txt
    python3 -m bench.make_long_prompt --tokens 4096 --seed 7 -o /tmp/p4k.txt
    python3 -m bench.make_long_prompt --count-only -o /tmp/long_prompt.txt

Token counts are estimates at 4 characters per token (within ~10% for this
prose); the exact tokenizer count depends on the model. Reuse one file when
comparing engines so the prompt length is identical.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

try:  # python3 -m bench.make_long_prompt
    from bench.parse import CHARS_PER_TOKEN, estimate_tokens
except ImportError:  # python3 bench/make_long_prompt.py
    from parse import CHARS_PER_TOKEN, estimate_tokens

SUBJECTS = (
    "queue",
    "worker",
    "cache",
    "pipeline",
    "ledger",
    "probe",
    "buffer",
    "router",
    "token",
    "stream",
    "batch",
    "shard",
    "index",
    "socket",
    "timer",
    "journal",
    "digest",
    "schema",
    "vector",
    "window",
    "planner",
    "gateway",
    "sampler",
    "registry",
    "marker",
)

VERBS = (
    "reports",
    "reads",
    "writes",
    "drains",
    "flushes",
    "bounds",
    "coalesces",
    "retries",
    "queues",
    "samples",
    "rotates",
    "merges",
    "partitions",
    "checks",
    "stamps",
    "forwards",
    "releases",
    "reorders",
    "tracks",
    "counts",
)

OBJECTS = (
    "packets",
    "entries",
    "frames",
    "records",
    "chunks",
    "offsets",
    "labels",
    "counters",
    "handles",
    "slots",
    "columns",
    "shards",
    "rows",
    "signals",
    "regions",
    "attempts",
    "tickets",
    "tokens",
    "blocks",
    "windows",
)

ADJECTIVES = (
    "idle",
    "warm",
    "cold",
    "noisy",
    "steady",
    "narrow",
    "wide",
    "bounded",
    "lazy",
    "strict",
    "shallow",
    "hidden",
    "stable",
    "rough",
    "atomic",
    "sparse",
    "dense",
    "quiet",
    "sharp",
    "flat",
)

TAILS = (
    "during the nightly pass",
    "under a light load",
    "when the backlog clears",
    "after the restart",
    "while the disk is busy",
    "before the check runs",
    "once per interval",
    "in the common case",
    "at the top of the hour",
    "after a failed attempt",
    "between two restarts",
    "when the queue is empty",
    "as the window closes",
    "while the counter resets",
    "before the batch drains",
)

NOTES = (
    "The result is compared against the previous pass and the larger value wins.",
    "Nothing is retried more than twice, and the second attempt is logged.",
    "The same rule applies to every shard regardless of size.",
    "When two readings disagree, the newer one is kept and the older one dropped.",
    "This keeps the buffer bounded without a second allocation.",
    "The order inside a batch does not matter as long as counts match.",
)


def _sentence(rng: random.Random) -> str:
    return (
        f"The {rng.choice(ADJECTIVES)} {rng.choice(SUBJECTS)} "
        f"{rng.choice(VERBS)} the {rng.choice(ADJECTIVES)} "
        f"{rng.choice(OBJECTS)} {rng.choice(TAILS)}."
    )


def _paragraph(rng: random.Random) -> str:
    sentences = [_sentence(rng) for _ in range(rng.randint(4, 7))]
    if rng.random() < 0.35:
        sentences.append(rng.choice(NOTES))
    return " ".join(sentences)


def generate(tokens: int = 8192, seed: int = 7) -> str:
    """Return synthetic prose whose estimated length is >= ``tokens``."""
    if tokens < 16:
        raise ValueError("tokens must be at least 16")
    rng = random.Random(seed)
    # +2 because the final newline/separator accounting below drops two chars.
    target_chars = int(tokens * CHARS_PER_TOKEN) + 2
    paragraphs: list[str] = []
    size = 0
    while size < target_chars:
        paragraph = _paragraph(rng)
        paragraphs.append(paragraph)
        size += len(paragraph) + 2
    return "\n\n".join(paragraphs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.make_long_prompt",
        description="Generate ~N tokens of synthetic text for prefill benchmarks.",
    )
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("-o", "--out", default=None, help="write here instead of stdout")
    parser.add_argument(
        "--count-only",
        action="store_true",
        help="print the estimated token count and write nothing",
    )
    args = parser.parse_args(argv)

    if args.tokens < 16:
        print("error: --tokens must be at least 16", file=sys.stderr)
        return 2

    text = generate(args.tokens, args.seed)
    count = estimate_tokens(text)
    print(
        f"~{count} tokens (estimated at {CHARS_PER_TOKEN:g} chars/token, "
        f"target {args.tokens})",
        file=sys.stderr,
    )

    if args.count_only:
        print(count)
        return 0

    if args.out:
        target = Path(args.out)
        if str(target.parent) not in ("", "."):
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {target}", file=sys.stderr)
    else:
        sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
