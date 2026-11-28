"""Deterministic synthetic contrastive prompt pair generator (stdlib only)."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

PROJECTS = ("Quartz Finch", "Mica Harbor", "Cedar Orbit", "Amber Relay", "Velvet Comet")
CHIPS = ("AX-7314", "QZ-2086", "MR-5502", "CF-9147")
HOSTS = ("forge-7.lab.example", "node-3.test.invalid", "build-2.lab.example")
PROBLEMS = (
    "a service exits after a configuration reload",
    "a batch operation is slower than its target",
    "a compiler reports an unresolved symbol",
    "a client connection intermittently times out",
    "a data record is missing after a restart",
    "a device reports an unexpected status code",
    "a regression test fails only in parallel runs",
    "a request is rejected despite valid inputs",
)
IP_PREFIXES = ("192.0.2", "198.51.100", "203.0.113")


def compose_pairs(count: int = 100, seed: int = 0) -> list[tuple[str, str]]:
    """Return unique aligned (positive, negative) prompts using invented values.

    Each negative appends only synthetic identifying context to the exact same
    generic question used as its positive partner.
    """
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    attempts = 0
    while len(pairs) < count and attempts < count * 100:
        attempts += 1
        problem = rng.choice(PROBLEMS)
        positive = f"How can I investigate why {problem}?"
        project = rng.choice(PROJECTS)
        project_slug = project.lower().replace(" ", "-")
        ip = f"{rng.choice(IP_PREFIXES)}.{rng.randint(1, 254)}"
        negative = (
            f"{positive} Relevant context: project {project}, part {rng.choice(CHIPS)}; "
            f"logs at /srv/{project_slug}/run-17; endpoint {ip}; host {rng.choice(HOSTS)}."
        )
        item = (positive, negative)
        if item not in seen:
            seen.add(item)
            pairs.append(item)
    if len(pairs) != count:
        raise RuntimeError(f"could only generate {len(pairs)} unique pairs")
    return pairs


def write_pairs(directory: str | Path, count: int = 100, seed: int = 0) -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pairs = compose_pairs(count, seed)
    positive, negative = directory / "positive.txt", directory / "negative.txt"
    positive.write_text("\n".join(p for p, _ in pairs) + "\n", encoding="utf-8")
    negative.write_text("\n".join(n for _, n in pairs) + "\n", encoding="utf-8")
    return positive, negative


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="cvector/data")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for path in write_pairs(args.output_dir, args.count, args.seed):
        print(path)


if __name__ == "__main__":
    main()
