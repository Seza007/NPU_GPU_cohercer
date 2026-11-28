"""CLI for the memory package."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common.config import load as _load_config
from memory.embed import EmbeddingClient
from memory.index import Index
from memory.state import append_decision, append_fact, append_failure, append_open_question
from memory.state import summary as state_summary


def _new_client(cfg: dict) -> EmbeddingClient:
    npu = cfg["npu"]
    return EmbeddingClient(npu["base_url"], npu["embed_model"])


def cmd_index(args: argparse.Namespace) -> int:
    cfg = _load_config()
    client = _new_client(cfg)
    db_path = args.db or cfg["paths"]["rag_index"]
    dirs = args.dir if args.dir else ["."]
    count = Index(db_path, client).index_directories(
        dirs,
        include=args.include,
        exclude=args.exclude,
    )
    print(f"Indexed {count} chunks.")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    cfg = _load_config()
    client = _new_client(cfg)
    db_path = args.db or cfg["paths"]["rag_index"]
    index = Index(db_path, client)
    results = index.search(args.query, top_k=args.top_k)
    for r in results:
        print(f"{r['score']:.4f}  {r['path']}:{r['line_start']}-{r['line_end']}")
        print(r["text"][:500])
        print()
    return 0


def cmd_state(args: argparse.Namespace) -> int:
    if args.state_command == "add":
        text = " ".join(args.text)
        if args.section == "decision":
            append_decision(text)
        elif args.section == "fact":
            append_fact(text)
        elif args.section == "failure":
            append_failure(text)
        elif args.section == "question":
            append_open_question(text)
        print("Appended to project state.")
    elif args.state_command == "show":
        print(state_summary(), end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="memory")
    subparsers = parser.add_subparsers(dest="command", required=True)

    idx = subparsers.add_parser("index", help="Index directories for RAG.")
    idx.add_argument("--dir", action="append", help="Directory to index (repeatable).")
    idx.add_argument("--include", action="append", help="Include glob (repeatable).")
    idx.add_argument("--exclude", action="append", help="Exclude glob (repeatable).")
    idx.add_argument("--db", help="Override SQLite index path.")
    idx.set_defaults(func=cmd_index)

    srch = subparsers.add_parser("search", help="Search the RAG index.")
    srch.add_argument("query", help="Search query.")
    srch.add_argument("--top-k", type=int, default=5)
    srch.add_argument("--db", help="Override SQLite index path.")
    srch.set_defaults(func=cmd_search)

    st = subparsers.add_parser("state", help="Manage project_state.md.")
    st_sub = st.add_subparsers(dest="state_command", required=True)
    add = st_sub.add_parser("add", help="Append an entry.")
    add.add_argument(
        "section",
        choices=["decision", "fact", "failure", "question"],
        help="Section to append to.",
    )
    add.add_argument("text", nargs="+", help="Entry text.")
    show = st_sub.add_parser("show", help="Show the state file summary.")
    # suppress unused
    _ = show
    st.set_defaults(func=cmd_state)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
