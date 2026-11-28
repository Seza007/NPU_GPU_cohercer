"""Reliability check for local tool calling using only invented sandbox data."""
import argparse
import json
import tempfile
from pathlib import Path
from common.config import load
from brain.client import chat
from brain import tools as sandbox_tools

TOOL_SPEC = [{"type": "function", "function": {"name": name, "description": desc,
    "parameters": schema}} for name, desc, schema in [
    ("ls", "List sandbox directory", {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
    ("read_file", "Read a sandbox file", {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
    ("edit_file", "Replace exact text in sandbox file", {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]})]]


def run_attempt(base_url, model, task):
    with tempfile.TemporaryDirectory(prefix="admin-brain-") as tmp:
        root = Path(tmp)
        (root / "note.txt").write_text("SYNTHETIC: amber comet\n")
        prompts = {
          "ls": ("List the sandbox root", lambda: "note.txt" in sandbox_tools.ls(root)),
          "read": ("Read note.txt", lambda: "amber comet" in sandbox_tools.read_file(root, "note.txt")),
          "edit": ("Replace amber with violet in note.txt", lambda: "violet comet" in sandbox_tools.read_file(root, "note.txt")),
        }
        prompt, check = prompts[task]
        result = chat(base_url, model, [{"role": "user", "content": prompt}], TOOL_SPEC, thinking_off=True)
        for call in result["tool_calls"]:
            fn = call["function"]["name"]
            args = call["function"]["arguments"]
            if fn not in {"ls", "read_file", "edit_file"}:
                raise ValueError("unknown tool")
            getattr(sandbox_tools, fn)(root, **args)
        return check()


def main(argv=None, runner=None, output=None):
    import sys
    output = output or sys.stdout
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", "--attempts", dest="n", type=int, default=20,
                        help="attempts per task (default: 20)")
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be positive")
    cfg = load()["brain"]
    rates = {}
    for task in ("ls", "read", "edit"):
        success = 0
        for _ in range(args.n):
            try:
                success += bool((runner or run_attempt)(cfg["base_url"], cfg["model"], task))
            except Exception as exc:
                # Keep per-attempt exceptions out of the summary to avoid leaking server details.
                del exc
        rates[task] = success
        print(f"{task}: {success}/{args.n} ({success/args.n:.0%})", file=output)
    total = sum(rates.values())
    target = args.n * 3
    print(f"overall: {total}/{target} ({total/target:.0%})", file=output)
    return 0 if total == target else 1


if __name__ == "__main__":
    raise SystemExit(main())
