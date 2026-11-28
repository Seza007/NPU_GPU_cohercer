import argparse
import collections
import json
import sys
from pathlib import Path
from common.config import load
from hands.audit import AuditLog


def main(argv=None):
    p = argparse.ArgumentParser(description="View local outbound audit JSONL")
    p.add_argument("--stage")
    p.add_argument("--limit", type=int)
    p.add_argument("--verify", action="store_true",
                   help="Verify the hash chain and report the first broken link")
    p.add_argument("path", nargs="?", default=None)
    a = p.parse_args(argv)
    if a.limit is not None and a.limit <= 0:
        return 0
    path = Path(a.path or load()["paths"]["audit_log"])

    if a.verify:
        log = AuditLog(path)
        ok = log.verify()
        if ok:
            print(f"audit_tail: chain OK in {path}")
            return 0
        else:
            print(f"audit_tail: BROKEN chain in {path}", file=sys.stderr)
            return 1

    # Stream the file. With --limit only the last N matching rows are kept in memory.
    tail = collections.deque(maxlen=a.limit) if a.limit is not None else None
    skipped = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    skipped += 1  # torn or foreign line: report it, never crash
                    continue
                if not isinstance(row, dict):
                    skipped += 1
                    continue
                if a.stage and row.get("stage") != a.stage:
                    continue
                if tail is None:
                    print(json.dumps(row, ensure_ascii=False, sort_keys=True))
                else:
                    tail.append(row)
    except FileNotFoundError:
        return 0
    for row in tail or ():
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    if skipped:
        print(f"audit_tail: skipped {skipped} unparseable line(s) in {path}", file=sys.stderr)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
