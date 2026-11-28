"""Terminal approval CLI for outbound requests.

Default deny; non-TTY input always denies.
"""

from __future__ import annotations
import sys
from common.schemas import OutboundRequest


def _interactive() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty() is True
    except Exception:
        return False


def prompt(request: OutboundRequest) -> bool:
    """Show the exact request JSON and require the user to type ``yes``.

    Fail-closed: a non-TTY stdin, or any error while reading, denies.
    """
    if not _interactive():
        return False

    print("The following sanitized request will be sent to the cloud:")
    print(request.to_json())
    print("\nType 'yes' (exactly) to approve. Any other input denies.")
    try:
        answer = input("> ")
    except Exception:  # EOFError, OSError, etc. Ctrl-C still propagates and denies.
        return False
    return answer == "yes"


def main() -> int:
    """CLI entry point. Reads a JSON OutboundRequest from stdin."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Approve a sanitized outbound request.")
    parser.add_argument("json", help="OutboundRequest as JSON")
    args = parser.parse_args()

    try:
        request = OutboundRequest.from_dict(json.loads(args.json))
    except Exception as exc:
        print(f"Invalid request: {exc}", file=sys.stderr)
        return 1

    if prompt(request):
        print("approved")
        return 0
    print("denied")
    return 1
