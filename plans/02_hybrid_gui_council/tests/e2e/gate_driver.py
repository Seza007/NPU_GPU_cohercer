"""Subprocess driver for an actual privacy-gate run against localhost fakes."""
from __future__ import annotations

import json

from common.config import load
from common.schemas import OUTBOUND_JSON_SCHEMA
from gate.brain_request import BrainClient
from gate.cloud import CloudClient
from gate.mod import ModClient
from gate.pipeline import run
from gate.scrub import load_denylist


def main() -> int:
    config = load()
    raw = {
        "problem_class": "debugging",
        "abstract_setup": "A synthetic service at 192.0.2.44 has a bounded queue.",
        "question": "How should retry delay remain bounded?",
        "constraints": ["Use only synthetic data."],
    }
    brain = BrainClient(config=config)
    draft = brain.request(
        "Convert this synthetic task into a constrained OutboundRequest.\n" + json.dumps(raw),
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "outbound_request", "schema": OUTBOUND_JSON_SCHEMA, "strict": True},
        },
    )
    result = run(
        draft,
        mod=ModClient(config=config).judge,
        approve=lambda _request: True,
        cloud=CloudClient(config=config).send,
        denylist=load_denylist(config["paths"]["denylist"]),
    )
    print(json.dumps({"status": result.status, "rounds": result.rounds}, sort_keys=True))
    return 0 if result.status == "sent" else 1


if __name__ == "__main__":
    raise SystemExit(main())
