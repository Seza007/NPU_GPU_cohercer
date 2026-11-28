"""Shared wire schemas. Every package imports these; do not redefine elsewhere.

OutboundRequest: what the brain may send toward the cloud. No free-text field
beyond the four constrained ones below. ModVerdict: what the NPU mod returns.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json

PROBLEM_CLASSES = (
    "algorithm", "debugging", "build_system", "hardware_design", "math",
    "performance", "api_usage", "architecture", "tooling", "other",
)
MAX_LEN = {"abstract_setup": 1200, "question": 600, "constraint": 200}
MAX_CONSTRAINTS = 8

OUTBOUND_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["problem_class", "abstract_setup", "question", "constraints"],
    "properties": {
        "problem_class": {"type": "string", "enum": list(PROBLEM_CLASSES)},
        "abstract_setup": {"type": "string", "maxLength": MAX_LEN["abstract_setup"]},
        "question": {"type": "string", "maxLength": MAX_LEN["question"]},
        "constraints": {"type": "array", "maxItems": MAX_CONSTRAINTS,
                        "items": {"type": "string", "maxLength": MAX_LEN["constraint"]}},
    },
}

MOD_VERDICT_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["leaky", "suspect_spans", "rewrite"],
    "properties": {
        "leaky": {"type": "boolean"},
        "suspect_spans": {"type": "array", "items": {"type": "string"}},
        "rewrite": {"anyOf": [{"type": "null"}, OUTBOUND_JSON_SCHEMA]},
    },
}

class SchemaError(ValueError):
    pass

@dataclass
class OutboundRequest:
    problem_class: str
    abstract_setup: str
    question: str
    constraints: list[str] = field(default_factory=list)

    def validate(self) -> "OutboundRequest":
        if self.problem_class not in PROBLEM_CLASSES:
            raise SchemaError(f"bad problem_class {self.problem_class!r}")
        for name in ("abstract_setup", "question"):
            v = getattr(self, name)
            if not isinstance(v, str) or not v.strip() or len(v) > MAX_LEN[name]:
                raise SchemaError(f"bad {name}")
        if not isinstance(self.constraints, list) or len(self.constraints) > MAX_CONSTRAINTS:
            raise SchemaError("bad constraints")
        for c in self.constraints:
            if not isinstance(c, str) or len(c) > MAX_LEN["constraint"]:
                raise SchemaError("bad constraint item")
        return self

    @classmethod
    def from_dict(cls, d: dict) -> "OutboundRequest":
        extra = set(d) - {"problem_class", "abstract_setup", "question", "constraints"}
        if extra:
            raise SchemaError(f"unexpected fields {sorted(extra)}")
        try:
            return cls(**d).validate()
        except TypeError as e:
            raise SchemaError(str(e)) from e

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

@dataclass
class ModVerdict:
    leaky: bool
    suspect_spans: list[str]
    rewrite: OutboundRequest | None

    @classmethod
    def from_dict(cls, d: dict) -> "ModVerdict":
        if set(d) != {"leaky", "suspect_spans", "rewrite"} or not isinstance(d["leaky"], bool):
            raise SchemaError("bad ModVerdict")
        if not isinstance(d["suspect_spans"], list) or not all(isinstance(s, str) for s in d["suspect_spans"]):
            raise SchemaError("bad suspect_spans")
        rw = OutboundRequest.from_dict(d["rewrite"]) if d["rewrite"] is not None else None
        return cls(d["leaky"], d["suspect_spans"], rw)

    def to_dict(self) -> dict:
        return {"leaky": self.leaky, "suspect_spans": self.suspect_spans,
                "rewrite": self.rewrite.to_dict() if self.rewrite else None}

# Audit log line (JSONL, append-only), written by hands/audit.py:
# {"ts": ISO8601, "stage": "scrub1|mod|scrub2|approval|sent|response|bounced",
#  "request": OutboundRequest dict, "detail": {...}, "approved": bool|null}
