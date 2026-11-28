"""Seeded schema and grammar consistency properties, using stdlib only."""

from __future__ import annotations

import random
import re
import string
import unittest
from pathlib import Path
from typing import Any

from common.schemas import (
    MAX_CONSTRAINTS,
    MAX_LEN,
    MOD_VERDICT_JSON_SCHEMA,
    OUTBOUND_JSON_SCHEMA,
    PROBLEM_CLASSES,
    ModVerdict,
    OutboundRequest,
    SchemaError,
)


def schema_accepts(schema: dict[str, Any], value: Any) -> bool:
    """Validate the small JSON-Schema subset actually used by common/schemas."""
    if "anyOf" in schema:
        return any(schema_accepts(option, value) for option in schema["anyOf"])

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            return False
        required = schema.get("required", [])
        if any(key not in value for key in required):
            return False
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and any(key not in properties for key in value):
            return False
        return all(key not in properties or schema_accepts(properties[key], item) for key, item in value.items())
    if expected_type == "array":
        if not isinstance(value, list):
            return False
        if len(value) > schema.get("maxItems", float("inf")):
            return False
        item_schema = schema.get("items")
        return item_schema is None or all(schema_accepts(item_schema, item) for item in value)
    if expected_type == "string":
        if not isinstance(value, str):
            return False
        if len(value) > schema.get("maxLength", float("inf")):
            return False
        return "enum" not in schema or value in schema["enum"]
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "null":
        return value is None
    raise AssertionError(f"unsupported schema subset: {schema!r}")


def _word(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(string.ascii_letters + string.digits + " -_") for _ in range(length))


def _nonblank_word(rng: random.Random, length: int) -> str:
    """Produce a non-blank string while retaining boundary-length coverage."""
    if length <= 0:
        raise ValueError("a required string must have positive length")
    return rng.choice(string.ascii_letters) + _word(rng, length - 1)


def _valid_outbound_dict(rng: random.Random) -> dict[str, Any]:
    abstract_len = rng.choice((1, 2, 16, MAX_LEN["abstract_setup"] - 1, MAX_LEN["abstract_setup"]))
    question_len = rng.choice((1, 2, 16, MAX_LEN["question"] - 1, MAX_LEN["question"]))
    constraint_count = rng.randint(0, MAX_CONSTRAINTS)
    return {
        "problem_class": rng.choice(PROBLEM_CLASSES),
        "abstract_setup": _nonblank_word(rng, abstract_len),
        "question": _nonblank_word(rng, question_len),
        "constraints": [_word(rng, rng.choice((0, 1, 20, MAX_LEN["constraint"]))) for _ in range(constraint_count)],
    }


def _invalid_outbound_dicts(rng: random.Random) -> list[dict[str, Any]]:
    valid = _valid_outbound_dict(rng)
    cases = []
    extra = dict(valid)
    extra["raw"] = "invented only"
    cases.append(extra)
    bad_class = dict(valid)
    bad_class["problem_class"] = "not-a-problem-class"
    cases.append(bad_class)
    wrong_abstract = dict(valid)
    wrong_abstract["abstract_setup"] = rng.choice((None, 17, ["text"]))
    cases.append(wrong_abstract)
    long_question = dict(valid)
    long_question["question"] = "q" * (MAX_LEN["question"] + 1)
    cases.append(long_question)
    non_list_constraints = dict(valid)
    non_list_constraints["constraints"] = ("constraint",)
    cases.append(non_list_constraints)
    too_many_constraints = dict(valid)
    too_many_constraints["constraints"] = ["x"] * (MAX_CONSTRAINTS + 1)
    cases.append(too_many_constraints)
    long_constraint = dict(valid)
    long_constraint["constraints"] = ["c"] * (MAX_LEN["constraint"] + 1)
    cases.append(long_constraint)
    non_string_constraint = dict(valid)
    non_string_constraint["constraints"] = [None]
    cases.append(non_string_constraint)
    # Missing required string fields
    for field in ("problem_class", "abstract_setup", "question"):
        missing = dict(valid)
        del missing[field]
        cases.append(missing)
    return cases


class OutboundSchemaPropertyTests(unittest.TestCase):
    VALID_CASES = 1_200
    INVALID_CASES = 1_800

    def test_seeded_valid_outbound_dicts_are_accepted_by_both(self):
        rng = random.Random(0x5C0EAA)
        for case in range(self.VALID_CASES):
            raw = _valid_outbound_dict(rng)
            self.assertTrue(schema_accepts(OUTBOUND_JSON_SCHEMA, raw), f"case={case}")
            self.assertEqual(OutboundRequest.from_dict(raw).to_dict(), raw, f"case={case}")

    def test_seeded_invalid_outbound_dicts_are_rejected_by_both(self):
        rng = random.Random(0xBAD5C0DE)
        for case in range(self.INVALID_CASES):
            for raw in _invalid_outbound_dicts(rng):
                self.assertFalse(schema_accepts(OUTBOUND_JSON_SCHEMA, raw), f"case={case} raw={raw!r}")
                with self.assertRaises(SchemaError, msg=f"case={case} raw={raw!r}"):
                    OutboundRequest.from_dict(raw)


class GrammarConsistencyTests(unittest.TestCase):
    def test_grammar_enums_and_bounds_match_canonical_schema_constants(self):
        grammar_path = Path(__file__).resolve().parents[2] / "gate" / "grammar.gbnf"
        grammar = grammar_path.read_text(encoding="utf-8")

        enum_line = re.search(r"^problem-class ::= (.+)$", grammar, flags=re.MULTILINE)
        self.assertIsNotNone(enum_line)
        grammar_enums = tuple(re.findall(r'"\\"([^"\\]+)\\""', enum_line.group(1)))
        self.assertEqual(grammar_enums, PROBLEM_CLASSES)

        for rule, key in (("abstract-setup-string", "abstract_setup"), ("question-string", "question"), ("constraint-string", "constraint")):
            match = re.search(rf"^{rule} ::= .*?\{{0,(\d+)\}}", grammar, flags=re.MULTILINE)
            self.assertIsNotNone(match, rule)
            self.assertEqual(int(match.group(1)), MAX_LEN[key], rule)

        constraint_max = re.search(r"constraint-string ws\)\{0,(\d+)\}", grammar)
        self.assertIsNotNone(constraint_max)
        self.assertEqual(int(constraint_max.group(1)) + 1, MAX_CONSTRAINTS)


def _junk_values(rng: random.Random):
    """Yield arbitrary JSON-like mapping and atom values."""
    atoms: list[Any] = [None, True, False, 0, -1, 3.14, "", "leaky", [], ["leaky"], {"leaky": True}, {}]
    for _ in range(1_500):
        choice = rng.randrange(6)
        if choice == 0:
            yield rng.choice(atoms)
        elif choice == 1:
            yield [rng.choice(atoms) for _ in range(rng.randint(0, 3))]
        elif choice == 2:
            yield {rng.choice(("leaky", "suspect_spans", "rewrite", "extra")): rng.choice(atoms)}
        elif choice == 3:
            yield {"leaky": rng.choice(atoms), "suspect_spans": rng.choice(atoms), "rewrite": rng.choice(atoms)}
        elif choice == 4:
            yield {"leaky": rng.choice((True, False)), "suspect_spans": [rng.choice(atoms)], "rewrite": None, "extra": 1}
        else:
            yield {"leaky": rng.choice((True, False)), "suspect_spans": [], "rewrite": {"problem_class": "wrong"}}


def _malformed_mod_verdict_dicts(rng: random.Random) -> list[dict[str, Any]]:
    """Produce malformed dictionaries exercising every failure branch in ModVerdict.from_dict."""
    cases: list[dict[str, Any]] = []
    # Missing required keys
    cases.append({"suspect_spans": [], "rewrite": None})
    cases.append({"leaky": False, "rewrite": None})
    cases.append({"leaky": False, "suspect_spans": []})
    # Extra unexpected keys
    cases.append({"leaky": False, "suspect_spans": [], "rewrite": None, "extra_field": "disallowed"})
    # Non-boolean leaky field
    for bad_leaky in (0, 1, "true", None, [], {}):
        cases.append({"leaky": bad_leaky, "suspect_spans": [], "rewrite": None})
    # Non-list suspect_spans
    for bad_spans in ("span", 123, None, {}):
        cases.append({"leaky": False, "suspect_spans": bad_spans, "rewrite": None})
    # suspect_spans containing non-strings
    for bad_item in (123, None, True, ["nested"]):
        cases.append({"leaky": False, "suspect_spans": [bad_item], "rewrite": None})
    # Malformed rewrite dictionary (delegates to OutboundRequest.from_dict)
    cases.append({"leaky": False, "suspect_spans": [], "rewrite": {"problem_class": "nonexistent"}})
    cases.append({"leaky": False, "suspect_spans": [], "rewrite": {"extra": 1}})
    cases.append({"leaky": False, "suspect_spans": [], "rewrite": []})
    cases.append({"leaky": False, "suspect_spans": [], "rewrite": "invalid_string_rewrite"})
    return cases


class ModVerdictFuzzTests(unittest.TestCase):
    def test_seeded_valid_mod_verdicts_are_accepted_by_both(self):
        rng = random.Random(0xA10D)
        for case in range(800):
            rewrite = _valid_outbound_dict(rng) if rng.randrange(2) else None
            raw = {
                "leaky": bool(rng.randrange(2)),
                "suspect_spans": [_word(rng, rng.randint(0, 24)) for _ in range(rng.randint(0, 5))],
                "rewrite": rewrite,
            }
            self.assertTrue(schema_accepts(MOD_VERDICT_JSON_SCHEMA, raw), f"case={case}")
            self.assertEqual(ModVerdict.from_dict(raw).to_dict(), raw, f"case={case}")

    def test_invalid_mod_verdict_mappings_raise_schema_error(self):
        rng = random.Random(0xA4F5)
        for case, raw in enumerate(_junk_values(rng)):
            if not isinstance(raw, dict) or schema_accepts(MOD_VERDICT_JSON_SCHEMA, raw):
                continue
            if raw.get("rewrite") is not None and not isinstance(raw.get("rewrite"), dict):
                # Nested non-mappings are exercised separately below
                continue
            with self.assertRaises(SchemaError, msg=f"case={case} raw={raw!r}"):
                ModVerdict.from_dict(raw)

    def test_malformed_mod_verdict_dictionaries_raise_only_schema_error(self):
        """Fuzz malformed ModVerdict dictionaries: every invalid dict raises SchemaError."""
        rng = random.Random(0xD1C7)
        for raw in _malformed_mod_verdict_dicts(rng):
            self.assertFalse(schema_accepts(MOD_VERDICT_JSON_SCHEMA, raw), f"raw={raw!r}")
            with self.assertRaises(SchemaError, msg=f"raw={raw!r}"):
                ModVerdict.from_dict(raw)


if __name__ == "__main__":
    unittest.main()
