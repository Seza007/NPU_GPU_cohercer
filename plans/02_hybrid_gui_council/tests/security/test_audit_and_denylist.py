"""Audit-integrity and denylist robustness probes with synthetic fixtures."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path

from common.schemas import ModVerdict, OutboundRequest
from gate.pipeline import run
from gate.scrub import load_denylist, scrub
from hands.audit import AuditLog


class AuditIntegrityTests(unittest.TestCase):
    def test_pipeline_audit_contains_scrubbed_snapshots_not_raw_draft(self):
        secret = "198.51.100.183"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "private" / "outbound.jsonl"
            log = AuditLog(path)
            result = run(
                OutboundRequest("debugging", f"Synthetic endpoint {secret} failed.", "How should retries work?", []),
                mod=lambda _request: ModVerdict(False, [], None),
                approve=lambda _request: True,
                cloud=lambda approved: {"question": approved.request.question},
                denylist=[],
                audit=log.write,
            )
            audit = path.read_text(encoding="utf-8")
            rows = [json.loads(line) for line in audit.splitlines()]
            self.assertEqual(result.status, "sent")
            self.assertNotIn(secret, audit)
            self.assertEqual([row["stage"] for row in rows], ["scrub1", "mod", "scrub2", "approval", "sent", "response"])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)

    def test_no_stage_of_the_audit_contains_the_raw_draft_secret_on_the_rebrief_path(self):
        secret = "198.51.100.201"
        verdicts = iter([ModVerdict(True, ["synthetic span"], None), ModVerdict(False, [], None)])

        def rebrief(_request, _spans):
            return OutboundRequest("debugging", "Generic synthetic setup.", "Generic question?", [])

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            result = run(
                OutboundRequest("debugging", f"Synthetic endpoint {secret} failed.", "How should retries work?", []),
                mod=lambda _request: next(verdicts),
                approve=lambda _request: True,
                cloud=lambda _approved: {"ok": True},
                denylist=[],
                audit=AuditLog(path).write,
                rebrief=rebrief,
            )
            audit = path.read_text(encoding="utf-8")
        stages = [json.loads(line)["stage"] for line in audit.splitlines()]
        self.assertEqual(result.status, "sent")
        self.assertIn("bounced", stages)
        self.assertNotIn(secret, audit)

    def test_audit_file_and_parent_are_private_even_when_preexisting_loose(self):
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td) / "private"
            parent.mkdir()
            os.chmod(parent, 0o755)
            path = parent / "outbound.jsonl"
            path.write_text("", encoding="utf-8")
            os.chmod(path, 0o644)
            AuditLog(path).write("scrub1", {"question": "synthetic"}, {}, None)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(parent.stat().st_mode), 0o700)

    def test_bug_zero_round_budget_audits_the_raw_draft(self):
        secret = "198.51.100.202"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            result = run(
                OutboundRequest("debugging", f"Synthetic endpoint {secret} failed.", "How should retries work?", []),
                mod=lambda _request: ModVerdict(False, [], None),
                approve=lambda _request: True,
                cloud=lambda _approved: {"ok": True},
                denylist=[],
                audit=AuditLog(path).write,
                max_rounds=0,
            )
            audit = path.read_text(encoding="utf-8")
        self.assertEqual(result.status, "blocked")
        self.assertNotIn(secret, audit)

    def test_bug_audit_is_not_tamper_evident_against_later_same_user_writer(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            log.write("scrub1", {"question": "synthetic"}, {}, None)
            log.write("approval", {"question": "synthetic"}, {}, True)
            lines = path.read_text(encoding="utf-8").splitlines()
            earlier = json.loads(lines[0])
            earlier["approved"] = True
            lines[0] = json.dumps(earlier, separators=(",", ":"))
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            verify = getattr(log, "verify", None)
            self.assertIsNotNone(verify, "AuditLog exposes no integrity verifier")
            try:
                accepted = verify()
            except Exception:
                accepted = False
            self.assertFalse(accepted, "same-uid edit of an earlier record was not detected")


class DenylistRobustnessTests(unittest.TestCase):
    def test_regex_metacharacters_bom_crlf_empty_lines_and_long_term_do_not_crash(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "denylist.txt"
            path.write_text("﻿C++\r\na.b\r\n(x)\r\n[\r\n\r\n# comment\r\n", encoding="utf-8")
            terms = load_denylist(path)
            self.assertEqual(len(terms), 4)
            for term in terms:
                with self.subTest(term=term):
                    scrub("A synthetic C++ a.b (x) [ reference.", denylist=[term])

        long_term = "Synthetic" + ("A" * 4096)
        cleaned, _hits = scrub("A generic clean request.", denylist=[long_term])
        self.assertEqual(cleaned, "A generic clean request.")

    def test_bom_and_crlf_term_from_file_redacts_its_target(self):
        # The BOM is kept in the loaded term text, but the splitter drops it, so
        # matching still works.  This pins the behaviour so that it cannot regress.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "denylist.txt"
            path.write_bytes("﻿SyntheticName\r\nOtherName\r\n".encode("utf-8"))
            terms = load_denylist(path)
        cleaned, hits = scrub("A SyntheticName request mentions OtherName.", denylist=terms)
        self.assertNotIn("SyntheticName", cleaned)
        self.assertNotIn("OtherName", cleaned)
        self.assertEqual({hit.category for hit in hits}, {"denylist"})

    def test_metacharacter_terms_redact_their_literal_name_parts(self):
        for term in ("Foo.*Bar", "Foo|Bar", "Foo(x)Bar", "Foo+Bar?", "Foo\\Bar", "Foo^Bar$"):
            with self.subTest(term=term):
                cleaned, _hits = scrub(f"Synthetic {term} note.", denylist=[term])
                self.assertNotIn("Foo", cleaned)
                self.assertNotIn("Bar", cleaned)

    def test_hash_in_denylist_line_is_preserved_as_part_of_term(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "denylist.txt"
            path.write_text("Cobalt#Narwhal\n", encoding="utf-8")
            terms = load_denylist(path)
        cleaned, _hits = scrub("Cobalt#Narwhal ships on schedule.", denylist=terms)
        self.assertNotIn("Narwhal", cleaned)

    def test_punctuation_only_denylist_term_does_not_degrade_to_single_letter(self):
        cleaned, _hits = scrub("C language uses a generic syntax.", denylist=["C++"])
        self.assertNotIn("<NAME>", cleaned)

    def test_bug_ten_thousand_term_denylist_is_not_fast_enough_for_interactive_gate(self):
        terms = [f"SyntheticTerm{i:05d}" for i in range(10_000)]
        start = time.monotonic()
        cleaned, hits = scrub("A generic clean request.", denylist=terms)
        elapsed = time.monotonic() - start
        self.assertEqual((cleaned, hits), ("A generic clean request.", []))
        self.assertLess(elapsed, 2.0, f"10k denylist scan took {elapsed:.3f}s")


if __name__ == "__main__":
    unittest.main()
