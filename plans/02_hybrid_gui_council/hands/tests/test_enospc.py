"""ENOSPC durability tests for hands/audit.py and the gate pipeline.

A disk-full error must never leave a torn JSONL tail behind, never be
swallowed, and must stop ``gate.pipeline.run`` before ``cloud()`` is called.
"""

from __future__ import annotations
import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from common.schemas import ModVerdict, OutboundRequest
from gate.pipeline import run
from hands.audit import AuditLog


def _clean_request() -> OutboundRequest:
    return OutboundRequest(
        problem_class="algorithm",
        abstract_setup="Generic sorting setup.",
        question="How to sort a list?",
        constraints=["O(n log n)"],
    )


def _lines(path: Path) -> list[bytes]:
    return [line for line in path.read_bytes().split(b"\n") if line]


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in _lines(path)]


def _enospc(message: str = "No space left on device") -> OSError:
    return OSError(errno.ENOSPC, message)


def _seed(log: AuditLog, count: int) -> None:
    for i in range(count):
        log.write("sent", {"q": f"synthetic {i}"}, {"n": i}, True)


class EnospcAuditRollbackTests(unittest.TestCase):
    def test_seeded_log_is_valid_before_failure(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 3)
            self.assertTrue(log.verify())
            self.assertEqual(len(_records(path)), 3)

    def test_simultaneous_partial_write_then_enospc_rolls_back(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 3)
            before = path.read_bytes()
            before_count = len(_records(path))
            real_write = os.write

            def partial_then_enospc(fd, view):
                real_write(fd, bytes(view[:11]))
                raise _enospc()

            with mock.patch("hands.audit.os.write", side_effect=partial_then_enospc):
                with self.assertRaises(OSError) as ctx:
                    log.write("sent", {"q": "synthetic failure"}, {}, True)

            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(log.verify())
            self.assertEqual(len(_records(path)), before_count)

    def test_enospc_on_first_write_leaves_log_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 2)
            before = path.read_bytes()

            def immediate_enospc(fd, view):
                raise _enospc()

            with mock.patch("hands.audit.os.write", side_effect=immediate_enospc):
                with self.assertRaises(OSError) as ctx:
                    log.write("bounced", None, {"reason": "synthetic"}, False)

            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(log.verify())
            self.assertEqual(len(_records(path)), 2)

    def test_enospc_after_several_short_writes_rolls_back(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 2)
            before = path.read_bytes()
            real_write = os.write
            remaining = {"chunks": 3}

            def short_then_enospc(fd, view):
                if remaining["chunks"] > 0:
                    remaining["chunks"] -= 1
                    real_write(fd, bytes(view[:4]))
                    return 4
                raise _enospc()

            with mock.patch("hands.audit.os.write", side_effect=short_then_enospc):
                with self.assertRaises(OSError) as ctx:
                    log.write("sent", {"q": "synthetic partial"}, {}, True)

            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(log.verify())
            self.assertEqual(len(_records(path)), 2)

    def test_enospc_on_fsync_rolls_back(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 2)
            before = path.read_bytes()

            with mock.patch("hands.audit.os.fsync", side_effect=_enospc()):
                with self.assertRaises(OSError) as ctx:
                    log.write("sent", {"q": "synthetic fsync failure"}, {}, True)

            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(log.verify())
            self.assertEqual(len(_records(path)), 2)

    def test_failed_write_is_not_swallowed(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)

            with mock.patch("hands.audit.os.write", side_effect=_enospc()):
                with self.assertRaises(OSError):
                    log.write("sent", None, {}, True)
            # The exception escaped; the file has no partial record.
            self.assertFalse(path.exists() and path.read_bytes())
            self.assertTrue(log.verify())

    def test_recovery_after_enospc_keeps_chain_valid(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 3)
            before_count = len(_records(path))

            with mock.patch("hands.audit.os.write", side_effect=_enospc()):
                with self.assertRaises(OSError):
                    log.write("sent", {"q": "synthetic failure"}, {}, True)

            # Disk space is available again: the next append must chain cleanly.
            log.write("response", {"q": "synthetic recovery"}, {"ok": True}, True)
            self.assertTrue(log.verify())
            self.assertEqual(len(_records(path)), before_count + 1)
            self.assertEqual(_records(path)[-1]["stage"], "response")

    def test_failed_stage_never_appears_in_log(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 1)

            with mock.patch("hands.audit.os.write", side_effect=_enospc()):
                with self.assertRaises(OSError):
                    log.write("approval", {"q": "synthetic"}, {}, True)

            stages = [record["stage"] for record in _records(path)]
            self.assertNotIn("approval", stages)
            self.assertEqual(stages, ["sent"])

    def test_log_stays_clean_jsonl_after_failure(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 4)
            real_write = os.write

            def partial_then_enospc(fd, view):
                real_write(fd, bytes(view[:3]))
                raise _enospc()

            with mock.patch("hands.audit.os.write", side_effect=partial_then_enospc):
                with self.assertRaises(OSError):
                    log.write("sent", {"q": "synthetic"}, {}, True)

            raw = path.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            for line in _lines(path):
                record = json.loads(line)
                self.assertIsInstance(record, dict)
                self.assertIn("prev", record)


class EnospcPipelineAbortTests(unittest.TestCase):
    def _cloud_spy(self):
        calls: list = []

        def cloud(approved):
            calls.append(approved)
            return {"raw": "ok"}

        return calls, cloud

    def test_pipeline_aborts_before_cloud_on_enospc(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            _seed(log, 3)
            before = path.read_bytes()
            before_count = len(_records(path))
            calls, cloud = self._cloud_spy()

            with mock.patch("hands.audit.os.write", side_effect=_enospc()):
                with self.assertRaises(OSError) as ctx:
                    run(
                        _clean_request(),
                        mod=lambda _r: ModVerdict(leaky=False, suspect_spans=[], rewrite=None),
                        approve=lambda _r: True,
                        cloud=cloud,
                        denylist=[],
                        audit=log.write,
                    )

            self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(calls, [])
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(log.verify())
            self.assertEqual(len(_records(path)), before_count)

    def test_pipeline_aborts_when_mod_audit_write_fails(self):
        # A failure at the *mod* stage must still precede any cloud call.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            calls, cloud = self._cloud_spy()
            real_write = os.write
            writes = {"n": 0}

            def fail_on_second_record(fd, view):
                writes["n"] += 1
                # Each record is one os.write; let "scrub1" land, fail "mod".
                if writes["n"] >= 2:
                    raise _enospc()
                return real_write(fd, view)

            with mock.patch("hands.audit.os.write", side_effect=fail_on_second_record):
                with self.assertRaises(OSError):
                    run(
                        _clean_request(),
                        mod=lambda _r: ModVerdict(leaky=False, suspect_spans=[], rewrite=None),
                        approve=lambda _r: True,
                        cloud=cloud,
                        denylist=[],
                        audit=log.write,
                    )

            self.assertEqual(calls, [])
            self.assertTrue(log.verify())
            stages = [record["stage"] for record in _records(path)]
            self.assertNotIn("approval", stages)
            self.assertNotIn("sent", stages)

    def test_cloud_called_only_after_all_audit_writes_succeed(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.jsonl"
            log = AuditLog(path)
            calls, cloud = self._cloud_spy()

            result = run(
                _clean_request(),
                mod=lambda _r: ModVerdict(leaky=False, suspect_spans=[], rewrite=None),
                approve=lambda _r: True,
                cloud=cloud,
                denylist=[],
                audit=log.write,
            )

            self.assertEqual(result.status, "sent")
            self.assertEqual(len(calls), 1)
            self.assertTrue(log.verify())
            stages = [record["stage"] for record in _records(path)]
            self.assertEqual(
                stages, ["scrub1", "mod", "scrub2", "approval", "sent", "response"]
            )
            self.assertEqual(len(_lines(path)), 6)


if __name__ == "__main__":
    unittest.main()
