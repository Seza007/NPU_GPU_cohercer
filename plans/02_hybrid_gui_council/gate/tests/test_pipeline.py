"""Tests for gate/pipeline.py."""

from __future__ import annotations
import unittest
from unittest.mock import patch
from common.schemas import OutboundRequest, ModVerdict
from gate.pipeline import run


def _noop_audit(stage, request, detail, approved):
    pass


class PipelineTests(unittest.TestCase):
    def _clean_request(self) -> OutboundRequest:
        return OutboundRequest(
            problem_class="algorithm",
            abstract_setup="Generic sorting setup.",
            question="How to sort a list?",
            constraints=["O(n log n)"],
        )

    def _leaky_request(self) -> OutboundRequest:
        return OutboundRequest(
            problem_class="debugging",
            abstract_setup="Server at 10.0.0.1 fails.",
            question="Why?",
            constraints=[],
        )

    def test_clean_request_sends(self):
        req = self._clean_request()
        sent: list[OutboundRequest] = []

        def mod(request):
            return ModVerdict(leaky=False, suspect_spans=[], rewrite=None)

        def approve(request):
            return True

        def cloud(approved):
            sent.append(approved.request)
            return {"raw": "ok"}

        result = run(req, mod=mod, approve=approve, cloud=cloud, denylist=[], audit=_noop_audit)
        self.assertEqual(result.status, "sent")
        self.assertEqual(result.rounds, 1)
        self.assertEqual(result.final_request, req)
        self.assertEqual(sent, [req])

    def test_approval_denied(self):
        req = self._clean_request()

        def mod(request):
            return ModVerdict(leaky=False, suspect_spans=[], rewrite=None)

        def approve(request):
            return False

        def cloud(approved):
            raise AssertionError("cloud should not be called")

        result = run(req, mod=mod, approve=approve, cloud=cloud, denylist=[], audit=_noop_audit)
        self.assertEqual(result.status, "denied")
        self.assertEqual(result.rounds, 1)
        self.assertIsNotNone(result.final_request)

    def test_bounce_loop_resolves(self):
        req = self._leaky_request()
        calls: list[int] = []

        def mod(request):
            calls.append(1)
            if len(calls) == 1:
                return ModVerdict(leaky=True, suspect_spans=["synthetic endpoint"], rewrite=None)
            return ModVerdict(leaky=False, suspect_spans=[], rewrite=None)

        def rebrief(request, suspect_spans):
            return OutboundRequest(
                problem_class="debugging",
                abstract_setup="Server is unreachable.",
                question="Why?",
                constraints=[],
            )

        def approve(request):
            return True

        def cloud(approved):
            return {"raw": "ok"}

        result = run(req, mod=mod, approve=approve, cloud=cloud, denylist=[], rebrief=rebrief, max_rounds=2, audit=_noop_audit)
        self.assertEqual(result.status, "sent")
        self.assertEqual(result.rounds, 2)

    def test_bounce_loop_blocks_after_max_rounds(self):
        req = self._leaky_request()

        def mod(request):
            return ModVerdict(leaky=True, suspect_spans=["leak"], rewrite=None)

        def rebrief(request, suspect_spans):
            return request

        def approve(request):
            return True

        def cloud(approved):
            return {"raw": "ok"}

        result = run(req, mod=mod, approve=approve, cloud=cloud, denylist=[], rebrief=rebrief, max_rounds=2, audit=_noop_audit)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.rounds, 2)
        self.assertIsNone(result.final_request)

    def test_scrub2_hit_blocks(self):
        # Mod claims clean but leaves a leak in its rewrite.
        req = self._clean_request()

        def mod(request):
            rewrite = OutboundRequest(
                problem_class="debugging",
                abstract_setup="Server at 192.168.0.1 fails.",
                question="Why?",
                constraints=[],
            )
            return ModVerdict(leaky=False, suspect_spans=[], rewrite=rewrite)

        def approve(request):
            return True

        def cloud(approved):
            return {"raw": "ok"}

        result = run(req, mod=mod, approve=approve, cloud=cloud, denylist=[], audit=_noop_audit)
        self.assertEqual(result.status, "blocked")

    def test_mod_sees_scrubbed_data_and_exception_blocks(self):
        req = self._leaky_request()
        seen = []

        def mod(request):
            seen.append(request.abstract_setup)
            raise RuntimeError("synthetic mod failure")

        result = run(req, mod=mod, approve=lambda _r: True,
                     cloud=lambda _a: self.fail("must not send"), denylist=[],
                     audit=_noop_audit)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(seen, ["Server at <IP> fails."])

    def test_default_audit_delegates_in_stage_order(self):
        events = []
        req = self._clean_request()
        with patch("hands.audit.default_audit", side_effect=lambda stage, *_: events.append(stage)):
            result = run(req, mod=lambda _r: ModVerdict(False, [], None),
                         approve=lambda _r: True, cloud=lambda _a: {"ok": True}, denylist=[])
        self.assertEqual(result.status, "sent")
        self.assertEqual(events, ["scrub1", "mod", "scrub2", "approval", "sent", "response"])


if __name__ == "__main__":
    unittest.main()
