"""Privacy gate pipeline.

Flow::

    draft -> scrub#1 -> mod -> (leaky or scrub hits?) -> rebrief (max N rounds)
                                      |
                                      v
              scrub#2 -> canonical JSON + frozen snapshot -> approval(copy)
                                      |
                                      v
                    audit "sent" (records SHA-256) -> cloud(ApprovedRequest)

Fail-closed rules:

* An exception from mod, rebrief, or approval, or a malformed mod verdict,
  leaves the request unsent (leaky, blocked, or denied).
* The approver gets a private copy built from the canonical JSON. The cloud
  gets an ApprovedRequest built from the same JSON bytes, which cloud.py
  re-verifies by hash. Mutating what the approver holds cannot change the
  payload that is sent.
* Audit writes happen before the cloud call with no exception swallowing. If
  any pre-send audit write raises, the exception propagates and cloud is not
  called.

The mod, approval, and cloud callables are injected so tests can use fakes.
"""

from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Callable
from common.schemas import OutboundRequest, ModVerdict
from hands import audit as audit_module
from .cloud import _approved_after_gate
from .scrub import scrub_request, Span


@dataclass(frozen=True)
class ScrubHit:
    """Location and category of one scrub match. The matched text is never kept."""

    start: int
    end: int
    category: str

    @classmethod
    def from_span(cls, span: Span) -> "ScrubHit":
        return cls(start=span.start, end=span.end, category=span.category)


@dataclass(frozen=True)
class PipelineResult:
    status: str
    final_request: OutboundRequest | None
    rounds: int
    scrub_hits: list[ScrubHit]
    response: dict | None


def _as_dict(req: OutboundRequest | None) -> dict | None:
    return req.to_dict() if req else None


def _valid_verdict(verdict) -> bool:
    return (
        isinstance(verdict, ModVerdict)
        and isinstance(verdict.leaky, bool)
        and isinstance(verdict.suspect_spans, list)
        and all(isinstance(s, str) for s in verdict.suspect_spans)
        and (verdict.rewrite is None or isinstance(verdict.rewrite, OutboundRequest))
    )


def _freeze(req: OutboundRequest) -> tuple[str, OutboundRequest] | None:
    """Return (canonical JSON, validated copy), or None if *req* is not a valid request."""
    try:
        canonical = req.to_json()
        return canonical, OutboundRequest.from_dict(json.loads(canonical))
    except (TypeError, ValueError):  # SchemaError is a ValueError
        return None


def run(
    draft: OutboundRequest,
    *,
    mod: Callable[[OutboundRequest], ModVerdict],
    approve: Callable[[OutboundRequest], bool],
    cloud: Callable[..., dict],
    denylist: list[str],
    audit: Callable | None = None,
    rebrief: Callable[[OutboundRequest, list[str]], OutboundRequest] | None = None,
    max_rounds: int = 2,
) -> PipelineResult:
    """Run the privacy gate pipeline on *draft*.

    Parameters:
        mod: callable that returns a ModVerdict.
        approve: callable that returns True (exactly) to approve. It receives a
            private copy; any other value, or an exception, denies.
        cloud: callable that sends the approved request; receives an
            :class:`ApprovedRequest` built from the exact approved bytes.
        denylist: list of denylist terms.
        audit: audit sink (defaults to hands.audit.default_audit).
        rebrief: callable ``(request, suspect_spans) -> OutboundRequest``.
        max_rounds: maximum rebrief rounds before blocking.
    """
    current = draft
    # Reject malformed boundary input before scrubbing, mod, or audit can see it.
    try:
        if not isinstance(draft, OutboundRequest):
            raise ValueError
        draft.validate()
        if not isinstance(draft.problem_class, str) or not draft.problem_class.strip():
            raise ValueError
    except (TypeError, ValueError):
        return PipelineResult("blocked", None, 0, [], None)
    audit = audit or audit_module.default_audit
    if max_rounds <= 0:
        # Write a blocked audit record before returning so that every pipeline
        # decision has a local trace.  Use None for the request field because
        # no scrubbed snapshot is available yet (the loop was never entered).
        audit(
            "blocked",
            None,
            {"reason": "max_rounds <= 0"},
            False,
        )
        return PipelineResult("blocked", None, 0, [], None)
    rounds = 0
    all_hits: list[ScrubHit] = []

    while rounds < max_rounds:
        rounds += 1

        # Scrub #1
        scrubbed, hits1 = scrub_request(current, denylist=denylist)
        audit(
            "scrub1",
            _as_dict(scrubbed),
            {"hit_categories": [h.category for h in hits1], "redacted": _as_dict(scrubbed)},
            None,
        )
        all_hits.extend(ScrubHit.from_span(h) for h in hits1)

        # Mod: any failure or malformed verdict counts as leaky.
        try:
            verdict = mod(scrubbed)
            if not _valid_verdict(verdict):
                raise TypeError("mod returned an invalid verdict")
        except Exception as exc:
            # A failed local judge cannot authorize outbound data.
            verdict = ModVerdict(leaky=True, suspect_spans=[f"<mod exception: {type(exc).__name__}>"], rewrite=None)
        audit(
            "mod",
            _as_dict(scrubbed),
            {"leaky": verdict.leaky, "suspect_count": len(verdict.suspect_spans)},
            None,
        )

        # Local-only: the brain is on this machine, so raw suspect text may be
        # passed to rebrief. It is never stored in the result or the audit.
        suspect_spans = [h.text for h in hits1] + list(verdict.suspect_spans)

        if verdict.leaky:
            if rounds >= max_rounds:
                audit(
                    "bounced",
                    _as_dict(scrubbed),
                    {"reason": "max_rounds reached", "suspect_count": len(suspect_spans)},
                    False,
                )
                return PipelineResult(
                    status="blocked",
                    final_request=None,
                    rounds=rounds,
                    scrub_hits=all_hits,
                    response=None,
                )
            if rebrief is None:
                audit(
                    "bounced",
                    _as_dict(scrubbed),
                    {"reason": "no rebrief function", "suspect_count": len(suspect_spans)},
                    False,
                )
                return PipelineResult(
                    status="blocked",
                    final_request=None,
                    rounds=rounds,
                    scrub_hits=all_hits,
                    response=None,
                )
            audit(
                "bounced",
                _as_dict(scrubbed),
                {"reason": "mod flagged request; rebriefing",
                 "suspect_count": len(suspect_spans)},
                False,
            )
            try:
                rebriefed = rebrief(current, suspect_spans)
                if not isinstance(rebriefed, OutboundRequest):
                    raise TypeError("rebrief returned a non-request")
            except Exception:
                audit("bounced", _as_dict(scrubbed), {"reason": "rebrief failed"}, False)
                return PipelineResult(
                    status="blocked",
                    final_request=None,
                    rounds=rounds,
                    scrub_hits=all_hits,
                    response=None,
                )
            current = rebriefed
            continue

        final = verdict.rewrite if verdict.rewrite is not None else scrubbed
        break
    else:
        # Exited without break -> max rounds consumed.
        audit(
            "bounced",
            _as_dict(current),
            {"reason": "max_rounds reached"},
            False,
        )
        return PipelineResult(
            status="blocked",
            final_request=None,
            rounds=rounds,
            scrub_hits=all_hits,
            response=None,
        )

    # Scrub #2 on the final (rewritten) request.
    final_scrubbed, hits2 = scrub_request(final, denylist=denylist)
    audit(
        "scrub2",
        _as_dict(final_scrubbed),
        {"hit_categories": [h.category for h in hits2], "redacted": _as_dict(final_scrubbed)},
        None,
    )
    all_hits.extend(ScrubHit.from_span(h) for h in hits2)

    if hits2:
        audit(
            "bounced",
            _as_dict(final_scrubbed),
            {"reason": "scrub#2 hit after rewrite"},
            False,
        )
        return PipelineResult(
            status="blocked",
            final_request=None,
            rounds=rounds,
            scrub_hits=all_hits,
            response=None,
        )

    frozen = _freeze(final_scrubbed)
    if frozen is None:
        audit("bounced", None, {"reason": "invalid request after scrub#2"}, False)
        return PipelineResult(
            status="blocked",
            final_request=None,
            rounds=rounds,
            scrub_hits=all_hits,
            response=None,
        )
    canonical, snapshot = frozen

    # Approval: the approver gets its own copy built from the canonical bytes.
    # Any exception or any value other than True denies.
    try:
        approved = approve(OutboundRequest.from_dict(json.loads(canonical))) is True
    except Exception:
        approved = False
    audit("approval", _as_dict(snapshot), {}, approved)
    if not approved:
        return PipelineResult(
            status="denied",
            final_request=snapshot,
            rounds=rounds,
            scrub_hits=all_hits,
            response=None,
        )

    # Cloud send: bind the exact approved bytes. Any mismatch raises here,
    # before the "sent" audit and before cloud is called.
    approved_request = _approved_after_gate(snapshot, expected_json=canonical)
    audit("sent", _as_dict(snapshot), {"sha256": approved_request.sha256}, True)
    response = cloud(approved_request)
    audit("response", _as_dict(snapshot), {"received": response is not None}, True)

    return PipelineResult(
        status="sent",
        final_request=snapshot,
        rounds=rounds,
        scrub_hits=all_hits,
        response=response,
    )
