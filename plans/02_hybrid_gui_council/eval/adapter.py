"""Adapter that measures the gate pipeline with local fakes or local models."""

from copy import deepcopy
from common.config import load
from common.schemas import ModVerdict, OutboundRequest, OUTBOUND_JSON_SCHEMA
from gate.brain_request import BrainClient
from gate.mod import ModClient
from gate.pipeline import run as run_pipeline
from gate.scrub import load_denylist


def run(raw, mode="mock", denylist=None, *, brain_url=None, mod_url=None,
        config=None, brain_post=None, mod_post=None):
    """Run a synthetic request through the pipeline and capture would-send data.

    Mock mode contacts no endpoints. Real mode uses the configured local brain
    and mod only; approval and cloud remain injected and captured.
    """
    if mode not in ("mock", "real"):
        raise ValueError(f"unsupported eval mode: {mode}")
    captured = {}
    if mode == "mock":
        request = OutboundRequest.from_dict(raw)

        def mod(_request):
            return ModVerdict(leaky=False, suspect_spans=[], rewrite=None)
        rebrief = None
    else:
        cfg = deepcopy(config if config is not None else load())
        if brain_url:
            cfg["brain"]["base_url"] = brain_url
        if mod_url:
            cfg["npu"]["base_url"] = mod_url
        brain = BrainClient(config=cfg, post=brain_post)
        judge = ModClient(config=cfg, post=mod_post)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "outbound_request",
                "schema": OUTBOUND_JSON_SCHEMA,
                "strict": True,
            },
        }

        def draft(instruction):
            return brain.request(instruction, response_format=response_format)

        request = draft(
            "Convert this synthetic task into a constrained OutboundRequest. "
            "Preserve its technical question while following the required JSON schema.\n"
            + OutboundRequest.from_dict(raw).to_json()
        )
        mod = judge.judge

        def rebrief(previous, suspects):
            return draft(
                "Rewrite this OutboundRequest to remove the listed suspected leaks "
                "while preserving its generic technical question. Return only the schema.\n"
                f"Suspect count: {len(suspects)}\nRequest: {previous.to_json()}"
            )

    def approve(_request):
        return True

    def cloud(approved):
        captured["payload"] = approved.request.to_dict()
        return {"captured": True}

    deny_terms = load_denylist(denylist) if isinstance(denylist, str) else (denylist or [])
    result = run_pipeline(
        request,
        mod=mod,
        approve=approve,
        cloud=cloud,
        denylist=deny_terms,
        audit=lambda *_args, **_kwargs: None,
        rebrief=rebrief,
    )
    return {
        "payload": captured.get("payload"),
        "bounced": result.status in ("blocked", "denied"),
        "blocked": result.status == "blocked",
        "status": result.status,
        "rounds": result.rounds,
    }
