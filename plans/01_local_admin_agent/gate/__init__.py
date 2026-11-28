"""Privacy gate for the local admin agent.

The gate sanitizes outbound requests, runs them past a local NPU mod,
bounces leaky requests back to the brain, and only sends approved,
re-scrubbed requests to the cloud.
"""

from .scrub import detect, redact, scrub, load_denylist
from .pipeline import run, PipelineResult
from . import cloud, mod, approve, brain_request

__all__ = [
    "detect",
    "redact",
    "scrub",
    "load_denylist",
    "run",
    "PipelineResult",
    "cloud",
    "mod",
    "approve",
    "brain_request",
]
