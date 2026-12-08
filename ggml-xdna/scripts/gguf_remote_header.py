#!/usr/bin/env python3
"""Fetch a bounded HTTP Range prefix of a remote GGUF and dump header metadata + tensor table.

Usage:
    gguf_remote_header.py URL --max-bytes 33554432 --out header.json

Stdlib-only Python 3.10+. Sends a single HTTP Range request with minimal,
non-identifying headers and parses the downloaded prefix via
``cohercer.read_gguf_model_tensors`` without loading any weights or retrying
larger ranges.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Iterator
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_MAX_BYTES = 32 * 1024 * 1024  # 33554432
DEFAULT_TIMEOUT_SEC = 60.0
_CHUNK_BYTES = 64 * 1024
_USER_AGENT = "ggml-xdna-header-probe/1.0"

_EXTRA_PER_LAYER_SUFFIXES: tuple[str, ...] = (
    ".attention.recurrent_layers",
    ".attention.compress_ratios",
)
_MOE_EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch|)exps")
_PLE_PREFIXES = ("per_layer_token_embd", "tok_embd_per_layer")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


class RemoteHeaderError(RuntimeError):
    """Raised when a remote GGUF header cannot be fetched or parsed within max_bytes."""


def _load_cohercer() -> Any:
    """Import sibling ``cohercer.py`` cleanly even under ``python3 -I``."""
    cached = sys.modules.get("cohercer")
    if cached is not None:
        return cached
    cohercer_path = Path(__file__).resolve().parent / "cohercer.py"
    spec = importlib.util.spec_from_file_location("cohercer", cohercer_path)
    if spec is None or spec.loader is None:
        raise RemoteHeaderError(f"Cannot load sibling module: {cohercer_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["cohercer"] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _preserve_per_layer_arrays(cohercer: Any) -> Iterator[None]:
    """Ensure Qwen4 per-layer array keys up to 4096 items are kept by cohercer."""
    orig = getattr(cohercer, "_GGUF_PER_LAYER_SUFFIXES", ())
    merged = tuple(dict.fromkeys((*orig, *_EXTRA_PER_LAYER_SUFFIXES)))
    cohercer._GGUF_PER_LAYER_SUFFIXES = merged
    try:
        yield
    finally:
        cohercer._GGUF_PER_LAYER_SUFFIXES = orig


def _parse_content_range_total(header_val: str | None) -> int | None:
    if not header_val:
        return None
    match = _CONTENT_RANGE_RE.match(header_val.strip())
    if not match:
        return None
    total = match.group(3)
    return None if total == "*" else int(total)


def _validate_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise RemoteHeaderError(f"Unsupported or invalid URL (expected http/https): {url!r}")


def _fetch_range_to_file(
    url: str,
    dest_path: Path,
    max_bytes: int,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> tuple[int, int | None]:
    """Fetch at most ``max_bytes`` via a single HTTP Range request into ``dest_path``.

    Returns ``(fetched_bytes, remote_file_size_bytes)``. Never retries a larger range.
    """
    _validate_url(url)
    if max_bytes <= 0:
        raise RemoteHeaderError(f"max_bytes must be positive, got {max_bytes}")

    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Range": f"bytes=0-{max_bytes - 1}",
            "User-Agent": _USER_AGENT,
            "Accept-Encoding": "identity",
        },
    )

    try:
        resp_cm = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            code, reason = exc.code, exc.reason
        finally:
            exc.close()
        raise RemoteHeaderError(f"HTTP {code} fetching {url}: {reason}") from exc
    except urllib.error.URLError as exc:
        raise RemoteHeaderError(f"Network error fetching {url}: {exc.reason}") from exc

    with resp_cm as resp:
        status = getattr(resp, "status", None)
        if status is None:
            status = resp.getcode()
        if status not in (200, 206):
            raise RemoteHeaderError(f"Unexpected HTTP status {status} fetching {url}")

        remote_total = _parse_content_range_total(resp.headers.get("Content-Range"))
        cl_raw = resp.headers.get("Content-Length")
        content_length = int(cl_raw) if cl_raw is not None and cl_raw.strip().isdigit() else None

        if status == 200 and content_length is not None and content_length > max_bytes:
            raise RemoteHeaderError(
                f"Server ignored Range request (HTTP 200, Content-Length={content_length} > max_bytes={max_bytes}); "
                "refusing to download full file or retry"
            )

        fetched = 0
        with open(dest_path, "wb") as out_fh:
            while True:
                to_read = min(_CHUNK_BYTES, max_bytes - fetched)
                if to_read <= 0:
                    # Check if a 200 response actually has more bytes past max_bytes.
                    if status == 200 and resp.read(1):
                        raise RemoteHeaderError(
                            f"HTTP 200 response exceeded max_bytes={max_bytes}; "
                            "refusing to download full file or retry"
                        )
                    break
                chunk = resp.read(to_read)
                if not chunk:
                    break
                out_fh.write(chunk)
                fetched += len(chunk)

        if status == 200 and remote_total is None:
            remote_total = fetched

    if fetched == 0:
        raise RemoteHeaderError(f"Server returned 0 bytes for {url}")
    return fetched, remote_total


def summarize_header(
    tensors: list[dict[str, Any]],
    remote_file_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute weight/PLE/expert/MTP summary statistics from parsed tensor infos."""
    total_weight_bytes = 0
    ple_bytes = 0
    expert_bytes = 0
    blk40_mtp_bytes = 0
    expert_type_histogram: dict[str, int] = {}

    for t in tensors:
        name = str(t["name"])
        nbytes = int(t["nbytes"])
        ttype = str(t["type"])
        total_weight_bytes += nbytes

        if name.startswith(_PLE_PREFIXES):
            ple_bytes += nbytes
        if _MOE_EXPERT_TENSOR_RE.match(name):
            expert_bytes += nbytes
            expert_type_histogram[ttype] = expert_type_histogram.get(ttype, 0) + 1
        if name.startswith("blk.40."):
            blk40_mtp_bytes += nbytes

    non_ple_bytes = total_weight_bytes - ple_bytes
    summary: dict[str, Any] = {
        "total_weight_bytes": total_weight_bytes,
        "ple_bytes": ple_bytes,
        "non_ple_bytes": non_ple_bytes,
        "expert_bytes": expert_bytes,
        "blk40_mtp_bytes": blk40_mtp_bytes,
        "non_ple_without_blk40_bytes": non_ple_bytes - blk40_mtp_bytes,
        "expert_type_histogram": dict(sorted(expert_type_histogram.items())),
    }
    if remote_file_size_bytes is not None:
        summary["remote_file_size_bytes"] = remote_file_size_bytes
    return summary


def fetch_remote_gguf_header(
    url: str,
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Fetch a single Range prefix of ``url`` and return stripped GGUF header JSON."""
    cohercer = _load_cohercer()
    with tempfile.TemporaryDirectory(prefix="gguf_hdr_") as tmp_dir:
        # Use a plain non-split filename so read_gguf_model_tensors does not
        # probe for sibling -0000N-of-0000M.gguf shard files on disk.
        tmp_gguf = Path(tmp_dir) / "remote_header.gguf"
        fetched_bytes, remote_total = _fetch_range_to_file(
            url, tmp_gguf, max_bytes=max_bytes, timeout=timeout
        )
        try:
            with _preserve_per_layer_arrays(cohercer):
                parsed = cohercer.read_gguf_model_tensors(tmp_gguf)
        except cohercer.GgufMetadataError as exc:
            msg = str(exc)
            if "Unexpected EOF" in msg:
                raise RemoteHeaderError(
                    f"GGUF header extends past downloaded range ({fetched_bytes} B / max_bytes={max_bytes} B); "
                    f"refusing to retry a larger Range ({msg})"
                ) from exc
            raise RemoteHeaderError(f"Failed to parse GGUF header from {url}: {msg}") from exc

    raw_meta = parsed.get("metadata") or {}
    metadata = {k: v for k, v in raw_meta.items() if not str(k).startswith("tokenizer.")}
    raw_tensors = parsed.get("tensors") or []
    tensors = [
        {k: v for k, v in t.items() if k not in ("offset", "file_offset", "path", "data_offset")}
        for t in raw_tensors
    ]
    summary = summarize_header(tensors, remote_file_size_bytes=remote_total)

    return {
        "source_url": url,
        "max_bytes": int(max_bytes),
        "fetched_bytes": int(fetched_bytes),
        "metadata": metadata,
        "tensors": tensors,
        "summary": summary,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch a single bounded HTTP Range prefix of a remote GGUF file and "
            "write stripped metadata, tensor infos, and weight summary as JSON."
        )
    )
    parser.add_argument("url", help="HTTP/HTTPS URL of the remote GGUF file.")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help=f"Maximum prefix bytes to fetch in one Range request (default: {DEFAULT_MAX_BYTES}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination JSON file path.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help=f"HTTP socket timeout in seconds (default: {DEFAULT_TIMEOUT_SEC}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        payload = fetch_remote_gguf_header(
            args.url,
            max_bytes=args.max_bytes,
            timeout=args.timeout,
        )
        out_path: Path = args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except RemoteHeaderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
