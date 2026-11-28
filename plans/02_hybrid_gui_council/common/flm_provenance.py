"""Phase 3 FLM MIT Source Rebuild & Permanent Adoption Provenance Gate (stdlib only).

Implements council Round 2 conditions (plan.md §2 Gate G1B, §4 Step 3.3, §6 R8):
- Phase 1 synthetic benchmarking may use release artifacts ONLY inside a verified
  zero-egress sandbox (egress_zero_verified, ip_outgoing_bytes == 0, connect() EPERM).
- Permanent production adoption past Phase 3 additionally requires:
  1. A pinned 40-char git commit SHA from MIT-licensed FastFlowLM / flm-dev-kit.
  2. A recorded SHA-256 checksum matching the locally rebuilt `flm` binary on disk.
  3. Verified zero-egress enforcement on the unit.
  4. Passing Gate G3 parity (click_agreement >= 0.98, tool_regressions == 0).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import sys

_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MIN_CLICK_AGREEMENT = 0.98
_MIN_PARITY_SCREENSHOTS = 50
_ALLOWED_MIT_LICENSES = frozenset({"MIT", "MIT LICENSE"})


@dataclass(frozen=True)
class FlmProvenanceRecord:
    """Recorded provenance, sandbox, binary hash, and parity evidence for FLM."""

    source_repo: str = "FastFlowLM/FastFlowLM"
    source_commit_sha: str = ""
    license: str = ""
    flm_version: str = ""
    binary_sha256: str = ""
    xclbin_sha256s: dict[str, str] = field(default_factory=dict)
    model_sha256: str = ""
    egress_zero_verified: bool = False
    ip_outgoing_bytes: int | None = None
    egress_negative_connect_eperm: bool = False
    click_agreement: float | None = None
    tool_regressions: int | None = None
    parity_screenshots: int | None = None
    notes: str = ""


@dataclass(frozen=True)
class ProvenanceVerdict:
    """Result of verifying an FlmProvenanceRecord against Phase 1 & Phase 3 gates."""

    allowed_for_phase1_synthetic: bool
    allowed_for_permanent_adoption: bool
    blocking_reasons: list[str] = field(default_factory=list)
    computed_binary_sha256: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def sha256_file(path: str | os.PathLike) -> str:
    """Return lowercase hex SHA-256 digest of the file at *path*."""
    p = Path(path)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256(digest: str) -> bool:
    return isinstance(digest, str) and bool(_HEX64_RE.fullmatch(digest.strip()))


def _is_valid_commit_sha(commit: str) -> bool:
    return isinstance(commit, str) and bool(_HEX40_RE.fullmatch(commit.strip()))


def _is_mit_license(license_str: str) -> bool:
    return isinstance(license_str, str) and license_str.strip().upper() in _ALLOWED_MIT_LICENSES


def _is_allowed_repo(repo: str) -> bool:
    if not isinstance(repo, str):
        return False
    low = repo.strip().lower()
    return bool(low) and ("fastflowlm" in low or "flm-dev-kit" in low)


def verify_flm_provenance(
    record: FlmProvenanceRecord,
    *,
    binary_path: Path | str | None = None,
) -> ProvenanceVerdict:
    """Validate Phase 1 synthetic eligibility and Phase 3 permanent adoption gate."""
    phase1_blocks: list[str] = []
    perm_blocks: list[str] = []
    computed_sha: str | None = None

    # 1. Zero-egress sandbox proof (required for BOTH Phase 1 synthetic and permanent adoption).
    if record.egress_zero_verified is not True:
        phase1_blocks.append("egress_zero_verified must be True")
    if (
        isinstance(record.ip_outgoing_bytes, bool)
        or not isinstance(record.ip_outgoing_bytes, int)
        or record.ip_outgoing_bytes != 0
    ):
        phase1_blocks.append(f"ip_outgoing_bytes must equal 0 (got {record.ip_outgoing_bytes!r})")
    if record.egress_negative_connect_eperm is not True:
        phase1_blocks.append("egress_negative_connect_eperm must be True (negative connect() EPERM check)")

    # 2. Binary SHA-256 verification (tampered or missing binary blocks BOTH Phase 1 & permanent).
    if binary_path is not None:
        bp = Path(binary_path)
        if not bp.is_file():
            phase1_blocks.append(f"binary_path does not exist or is not a file: {bp}")
        else:
            computed_sha = sha256_file(bp)
            if not _is_valid_sha256(record.binary_sha256):
                phase1_blocks.append("binary_sha256 must be a pinned 64-char hex SHA-256 when verifying binary_path")
            elif computed_sha.lower() != record.binary_sha256.strip().lower():
                phase1_blocks.append(
                    f"binary SHA-256 mismatch: manifest={record.binary_sha256.strip().lower()} "
                    f"!= disk={computed_sha}"
                )
    else:
        if not _is_valid_sha256(record.binary_sha256):
            perm_blocks.append("binary_sha256 must be a valid 64-char hex SHA-256 of the rebuilt local binary")

    # Optional xclbin / model digest format checks if populated.
    if not isinstance(record.xclbin_sha256s, dict):
        perm_blocks.append("xclbin_sha256s must be a mapping of filename to SHA-256")
    else:
        for name, digest in record.xclbin_sha256s.items():
            if not _is_valid_sha256(digest):
                perm_blocks.append(f"invalid xclbin SHA-256 for {name!r}")
    if record.model_sha256 and not _is_valid_sha256(record.model_sha256):
        perm_blocks.append("model_sha256 must be a valid 64-char hex SHA-256 when set")

    # 3. Pinned MIT source repository & 40-char git commit SHA (required for permanent adoption).
    if not _is_allowed_repo(record.source_repo):
        perm_blocks.append(
            f"source_repo must reference FastFlowLM or flm-dev-kit (got {record.source_repo!r})"
        )
    if not _is_valid_commit_sha(record.source_commit_sha):
        perm_blocks.append(
            f"source_commit_sha must be a pinned 40-char hex git commit SHA (got {record.source_commit_sha!r})"
        )
    if not _is_mit_license(record.license):
        perm_blocks.append(
            f"license must declare MIT (got {record.license!r})"
        )

    # 4. Gate G3 parity on the locally rebuilt binary (required for permanent adoption).
    if (
        isinstance(record.click_agreement, bool)
        or not isinstance(record.click_agreement, (int, float))
        or not (0.0 <= float(record.click_agreement) <= 1.0)
    ):
        perm_blocks.append(
            f"click_agreement must be a float in [0.0, 1.0] >= {_MIN_CLICK_AGREEMENT} (got {record.click_agreement!r})"
        )
    elif float(record.click_agreement) < _MIN_CLICK_AGREEMENT:
        perm_blocks.append(
            f"Gate G3 parity failed: click_agreement={float(record.click_agreement):.4f} < {_MIN_CLICK_AGREEMENT}"
        )

    if (
        isinstance(record.tool_regressions, bool)
        or not isinstance(record.tool_regressions, int)
        or record.tool_regressions != 0
    ):
        perm_blocks.append(
            f"Gate G3 parity failed: tool_regressions must be 0 (got {record.tool_regressions!r})"
        )

    if record.parity_screenshots is not None:
        if (
            isinstance(record.parity_screenshots, bool)
            or not isinstance(record.parity_screenshots, int)
            or record.parity_screenshots < _MIN_PARITY_SCREENSHOTS
        ):
            perm_blocks.append(
                f"Gate G3 parity requires >= {_MIN_PARITY_SCREENSHOTS} screenshots "
                f"(got {record.parity_screenshots!r})"
            )

    all_blocks = phase1_blocks + perm_blocks
    allowed_phase1 = len(phase1_blocks) == 0
    allowed_permanent = len(all_blocks) == 0
    return ProvenanceVerdict(
        allowed_for_phase1_synthetic=allowed_phase1,
        allowed_for_permanent_adoption=allowed_permanent,
        blocking_reasons=all_blocks,
        computed_binary_sha256=computed_sha,
    )


def save_provenance(record: FlmProvenanceRecord, path: str | os.PathLike) -> Path:
    """Serialize *record* to a JSON manifest file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(record), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def load_provenance(path: str | os.PathLike) -> FlmProvenanceRecord:
    """Load an FlmProvenanceRecord from a JSON manifest file."""
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid provenance JSON at {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Provenance manifest at {p} must be a JSON object")

    allowed_fields = set(FlmProvenanceRecord.__dataclass_fields__.keys())
    extra = set(raw.keys()) - allowed_fields
    if extra:
        raise ValueError(f"Unexpected provenance manifest fields: {sorted(extra)}")
    try:
        return FlmProvenanceRecord(**raw)
    except TypeError as exc:
        raise ValueError(f"Invalid provenance manifest fields at {p}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify FLM provenance manifest for Phase 1 synthetic and Phase 3 permanent adoption."
    )
    parser.add_argument("--manifest", required=True, help="Path to FLM provenance JSON manifest.")
    parser.add_argument("--binary", default=None, help="Optional path to local `flm` binary to SHA-256 verify.")
    parser.add_argument(
        "--phase1",
        action="store_true",
        help="Exit 0 if allowed_for_phase1_synthetic (instead of requiring permanent adoption).",
    )
    args = parser.parse_args(argv)

    record = load_provenance(args.manifest)
    verdict = verify_flm_provenance(record, binary_path=Path(args.binary) if args.binary else None)
    print(verdict.to_json())
    ok = verdict.allowed_for_phase1_synthetic if args.phase1 else verdict.allowed_for_permanent_adoption
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
