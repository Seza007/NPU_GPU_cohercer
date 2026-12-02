#!/usr/bin/env python3
"""WP-08: generate the v2 in-wave co-execution split table.

Plan: ggml-xdna/docs/v2_parallel_cohercer_plan_r2.md sections 3.1, 3.4 and 5.

Input 1 (--stats): a ``GGML_XDNA_STATS_OUT`` JSON document
(``"schema": "ggml-xdna-stats-v1"``). Its ``per_shape`` keys are
``"<dtype>_n<N>_k<K>"`` and the writer fills ``<dtype>`` from
``XdnaT1OpRecord::dtype`` (src/xdna-config.h:37), which is the
``t1_dtype_tag()`` spelling (src/xdna-exec.cpp:442-451, assigned at :1855,
key built at :115):

    q4k | q5k | q6k | bf16 | f16

No other dtype can appear: ``t1_dtype_tag()`` returns ``nullptr`` for every
other ggml type, so those ops never reach ``xdna_stats_record_t1``.

Input 2 (--co-rates): the co-engine rate JSON written by the WP-11 rate tool:

    {"engine": "cpu", "shapes": [{"dtype": "q4_K", "n": 12288, "k": 4096,
                                  "ns_per_row": 812.5}]}

Its ``dtype`` is ``ggml_type_name()`` spelling.

Output (--out): the TSV read by ``xdna::v2::SplitTable::load_tsv`` (plan
section 3.1): ``"<dtype> <N> <K> <npu_ns_per_row> <co_ns_per_row>"``, with
``#`` comments, ``dtype`` in ``ggml_type_name()`` spelling and both rates the
wall nanoseconds of one token row.

The NPU rate is derived exactly as plan section 3.4 states::

    npu_ns_per_row = us * 1000 * 2 * N * K / flops

``per_shape.flops`` sums ``2 * M * N * K`` over the shape's dispatches, so the
quotient is the mean wall time of one row. ``per_shape.us`` is the writer's
integer-truncated ``ns / 1000`` (src/xdna-exec.cpp:191): a shape whose total
wall time is below 1 ms dumps ``us == 0`` and carries no usable rate, so it is
dropped with a warning. Feed the stats pass from a prefill run (M >= 64), not
from decode.

Only shapes present on *both* sides produce a row; everything else is dropped
with a warning. A duplicate key is resolved last-wins, matching the C++
loader's rule.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

# t1_dtype_tag() spelling -> ggml_type_name() spelling.
STATS_TO_GGML_DTYPE: Dict[str, str] = {
    "q4k": "q4_K",
    "q5k": "q5_K",
    "q6k": "q6_K",
    "bf16": "bf16",
    "f16": "f16",
}

# ggml_type_name() strings (ggml.h GGML_TYPE_NAME[]). Kept in sync by hand:
# this is the spelling the split table must use, so an unknown name is a bug in
# the co-rate input rather than a new dtype.
GGML_TYPE_NAMES = frozenset(
    {
        "f32",
        "f16",
        "q4_0",
        "q4_1",
        "q5_0",
        "q5_1",
        "q8_0",
        "q8_1",
        "q2_K",
        "q3_K",
        "q4_K",
        "q5_K",
        "q6_K",
        "q8_K",
        "iq2_xxs",
        "iq2_xs",
        "iq3_xxs",
        "iq1_s",
        "iq4_nl",
        "iq3_s",
        "iq2_s",
        "iq4_xs",
        "i8",
        "i16",
        "i32",
        "i64",
        "f64",
        "iq1_m",
        "bf16",
        "tq1_0",
        "tq2_0",
        "mxfp4",
        "nvfp4",
    }
)

_GGML_TYPE_BY_LOWER = {name.lower(): name for name in GGML_TYPE_NAMES}

# Greedy <dtype> so a key with more than one "_n<digits>_k<digits>" tail
# resolves against the last one.
_STATS_KEY_RE = re.compile(r"^(?P<dtype>.+)_n(?P<n>\d+)_k(?P<k>\d+)$")

ShapeKey = Tuple[str, int, int]


class SplitTableError(ValueError):
    """Malformed input document or TSV; the message names the offending field."""


class StatsSample(NamedTuple):
    flops: int
    us: int


class SplitRow(NamedTuple):
    dtype: str
    n: int
    k: int
    npu_ns_per_row: float
    co_ns_per_row: float


class SplitWarning(NamedTuple):
    code: str
    detail: str

    def __str__(self) -> str:  # pragma: no cover - trivial formatting
        return f"{self.code}: {self.detail}"


# --------------------------------------------------------------------------- #
# dtype spelling
# --------------------------------------------------------------------------- #


def stats_dtype_to_ggml(dtype: str) -> Optional[str]:
    """Map a stats-writer dtype tag to ``ggml_type_name()`` spelling.

    Accepts the t1 tag (``q4k``), an already-ggml name (``q4_K``) and the
    case-insensitive form of either. Returns ``None`` for anything else.
    """
    if not isinstance(dtype, str) or not dtype:
        return None
    name = dtype.strip()
    if name in GGML_TYPE_NAMES:
        return name
    lowered = name.lower()
    if lowered in _GGML_TYPE_BY_LOWER:
        return _GGML_TYPE_BY_LOWER[lowered]
    return STATS_TO_GGML_DTYPE.get(lowered)


def parse_stats_key(key: str) -> ShapeKey:
    """Split ``"<dtype>_n<N>_k<K>"`` into ``(ggml dtype, N, K)``.

    Raises SplitTableError when the key shape or the dtype spelling is unknown,
    because either means the stats writer changed.
    """
    if not isinstance(key, str):
        raise SplitTableError(f"stats: non-string per_shape key {key!r}")
    match = _STATS_KEY_RE.match(key)
    if match is None:
        raise SplitTableError(
            f"stats: per_shape key {key!r} is not '<dtype>_n<N>_k<K>'"
        )
    dtype = stats_dtype_to_ggml(match.group("dtype"))
    if dtype is None:
        raise SplitTableError(
            f"stats: per_shape key {key!r} has unknown dtype {match.group('dtype')!r}; "
            f"known stats tags are {sorted(STATS_TO_GGML_DTYPE)}"
        )
    n = int(match.group("n"))
    k = int(match.group("k"))
    if n <= 0 or k <= 0:
        raise SplitTableError(f"stats: per_shape key {key!r} has non-positive N or K")
    return dtype, n, k


# --------------------------------------------------------------------------- #
# input documents
# --------------------------------------------------------------------------- #


def _require_count(value: object, what: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SplitTableError(f"{what}: expected an integer, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise SplitTableError(f"{what}: expected an integer, got {value!r}")
    number = int(value)
    if number < 0 or (positive and number == 0):
        raise SplitTableError(f"{what}: expected a {'positive' if positive else 'non-negative'} integer, got {number}")
    return number


def _require_number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SplitTableError(f"{what}: expected a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise SplitTableError(f"{what}: expected a finite number, got {value!r}")
    return number


def parse_stats(doc: object) -> Dict[ShapeKey, StatsSample]:
    """Normalise a stats document to ``{(dtype, n, k): StatsSample}``."""
    if not isinstance(doc, dict):
        raise SplitTableError("stats: top-level JSON must be an object")
    per_shape = doc.get("per_shape")
    if not isinstance(per_shape, dict):
        raise SplitTableError("stats: missing or non-object 'per_shape'")
    stats: Dict[ShapeKey, StatsSample] = {}
    for key, entry in per_shape.items():
        shape = parse_stats_key(key)
        if not isinstance(entry, dict):
            raise SplitTableError(f"stats: per_shape[{key!r}] must be an object")
        flops = _require_count(entry.get("flops"), f"stats: per_shape[{key!r}].flops")
        us = _require_count(entry.get("us"), f"stats: per_shape[{key!r}].us")
        if shape in stats:
            raise SplitTableError(
                f"stats: per_shape maps two keys onto {shape[0]} n={shape[1]} k={shape[2]}"
            )
        stats[shape] = StatsSample(flops=flops, us=us)
    return stats


def parse_co_rates(doc: object) -> Tuple[Dict[ShapeKey, float], List[SplitWarning]]:
    """Normalise a co-engine rate document to ``{(dtype, n, k): ns_per_row}``.

    Structurally broken entries raise; unusable-but-well-formed entries (unknown
    dtype, non-positive rate) are dropped with a warning.
    """
    shapes = doc.get("shapes") if isinstance(doc, dict) else None
    if not isinstance(shapes, list):
        raise SplitTableError("co-rates: missing or non-array 'shapes'")
    rates: Dict[ShapeKey, float] = {}
    warnings: List[SplitWarning] = []
    for index, item in enumerate(shapes):
        where = f"co-rates: shapes[{index}]"
        if not isinstance(item, dict):
            raise SplitTableError(f"{where} must be an object")
        raw_dtype = item.get("dtype")
        if not isinstance(raw_dtype, str) or not raw_dtype.strip():
            raise SplitTableError(f"{where}.dtype must be a non-empty string")
        n = _require_count(item.get("n"), f"{where}.n", positive=True)
        k = _require_count(item.get("k"), f"{where}.k", positive=True)
        rate = _require_number(item.get("ns_per_row"), f"{where}.ns_per_row")
        dtype = stats_dtype_to_ggml(raw_dtype)
        if dtype is None:
            warnings.append(
                SplitWarning("co_dtype_unknown", f"{raw_dtype!r} n={n} k={k}")
            )
            continue
        if not rate > 0.0:
            warnings.append(
                SplitWarning(
                    "co_rate_invalid", f"{dtype} n={n} k={k} ns_per_row={rate!r}"
                )
            )
            continue
        key = (dtype, n, k)
        if key in rates:
            warnings.append(
                SplitWarning(
                    "co_rate_duplicate",
                    f"{dtype} n={n} k={k}: {_fmt_rate(rates[key])} -> {_fmt_rate(rate)} (last wins)",
                )
            )
        rates[key] = rate
    return rates, warnings


def co_engine(doc: object) -> Optional[str]:
    """The ``engine`` label of a co-rate document, when it is a usable string."""
    engine = doc.get("engine") if isinstance(doc, dict) else None
    if isinstance(engine, str) and engine.strip():
        return engine.strip().replace("\n", " ")
    return None


def load_json(path: str) -> object:
    """Read and parse a JSON document; ``-`` means stdin."""
    if path == "-":
        text = sys.stdin.read()
    else:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SplitTableError(f"{path}: invalid JSON: {exc}") from exc


# --------------------------------------------------------------------------- #
# rates and table
# --------------------------------------------------------------------------- #


def npu_ns_per_row(us: int, flops: int, n: int, k: int) -> float:
    """Plan section 3.4: ``us * 1000 * 2 * N * K / flops`` nanoseconds per row."""
    if flops <= 0:
        raise SplitTableError(f"npu_ns_per_row: flops must be positive, got {flops}")
    if n <= 0 or k <= 0:
        raise SplitTableError(f"npu_ns_per_row: N and K must be positive, got n={n} k={k}")
    return float(us) * 1000.0 * 2.0 * float(n) * float(k) / float(flops)


def build_split_rows(
    stats: Dict[ShapeKey, StatsSample],
    co_rates: Dict[ShapeKey, float],
) -> Tuple[List[SplitRow], List[SplitWarning]]:
    """Join the two sides into table rows, in ``(dtype, N, K)`` order."""
    rows: List[SplitRow] = []
    warnings: List[SplitWarning] = []
    for shape in sorted(stats):
        dtype, n, k = shape
        sample = stats[shape]
        if sample.flops <= 0:
            warnings.append(
                SplitWarning(
                    "zero_flops",
                    f"{dtype} n={n} k={k}: per_shape flops is {sample.flops}",
                )
            )
            continue
        if sample.us <= 0:
            warnings.append(
                SplitWarning(
                    "zero_us",
                    f"{dtype} n={n} k={k}: per_shape us is {sample.us}; "
                    "run the stats pass with a prefill-sized batch",
                )
            )
            continue
        co_ns = co_rates.get(shape)
        if co_ns is None:
            warnings.append(
                SplitWarning("missing_co_rate", f"{dtype} n={n} k={k}")
            )
            continue
        rows.append(
            SplitRow(
                dtype=dtype,
                n=n,
                k=k,
                npu_ns_per_row=npu_ns_per_row(sample.us, sample.flops, n, k),
                co_ns_per_row=co_ns,
            )
        )
    for shape in sorted(co_rates):
        if shape not in stats:
            warnings.append(
                SplitWarning(
                    "missing_stats", f"{shape[0]} n={shape[1]} k={shape[2]}"
                )
            )
    return rows, warnings


def _fmt_rate(value: float) -> str:
    """Plain decimal, no exponent, no trailing zeros, and > 0 for a valid rate.

    Real rates are hundreds of ns per row. The extra precision is only there so
    a tiny rate can never round to "0", which ``load_tsv`` would reject.
    """
    for places in (6, 9, 12):
        text = f"{value:.{places}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        if text not in ("", "0", "-0"):
            return text
    return text or "0"


def render_tsv(rows: Sequence[SplitRow], engine: Optional[str] = None) -> str:
    """Serialise rows to the TSV ``SplitTable::load_tsv`` reads."""
    lines = [
        "# ggml-xdna v2 co-execution split table (WP-08, plan r2 section 3.1)",
        "# columns: <dtype> <N> <K> <npu_ns_per_row> <co_ns_per_row>",
        "# dtype: ggml_type_name(); rates: wall ns per token row; last duplicate wins",
    ]
    if engine:
        lines.append("# engine: " + engine.replace("\n", " "))
    lines.append("")
    for row in rows:
        lines.append(
            f"{row.dtype} {row.n} {row.k} "
            f"{_fmt_rate(row.npu_ns_per_row)} {_fmt_rate(row.co_ns_per_row)}"
        )
    return "\n".join(lines) + "\n"


def parse_tsv(text: str) -> List[SplitRow]:
    """Parse a split table back; mirrors the C++ loader's validation."""
    rows: Dict[ShapeKey, SplitRow] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise SplitTableError(
                f"tsv: line {lineno}: expected 5 fields, got {len(fields)}: {line!r}"
            )
        dtype = fields[0]
        if dtype not in GGML_TYPE_NAMES:
            raise SplitTableError(
                f"tsv: line {lineno}: unknown dtype {dtype!r} "
                "(the table uses ggml_type_name() spelling)"
            )
        try:
            n = int(fields[1])
            k = int(fields[2])
            npu_ns = float(fields[3])
            co_ns = float(fields[4])
        except ValueError as exc:
            raise SplitTableError(f"tsv: line {lineno}: non-numeric field: {line!r}") from exc
        if n <= 0 or k <= 0:
            raise SplitTableError(f"tsv: line {lineno}: N and K must be positive")
        if not (math.isfinite(npu_ns) and npu_ns > 0.0):
            raise SplitTableError(f"tsv: line {lineno}: npu_ns_per_row must be > 0")
        if not (math.isfinite(co_ns) and co_ns > 0.0):
            raise SplitTableError(f"tsv: line {lineno}: co_ns_per_row must be > 0")
        rows[(dtype, n, k)] = SplitRow(dtype, n, k, npu_ns, co_ns)
    return list(rows.values())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v2_split_table.py",
        description="Build the ggml-xdna v2 co-execution split table (WP-08).",
    )
    parser.add_argument(
        "--stats",
        required=True,
        help="GGML_XDNA_STATS_OUT JSON ('-' reads stdin)",
    )
    parser.add_argument(
        "--co-rates",
        dest="co_rates",
        required=True,
        help="co-engine rate JSON from the WP-11 / WP-05 rate tools ('-' reads stdin)",
    )
    parser.add_argument(
        "-o",
        "--out",
        default="-",
        help="TSV destination ('-' writes stdout, the default)",
    )
    parser.add_argument(
        "--engine",
        default=None,
        help="comment line label; defaults to the co-rates file's 'engine' field",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="do not print drop warnings to stderr",
    )
    return parser


def _emit(text: str, out_path: str) -> None:
    if out_path == "-":
        sys.stdout.write(text)
        return
    tmp = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, out_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        stats_doc = load_json(args.stats)
        co_doc = load_json(args.co_rates)
        stats = parse_stats(stats_doc)
        co_rates, warnings = parse_co_rates(co_doc)
        rows, build_warnings = build_split_rows(stats, co_rates)
    except (SplitTableError, OSError) as exc:
        print(f"v2_split_table: error: {exc}", file=sys.stderr)
        return 1
    warnings.extend(build_warnings)
    if not args.quiet:
        for warning in warnings:
            print(
                f"v2_split_table: warning[{warning.code}]: {warning.detail}",
                file=sys.stderr,
            )
    if not rows:
        print(
            "v2_split_table: error: no shape has both an NPU rate and a co-engine rate",
            file=sys.stderr,
        )
        return 1
    engine = args.engine if args.engine is not None else co_engine(co_doc)
    text = render_tsv(rows, engine=engine)
    try:
        _emit(text, args.out)
    except OSError as exc:
        print(f"v2_split_table: error: cannot write {args.out}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
