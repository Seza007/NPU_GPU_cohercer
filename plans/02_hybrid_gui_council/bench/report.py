"""Fill the plan's benchmark-log table and evaluate decision gates 1-4.

Reads ``bench/results/*.json`` by default (files written by ``run_llama_bench.sh`` /
``run_flm.sh``), prints the benchmark-log markdown table with the same rows and
columns as the plan, then evaluates the four decision gates.

Gate semantics: a gate is PASS when the condition worded in the plan holds and
its stated decision therefore applies, FAIL when the numbers do not satisfy it,
and PENDING when the data it needs has not been measured yet. The resulting
decisions (hybrid track go/drop, keep the 25 W cap, brain quant ok/drop) are
printed after the gates.

    python3 -m bench.report
    python3 -m bench.report --results-dir bench/results --markdown-out bench/results/benchmark-log.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

from bench.parse import is_bench_result

HEADER = (
    "Test",
    "Model",
    "Engine",
    "Prefill (tok/s)",
    "Decode (tok/s)",
    "Peak temp (°C)",
    "Power cap (W)",
)

BRAIN_MODEL = "Qwen3.6-35B-A3B IQ3"

# Thresholds, all documented in the plan's gate wording.
EQUAL_TOLERANCE = 0.10  # "roughly equal" / "within ~10%" -> +/-10%
RATIO_EPSILON = 1e-9  # absorbs float noise so the inclusive +/-10% edges hold
GATE1_RATIO = 2.0  # "at least 2-3x"
GATE1_STRONG_RATIO = 3.0
COOLER_MARGIN_C = 5.0  # "clearly cooler"
GATE4_MIN_DECODE = 10.0  # "under ~10 tok/s"

GATE_WORDINGS = (
    "NPU prefill at least 2–3× Vulkan prefill, or clearly cooler at equal speed "
    "→ the hybrid research track is worth scoping.",
    "NPU prefill roughly equal to Vulkan → drop the hybrid track; slot caching "
    "covers prefill.",
    "Capped decode within ~10% of uncapped → keep the 25 W cap permanently.",
    "Brain decode under ~10 tok/s → drop to a smaller quant or a smaller MoE "
    "before building agent loops.",
)

GATE_LEGEND = (
    "PASS = the gate's condition holds and its decision applies. "
    "FAIL = the condition does not hold. PENDING = missing data."
)


@dataclass(frozen=True)
class RowSpec:
    row_id: str
    test: str
    model: str
    engine: str
    seed_prefill: str = ""
    seed_decode: str = ""
    seed_temp: str = ""
    seed_power: str = ""
    seed_prefill_value: float | None = None
    seed_decode_value: float | None = None
    seed_temp_value: float | None = None
    seed_power_value: float | None = None


ROWS = (
    RowSpec(
        "baseline-npu",
        "Baseline decode",
        "Qwen3.5-4B",
        "NPU (FLM)",
        seed_decode="~19",
        seed_decode_value=19.0,
        seed_temp="~80",
        seed_temp_value=80.0,
        seed_power="uncapped",
    ),
    RowSpec(
        "baseline-vulkan",
        "Baseline decode",
        "Qwen3.5-4B",
        "Vulkan + CPU",
        seed_decode="~18–19",
        seed_decode_value=18.5,
        seed_temp="~80",
        seed_temp_value=80.0,
        seed_power="uncapped",
    ),
    RowSpec("prefill-npu", "Prefill, 8K prompt", "Qwen3.5-4B", "NPU (FLM)"),
    RowSpec("prefill-vulkan", "Prefill, 8K prompt", "Qwen3.5-4B", "Vulkan, -ngl 99"),
    RowSpec(
        "capped-vulkan",
        "Capped run",
        "Qwen3.5-4B",
        "Vulkan, -ngl 99",
        seed_power="25",
        seed_power_value=25.0,
    ),
    RowSpec(
        "brain",
        "Brain",
        BRAIN_MODEL,
        "Vulkan",
        seed_power="25",
        seed_power_value=25.0,
    ),
    RowSpec("mod", "Mod", "LFM2.5-1.2B", "NPU (FLM)"),
)

_ROWS_BY_ID = {spec.row_id: spec for spec in ROWS}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _num(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
    else:
        try:
            out = float(str(value).strip())
        except (TypeError, ValueError):
            return None
    return out if math.isfinite(out) else None


def _rate_text(value: float) -> str:
    return f"{value:.1f}"


def _temp_text(value: float) -> str:
    return f"{value:.1f}"


def _power_text(value) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        number = float(value)
        return str(int(number)) if number.is_integer() else f"{number:g}"
    text = str(value).strip()
    if not text:
        return ""
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else f"{number:g}"


def _power_is_25(value) -> bool:
    number = _num(value)
    return number is not None and abs(number - 25.0) < 1e-9


def _equal(ratio: float) -> bool:
    return abs(ratio - 1.0) <= EQUAL_TOLERANCE + RATIO_EPSILON


@dataclass
class Cell:
    text: str = ""
    value: float | None = None
    approx: bool = False


@dataclass
class RowValues:
    prefill: Cell = field(default_factory=Cell)
    decode: Cell = field(default_factory=Cell)
    temp: Cell = field(default_factory=Cell)
    power: Cell = field(default_factory=Cell)
    sources: list[str] = field(default_factory=list)


def resolve_row(result: dict) -> str:
    """Row id for a result file: explicit ``row`` first, then a safe guess."""
    explicit = result.get("row")
    if isinstance(explicit, str) and explicit in _ROWS_BY_ID:
        return explicit
    model = str(result.get("model") or "").lower()
    engine = str(result.get("engine") or "").lower()
    has_prefill = _num(result.get("prefill_tok_s")) is not None

    if any(token in model for token in ("35b", "a3b", "qwen3.6-35")):
        return "brain"
    if any(token in model for token in ("lfm", "1.2b")):
        return "mod"

    npu = "npu" in engine or "flm" in engine or "fastflow" in engine
    if npu:
        return "prefill-npu" if has_prefill else "baseline-npu"
    if _power_is_25(result.get("power_cap")):
        return "capped-vulkan"
    if has_prefill:
        return "prefill-vulkan"
    return "baseline-vulkan"


def _apply_result(row: RowValues, result: dict, source: str) -> None:
    prefill = _num(result.get("prefill_tok_s"))
    if prefill is not None:
        row.prefill = Cell(_rate_text(prefill), prefill)
    decode = _num(result.get("decode_tok_s"))
    if decode is not None:
        row.decode = Cell(_rate_text(decode), decode)
    temp = _num(result.get("peak_temp_c"))
    if temp is not None:
        row.temp = Cell(_temp_text(temp), temp)
    cap = result.get("power_cap")
    if cap is not None and str(cap).strip() != "":
        row.power = Cell(_power_text(cap), _num(cap))
    if source:
        row.sources.append(source)


def build_table(results: list[dict]) -> dict[str, RowValues]:
    """Seed the plan's measured rows, then apply results (newest wins)."""
    table: dict[str, RowValues] = {}
    for spec in ROWS:
        row = RowValues()
        if spec.seed_prefill:
            row.prefill = Cell(spec.seed_prefill, spec.seed_prefill_value, approx=True)
        if spec.seed_decode:
            row.decode = Cell(spec.seed_decode, spec.seed_decode_value, approx=True)
        if spec.seed_temp:
            row.temp = Cell(spec.seed_temp, spec.seed_temp_value, approx=True)
        if spec.seed_power:
            row.power = Cell(spec.seed_power, spec.seed_power_value, approx=True)
        table[spec.row_id] = row

    ordered = sorted(results, key=lambda res: str(res.get("created_at") or ""))
    for result in ordered:
        if not is_bench_result(result):
            continue
        row_id = resolve_row(result)
        source = str(result.get("_source") or result.get("test") or "")
        _apply_result(table[row_id], result, source)
    return table


# --------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------


@dataclass
class GateResult:
    number: int
    status: str  # PASS | FAIL | PENDING
    numbers: str
    wording: str


@dataclass
class Decisions:
    hybrid: str  # go | drop | pending
    hybrid_reason: str
    power_cap: str  # keep | revisit | pending
    power_cap_reason: str
    brain_quant: str  # ok | drop | pending
    brain_quant_reason: str


def evaluate_gates(table: dict[str, RowValues]) -> list[GateResult]:
    npu = table["prefill-npu"]
    vulkan = table["prefill-vulkan"]
    capped = table["capped-vulkan"]
    baseline = table["baseline-vulkan"]
    brain = table["brain"]

    gates: list[GateResult] = []

    # Gate 1: NPU prefill >= 2-3x Vulkan, or clearly cooler at equal speed.
    npu_rate, vulkan_rate = npu.prefill.value, vulkan.prefill.value
    if npu_rate is None or vulkan_rate is None or vulkan_rate == 0:
        missing = []
        if npu_rate is None:
            missing.append("NPU (--row prefill-npu)")
        if vulkan_rate is None or vulkan_rate == 0:
            missing.append("Vulkan (--row prefill-vulkan)")
        detail = "missing 8K prefill for " + " and ".join(missing)
        status = "PENDING"
    else:
        ratio = npu_rate / vulkan_rate
        detail = (
            f"NPU prefill {npu_rate:.1f} tok/s vs Vulkan prefill "
            f"{vulkan_rate:.1f} tok/s = {ratio:.2f}×"
        )
        npu_temp, vulkan_temp = npu.temp.value, vulkan.temp.value
        if npu_temp is not None and vulkan_temp is not None:
            detail += f"; peak {npu_temp:.1f} °C vs {vulkan_temp:.1f} °C"
        if ratio >= GATE1_RATIO:
            detail += f" (≥{GATE1_RATIO:g}×)"
            if ratio >= GATE1_STRONG_RATIO:
                detail += f" and ≥{GATE1_STRONG_RATIO:g}×"
            status = "PASS"
        elif (
            _equal(ratio)
            and npu_temp is not None
            and vulkan_temp is not None
            and (vulkan_temp - npu_temp) >= COOLER_MARGIN_C
        ):
            detail += (
                f" (equal speed, {vulkan_temp - npu_temp:.1f} °C cooler: "
                f"≥{COOLER_MARGIN_C:g} °C counts as clear)"
            )
            status = "PASS"
        else:
            status = "FAIL"
            if _equal(ratio):
                detail += (
                    f" (equal speed but not clearly cooler; needs "
                    f"≥{COOLER_MARGIN_C:g} °C less)"
                )
    gates.append(GateResult(1, status, detail, GATE_WORDINGS[0]))

    # Gate 2: NPU prefill roughly equal to Vulkan -> drop the hybrid track.
    if npu_rate is None or vulkan_rate is None or vulkan_rate == 0:
        missing = []
        if npu_rate is None:
            missing.append("NPU (--row prefill-npu)")
        if vulkan_rate is None or vulkan_rate == 0:
            missing.append("Vulkan (--row prefill-vulkan)")
        detail = "missing 8K prefill for " + " and ".join(missing)
        status = "PENDING"
    else:
        ratio = npu_rate / vulkan_rate
        detail = (
            f"NPU prefill {npu_rate:.1f} tok/s vs Vulkan prefill "
            f"{vulkan_rate:.1f} tok/s = {ratio:.2f}× "
            f"(roughly equal = within ±{EQUAL_TOLERANCE * 100:.0f}%)"
        )
        status = "PASS" if _equal(ratio) else "FAIL"
    gates.append(GateResult(2, status, detail, GATE_WORDINGS[1]))

    # Gate 3: capped decode within ~10% of uncapped -> keep the 25 W cap.
    capped_rate, baseline_rate = capped.decode.value, baseline.decode.value
    if capped_rate is None or baseline_rate is None or baseline_rate == 0:
        missing = []
        if capped_rate is None:
            missing.append("capped Vulkan (--row capped-vulkan)")
        if baseline_rate is None or baseline_rate == 0:
            missing.append("uncapped Vulkan baseline (--row baseline-vulkan)")
        detail = "missing decode for " + " and ".join(missing)
        status = "PENDING"
    else:
        ratio = capped_rate / baseline_rate
        within = ratio >= 1.0 - EQUAL_TOLERANCE - RATIO_EPSILON
        detail = (
            f"capped {capped_rate:.1f} tok/s vs uncapped {baseline_rate:.1f} tok/s "
            f"= {ratio * 100:.1f}%"
        )
        if baseline.decode.approx:
            detail += " (uncapped baseline is the plan's preseeded midpoint)"
        status = "PASS" if within else "FAIL"
        if within:
            detail += f" (within ~{EQUAL_TOLERANCE * 100:.0f}%)"
        else:
            detail += f" (more than ~{EQUAL_TOLERANCE * 100:.0f}% slower)"
    gates.append(GateResult(3, status, detail, GATE_WORDINGS[2]))

    # Gate 4: brain decode under ~10 tok/s -> drop the quant.
    brain_rate = brain.decode.value
    if brain_rate is None:
        detail = "missing brain decode (--row brain)"
        status = "PENDING"
    else:
        detail = (
            f"brain decode {brain_rate:.1f} tok/s vs "
            f"{GATE4_MIN_DECODE:g} tok/s threshold"
        )
        status = "PASS" if brain_rate < GATE4_MIN_DECODE else "FAIL"
    gates.append(GateResult(4, status, detail, GATE_WORDINGS[3]))

    return gates


def decide(gates: list[GateResult]) -> Decisions:
    gate1, gate2, gate3, gate4 = gates

    if gate1.status == "PASS":
        hybrid = "go"
        hybrid_reason = f"gate 1 passed: {gate1.numbers}"
    elif gate2.status == "PASS":
        hybrid = "drop"
        hybrid_reason = (
            "gate 2 passed: NPU prefill is roughly equal to Vulkan, so slot "
            "caching covers prefill"
        )
    elif gate1.status == "FAIL" and gate2.status == "FAIL":
        hybrid = "drop"
        hybrid_reason = (
            "gate 1 failed and prefill is not roughly equal: the NPU is not "
            "worth the research track"
        )
    else:
        hybrid = "pending"
        hybrid_reason = (
            "pending: run the 8K prefill benchmark on both engines "
            "(--row prefill-npu, --row prefill-vulkan)"
        )

    if gate3.status == "PASS":
        power_cap = "keep"
        power_cap_reason = (
            "capped decode is within ~10% of uncapped, so keep the 25 W cap "
            "permanently"
        )
    elif gate3.status == "FAIL":
        power_cap = "revisit"
        power_cap_reason = (
            "capped decode is more than ~10% slower than uncapped; do not keep "
            "the 25 W cap permanently"
        )
    else:
        power_cap = "pending"
        power_cap_reason = (
            "pending: run the missing decode benchmark(s): " + gate3.numbers
        )

    if gate4.status == "PASS":
        brain_quant = "drop"
        brain_quant_reason = (
            "decode is under ~10 tok/s; drop to a smaller quant or a smaller MoE "
            "before building agent loops"
        )
    elif gate4.status == "FAIL":
        brain_quant = "ok"
        brain_quant_reason = "decode is at least ~10 tok/s, so keep this quant"
    else:
        brain_quant = "pending"
        brain_quant_reason = "pending: run the brain benchmark (--row brain)"

    return Decisions(
        hybrid,
        hybrid_reason,
        power_cap,
        power_cap_reason,
        brain_quant,
        brain_quant_reason,
    )


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def render(
    table: dict[str, RowValues],
    gates: list[GateResult],
    decisions: Decisions,
    results: list[dict] | None = None,
) -> str:
    lines = ["## Benchmark log", ""]
    lines.append("| " + " | ".join(HEADER) + " |")
    lines.append("| " + " | ".join("---" for _ in HEADER) + " |")
    for spec in ROWS:
        row = table[spec.row_id]
        cells = (
            spec.test,
            spec.model,
            spec.engine,
            row.prefill.text,
            row.decode.text,
            row.temp.text,
            row.power.text,
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("`~` marks values pasted from the plan; a blank cell has not been measured yet.")
    lines.append("")
    lines.append("## Decision gates")
    lines.append("")
    lines.append(GATE_LEGEND)
    lines.append("")
    for gate in gates:
        lines.append(f"{gate.number}. **{gate.status}** — {gate.numbers}")
        lines.append(f"   Gate: {gate.wording}")
    lines.append("")
    lines.append("## Decisions")
    lines.append("")
    lines.append(
        f"- Hybrid track (NPU prefill into llama.cpp): "
        f"**{decisions.hybrid}** — {decisions.hybrid_reason}"
    )
    lines.append(
        f"- 25 W power cap: **{decisions.power_cap}** — {decisions.power_cap_reason}"
    )
    lines.append(
        f"- Brain quant ({BRAIN_MODEL}): **{decisions.brain_quant}** — "
        f"{decisions.brain_quant_reason}"
    )
    lines.append("")
    lines.append("## Sources")
    lines.append("")
    used = [res for res in (results or []) if is_bench_result(res)]
    if used:
        for res in used:
            lines.append(f"- `{res.get('_source', '?')}` → row `{resolve_row(res)}`")
    else:
        lines.append("_No bench result files yet; only the plan's seeded baselines are shown._")
    return "\n".join(lines)


def load_results(paths) -> list[dict]:
    results: list[dict] = []
    for path in paths:
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        if not is_bench_result(data):
            continue
        data["_source"] = path.name
        results.append(data)
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.report",
        description="Fill the plan's benchmark-log table and evaluate gates 1-4.",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="result JSON files (default: every bench/results/*.json)",
    )
    parser.add_argument(
        "--results-dir",
        default=str(Path(__file__).resolve().parent / "results"),
        help="directory to read *.json from when no files are given (default: bench/results)",
    )
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="also write the rendered markdown to this path",
    )
    args = parser.parse_args(argv)

    if args.files:
        paths = [Path(name) for name in args.files]
    else:
        paths = sorted(Path(args.results_dir).glob("*.json"))
    results = load_results(paths)
    if not results:
        print(
            f"# no bench results in {args.results_dir} yet; showing seeded baselines",
            file=sys.stderr,
        )

    table = build_table(results)
    gates = evaluate_gates(table)
    decisions = decide(gates)
    markdown = render(table, gates, decisions, results) + "\n"

    if args.markdown_out:
        target = Path(args.markdown_out)
        if str(target.parent) not in ("", "."):
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        print(f"wrote {target}", file=sys.stderr)

    sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
