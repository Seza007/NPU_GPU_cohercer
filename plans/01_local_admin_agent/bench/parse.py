"""Parsers and result-file helpers for bench/ (Python stdlib only).

Three external formats are parsed here:

* ``llama-bench -o json``          -> :class:`BenchResult` (pp/tg rows, ``avg_ts``)
* FLM (FastFlowLM) verbose output  -> :class:`FlmMetrics` (prefill/decode tok/s)
* ``sensors -j``                   -> canonical temperature map

Result files written by ``run_llama_bench.sh`` / ``run_flm.sh`` look like::

    {
      "kind": "llama-bench" | "flm",
      "test": "prefill-8k-vulkan",
      "row": "prefill-vulkan" | null,
      "model": "Qwen3.5-4B",
      "engine": "vulkan",
      "power_cap": 25 | "uncapped" | null,
      "created_at": "2026-11-04T09:00:00+00:00",
      "command": "llama-bench -m model.gguf -p 8192 -n 128 -o json",
      "prefill_tok_s": 612.4,
      "decode_tok_s": 18.6,
      "peak_temp_c": 82.1,
      "temp_source": "gpu_edge",
      "temps": {"cpu_tctl": 78.0, "gpu_edge": 82.1},
      "bench": [ ... raw llama-bench rows ... ],   # llama-bench only
      "flm": { ... parsed FLM metrics ... },       # flm only
      "raw_log": "..."                             # flm only, tail
    }

CLI used by the shell wrappers::

    python3 -m bench.parse sample-sensors --interval 1
    python3 -m bench.parse write-result --kind llama-bench --bench-path RAW \
        --test prefill-8k --model Qwen3.5-4B --engine vulkan --row prefill-vulkan \
        --power-cap uncapped --temps-path TEMPS --out results/x.json
    python3 -m bench.parse estimate-tokens prompt.txt
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

CHARS_PER_TOKEN = 4.0
RAW_LOG_LIMIT = 4000

CANONICAL_TEMPS = (
    "cpu_tctl",
    "cpu_tdie",
    "cpu_tccd1",
    "cpu_package",
    "gpu_edge",
    "gpu_junction",
    "gpu_mem",
)

KINDS = ("llama-bench", "flm")


class ParseError(ValueError):
    """Input does not look like the format we expect."""


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07]*\x07)")


def _num(value) -> float | None:
    """Best-effort finite float, else None. Booleans are not numbers here."""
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


def _int(value) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _int_count(text: str) -> int | None:
    try:
        return int(str(text).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _round(value, ndigits: int):
    out = _num(value)
    return None if out is None else round(out, ndigits)


def _clip(line: str, limit: int = 200) -> str:
    line = " ".join(str(line).split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _tail(text, limit: int = RAW_LOG_LIMIT) -> str | None:
    if text is None:
        return None
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    text = str(text)
    return text if len(text) <= limit else "..." + text[-limit:]


def _lines(text) -> list[str]:
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    if not isinstance(text, str):
        raise ParseError("expected text input")
    text = _ANSI_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\b", "")
    return text.split("\n")


def _coerce_json(payload):
    """Parse JSON from a dict/list or from text that may carry a log prefix."""
    if isinstance(payload, (dict, list)):
        return payload
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", "replace")
    if not isinstance(payload, str):
        raise ParseError("expected JSON text")
    text = payload.lstrip("\ufeff").strip()
    if not text:
        raise ParseError("empty input, expected JSON")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = min(
        (pos for pos in (text.find("{"), text.find("[")) if pos >= 0), default=-1
    )
    if start < 0:
        raise ParseError("no JSON object found in input")
    try:
        obj, _end = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON: {exc}") from exc
    return obj


def _iter_json_objects(text):
    """Yield every JSON value in ``text``, skipping any non-JSON noise."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    if not isinstance(text, str):
        return
    decoder = json.JSONDecoder()
    index, length = 0, len(text)
    while index < length:
        while index < length and text[index] not in "{[":
            index += 1
        if index >= length:
            return
        try:
            obj, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index += 1
            continue
        yield obj
        index = end


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def estimate_tokens(text: str) -> int:
    """Rough BPE token count: ~4 characters per token (within ~10%)."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return max(1, int(round(len(str(text)) / CHARS_PER_TOKEN)))


def normalize_power_cap(value) -> int | float | str | None:
    """``25``/``"25"`` -> 25, ``"uncapped"`` -> "uncapped", empty -> None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return int(number) if number.is_integer() else number
    text = str(value).strip()
    if not text:
        return None
    if text.lower() in ("uncapped", "off", "none", "null", "default"):
        return None if text.lower() in ("none", "null") else "uncapped"
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() else number


# --------------------------------------------------------------------------
# llama-bench
# --------------------------------------------------------------------------


@dataclass
class BenchRow:
    n_prompt: int = 0
    n_gen: int = 0
    avg_ts: float | None = None
    avg_ns: float | None = None
    stddev_ts: float | None = None
    n_gpu_layers: int | None = None
    model_type: str | None = None
    backend: str | None = None


@dataclass
class BenchResult:
    rows: list[BenchRow] = field(default_factory=list)
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None
    prefill_tokens: int | None = None
    decode_tokens: int | None = None
    n_gpu_layers: int | None = None
    model_type: str | None = None


def _bench_payload(payload) -> list[dict]:
    data = _coerce_json(payload)
    if isinstance(data, dict):
        for key in ("bench", "results", "rows"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            raise ParseError("llama-bench JSON: expected a list of result objects")
    if not isinstance(data, list):
        raise ParseError("llama-bench JSON: expected a list of result objects")
    rows = [row for row in data if isinstance(row, dict)]
    if data and not rows:
        raise ParseError("llama-bench JSON: no result objects found")
    return rows


def _row_from(raw: dict) -> BenchRow:
    row = BenchRow(
        n_prompt=_int(raw.get("n_prompt")) or 0,
        n_gen=_int(raw.get("n_gen")) or 0,
        avg_ns=_num(raw.get("avg_ns")),
        stddev_ts=_num(raw.get("stddev_ts")),
        n_gpu_layers=_int(raw.get("n_gpu_layers")),
        model_type=raw.get("model_type") if isinstance(raw.get("model_type"), str) else None,
        backend=raw.get("backend") if isinstance(raw.get("backend"), str) else None,
    )
    tokens = row.n_prompt or row.n_gen
    avg_ts = _num(raw.get("avg_ts"))
    if avg_ts is None or avg_ts <= 0:
        if row.avg_ns and row.avg_ns > 0 and tokens:
            avg_ts = tokens / (row.avg_ns / 1e9)
    row.avg_ts = avg_ts if avg_ts is not None and avg_ts > 0 else None
    return row


def parse_llama_bench(payload) -> BenchResult:
    """Parse ``llama-bench -o json`` output (text, list or dict wrapper)."""
    rows = [_row_from(raw) for raw in _bench_payload(payload)]
    result = BenchResult(rows=rows)
    if not rows:
        return result

    prefill = [r for r in rows if r.n_gen == 0 and r.n_prompt > 0 and r.avg_ts is not None]
    decode = [r for r in rows if r.n_gen > 0 and r.avg_ts is not None]

    if prefill:
        best = max(prefill, key=lambda r: r.n_prompt)
        result.prefill_tok_s = best.avg_ts
        result.prefill_tokens = best.n_prompt
    if decode:
        best = max(decode, key=lambda r: r.n_gen)
        result.decode_tok_s = best.avg_ts
        result.decode_tokens = best.n_gen

    layers = [r.n_gpu_layers for r in rows if r.n_gpu_layers is not None]
    if layers:
        result.n_gpu_layers = layers[0]
    for row in rows:
        if row.model_type:
            result.model_type = row.model_type
            break
    return result


# --------------------------------------------------------------------------
# FLM (FastFlowLM) verbose output
# --------------------------------------------------------------------------

# A rate is a number immediately followed by a tokens-per-second unit.
_RATE_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*"
    r"(?:tok(?:en)?s?\s*(?:/|per)\s*(?:sec(?:ond)?s?|s)|tokens?\s*/\s*s|t/s)\b",
    re.IGNORECASE,
)
_TPS_RE = re.compile(r"\bTPS\b\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_TTFT_RE = re.compile(
    r"\b(?:ttft|time[ _-]to[ _-]first[ _-]token)\b[^0-9]{0,24}"
    r"([0-9]+(?:\.[0-9]+)?)\s*(ms|s|sec(?:ond)?s?)?",
    re.IGNORECASE,
)
_PROMPT_TOKENS_RE = re.compile(
    r"\b(?:prompt|prefill|input)\s*tokens?\b[^0-9]{0,12}([0-9][0-9,]*)",
    re.IGNORECASE,
)
_PROMPT_TOKENS_RE2 = re.compile(
    r"\b(?:prompt|prefill(?:ing)?|input)\b[^0-9\n]{0,12}"
    r"(?<![0-9.,])([0-9][0-9,]*)\s*tokens?\b",
    re.IGNORECASE,
)
_GEN_TOKENS_RE = re.compile(
    r"\b(?:generated|generation|decode|output|completion)\s*tokens?\b[^0-9]{0,12}([0-9][0-9,]*)",
    re.IGNORECASE,
)
_GEN_TOKENS_RE2 = re.compile(
    r"\b(?:generated|generation|decode|output|completion)\b[^0-9\n]{0,12}"
    r"(?<![0-9.,])([0-9][0-9,]*)\s*tokens?\b",
    re.IGNORECASE,
)
_BARE_TOKENS_RE = re.compile(r"(?<![0-9.,])([0-9][0-9,]*)\s*tokens?\b", re.IGNORECASE)
_RUNS_RE = re.compile(r"/\s*([0-9][0-9,]*)\s+runs?\b", re.IGNORECASE)

_PREFILL_KW = re.compile(r"\b(prefill(?:ing)?|pre-fill|prompt|pp|ttft)\b")
_DECODE_KW = re.compile(r"\b(decode|decoding|generation|generated|gen|tg|tps|eval)\b")


@dataclass
class FlmMetrics:
    prefill_tok_s: float | None = None
    decode_tok_s: float | None = None
    ttft_s: float | None = None
    prompt_tokens: int | None = None
    gen_tokens: int | None = None
    prefill_derived: bool = False
    sources: dict[str, str] = field(default_factory=dict)


def _last_match_end(pattern: re.Pattern, text: str) -> int | None:
    end = None
    for match in pattern.finditer(text):
        end = match.end()
    return end


def _classify_rate(line: str, match: re.Match) -> str | None:
    """Label a rate by the nearest prefill/decode keyword on its line.

    "prompt eval" is normalised to "prefill" so llama.cpp's
    ``prompt eval time = ... tokens per second`` is not read as a decode rate.
    """
    prefix = line[max(0, match.start() - 96) : match.start()].lower()
    prefix = prefix.replace("prompt eval", "prefill")
    prefill_end = _last_match_end(_PREFILL_KW, prefix)
    decode_end = _last_match_end(_DECODE_KW, prefix)
    if prefill_end is not None or decode_end is not None:
        if decode_end is None:
            return "prefill"
        if prefill_end is None:
            return "decode"
        return "decode" if decode_end > prefill_end else "prefill"

    suffix = line[match.end() : match.end() + 40].lower()
    has_prefill = bool(_PREFILL_KW.search(suffix))
    has_decode = bool(_DECODE_KW.search(suffix))
    if has_prefill and not has_decode:
        return "prefill"
    if has_decode and not has_prefill:
        return "decode"
    return None


def _header_kind(line_lower: str) -> str | None:
    if _PREFILL_KW.search(line_lower):
        return "prefill"
    if _DECODE_KW.search(line_lower):
        return "decode"
    return None


def parse_flm_output(payload, prompt_tokens: int | None = None) -> FlmMetrics:
    """Extract prefill/decode tok/s, TTFT and token counts from an FLM log.

    Understands, among others::

        Prefill: 126.4 tok/s
        decode speed: 19.11 tokens/s
        llama_perf_context_print: prompt eval time = ... , 6590.12 tokens per second
        [flm] prompt tokens: 8192        (with TTFT, prefill is derived)
        decode: 128 tokens in 6.70 s

    A rate line with no label is attributed to the nearest preceding
    ``prefill``/``decode`` section header. Two unlabelled rates fall back to
    first = prefill, second = decode; a single unlabelled rate is treated as
    decode (a lone "N tokens/s" summary is almost always generation).
    """
    metrics = FlmMetrics()
    if prompt_tokens is not None:
        metrics.prompt_tokens = int(prompt_tokens)

    current: str | None = None
    pending: list[float] = []

    for raw in _lines(payload):
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        hits = list(_RATE_RE.finditer(line))
        kind: str | None = None

        for match in hits:
            value = _num(match.group(1))
            if value is None or value <= 0:
                continue
            rate_kind = _classify_rate(line, match) or current
            if rate_kind is None:
                pending.append(value)
                continue
            kind = kind or rate_kind
            if rate_kind == "prefill" and metrics.prefill_tok_s is None:
                metrics.prefill_tok_s = value
                metrics.sources["prefill"] = _clip(line)
            elif rate_kind == "decode" and metrics.decode_tok_s is None:
                metrics.decode_tok_s = value
                metrics.sources["decode"] = _clip(line)

        if hits:
            if kind is None:
                kind = current
        else:
            if len(low) <= 60:
                header = _header_kind(low)
                if header:
                    current = header
            kind = current
            if metrics.decode_tok_s is None:
                tps = _TPS_RE.search(line)
                value = _num(tps.group(1)) if tps else None
                if value is not None and value > 0:
                    metrics.decode_tok_s = value
                    metrics.sources["decode"] = _clip(line)

        match = _PROMPT_TOKENS_RE.search(line) or _PROMPT_TOKENS_RE2.search(line)
        if match and metrics.prompt_tokens is None:
            count = _int_count(match.group(1))
            if count:
                metrics.prompt_tokens = count
                metrics.sources["prompt_tokens"] = _clip(line)

        match = _GEN_TOKENS_RE.search(line) or _GEN_TOKENS_RE2.search(line)
        if match and metrics.gen_tokens is None:
            count = _int_count(match.group(1))
            if count:
                metrics.gen_tokens = count
                metrics.sources["gen_tokens"] = _clip(line)

        if kind == "decode" and metrics.gen_tokens is None:
            runs = _RUNS_RE.search(line)
            count = _int_count(runs.group(1)) if runs else None
            if count:
                metrics.gen_tokens = count
                metrics.sources["gen_tokens"] = _clip(line)

        if kind is not None:
            bare = _BARE_TOKENS_RE.search(line)
            count = _int_count(bare.group(1)) if bare else None
            if count:
                if kind == "prefill" and metrics.prompt_tokens is None:
                    metrics.prompt_tokens = count
                    metrics.sources["prompt_tokens"] = _clip(line)
                elif kind == "decode" and metrics.gen_tokens is None:
                    metrics.gen_tokens = count
                    metrics.sources["gen_tokens"] = _clip(line)

        match = _TTFT_RE.search(line)
        if match and metrics.ttft_s is None:
            value = _num(match.group(1))
            unit = (match.group(2) or "s").lower()
            if value is not None and value > 0:
                metrics.ttft_s = value / 1000.0 if unit.startswith("ms") else value
                metrics.sources["ttft"] = _clip(line)

    for value in pending:
        if metrics.prefill_tok_s is None and len(pending) >= 2:
            metrics.prefill_tok_s = value
            metrics.sources["prefill"] = "unlabelled rate (first in output)"
            continue
        if metrics.decode_tok_s is None:
            metrics.decode_tok_s = value
            metrics.sources["decode"] = "unlabelled rate"
            continue

    if (
        metrics.prefill_tok_s is None
        and metrics.ttft_s
        and metrics.prompt_tokens
    ):
        metrics.prefill_tok_s = metrics.prompt_tokens / metrics.ttft_s
        metrics.prefill_derived = True
        metrics.sources["prefill"] = (
            f"derived: {metrics.prompt_tokens} prompt tokens / {metrics.ttft_s:.2f} s TTFT"
        )

    return metrics


# --------------------------------------------------------------------------
# sensors -j
# --------------------------------------------------------------------------

_CPU_FEATURES = {
    "tctl": "cpu_tctl",
    "tdie": "cpu_tdie",
    "tccd1": "cpu_tccd1",
    "package id 0": "cpu_package",
}
_GPU_FEATURES = {
    "edge": "gpu_edge",
    "junction": "gpu_junction",
    "mem": "gpu_mem",
}


def _first_temp(values: dict) -> float | None:
    for key in ("temp1_input", "temp1_average"):
        temp = _num(values.get(key))
        if temp is not None:
            return temp
    for key in sorted(values):
        low = str(key).lower()
        if "temp" in low and low.endswith("_input"):
            temp = _num(values[key])
            if temp is not None:
                return temp
    return None


def parse_sensors(payload) -> dict[str, float]:
    """Parse ``sensors -j`` into {"cpu_tctl": 78.6, "gpu_edge": 80.0, ...}."""
    data = _coerce_json(payload)
    if not isinstance(data, dict):
        raise ParseError("sensors -j: expected a JSON object")
    temps: dict[str, float] = {}
    for adapter, chip in data.items():
        if not isinstance(chip, dict):
            continue
        name = str(adapter).lower()
        is_cpu = "k10temp" in name or "coretemp" in name or "cpu" in name
        is_gpu = "amdgpu" in name or "radeon" in name or "gpu" in name
        for feature, values in chip.items():
            if feature == "Adapter" or not isinstance(values, dict):
                continue
            temp = _first_temp(values)
            if temp is None:
                continue
            feature_low = str(feature).lower()
            key = None
            if is_cpu and feature_low in _CPU_FEATURES:
                key = _CPU_FEATURES[feature_low]
            elif is_gpu and feature_low in _GPU_FEATURES:
                key = _GPU_FEATURES[feature_low]
            elif feature_low == "tctl":
                key = "cpu_tctl"
            elif feature_low == "edge":
                key = "gpu_edge"
            if key and key not in temps:
                temps[key] = temp
    return temps


def load_samples_text(text) -> list[dict]:
    """Read a sampler file (compact JSONL or pretty snapshots) into temp maps."""
    samples: list[dict] = []
    for obj in _iter_json_objects(text):
        if not isinstance(obj, dict) or not obj:
            continue
        if all(key in CANONICAL_TEMPS for key in obj) and all(
            _num(value) is not None for value in obj.values()
        ):
            samples.append({key: float(value) for key, value in obj.items()})
            continue
        try:
            parsed = parse_sensors(obj)
        except ParseError:
            continue
        if parsed:
            samples.append(parsed)
    return samples


def peak_temps(samples) -> tuple[float | None, str | None, dict[str, float]]:
    """Return (peak °C, sensor name of the peak, per-sensor peaks)."""
    peaks: dict[str, float] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        for key, raw in sample.items():
            value = _num(raw)
            if value is None:
                continue
            if key not in peaks or value > peaks[key]:
                peaks[key] = value
    if not peaks:
        return None, None, {}
    source = max(peaks, key=lambda name: peaks[name])
    return peaks[source], source, peaks


def _run_sensors() -> str:
    try:
        proc = subprocess.run(
            ["sensors", "-j"], capture_output=True, text=True, check=False
        )
    except OSError as exc:
        raise ParseError(f"sensors could not run: {exc}") from exc
    if not proc.stdout.strip():
        detail = proc.stderr.strip()
        raise ParseError("sensors -j produced no output" + (f": {detail}" if detail else ""))
    return proc.stdout


def sample_sensors(
    interval: float = 1.0,
    count: int | None = None,
    out=None,
    reader=_run_sensors,
    sleeper=time.sleep,
) -> int:
    """Print one compact temperature map per interval until stopped.

    ``count`` bounds the number of samples (tests, one-shot use); ``None``
    loops until the process is killed, which is how the wrapper scripts sample.
    Returns the number of emitted samples.
    """
    out = sys.stdout if out is None else out
    emitted = 0
    remaining = count
    while True:
        try:
            text = reader()
        except ParseError as exc:
            print(f"sensors: {exc}", file=sys.stderr)
            return emitted
        try:
            temps = parse_sensors(text)
        except ParseError as exc:
            print(f"sensors: {exc}", file=sys.stderr)
        else:
            if temps:
                print(json.dumps(temps, sort_keys=True), file=out, flush=True)
                emitted += 1
        if remaining is not None:
            remaining -= 1
            if remaining <= 0:
                break
        sleeper(interval)
    return emitted


# --------------------------------------------------------------------------
# result files
# --------------------------------------------------------------------------


def is_bench_result(obj) -> bool:
    return isinstance(obj, dict) and obj.get("kind") in KINDS


def build_llama_bench_result(
    payload,
    *,
    test: str,
    model: str,
    engine: str = "vulkan",
    row: str | None = None,
    power_cap=None,
    command: str | None = None,
    created_at: str | None = None,
) -> dict:
    parsed = parse_llama_bench(payload)
    return {
        "kind": "llama-bench",
        "test": test,
        "row": row,
        "model": model,
        "engine": engine,
        "power_cap": normalize_power_cap(power_cap),
        "created_at": created_at or utc_now(),
        "command": command,
        "prefill_tok_s": _round(parsed.prefill_tok_s, 2),
        "decode_tok_s": _round(parsed.decode_tok_s, 2),
        "prefill_tokens": parsed.prefill_tokens,
        "decode_tokens": parsed.decode_tokens,
        "n_gpu_layers": parsed.n_gpu_layers,
        "bench": _bench_payload(payload),
    }


def build_flm_result(
    log_text,
    *,
    test: str,
    model: str,
    engine: str = "npu",
    row: str | None = None,
    power_cap=None,
    command: str | None = None,
    created_at: str | None = None,
    prompt_tokens: int | None = None,
) -> dict:
    metrics = parse_flm_output(log_text, prompt_tokens=prompt_tokens)
    return {
        "kind": "flm",
        "test": test,
        "row": row,
        "model": model,
        "engine": engine,
        "power_cap": normalize_power_cap(power_cap),
        "created_at": created_at or utc_now(),
        "command": command,
        "prefill_tok_s": _round(metrics.prefill_tok_s, 2),
        "decode_tok_s": _round(metrics.decode_tok_s, 2),
        "prefill_derived": metrics.prefill_derived,
        "prompt_tokens": metrics.prompt_tokens,
        "gen_tokens": metrics.gen_tokens,
        "flm": asdict(metrics),
        "raw_log": _tail(log_text),
    }


def attach_temperatures(
    result: dict,
    *,
    samples_text=None,
    samples: list[dict] | None = None,
) -> dict:
    if samples is None:
        samples = load_samples_text(samples_text or "")
    peak, source, peaks = peak_temps(samples)
    result["peak_temp_c"] = _round(peak, 1)
    result["temp_source"] = source
    result["temps"] = {key: _round(value, 1) for key, value in sorted(peaks.items())}
    return result


def write_result_file(result: dict, path: str | Path) -> Path:
    target = Path(path)
    if str(target.parent) not in ("", "."):
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _summary_line(result: dict) -> str:
    parts = []
    if result.get("prefill_tok_s") is not None:
        parts.append(f"prefill {result['prefill_tok_s']:.1f} tok/s")
    if result.get("decode_tok_s") is not None:
        parts.append(f"decode {result['decode_tok_s']:.1f} tok/s")
    if result.get("peak_temp_c") is not None:
        parts.append(f"peak {result['peak_temp_c']:.1f} °C")
    if not parts:
        parts.append("no timings parsed; check that FLM/llama-bench printed rates")
    return ", ".join(parts)


def _cmd_llama_bench(args) -> int:
    parsed = parse_llama_bench(_read_text(args.path))
    print(json.dumps(asdict(parsed), indent=2, sort_keys=True))
    return 0


def _cmd_flm(args) -> int:
    metrics = parse_flm_output(_read_text(args.path), prompt_tokens=args.prompt_tokens)
    print(json.dumps(asdict(metrics), indent=2, sort_keys=True))
    return 0


def _cmd_sensors(args) -> int:
    print(json.dumps(parse_sensors(_read_text(args.path)), indent=2, sort_keys=True))
    return 0


def _cmd_sensors_peaks(args) -> int:
    peak, source, peaks = peak_temps(load_samples_text(_read_text(args.path)))
    print(
        json.dumps(
            {"peak_temp_c": peak, "temp_source": source, "temps": peaks},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_sample_sensors(args) -> int:
    sample_sensors(interval=args.interval, count=args.count)
    return 0


def _cmd_estimate_tokens(args) -> int:
    print(estimate_tokens(_read_text(args.path)))
    return 0


def _cmd_write_result(args) -> int:
    if args.kind == "llama-bench":
        if not args.bench_path:
            raise ParseError("--bench-path is required with --kind llama-bench")
        result = build_llama_bench_result(
            _read_text(args.bench_path),
            test=args.test,
            model=args.model,
            engine=args.engine or "vulkan",
            row=args.row,
            power_cap=args.power_cap,
            command=args.command,
            created_at=args.created_at,
        )
    else:
        if not args.log_path:
            raise ParseError("--log-path is required with --kind flm")
        result = build_flm_result(
            _read_text(args.log_path),
            test=args.test,
            model=args.model,
            engine=args.engine or "npu",
            row=args.row,
            power_cap=args.power_cap,
            command=args.command,
            created_at=args.created_at,
            prompt_tokens=args.prompt_tokens,
        )

    if args.temps_path:
        temps_path = Path(args.temps_path)
        if temps_path.exists():
            attach_temperatures(
                result,
                samples_text=temps_path.read_text(encoding="utf-8", errors="replace"),
            )
        else:
            attach_temperatures(result, samples=[])
    else:
        # Keep the result schema stable when temperature sampling is disabled.
        attach_temperatures(result, samples=[])

    target = write_result_file(result, args.out)
    print(target)
    print(_summary_line(result), file=sys.stderr)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.parse",
        description="Parse llama-bench JSON, FLM verbose output and sensors -j.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    bench = sub.add_parser("llama-bench", help="parse llama-bench -o json output")
    bench.add_argument("path", help="JSON file, or - for stdin")
    bench.set_defaults(func=_cmd_llama_bench)

    flm = sub.add_parser("flm", help="parse an FLM verbose log")
    flm.add_argument("path", help="log file, or - for stdin")
    flm.add_argument("--prompt-tokens", type=int, default=None)
    flm.set_defaults(func=_cmd_flm)

    sensors = sub.add_parser("sensors", help="parse one sensors -j snapshot")
    sensors.add_argument("path", help="JSON file, or - for stdin")
    sensors.set_defaults(func=_cmd_sensors)

    peaks = sub.add_parser("sensors-peaks", help="peak temperatures from a sample file")
    peaks.add_argument("path", help="sampler file, or - for stdin")
    peaks.set_defaults(func=_cmd_sensors_peaks)

    sampler = sub.add_parser("sample-sensors", help="sample sensors -j once per interval")
    sampler.add_argument("--interval", type=float, default=1.0)
    sampler.add_argument("--count", type=int, default=None)
    sampler.set_defaults(func=_cmd_sample_sensors)

    tokens = sub.add_parser("estimate-tokens", help="rough token count of a text file")
    tokens.add_argument("path", help="text file, or - for stdin")
    tokens.set_defaults(func=_cmd_estimate_tokens)

    write = sub.add_parser("write-result", help="write a normalized result JSON file")
    write.add_argument("--kind", choices=KINDS, required=True)
    write.add_argument("--test", required=True)
    write.add_argument("--model", required=True)
    write.add_argument("--engine")
    write.add_argument("--row")
    write.add_argument("--power-cap")
    write.add_argument("--command")
    write.add_argument("--created-at")
    write.add_argument("--bench-path")
    write.add_argument("--log-path")
    write.add_argument("--temps-path")
    write.add_argument("--prompt-tokens", type=int, default=None)
    write.add_argument("--out", required=True)
    write.set_defaults(func=_cmd_write_result)

    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except ParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
