"""Synthetic scale checks.  Run with ``SCALE_FACTOR=0.1`` for a quick pass."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import resource
import statistics
import tempfile
import time
import tracemalloc
import unittest

from bench import report as bench_report
from common.schemas import ModVerdict, OutboundRequest
from gate.pipeline import run as run_pipeline
from gate.scrub import scrub
from hands.audit import AuditLog
from hands.audit_tail import main as audit_tail_main
from memory.compaction import estimate_tokens
from memory.index import Index
from memory.state import summary
from memory.truncate import truncate


MiB = 1024 * 1024
RSS_BYTES_PER_UNIT = 1 if os.uname().sysname == "Darwin" else 1024


def _scale_factor() -> float:
    raw = os.environ.get("SCALE_FACTOR", "1")
    try:
        factor = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"SCALE_FACTOR must be a positive number, got {raw!r}") from exc
    if not math.isfinite(factor) or factor <= 0:
        raise RuntimeError(f"SCALE_FACTOR must be a positive number, got {raw!r}")
    return factor


SCALE_FACTOR = _scale_factor()


def scaled(full: int, *, minimum: int = 1) -> int:
    return max(minimum, math.ceil(full * SCALE_FACTOR))


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[math.ceil(fraction * len(ordered)) - 1]


# Embedding-Gemma-300M's default output width. Confirm against the served model on the laptop.
EMBED_DIMS = 768


class FastEmbedder:
    """Deterministic fake with the ``EmbeddingClient.embed`` interface at real width.

    Vectors must be as wide as the production embedder: search cost and index size
    both scale with dimension, so a narrow fake would hide the real limits.
    """

    def __init__(self, dims: int = EMBED_DIMS) -> None:
        self.dims = dims
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        vectors: list[list[float]] = []
        for text in texts:
            total = sum(ord(char) for char in text)
            length = len(text)
            vectors.append([float(((total * (dim + 1) + length) % 101) + 1) for dim in range(self.dims)])
        return vectors


class ScaleTests(unittest.TestCase):
    """Large-but-synthetic regression checks; no endpoint, hardware, or model is used."""

    metrics: list[tuple[str, float, float, float, str]] = []

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="admin-agent-scale-")
        root = Path(cls._tmp.name)
        cls._old_config = os.environ.get("ADMIN_AGENT_CONFIG")
        config = root / "config.toml"
        config.write_text(
            "\n".join(
                [
                    "[brain]",
                    'base_url = "http://127.0.0.1:18080/v1"',
                    'model = "synthetic-brain"',
                    f'gguf_path = "{root / "synthetic.gguf"}"',
                    "ctx_size = 32768",
                    f'slot_save_path = "{root / "slots"}"',
                    "[npu]",
                    'base_url = "http://127.0.0.1:15262/v1"',
                    'mod_model = "synthetic-mod"',
                    'embed_model = "synthetic-embedder"',
                    "[cloud]",
                    'base_url = "https://advisor.invalid/v1"',
                    'model = "synthetic-advisor"',
                    'api_key_env = "ADMIN_AGENT_SCALE_SYNTHETIC_KEY"',
                    "[paths]",
                    f'state_dir = "{root / "state"}"',
                    f'project_state = "{root / "state" / "project_state.md"}"',
                    f'audit_log = "{root / "audit" / "outbound.jsonl"}"',
                    f'denylist = "{root / "denylist.txt"}"',
                    f'rag_index = "{root / "index" / "rag.sqlite"}"',
                    "",
                ]
            ),
            encoding="utf-8",
        )
        os.environ["ADMIN_AGENT_CONFIG"] = str(config)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._old_config is None:
            os.environ.pop("ADMIN_AGENT_CONFIG", None)
        else:
            os.environ["ADMIN_AGENT_CONFIG"] = cls._old_config
        print(f"\nScale performance (SCALE_FACTOR={SCALE_FACTOR:g})")
        print("Seconds include tracemalloc overhead; peak is the traced Python allocation peak.")
        print("| workload | seconds | tracemalloc peak MiB | threshold |")
        print("| --- | ---: | ---: | --- |")
        for name, seconds, trace_mib, _rss_mib, threshold in cls.metrics:
            print(f"| {name} | {seconds:.3f} | {trace_mib:.1f} | {threshold} |")
        cls._tmp.cleanup()

    def _measure(self, name: str, threshold: str, fn):
        tracemalloc.start()
        tracemalloc.reset_peak()
        rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        started = time.perf_counter()
        try:
            result = fn()
        finally:
            elapsed = time.perf_counter() - started
            _current, peak = tracemalloc.get_traced_memory()
            rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            tracemalloc.stop()
        trace_mib = peak / MiB
        rss_mib = max(0, rss_after - rss_before) * RSS_BYTES_PER_UNIT / MiB
        self.metrics.append((name, elapsed, trace_mib, rss_mib, threshold))
        return result, elapsed, trace_mib, rss_mib

    def test_memory_index_twenty_thousand_chunks_incremental_and_search(self) -> None:
        files = scaled(2_000, minimum=2)
        changed = max(1, math.ceil(files * 0.01))
        root = Path(self._tmp.name) / "index-source"
        root.mkdir(exist_ok=True)
        # 355 nonblank lines give exactly ten 40-line windows at a 5-line overlap.
        for file_no in range(files):
            content = "\n".join(
                f"synthetic record {file_no} line {line_no}" for line_no in range(355)
            )
            (root / f"synthetic-{file_no:05d}.txt").write_text(content, encoding="utf-8")

        db_path = Path(self._tmp.name) / "index" / "scale.sqlite"
        embedder = FastEmbedder()
        index = Index(db_path, embedder)
        indexed, index_seconds, _peak, _rss = self._measure(
            "memory.index initial", "< 180 s; 20k chunks at SCALE_FACTOR=1", lambda: index.index_directories([root], include=["*.txt"])
        )
        self.assertEqual(indexed, files * 10)

        for file_no in range(changed):
            path = root / f"synthetic-{file_no:05d}.txt"
            path.write_text(
                path.read_text(encoding="utf-8").replace("synthetic record", "synthetic revised", 1),
                encoding="utf-8",
            )
        reindexed, reindex_seconds, _peak, _rss = self._measure(
            "memory.index incremental 1%", "< 45 s", lambda: index.index_directories([root], include=["*.txt"])
        )
        self.assertEqual(reindexed, changed * 10)

        def searches() -> list[float]:
            durations = []
            for query_no in range(scaled(30, minimum=10)):
                started = time.perf_counter()
                found = index.search(f"synthetic record {query_no}", top_k=5)
                durations.append(time.perf_counter() - started)
                self.assertEqual(len(found), 5)
            return durations

        durations, search_seconds, _peak, _rss = self._measure(
            "memory.index search", "p95 < 500 ms", searches
        )
        p50, p95 = percentile(durations, 0.50), percentile(durations, 0.95)
        # The measured row covers the whole query loop; name it with the real percentiles.
        _name, _seconds, trace_mib, rss_mib, _threshold = self.metrics[-1]
        self.metrics[-1] = (
            f"memory.index search p50 {p50 * 1000:.1f} ms / p95 {p95 * 1000:.1f} ms ({len(durations)} queries, loop seconds)",
            search_seconds, trace_mib, rss_mib, "p95 < 500 ms",
        )
        db_mib = db_path.stat().st_size / MiB
        self.metrics.append((f"memory.index database {db_mib:.2f} MiB", 0.0, 0.0, 0.0, "< 128 MiB"))
        self.assertLess(index_seconds, 180.0, f"initial index took {index_seconds:.3f}s")
        self.assertLess(reindex_seconds, 45.0, f"incremental index took {reindex_seconds:.3f}s")
        self.assertLess(p95, 0.500, f"search p50={p50 * 1000:.1f}ms p95={p95 * 1000:.1f}ms")
        self.assertLess(db_mib, 128.0, f"database size={db_mib:.1f}MiB")

    def test_memory_truncate_fifty_mebibytes_stays_bounded(self) -> None:
        target_bytes = scaled(50 * MiB, minimum=MiB)
        line = "ordinary synthetic build output remains unremarkable\n"
        text = line * (target_bytes // len(line) + 1)
        text = text[:target_bytes]
        budget = 8_192
        output, elapsed, peak_mib, _rss = self._measure(
            "memory.truncate log", "< 10 s; peak < 200 MiB", lambda: truncate(text, byte_budget=budget)
        )
        self.assertLessEqual(len(output.encode("utf-8")), budget)
        self.assertLess(elapsed, 10.0, f"truncate took {elapsed:.3f}s")
        self.assertLess(peak_mib, 200.0, f"truncate tracemalloc peak={peak_mib:.1f}MiB")

    def test_compaction_estimates_one_hundred_thousand_tokens(self) -> None:
        tokens = scaled(100_000, minimum=1_000)
        messages = [{"role": "user", "content": "x" * (tokens * 4)}]
        estimated, elapsed, peak_mib, _rss = self._measure(
            "memory.compaction token estimate", "< 2 s; peak < 20 MiB", lambda: estimate_tokens(messages)
        )
        self.assertEqual(estimated, tokens)
        self.assertLess(elapsed, 2.0, f"token estimation took {elapsed:.3f}s")
        self.assertLess(peak_mib, 20.0, f"token estimation tracemalloc peak={peak_mib:.1f}MiB")

    def test_gate_scrub_mebibyte_and_pipeline_throughput(self) -> None:
        text = ("generic synthetic analysis uses ordinary words and stable interfaces. " * 20_000)[:scaled(MiB, minimum=64 * 1024)]
        (redacted, spans), elapsed, peak_mib, _rss = self._measure(
            "gate.scrub text", "< 5 s; peak < 80 MiB", lambda: scrub(text, denylist=["Synthetic Orbital"])
        )
        self.assertEqual(redacted, text)
        self.assertEqual(spans, [])
        self.assertLess(elapsed, 5.0, f"scrub took {elapsed:.3f}s")
        self.assertLess(peak_mib, 80.0, f"scrub tracemalloc peak={peak_mib:.1f}MiB")

        request = OutboundRequest(
            problem_class="debugging",
            abstract_setup="A generic program has an intermittent failure.",
            question="What isolated checks should run first?",
            constraints=["Use reproducible diagnostics."],
        )
        audit_events: list[str] = []

        def pipeline_batch() -> int:
            sent = 0
            for _ in range(scaled(1_000, minimum=10)):
                result = run_pipeline(
                    request,
                    mod=lambda _request: ModVerdict(False, [], None),
                    approve=lambda _request: True,
                    cloud=lambda _approved: {"synthetic": "ok"},
                    denylist=[],
                    audit=lambda stage, *_args: audit_events.append(stage),
                )
                sent += result.status == "sent"
            return sent

        sent, throughput_seconds, throughput_peak, _rss = self._measure(
            "gate.pipeline requests", "1000 requests < 15 s", pipeline_batch
        )
        self.assertEqual(sent, scaled(1_000, minimum=10))
        self.assertEqual(len(audit_events), sent * 6)
        self.assertLess(throughput_seconds, 15.0, f"pipeline {sent} requests took {throughput_seconds:.3f}s")
        self.assertLess(throughput_peak, 80.0, f"pipeline tracemalloc peak={throughput_peak:.1f}MiB")

    def test_audit_one_hundred_thousand_lines_and_tail_filter(self) -> None:
        lines = scaled(100_000, minimum=100)
        path = Path(self._tmp.name) / "audit" / "scale.jsonl"
        log = AuditLog(path)

        def append() -> None:
            for line_no in range(lines):
                log.write(
                    "sent" if line_no % 5 == 0 else "scrub1",
                    {"problem_class": "tooling", "question": f"synthetic-{line_no}"},
                    {"line": line_no},
                    True,
                )

        _result, elapsed, peak_mib, _rss = self._measure(
            "hands.audit append", "100k lines < 180 s; peak < 80 MiB", append
        )
        self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), lines)
        self.assertLess(elapsed, 180.0, f"audit append {lines} lines took {elapsed:.3f}s")
        self.assertLess(peak_mib, 80.0, f"audit append tracemalloc peak={peak_mib:.1f}MiB")

        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            code, tail_seconds, tail_peak, _rss = self._measure(
                "hands.audit_tail filter", "< 15 s; peak < 160 MiB",
                lambda: audit_tail_main(["--stage", "sent", "--limit", "25", str(path)]),
            )
        rows = [json.loads(line) for line in captured.getvalue().splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual(len(rows), 25)
        self.assertTrue(all(row["stage"] == "sent" for row in rows))
        self.assertLess(tail_seconds, 15.0, f"audit tail took {tail_seconds:.3f}s")
        self.assertLess(tail_peak, 160.0, f"audit tail tracemalloc peak={tail_peak:.1f}MiB")

    def test_memory_state_ten_thousand_entries_summary_bound(self) -> None:
        entries = scaled(10_000, minimum=100)
        path = Path(self._tmp.name) / "state" / "project_state.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "## Decisions\n\n## Facts\n"
            + "".join(f"- 2026-01-01T00:00:00+00:00 synthetic fact {number}\n" for number in range(entries))
            + "\n## Failures\n\n## Open questions\n",
            encoding="utf-8",
        )
        rendered, elapsed, peak_mib, _rss = self._measure(
            "memory.state summary", "< 5 s; <= 4096 chars; peak < 80 MiB",
            lambda: summary(path, max_chars=4_096, max_entries=30),
        )
        self.assertLessEqual(len(rendered), 4_096)
        self.assertIn(f"synthetic fact {entries - 1}", rendered)
        self.assertLess(elapsed, 5.0, f"state summary took {elapsed:.3f}s")
        self.assertLess(peak_mib, 80.0, f"state summary tracemalloc peak={peak_mib:.1f}MiB")

    def test_bench_report_one_thousand_result_files(self) -> None:
        results_dir = Path(self._tmp.name) / "bench-results"
        results_dir.mkdir(exist_ok=True)
        count = scaled(1_000, minimum=10)
        for item in range(count):
            payload = {
                "kind": "flm" if item % 2 else "llama-bench",
                "test": f"synthetic-{item}",
                "row": "prefill-npu" if item % 2 else "prefill-vulkan",
                "model": "Qwen3.5-4B",
                "engine": "npu" if item % 2 else "vulkan",
                "power_cap": "uncapped",
                "created_at": f"2026-01-01T00:{item // 60:02d}:{item % 60:02d}+00:00",
                "prefill_tok_s": 400.0 + item,
                "decode_tok_s": 18.0,
                "peak_temp_c": 70.0,
            }
            (results_dir / f"result-{item:05d}.json").write_text(json.dumps(payload), encoding="utf-8")

        def report_many() -> str:
            rows = bench_report.load_results(sorted(results_dir.glob("*.json")))
            table = bench_report.build_table(rows)
            return bench_report.render(table, bench_report.evaluate_gates(table), bench_report.decide(bench_report.evaluate_gates(table)), rows)

        rendered, elapsed, peak_mib, _rss = self._measure(
            "bench.report results", "1000 files < 15 s; peak < 80 MiB", report_many
        )
        self.assertIn("## Benchmark log", rendered)
        self.assertLess(elapsed, 15.0, f"bench report {count} files took {elapsed:.3f}s")
        self.assertLess(peak_mib, 80.0, f"bench report tracemalloc peak={peak_mib:.1f}MiB")


if __name__ == "__main__":
    unittest.main()
