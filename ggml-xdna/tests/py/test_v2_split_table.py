"""WP-08 tests: the v2 in-wave co-execution split-table generator.

Plan: ggml-xdna/docs/v2_parallel_cohercer_plan_r2.md sections 3.1, 3.4 and 5.

Everything here is stdlib-only (the plan's Python suite runs under
``python3 -m unittest``; pytest is not installed) and touches no hardware.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
FIXTURES = PY_DIR / "fixtures"
SCRIPT = SCRIPTS_DIR / "v2_split_table.py"

STATS_OK = FIXTURES / "v2_stats_qwen27b.json"
CO_OK = FIXTURES / "v2_co_rates_cpu.json"
STATS_EDGE = FIXTURES / "v2_stats_edge_cases.json"
CO_EDGE = FIXTURES / "v2_co_rates_edge_cases.json"

# The exact table the qwen27b fixture pair produces. Kept here rather than in a
# fixture so the golden output and its assertions stay in one place.
#
# npu_ns_per_row = us*1000*2*N*K/flops, and flops == 2*512*N*K*dispatches for
# every row of that fixture, so each rate is exactly us*1000/(512*dispatches).
EXPECTED_TSV = """\
# ggml-xdna v2 co-execution split table (WP-08, plan r2 section 3.1)
# columns: <dtype> <N> <K> <npu_ns_per_row> <co_ns_per_row>
# dtype: ggml_type_name(); rates: wall ns per token row; last duplicate wins
# engine: cpu

bf16 2560 2560 1500 26200
f16 4096 4096 2000 67100
q4_K 4096 4096 18666.666667 34600
q4_K 12288 4096 33549.031576 138400
q6_K 4096 11008 33637.152778 123500
q6_K 4096 14336 33599.934896 160900
"""


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _SplitTableModuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load_module("v2_split_table", SCRIPT)


class DtypeSpellingTest(_SplitTableModuleTest):
    """The stats writer's key dtype is t1_dtype_tag(), not ggml_type_name()."""

    def test_stats_tags_map_to_ggml_names(self) -> None:
        # src/xdna-exec.cpp:442-451 is the whole tag set; :1855 assigns rec.dtype
        # from it and :115 builds the key.
        self.assertEqual(
            dict(self.m.STATS_TO_GGML_DTYPE),
            {
                "q4k": "q4_K",
                "q5k": "q5_K",
                "q6k": "q6_K",
                "bf16": "bf16",
                "f16": "f16",
            },
        )
        for tag, name in self.m.STATS_TO_GGML_DTYPE.items():
            self.assertEqual(self.m.stats_dtype_to_ggml(tag), name)
            self.assertIn(name, self.m.GGML_TYPE_NAMES)

    def test_already_ggml_names_round_trip(self) -> None:
        for name in ("q4_K", "q6_K", "bf16", "f16"):
            self.assertEqual(self.m.stats_dtype_to_ggml(name), name)

    def test_unknown_dtype_is_none(self) -> None:
        for bad in ("q4k_fm", "q9_Z", "gguf", "", "  ", None, 7):
            self.assertIsNone(self.m.stats_dtype_to_ggml(bad))

    def test_stats_key_parsing(self) -> None:
        self.assertEqual(self.m.parse_stats_key("q4k_n12288_k4096"), ("q4_K", 12288, 4096))
        self.assertEqual(self.m.parse_stats_key("bf16_n2560_k2560"), ("bf16", 2560, 2560))
        for bad in ("q4k_12288_4096", "q4k_n12288", "n1_k1", "q4k_n0_k4096"):
            with self.assertRaises(self.m.SplitTableError):
                self.m.parse_stats_key(bad)


class NpuRateTest(_SplitTableModuleTest):
    """Plan section 3.4: npu_ns_per_row = us*1000*2*N*K/flops."""

    def test_formula_matches_hand_computation(self) -> None:
        # 800000 us over 48 dispatches of 2*512*12288*4096 flops each.
        flops = 48 * 2 * 512 * 12288 * 4096
        rate = self.m.npu_ns_per_row(800000, flops, 12288, 4096)
        self.assertAlmostEqual(rate, 800000 * 1e3 / (48 * 512), delta=1e-3)

    def test_single_dispatch_is_wall_div_m(self) -> None:
        # One dispatch, M=512 rows: the rate is the dispatch's wall time per row.
        flops = 2 * 512 * 12288 * 4096
        self.assertAlmostEqual(self.m.npu_ns_per_row(800000, flops, 12288, 4096), 800000e3 / 512)

    def test_rejects_zero_flops(self) -> None:
        with self.assertRaises(self.m.SplitTableError):
            self.m.npu_ns_per_row(1, 0, 4096, 4096)


class JoinTest(_SplitTableModuleTest):
    def setUp(self) -> None:
        self.stats = self.m.parse_stats(self.m.load_json(str(STATS_OK)))
        self.rates, _ = self.m.parse_co_rates(self.m.load_json(str(CO_OK)))
        self.rows, self.warnings = self.m.build_split_rows(self.stats, self.rates)

    def test_every_shape_joins(self) -> None:
        self.assertEqual(len(self.rows), 6)
        self.assertEqual([w.code for w in self.warnings], [])

    def test_rows_are_sorted_by_dtype_then_n_then_k(self) -> None:
        keys = [(r.dtype, r.n, r.k) for r in self.rows]
        self.assertEqual(keys, sorted(keys))

    def test_rates_are_positive(self) -> None:
        for row in self.rows:
            self.assertGreater(row.npu_ns_per_row, 0.0)
            self.assertGreater(row.co_ns_per_row, 0.0)
            self.assertTrue(math.isfinite(row.npu_ns_per_row))

    def test_shape_missing_on_co_side_is_dropped_with_warning(self) -> None:
        rates = dict(self.rates)
        del rates[("q4_K", 4096, 4096)]
        rows, warnings = self.m.build_split_rows(self.stats, rates)
        self.assertNotIn(("q4_K", 4096, 4096), [(r.dtype, r.n, r.k) for r in rows])
        self.assertIn("missing_co_rate", [w.code for w in warnings])

    def test_shape_missing_on_npu_side_is_dropped_with_warning(self) -> None:
        rates = dict(self.rates)
        rates[("q4_K", 16384, 4096)] = 1.0
        rows, warnings = self.m.build_split_rows(self.stats, rates)
        self.assertEqual(len(rows), 6)
        self.assertIn("missing_stats", [w.code for w in warnings])

    def test_zero_flops_is_dropped_with_warning(self) -> None:
        stats = dict(self.stats)
        stats[("q4_K", 4096, 4096)] = self.m.StatsSample(flops=0, us=500)
        rows, warnings = self.m.build_split_rows(stats, self.rates)
        self.assertNotIn(("q4_K", 4096, 4096), [(r.dtype, r.n, r.k) for r in rows])
        self.assertIn("zero_flops", [w.code for w in warnings])

    def test_zero_us_is_dropped_with_warning(self) -> None:
        # us is integer-truncated ns/1000 in the writer, so < 1 ms dumps as 0.
        stats = dict(self.stats)
        stats[("q4_K", 4096, 4096)] = self.m.StatsSample(flops=412316860416, us=0)
        rows, warnings = self.m.build_split_rows(stats, self.rates)
        self.assertNotIn(("q4_K", 4096, 4096), [(r.dtype, r.n, r.k) for r in rows])
        self.assertIn("zero_us", [w.code for w in warnings])

    def test_empty_join_is_not_an_error_here(self) -> None:
        rows, warnings = self.m.build_split_rows(self.stats, {})
        self.assertEqual(rows, [])
        self.assertEqual(len(warnings), 6)


class RenderTest(_SplitTableModuleTest):
    def test_fixture_round_trip(self) -> None:
        stats = self.m.parse_stats(self.m.load_json(str(STATS_OK)))
        rates, _ = self.m.parse_co_rates(self.m.load_json(str(CO_OK)))
        rows, _ = self.m.build_split_rows(stats, rates)
        text = self.m.render_tsv(rows, engine="cpu")

        self.assertEqual(text, EXPECTED_TSV)

        # And the rendered table parses back to the same values.
        reparsed = {r[:3]: r for r in self.m.parse_tsv(text)}
        self.assertEqual(sorted(reparsed), sorted(r[:3] for r in rows))
        for row in rows:
            back = reparsed[(row.dtype, row.n, row.k)]
            self.assertAlmostEqual(back.npu_ns_per_row, row.npu_ns_per_row, places=4)
            self.assertAlmostEqual(back.co_ns_per_row, row.co_ns_per_row, places=4)

    def test_engine_comment_is_sanitised(self) -> None:
        rows = [self.m.SplitRow("q4_K", 4096, 4096, 1000.0, 2000.0)]
        text = self.m.render_tsv(rows, engine="a\nb")
        self.assertIn("# engine: a b\n", text)
        self.assertEqual(len(text.splitlines()), 6)

    def test_rate_formatting_is_plain_decimal(self) -> None:
        rows = [self.m.SplitRow("q4_K", 4096, 4096, 1000.0, 0.0004)]
        data = [
            line
            for line in self.m.render_tsv(rows).splitlines()
            if line.strip() and not line.startswith("#")
        ]
        self.assertEqual(len(data), 1)
        fields = data[0].split()
        self.assertEqual(fields[:3], ["q4_K", "4096", "4096"])
        for field in fields[3:]:
            self.assertNotIn("e", field.lower())
            self.assertGreater(float(field), 0.0)


class LoaderContractTest(_SplitTableModuleTest):
    """render_tsv output must satisfy SplitTable::load_tsv (plan section 3.1)."""

    def _valid(self) -> str:
        return self.m.render_tsv(
            [self.m.SplitRow("q6_K", 4096, 11008, 33637.15, 123500.0)], engine="vulkan"
        )

    def test_good_table(self) -> None:
        rows = self.m.parse_tsv(self._valid())
        self.assertEqual([(r.dtype, r.n, r.k) for r in rows], [("q6_K", 4096, 11008)])

    def test_blank_lines_and_comments(self) -> None:
        text = "# top\n\n  # indented\n\nq4_K 1 1 1.5 2.5\n\n"
        self.assertEqual(len(self.m.parse_tsv(text)), 1)

    def test_trailing_comment_on_a_row(self) -> None:
        rows = self.m.parse_tsv("q4_K 8 8 1 2 # note\n")
        self.assertEqual(rows[0].n, 8)

    def test_malformed_lines_rejected(self) -> None:
        bad = [
            "q4_K 8 8 1",
            "q4_K 8 8 1 2 3",
            "q4_K eight 8 1 2",
            "q4_K 8 8 one 2",
            "q4k 8 8 1 2",
            "q4_K 0 8 1 2",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(self.m.SplitTableError):
                    self.m.parse_tsv(text)

    def test_non_positive_rates_rejected(self) -> None:
        for text in ("q4_K 8 8 0 2", "q4_K 8 8 1 0", "q4_K 8 8 -1 2", "q4_K 8 8 1 -2"):
            with self.subTest(text=text):
                with self.assertRaises(self.m.SplitTableError):
                    self.m.parse_tsv(text)

    def test_duplicate_keys_last_wins(self) -> None:
        rows = self.m.parse_tsv("q4_K 8 8 1 2\nq4_K 8 8 3 4\n")
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0].npu_ns_per_row, rows[0].co_ns_per_row), (3.0, 4.0))


class CoRatesParsingTest(_SplitTableModuleTest):
    def test_edge_fixture_drops_unusable_entries(self) -> None:
        doc = self.m.load_json(str(CO_EDGE))
        rates, warnings = self.m.parse_co_rates(doc)
        codes = sorted(w.code for w in warnings)
        self.assertEqual(
            codes,
            ["co_dtype_unknown", "co_rate_duplicate", "co_rate_invalid"],
        )
        # Last duplicate wins: 900.0, not 1000.0.
        self.assertEqual(rates[("q4_K", 12288, 4096)], 900.0)
        self.assertEqual(self.m.co_engine(doc), "vulkan")

    def test_duplicate_warning_names_the_values(self) -> None:
        doc = {
            "shapes": [
                {"dtype": "q5_K", "n": 4, "k": 4, "ns_per_row": 10.0},
                {"dtype": "q5_K", "n": 4, "k": 4, "ns_per_row": 20.0},
            ]
        }
        rates, warnings = self.m.parse_co_rates(doc)
        self.assertEqual(rates[("q5_K", 4, 4)], 20.0)
        self.assertEqual([w.code for w in warnings], ["co_rate_duplicate"])

    def test_structural_errors_raise(self) -> None:
        bad = [
            {},
            {"shapes": {}},
            {"shapes": [7]},
            {"shapes": [{"dtype": "", "n": 1, "k": 1, "ns_per_row": 1}]},
            {"shapes": [{"dtype": "q4_K", "n": 0, "k": 1, "ns_per_row": 1}]},
            {"shapes": [{"dtype": "q4_K", "n": 1, "k": 1}]},
            {"shapes": [{"dtype": "q4_K", "n": 1, "k": 1, "ns_per_row": "fast"}]},
            {"shapes": [{"dtype": "q4_K", "n": 1, "k": 1, "ns_per_row": float("inf")}]},
        ]
        for doc in bad:
            with self.subTest(doc=doc):
                with self.assertRaises(self.m.SplitTableError):
                    self.m.parse_co_rates(doc)

    def test_stats_document_errors_raise(self) -> None:
        bad = [
            [],
            {},
            {"per_shape": []},
            {"per_shape": {"q4k_n1_k1": []}},
            {"per_shape": {"q4k_n1_k1": {"flops": -1, "us": 1}}},
            {"per_shape": {"q9_n1_k1": {"flops": 1, "us": 1}}},
        ]
        for doc in bad:
            with self.subTest(doc=doc):
                with self.assertRaises(self.m.SplitTableError):
                    self.m.parse_stats(doc)


class EdgeFixtureJoinTest(_SplitTableModuleTest):
    def test_edge_pair_yields_only_usable_rows(self) -> None:
        stats = self.m.parse_stats(self.m.load_json(str(STATS_EDGE)))
        rates, co_warnings = self.m.parse_co_rates(self.m.load_json(str(CO_EDGE)))
        rows, warnings = self.m.build_split_rows(stats, rates)
        keys = [(r.dtype, r.n, r.k) for r in rows]
        self.assertEqual(
            keys,
            [("bf16", 2560, 2560), ("q4_K", 12288, 4096)],
        )
        codes = [w.code for w in warnings]
        self.assertIn("zero_flops", codes)   # q4_K 4096x4096
        self.assertIn("zero_us", codes)      # q6_K 4096x11008
        self.assertIn("missing_co_rate", codes)  # q5_K 8192x2560
        self.assertIn("missing_stats", codes)    # q4_K 14336x14336
        self.assertEqual([w.code for w in co_warnings].count("co_rate_duplicate"), 1)
        self.assertGreater(len(warnings), 0)


class CliTest(_SplitTableModuleTest):
    def test_cli_writes_a_loadable_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "split.tsv"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--stats",
                    str(STATS_OK),
                    "--co-rates",
                    str(CO_OK),
                    "--out",
                    str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertEqual(out.read_text(encoding="utf-8"), EXPECTED_TSV)
            self.assertEqual(len(self.m.parse_tsv(out.read_text(encoding="utf-8"))), 6)
            # Atomic write leaves no temp files behind.
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["split.tsv"])

    def test_cli_prints_warnings_for_the_edge_pair(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--stats",
                str(STATS_EDGE),
                "--co-rates",
                str(CO_EDGE),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("warning[zero_flops]", result.stderr)
        self.assertIn("warning[zero_us]", result.stderr)
        self.assertIn("warning[co_rate_duplicate]", result.stderr)
        self.assertIn("q4_K 12288 4096", result.stdout)

    def test_cli_quiet_suppresses_warnings(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--stats",
                str(STATS_EDGE),
                "--co-rates",
                str(CO_EDGE),
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")

    def test_cli_no_overlap_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            co = Path(tmp) / "co.json"
            co.write_text(
                json.dumps({"shapes": [{"dtype": "q4_K", "n": 1, "k": 1, "ns_per_row": 1.0}]}),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--stats",
                    str(STATS_OK),
                    "--co-rates",
                    str(co),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("no shape has both", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_cli_bad_json_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--stats", str(broken), "--co-rates", str(CO_OK)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("invalid JSON", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_cli_reads_stdin(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--stats", "-", "--co-rates", str(CO_OK)],
            input=STATS_OK.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(result.stdout, EXPECTED_TSV)


class FixtureIntegrityTest(_SplitTableModuleTest):
    def test_stats_fixtures_are_schema_v1(self) -> None:
        for path in (STATS_OK, STATS_EDGE):
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["schema"], "ggml-xdna-stats-v1", msg=path.name)
            self.assertIn("per_shape", doc, msg=path.name)

    def test_fixture_keys_use_stats_writer_spelling(self) -> None:
        for path in (STATS_OK, STATS_EDGE):
            doc = json.loads(path.read_text(encoding="utf-8"))
            for key in doc["per_shape"]:
                self.assertNotIn("_K", key, msg=f"{path.name}:{key}")
                self.m.parse_stats_key(key)

    def test_flops_match_the_documented_formula(self) -> None:
        # flops sums 2*M*N*K over dispatches; with M=512 here it is exact.
        doc = json.loads(STATS_OK.read_text(encoding="utf-8"))
        for key, entry in doc["per_shape"].items():
            dtype, n, k = self.m.parse_stats_key(key)
            self.assertEqual(entry["flops"], 2 * 512 * n * k * entry["dispatches"], msg=key)
            self.assertIn(dtype, self.m.GGML_TYPE_NAMES)

    def test_expected_tsv_is_loadable(self) -> None:
        expected = self.m.parse_tsv(EXPECTED_TSV)
        self.assertEqual(len(expected), 6)
        for row in expected:
            self.assertGreater(row.npu_ns_per_row, 0.0)
            self.assertGreater(row.co_ns_per_row, 0.0)


if __name__ == "__main__":
    unittest.main()
