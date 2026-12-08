"""Offline unit tests for WP-Q0: ``scripts/gguf_remote_header.py`` and Qwen4 fixtures.

Pure stdlib ``unittest``, completely offline: HTTP Range fetches are tested
against a mocked ``urllib.request.urlopen`` using tiny synthetic GGUF headers,
and both committed Qwen4-35B-A3B header fixtures (IQ2_M and IQ3_XXS) are
validated for schema, metadata preservation, and exact byte accounting.
"""

from __future__ import annotations

import ast
import email.message
import importlib.util
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import urllib.error

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
FIXTURES_DIR = PY_DIR / "fixtures"
REMOTE_HEADER_SCRIPT = SCRIPTS_DIR / "gguf_remote_header.py"
IQ2_M_FIXTURE = FIXTURES_DIR / "qwen4_35b_a3b_iq2_m.header.json"
IQ3_XXS_FIXTURE = FIXTURES_DIR / "qwen4_35b_a3b_iq3_xxs.header.json"

GIB = 1024 ** 3
F32, Q4_0, Q8_0, IQ4_NL = 0, 2, 8, 20


def _load_remote_header():
    name = "gguf_remote_header"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REMOTE_HEADER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {REMOTE_HEADER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_val(val: object) -> tuple[int, bytes]:
    if isinstance(val, bool):
        return 7, struct.pack("<?", val)
    if isinstance(val, int):
        return 4, struct.pack("<I", val)
    if isinstance(val, str):
        return 8, _gguf_str(val)
    if isinstance(val, list):
        elem_type = _gguf_val(val[0])[0]
        body = b"".join(_gguf_val(item)[1] for item in val)
        return 9, struct.pack("<IQ", elem_type, len(val)) + body
    raise TypeError(type(val))


def _build_synthetic_gguf(metadata: dict, tensors: list[tuple[str, int, list[int]]]) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, val in metadata.items():
        vtype, body = _gguf_val(val)
        out += _gguf_str(key) + struct.pack("<I", vtype) + body
    for name, type_id, dims in tensors:
        out += _gguf_str(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", type_id, 0)
    return bytes(out)


class _FakeHttpResponse:
    """Minimal context-managed HTTP response backed by an in-memory BytesIO."""

    def __init__(
        self,
        body: bytes,
        *,
        status: int = 206,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        msg = email.message.Message()
        for k, v in (headers or {}).items():
            msg[k] = v
        self.headers = msg
        self.closed = False

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def getcode(self) -> int:
        return self.status

    def close(self) -> None:
        if not self.closed:
            self._buf.close()
            self.closed = True

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class TestScriptHygiene(unittest.TestCase):
    def test_stdlib_only_imports(self):
        source = REMOTE_HEADER_SCRIPT.read_text(encoding="utf-8")
        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported <= sys.stdlib_module_names, f"Non-stdlib imports: {imported - sys.stdlib_module_names}")


class TestRemoteHeaderFetch(unittest.TestCase):
    def setUp(self):
        self.mod = _load_remote_header()
        self.sample_meta = {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 80,
            "qwen4exp.attention.recurrent_layers": [i % 4 != 3 for i in range(80)],
            "qwen4exp.attention.compress_ratios": [0 if i % 4 != 3 else 4 for i in range(80)],
            "qwen4exp.ple.conv_kernel": 4,
            "tokenizer.ggml.tokens": ["a", "b", "c"],
            "tokenizer.ggml.model": "gpt2",
        }
        self.sample_tensors = [
            ("per_layer_token_embd.weight", IQ4_NL, [128, 32]),
            ("token_embd.weight", Q8_0, [64, 16]),
            ("blk.0.ffn_up_exps.weight", Q4_0, [32, 16, 4]),
            ("blk.0.ffn_down_exps.weight", Q4_0, [32, 16, 4]),
            ("blk.40.ffn_gate_exps.weight", Q4_0, [32, 16, 4]),
            ("blk.40.attn_norm.weight", F32, [64]),
        ]
        self.raw_header = _build_synthetic_gguf(self.sample_meta, self.sample_tensors)

    def test_single_range_fetch_strips_tokenizer_and_summarizes(self):
        seen_requests = []

        def fake_urlopen(req, timeout=None):
            seen_requests.append((req, timeout))
            return _FakeHttpResponse(
                self.raw_header,
                status=206,
                headers={"Content-Range": f"bytes 0-{len(self.raw_header) - 1}/9876543210"},
            )

        url = "https://example.invalid/repo/model-00001-of-00002.gguf"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "nested" / "out.json"
            with mock.patch.object(self.mod.urllib.request, "urlopen", side_effect=fake_urlopen):
                rc = self.mod.main([url, "--max-bytes", "65536", "--out", str(out_json)])
            self.assertEqual(rc, 0)
            doc = json.loads(out_json.read_text(encoding="utf-8"))

        self.assertEqual(len(seen_requests), 1)
        req, _timeout = seen_requests[0]
        hdrs = {k.lower(): v for k, v in req.header_items()}
        self.assertEqual(hdrs.get("range"), "bytes=0-65535")
        self.assertEqual(hdrs.get("user-agent"), "ggml-xdna-header-probe/1.0")
        self.assertEqual(hdrs.get("accept-encoding"), "identity")
        self.assertNotIn("authorization", hdrs)
        self.assertNotIn("cookie", hdrs)

        self.assertEqual(doc["source_url"], url)
        self.assertEqual(doc["max_bytes"], 65536)
        self.assertEqual(doc["fetched_bytes"], len(self.raw_header))
        self.assertFalse(any(k.startswith("tokenizer.") for k in doc["metadata"]))
        self.assertEqual(len(doc["metadata"]["qwen4exp.attention.recurrent_layers"]), 80)
        self.assertEqual(len(doc["metadata"]["qwen4exp.attention.compress_ratios"]), 80)
        self.assertEqual(doc["metadata"]["qwen4exp.ple.conv_kernel"], 4)
        self.assertEqual(len(doc["tensors"]), len(self.sample_tensors))

        # Byte check:
        # per_layer_token_embd: 32 * (128/32)*18 = 2304
        # token_embd: 16 * (64/32)*34 = 1088
        # 3 expert tensors (q4_0 [32,16,4]): 3 * (16*4 * 18) = 3456
        # blk.40.attn_norm (f32 [64]): 256
        s = doc["summary"]
        self.assertEqual(s["ple_bytes"], 2304)
        self.assertEqual(s["expert_bytes"], 3456)
        self.assertEqual(s["blk40_mtp_bytes"], 1152 + 256)
        self.assertEqual(s["total_weight_bytes"], 2304 + 1088 + 3456 + 256)
        self.assertEqual(s["non_ple_bytes"], 1088 + 3456 + 256)
        self.assertEqual(s["non_ple_without_blk40_bytes"], 1088 + 2304)
        self.assertEqual(s["expert_type_histogram"], {"q4_0": 3})
        self.assertEqual(s["remote_file_size_bytes"], 9876543210)

    def test_truncated_header_fails_without_retry(self):
        truncated = self.raw_header[: len(self.raw_header) // 2]
        calls = 0

        def fake_urlopen(req, timeout=None):
            nonlocal calls
            calls += 1
            return _FakeHttpResponse(
                truncated,
                status=206,
                headers={"Content-Range": f"bytes 0-{len(truncated) - 1}/999999999"},
            )

        with mock.patch.object(self.mod.urllib.request, "urlopen", side_effect=fake_urlopen):
            with self.assertRaises(self.mod.RemoteHeaderError) as ctx:
                self.mod.fetch_remote_gguf_header("https://example.invalid/big.gguf", max_bytes=len(truncated))

        self.assertEqual(calls, 1)
        self.assertIn("refusing to retry", str(ctx.exception))

    def test_server_ignoring_range_with_200_and_oversized_content_length_fails(self):
        calls = 0

        def fake_urlopen(req, timeout=None):
            nonlocal calls
            calls += 1
            return _FakeHttpResponse(
                self.raw_header,
                status=200,
                headers={"Content-Length": "1073741824"},
            )

        with mock.patch.object(self.mod.urllib.request, "urlopen", side_effect=fake_urlopen):
            with self.assertRaises(self.mod.RemoteHeaderError) as ctx:
                self.mod.fetch_remote_gguf_header("https://example.invalid/huge.gguf", max_bytes=4096)

        self.assertEqual(calls, 1)
        self.assertIn("ignored Range", str(ctx.exception))

    def test_http_error_closes_response_cleanly_without_retry(self):
        calls = 0

        def fake_urlopen(req, timeout=None):
            nonlocal calls
            calls += 1
            fp = io.BytesIO(b"range not satisfiable")
            raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", email.message.Message(), fp)

        with mock.patch.object(self.mod.urllib.request, "urlopen", side_effect=fake_urlopen):
            with self.assertRaises(self.mod.RemoteHeaderError) as ctx:
                self.mod.fetch_remote_gguf_header("https://example.invalid/missing.gguf", max_bytes=4096)

        self.assertEqual(calls, 1)
        self.assertIn("416", str(ctx.exception))

    def test_rejects_non_http_url(self):
        with self.assertRaises(self.mod.RemoteHeaderError):
            self.mod.fetch_remote_gguf_header("file:///etc/passwd", max_bytes=1024)


class TestQwen4HeaderFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.iq2_m = json.loads(IQ2_M_FIXTURE.read_text(encoding="utf-8"))
        cls.iq3_xxs = json.loads(IQ3_XXS_FIXTURE.read_text(encoding="utf-8"))

    def _assert_common_qwen4_header(self, doc: dict) -> None:
        self.assertEqual(
            set(doc.keys()),
            {"source_url", "max_bytes", "fetched_bytes", "metadata", "tensors", "summary"},
        )
        meta = doc["metadata"]
        tensors = doc["tensors"]

        self.assertEqual(meta.get("general.architecture"), "qwen4exp")
        self.assertEqual(meta.get("qwen4exp.block_count"), 41)
        self.assertEqual(len(tensors), 912)
        self.assertFalse(any(k.startswith("tokenizer.") for k in meta))

        # 40 main blocks + 1 MTP block (blk.40) => 41 entries in per-layer arrays
        rec = meta.get("qwen4exp.attention.recurrent_layers")
        comp = meta.get("qwen4exp.attention.compress_ratios")
        self.assertIsInstance(rec, list)
        self.assertIsInstance(comp, list)
        self.assertEqual(len(rec), 41)
        self.assertEqual(len(comp), 41)
        self.assertEqual(sum(1 for x in rec[:40] if x), 30)
        self.assertEqual(sum(1 for x in rec[:40] if not x), 10)
        self.assertEqual(meta.get("qwen4exp.ple.conv_kernel"), 4)
        self.assertEqual(meta.get("qwen4exp.ple.layers"), [1])
        self.assertEqual(meta.get("qwen4exp.ple.ngram_size"), 3)
        self.assertEqual(meta.get("qwen4exp.ple.heads_per_ngram"), 8)

    def test_iq2_m_fixture(self):
        self._assert_common_qwen4_header(self.iq2_m)
        tensors = {t["name"]: t for t in self.iq2_m["tensors"]}
        ple = tensors["per_layer_token_embd.weight"]
        self.assertEqual(ple["type"], "iq4_nl")
        self.assertEqual(ple["nbytes"], 11520258048)

        s = self.iq2_m["summary"]
        self.assertEqual(s["ple_bytes"], 11520258048)
        self.assertEqual(s["total_weight_bytes"], 25512402432)
        self.assertAlmostEqual(s["total_weight_bytes"] / GIB, 23.76, places=2)
        self.assertEqual(s["non_ple_bytes"], 13992144384)
        self.assertAlmostEqual(s["non_ple_bytes"] / GIB, 13.03, places=2)
        self.assertEqual(s["non_ple_without_blk40_bytes"], 13505352192)
        self.assertEqual(s["blk40_mtp_bytes"], 486792192)
        self.assertEqual(s["expert_bytes"], 11412701184)
        self.assertEqual(
            s["expert_type_histogram"],
            {"iq2_s": 100, "iq3_s": 18, "iq4_xs": 2, "q4_0": 3},
        )
        self.assertEqual(s["remote_file_size_bytes"], 25523409184)

    def test_iq3_xxs_fixture(self):
        self._assert_common_qwen4_header(self.iq3_xxs)
        tensors = {t["name"]: t for t in self.iq3_xxs["tensors"]}
        ple = tensors["per_layer_token_embd.weight"]
        self.assertEqual(ple["type"], "iq4_nl")
        self.assertEqual(ple["nbytes"], 11520258048)

        s = self.iq3_xxs["summary"]
        self.assertEqual(s["ple_bytes"], 11520258048)
        self.assertEqual(s["total_weight_bytes"], 27908988416)
        self.assertAlmostEqual(s["total_weight_bytes"] / GIB, 25.99, places=2)
        self.assertEqual(s["non_ple_bytes"], 16388730368)
        self.assertAlmostEqual(s["non_ple_bytes"] / GIB, 15.26, places=2)
        self.assertEqual(s["non_ple_without_blk40_bytes"], 15901938176)
        self.assertEqual(s["blk40_mtp_bytes"], 486792192)
        self.assertEqual(s["expert_bytes"], 13631488000)
        self.assertEqual(
            s["expert_type_histogram"],
            {"iq3_xxs": 100, "iq4_xs": 18, "q4_0": 3, "q4_k": 1, "q5_k": 1},
        )
        self.assertEqual(s["remote_file_size_bytes"], 27919995168)

    def test_tensor_json_schema_unchanged(self):
        mod = _load_remote_header()
        body = _build_synthetic_gguf(
            {"general.architecture": "qwen4exp"},
            [("output.weight", F32, [4, 8])],
        )
        fake = _FakeHttpResponse(
            body,
            status=206,
            headers={"Content-Range": f"bytes 0-{len(body) - 1}/{len(body)}"},
        )
        with mock.patch("urllib.request.urlopen", return_value=fake):
            payload = mod.fetch_remote_gguf_header("https://example.invalid/model.gguf", max_bytes=4096)

        self.assertNotIn("data_offset", payload)
        self.assertEqual(len(payload["tensors"]), 1)
        self.assertEqual(
            set(payload["tensors"][0].keys()),
            {"name", "dims", "type_id", "type", "nbytes"},
        )


if __name__ == "__main__":
    unittest.main()
