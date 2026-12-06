"""Tests for WP-Q2 hybrid KV, indexer, recurrent, and PLE conv estimator."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from typing import Any

GGML_XDNA_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
HYBRID_KV_SCRIPT = SCRIPTS_DIR / "hybrid_kv.py"
COHERCER_SCRIPT = SCRIPTS_DIR / "cohercer.py"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
IQ2_M_FIXTURE = FIXTURES_DIR / "qwen4_35b_a3b_iq2_m.header.json"
IQ3_XXS_FIXTURE = FIXTURES_DIR / "qwen4_35b_a3b_iq3_xxs.header.json"

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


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


def _load_fixture_meta(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data["metadata"]


def _dense_meta(arch: str = "llama", n_layers: int = 32) -> dict[str, Any]:
    return {
        "general.architecture": arch,
        f"{arch}.block_count": n_layers,
        f"{arch}.embedding_length": 4096,
        f"{arch}.attention.head_count": 32,
        f"{arch}.attention.head_count_kv": 8,
        f"{arch}.attention.key_length": 128,
        f"{arch}.attention.value_length": 128,
    }


class HybridKvQwen4FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hkv = _load_module("hybrid_kv", HYBRID_KV_SCRIPT)
        cls.coh = _load_module("cohercer_cli", COHERCER_SCRIPT)
        with IQ2_M_FIXTURE.open("r", encoding="utf-8") as fh:
            cls.iq2_m_header = json.load(fh)
        cls.iq2_m_meta = cls.iq2_m_header["metadata"]
        cls.iq3_xxs_meta = _load_fixture_meta(IQ3_XXS_FIXTURE)

    def test_both_q0_fixtures_have_10_attn_layers(self) -> None:
        for name, meta in (("iq2_m", self.iq2_m_meta), ("iq3_xxs", self.iq3_xxs_meta)):
            with self.subTest(fixture=name):
                res = self.hkv.estimate(meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512)
                self.assertEqual(res["attn_layers"], 10)
                self.assertEqual(res["recurrent_layers"], 30)
                self.assertEqual(res["indexer_layers"], 10)
                self.assertEqual(res["ple_layers"], 1)

    def test_accepts_outer_header_dict_or_inner_metadata(self) -> None:
        outer = self.hkv.estimate(self.iq2_m_header, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512)
        inner = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512)
        self.assertEqual(outer, inner)

    def test_qwen4_kv_32k_q8_0_within_2pct(self) -> None:
        res = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512)
        expected = 10 * 2 * 512 * 1.0625 * 32768
        self.assertEqual(res["kv_bytes"], int(expected))
        self.assertLessEqual(abs(res["kv_bytes"] - expected) / expected, 0.02)

    def test_qwen4_indexer_k_only_zero_v_cache(self) -> None:
        # Settled R4 Micro-Fix #3: K-only (is_mla() -> has_v = false -> v = nullptr),
        # 10 layers * 1 head * 256 (128 * kpool_row=2) * bpe * ctx.
        res_32k_q8 = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512)
        exp_32k_q8 = 10 * 1 * 256 * 1.0625 * 32768
        self.assertEqual(res_32k_q8["indexer_bytes"], int(exp_32k_q8))
        self.assertLessEqual(abs(res_32k_q8["indexer_bytes"] - exp_32k_q8) / exp_32k_q8, 0.02)
        self.assertAlmostEqual(res_32k_q8["indexer_bytes"] / GIB, 0.0830078125, places=6)

        res_128k_q8 = self.hkv.estimate(self.iq2_m_meta, ctx=131072, kv_type="q8_0", n_seq_max=1, ubatch=512)
        exp_128k_q8 = 10 * 1 * 256 * 1.0625 * 131072
        self.assertEqual(res_128k_q8["indexer_bytes"], int(exp_128k_q8))
        self.assertAlmostEqual(res_128k_q8["indexer_bytes"] / GIB, 0.33203125, places=6)

        res_32k_f16 = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="f16", n_seq_max=1, ubatch=512)
        exp_32k_f16 = 10 * 1 * 256 * 2.0 * 32768
        self.assertEqual(res_32k_f16["indexer_bytes"], int(exp_32k_f16))
        self.assertAlmostEqual(res_32k_f16["indexer_bytes"] / GIB, 0.15625, places=6)

    def test_qwen4_recurrent_state_and_n_seq_scaling(self) -> None:
        r1 = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512)
        target_bytes = 62.8 * MIB
        self.assertLessEqual(abs(r1["recurrent_bytes"] - target_bytes) / target_bytes, 0.05)
        # Exact formula: 30 * ((4-1)*(4096 + 2*16*128) + 128*4096) * 1 * 4
        expected_r1 = 30 * (3 * 8192 + 524288) * 4
        self.assertEqual(r1["recurrent_bytes"], expected_r1)

        r4 = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=4, ubatch=512)
        self.assertEqual(r4["recurrent_bytes"], 4 * r1["recurrent_bytes"])

    def test_qwen4_ple_conv_state_formula(self) -> None:
        # llama-hparams.cpp:283-290: (ple_conv_kernel - 1) * ple_ngram_size * dsv4_hc_mult * n_embd
        # = (4 - 1) * 3 * 4 * 2048 = 73,728 floats -> 294,912 bytes at F32 for n_seq_max=1, spec_n_max=0.
        p1 = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512, spec_n_max=0)
        self.assertEqual(p1["ple_conv_bytes"], 3 * 3 * 4 * 2048 * 4)

        # Independent of ubatch; scales linearly with n_seq_max.
        p1_u128 = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=128, spec_n_max=0)
        self.assertEqual(p1_u128["ple_conv_bytes"], p1["ple_conv_bytes"])

        p4 = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=4, ubatch=512, spec_n_max=0)
        self.assertEqual(p4["ple_conv_bytes"], 4 * p1["ple_conv_bytes"])

        # With spec_n_max=3 on qwen4exp (rs_replay=True, llama-memory-recurrent.cpp:109,142-145):
        # n_pend = 4, n_win_p = (4 - 1) * 3 = 9, n_embd_p = (73728 // 9) * (9 + 4) = 8192 * 13.
        p_spec = self.hkv.estimate(self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=2, ubatch=512, spec_n_max=3)
        self.assertEqual(p_spec["ple_conv_bytes"], 8192 * (9 + 4) * 2 * 4)
        # Non-replay rollback widens rows by (1 + n_rs_seq):
        p_noreplay = self.hkv.estimate(
            self.iq2_m_meta, ctx=32768, kv_type="q8_0", n_seq_max=2, ubatch=512, spec_n_max=3, rs_replay=False,
        )
        self.assertEqual(p_noreplay["ple_conv_bytes"], 73728 * 2 * (1 + 3) * 4)

        # Replay recurrent state adds pending conv columns + spk/spv/spgb buffers.
        n_pend = 4
        expected_rec_spec = 30 * (
            (8192 * (3 + n_pend) + 524288) * 2 * 4
            + (128 * 16 + 4096 + 2 * 32) * n_pend * 2 * 4
        )
        self.assertEqual(p_spec["recurrent_bytes"], expected_rec_spec)


class HybridKvGeneralAndDenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hkv = _load_module("hybrid_kv", HYBRID_KV_SCRIPT)
        cls.coh = _load_module("cohercer_cli", COHERCER_SCRIPT)

    def test_dense_models_match_cohercer_byte_for_byte(self) -> None:
        for arch in ("llama", "gemma", "qwen2"):
            meta = _dense_meta(arch=arch, n_layers=24)
            for kv_type in ("f16", "q8_0", "q4_0"):
                for n_seq_max in (1, 4):
                    for kv_unified in (False, True):
                        with self.subTest(arch=arch, kv_type=kv_type, n_seq_max=n_seq_max, kv_unified=kv_unified):
                            got = self.hkv.estimate(
                                meta, ctx=16384, kv_type=kv_type, n_seq_max=n_seq_max,
                                ubatch=512, spec_n_max=0, kv_unified=kv_unified,
                            )
                            ref = self.coh.compute_kv_cache_bytes(
                                meta, ctx=16384, kv_type=kv_type, parallel=n_seq_max,
                                ubatch=512, kv_unified=kv_unified,
                            )
                            self.assertEqual(got["kv_bytes"], ref["bytes"])
                            self.assertEqual(got["indexer_bytes"], 0)
                            self.assertEqual(got["recurrent_bytes"], 0)
                            self.assertEqual(got["ple_conv_bytes"], 0)
                            self.assertEqual(got["attn_layers"], 24)
                            self.assertEqual(got["total_bytes"], ref["bytes"])

    def test_dense_swa_and_inkling2_loop_match_cohercer(self) -> None:
        swa_meta = _dense_meta(arch="gemma", n_layers=8)
        swa_meta["gemma.attention.sliding_window"] = 512
        swa_meta["gemma.attention.sliding_window_pattern"] = [True, True, True, False] * 2
        swa_meta["gemma.attention.key_length_swa"] = 64
        swa_meta["gemma.attention.value_length_swa"] = 64
        for kv_type in ("f16", "q8_0", "q4_0"):
            got = self.hkv.estimate(swa_meta, ctx=8192, kv_type=kv_type, n_seq_max=2, ubatch=256)
            ref = self.coh.compute_kv_cache_bytes(swa_meta, ctx=8192, kv_type=kv_type, parallel=2, ubatch=256)
            self.assertEqual(got["kv_bytes"], ref["bytes"])
            self.assertEqual(got["indexer_bytes"], 0)
            self.assertEqual(got["recurrent_bytes"], 0)
            self.assertEqual(got["ple_conv_bytes"], 0)

        loop_meta = _dense_meta(arch="inkling2_loop", n_layers=4)
        loop_meta.update({
            "inkling2_loop.loop.start": 1,
            "inkling2_loop.loop.end": 3,
            "inkling2_loop.loop.count": 3,
            "inkling2_loop.attention.head_count_kv": [2, 2, 4, 2],
            "inkling2_loop.attention.sliding_window": 10,
            "inkling2_loop.attention.sliding_window_pattern": [True, False, True, True],
        })
        got_loop = self.hkv.estimate(loop_meta, ctx=1024, kv_type="f16", n_seq_max=1, ubatch=246)
        ref_loop = self.coh.compute_kv_cache_bytes(loop_meta, ctx=1024, kv_type="f16", parallel=1, ubatch=246)
        self.assertEqual(got_loop["kv_bytes"], ref_loop["bytes"])
        self.assertEqual(got_loop["attn_layers"], ref_loop["slots"])

    def test_full_attention_interval_fallback_and_quantized_kv_types(self) -> None:
        # Remove attention.recurrent_layers so full_attention_interval=4 takes effect
        # across 40 trunk layers (plus 1 NextN layer excluded from trunk).
        meta = {
            "general.architecture": "qwen35moe",
            "qwen35moe.block_count": 41,
            "qwen35moe.nextn_predict_layers": 1,
            "qwen35moe.embedding_length": 2048,
            "qwen35moe.attention.head_count": 16,
            "qwen35moe.attention.head_count_kv": 2,
            "qwen35moe.attention.key_length": 256,
            "qwen35moe.attention.value_length": 256,
            "qwen35moe.full_attention_interval": 4,
            "qwen35moe.ssm.conv_kernel": 4,
            "qwen35moe.ssm.state_size": 128,
            "qwen35moe.ssm.group_count": 16,
            "qwen35moe.ssm.time_step_rank": 32,
            "qwen35moe.ssm.inner_size": 4096,
        }
        res_q8 = self.hkv.estimate(meta, ctx=32768, kv_type="q8_0", n_seq_max=1, ubatch=512)
        res_f16 = self.hkv.estimate(meta, ctx=32768, kv_type="f16", n_seq_max=1, ubatch=512)
        res_q4 = self.hkv.estimate(meta, ctx=32768, kv_type="q4_0", n_seq_max=1, ubatch=512)

        self.assertEqual(res_q8["attn_layers"], 10)
        self.assertEqual(res_q8["recurrent_layers"], 30)
        self.assertEqual(res_q8["indexer_bytes"], 0)
        self.assertEqual(res_q8["ple_conv_bytes"], 0)
        self.assertEqual(res_f16["kv_bytes"], 10 * 32768 * 2 * 512 * 2)
        self.assertEqual(res_q8["kv_bytes"], int(10 * 32768 * 2 * 512 * (34 / 32)))
        self.assertEqual(res_q4["kv_bytes"], int(10 * 32768 * 2 * 512 * (18 / 32)))
        # Recurrent state is always F32 regardless of KV quant type.
        self.assertEqual(res_q8["recurrent_bytes"], res_f16["recurrent_bytes"])
        self.assertEqual(res_q8["recurrent_bytes"], res_q4["recurrent_bytes"])

    def test_invalid_inputs_raise_value_error(self) -> None:
        meta = _dense_meta()
        with self.assertRaises(ValueError):
            self.hkv.estimate(meta, ctx=1024, kv_type="iq4_nl", n_seq_max=1, ubatch=512)
        with self.assertRaises(ValueError):
            self.hkv.estimate(meta, ctx=0, kv_type="q8_0", n_seq_max=1, ubatch=512)
        with self.assertRaises(ValueError):
            self.hkv.estimate({"general.architecture": "llama"}, ctx=1024, kv_type="q8_0", n_seq_max=1, ubatch=512)


if __name__ == "__main__":
    unittest.main()
