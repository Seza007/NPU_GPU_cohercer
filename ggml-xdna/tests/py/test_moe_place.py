"""Tests for the llama.cpp v2 MoE placement model (``scripts/moe_place.py``).

The Qwen4 cases use the committed Q0 remote-header fixtures (metadata and the
tensor info table only; no weight data is ever touched).  The Inkling case
writes a tiny synthetic GGUF header and compares against the legacy
``cohercer.place_moe_tensors`` oracle.

The helpers below are copied from ``test_moe_preflight.py`` on purpose: this
module stays self-contained and never imports across test modules.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

GGML_XDNA_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
COHERCER_SCRIPT = SCRIPTS_DIR / "cohercer.py"
MOE_PLACE_SCRIPT = SCRIPTS_DIR / "moe_place.py"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
IQ2_M_FIXTURE = FIXTURES_DIR / "qwen4_35b_a3b_iq2_m.header.json"
IQ3_XXS_FIXTURE = FIXTURES_DIR / "qwen4_35b_a3b_iq3_xxs.header.json"

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
F32, Q8_0, Q4_K, Q6_K, Q2_K = 0, 8, 12, 14, 10

POOLS = (
    "vulkan0",
    "vulkan_host",
    "xdna_host_pinned",
    "cpu_repack_anon",
    "cpu_anon",
    "cpu_file",
    "lazy_file",
    "hot_cpu_file",
)

_X86_NO_AVX512 = "processor\t: 0\nmodel name\t: synthetic\nflags\t\t: fpu vme avx2 avx512_other\n"
_X86_AVX512 = "processor\t: 0\nmodel name\t: synthetic\nflags\t\t: fpu vme avx2 avx512f avx512vl\n"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(val: object) -> tuple[int, bytes]:
    if isinstance(val, bool):
        return 7, struct.pack("<?", val)
    if isinstance(val, int):
        return 4, struct.pack("<I", val)
    if isinstance(val, str):
        return 8, _str(val)
    if isinstance(val, list):
        elem_type = _value(val[0])[0]
        body = b"".join(_value(item)[1] for item in val)
        return 9, struct.pack("<IQ", elem_type, len(val)) + body
    raise TypeError(type(val))


def _write_gguf(path: Path, metadata: dict, tensors: list[tuple[str, int, list[int]]]) -> Path:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, val in metadata.items():
        vtype, body = _value(val)
        out += _str(key) + struct.pack("<I", vtype) + body
    for name, type_id, dims in tensors:
        out += _str(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", type_id, 0)
    path.write_bytes(bytes(out))
    return path


def _inkling_kv_metadata() -> dict:
    a = "inkling2_loop"
    return {
        "general.architecture": a,
        f"{a}.block_count": 24,
        f"{a}.embedding_length": 2304,
        f"{a}.attention.head_count": [24] * 24,
        f"{a}.attention.head_count_kv": [8] * 24,
        f"{a}.attention.key_length": 128,
        f"{a}.attention.value_length": 128,
        f"{a}.attention.sliding_window": 1024,
        f"{a}.attention.sliding_window_pattern": [i % 6 != 5 for i in range(24)],
        f"{a}.loop.start": 6,
        f"{a}.loop.end": 18,
        f"{a}.loop.count": 3,
    }


def _inkling_tensors(blocks: int = 24) -> list[tuple[str, int, list[int]]]:
    """One q4_k expert tensor per block plus a non-claimable dense q8_0 weight."""
    tensors = [("token_embd.weight", F32, [2304, 1000])]
    for i in range(blocks):
        tensors.append((f"blk.{i}.ffn_up_exps.weight", Q4_K, [2304, 64, 8]))
        tensors.append((f"blk.{i}.attn_q.weight", Q8_0, [2304, 256]))
    return tensors


def _expert_bytes(tensors, lo: int, hi: int) -> int:
    import re

    pattern = re.compile(r"^blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch|)exps")
    total = 0
    for tensor in tensors:
        match = pattern.match(str(tensor["name"]))
        if match is not None and lo <= int(match.group(1)) < hi:
            total += int(tensor["nbytes"])
    return total


def _load_fixture(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class _FixtureBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mp = _load_module("moe_place_under_test", MOE_PLACE_SCRIPT)
        cls.x86_repack = cls.mp.X86_BASE_REPACK_TYPES | cls.mp.X86_AVX512_REPACK_TYPES

    def _place(self, **overrides):
        params = {
            "n_cpu_moe": 12,
            "ngl": 99,
            "mmap": True,
            "lazy_mode": "on",
            "claim_mul_mat_id": False,
            "load_mtp": False,
            "repack": True,
            "repack_types": self.x86_repack,
        }
        params.update(overrides)
        return self.mp.place_tensors(self.tensors, self.meta, **params)


class Qwen4IQ2MPlacementTests(_FixtureBase):
    """Qwen4 IQ2_M: PLE lazy, MTP skipped, iq2_s/iq3_s experts stay on disk."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._data = _load_fixture(IQ2_M_FIXTURE)

    def setUp(self) -> None:
        data = type(self)._data
        self.tensors = data["tensors"]
        self.meta = data["metadata"]
        self.summary = data["summary"]
        self.total = sum(int(t["nbytes"]) for t in self.tensors)
        self.ple = sum(int(t["nbytes"]) for t in self.tensors if t["name"] == "per_layer_token_embd.weight")
        self.token = sum(int(t["nbytes"]) for t in self.tensors if t["name"] == "token_embd.weight")
        self.mtp = sum(int(t["nbytes"]) for t in self.tensors if t["name"].startswith("blk.40."))
        self.cpu_moe_12 = _expert_bytes(self.tensors, 0, 12)

    def test_ple_is_lazy_and_never_vulkan0(self) -> None:
        self.assertEqual(self.ple, 11_520_258_048)
        self.assertEqual(self.ple, self.summary["ple_bytes"])
        pools = self._place()
        self.assertEqual(pools["lazy_file"], self.ple)
        self.assertEqual(pools["cpu_file"], self.token + self.cpu_moe_12)
        self.assertEqual(pools["hot_cpu_file"], pools["cpu_file"])
        self.assertEqual(pools["cpu_repack_anon"], 0)
        self.assertEqual(pools["xdna_host_pinned"], 0)
        self.assertEqual(pools["cpu_anon"], 0)
        self.assertEqual(pools["vulkan_host"], 0)
        # Everything except the lazy PLE, the two hot input/expert chunks and
        # the skipped MTP block is on the Vulkan device.
        self.assertEqual(
            pools["vulkan0"], self.total - self.mtp - self.ple - self.token - self.cpu_moe_12
        )
        self.assertEqual(sum(pools[key] for key in POOLS[:7]), self.total - self.mtp)

    def test_mtp_skipped_then_loaded(self) -> None:
        self.assertEqual(self.mtp, 486_792_192)
        self.assertEqual(self.mtp, self.summary["blk40_mtp_bytes"])
        skipped = self._place(load_mtp=False)
        loaded = self._place(load_mtp=True)
        self.assertEqual(skipped["skipped_mtp"], self.mtp)
        self.assertEqual(loaded["skipped_mtp"], 0)
        self.assertEqual(loaded["vulkan0"] - skipped["vulkan0"], self.mtp)
        self.assertEqual(
            sum(loaded[key] for key in POOLS[:7]), self.total
        )

    def test_cpu_moe_experts_are_file_backed(self) -> None:
        pools = self._place()
        self.assertGreater(self.cpu_moe_12, 0)
        self.assertEqual(pools["cpu_file"], self.token + self.cpu_moe_12)
        # iq2_s / iq3_s / iq4_xs are neither XDNA-claimable nor x86-repackable.
        self.assertEqual(pools["xdna_host_pinned"], 0)
        self.assertEqual(pools["cpu_repack_anon"], 0)

    def test_no_mmap_puts_ple_in_cpu_anon(self) -> None:
        pools = self._place(mmap=False)
        self.assertEqual(pools["lazy_file"], 0)
        self.assertEqual(pools["cpu_file"], 0)
        self.assertEqual(pools["cpu_anon"], self.ple + self.token)
        self.assertEqual(pools["vulkan_host"], self.cpu_moe_12)
        self.assertGreaterEqual(pools["cpu_anon"], self.ple)

    def test_no_mmap_no_host_puts_everything_cpu_anon(self) -> None:
        pools = self._place(mmap=False, no_host=True)
        self.assertEqual(pools["lazy_file"], 0)
        self.assertEqual(pools["vulkan_host"], 0)
        self.assertEqual(pools["cpu_anon"], self.ple + self.token + self.cpu_moe_12)

    def test_get_rows_ple_is_never_repacked(self) -> None:
        # The PLE is iq4_nl (an x86-repackable type), but it is a GET_ROWS
        # LAYER_INPUT tensor, so with lazy off it is file-backed, not repacked.
        pools = self._place(lazy_mode="off")
        self.assertEqual(pools["lazy_file"], 0)
        self.assertEqual(pools["cpu_repack_anon"], 0)
        self.assertEqual(pools["cpu_file"], self.token + self.ple + self.cpu_moe_12)

    def test_lazy_auto_threshold_keeps_large_ple(self) -> None:
        pools = self._place(lazy_mode="auto")
        self.assertEqual(pools["lazy_file"], self.ple)

    def test_is_blk_mtp_tensor_boundary(self) -> None:
        # qwen4exp: block_count 41 and nextn_predict_layers 1 -> n_layer 40,
        # so blk.40 is the first (and only) MTP block.
        self.assertTrue(self.mp.is_blk_mtp_tensor("blk.40.ffn_up_exps.weight", 40))
        self.assertFalse(self.mp.is_blk_mtp_tensor("blk.39.ffn_up_exps.weight", 40))
        self.assertFalse(self.mp.is_blk_mtp_tensor("token_embd.weight", 40))


class Qwen4IQ3XXSPlacementTests(_FixtureBase):
    """Qwen4 IQ3_XXS: blk.39 q4_k expert placement and -nr behaviour."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._data = _load_fixture(IQ3_XXS_FIXTURE)

    def setUp(self) -> None:
        data = type(self)._data
        self.tensors = data["tensors"]
        self.meta = data["metadata"]
        self.summary = data["summary"]
        self.total = sum(int(t["nbytes"]) for t in self.tensors)
        self.q4k_up = sum(
            int(t["nbytes"]) for t in self.tensors
            if t["name"] == "blk.39.ffn_up_exps.weight"
        )
        self.experts_12_40 = _expert_bytes(self.tensors, 12, 40)
        self.cpu_moe_12 = _expert_bytes(self.tensors, 0, 12)

    def test_block39_experts_stay_on_vulkan0_at_ncpu12(self) -> None:
        self.assertEqual(self.q4k_up, 150_994_944)
        p12 = self._place(n_cpu_moe=12)
        p40 = self._place(n_cpu_moe=40)
        self.assertEqual(p12["cpu_repack_anon"], 0)
        self.assertEqual(p40["cpu_repack_anon"], self.q4k_up)
        # Every expert tensor in blocks 12..39 leaves Vulkan when the whole
        # trunk is forced into CPU-moe, including blk.39's q4_k up projection.
        self.assertEqual(p12["vulkan0"] - p40["vulkan0"], self.experts_12_40)
        self.assertGreater(self.experts_12_40, self.q4k_up)

    def test_no_repack_moves_q4k_expert_to_cpu_file(self) -> None:
        p_on = self._place(n_cpu_moe=40, repack=True)
        p_off = self._place(n_cpu_moe=40, repack=False)
        self.assertEqual(p_on["cpu_repack_anon"], self.q4k_up)
        self.assertEqual(p_off["cpu_repack_anon"], 0)
        self.assertEqual(p_off["cpu_file"] - p_on["cpu_file"], self.q4k_up)
        self.assertEqual(p_off["vulkan0"], p_on["vulkan0"])


class InklingOracleTests(unittest.TestCase):
    """Synthetic Inkling header compared byte-for-byte with the old oracle."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mp = _load_module("moe_place_inkling", MOE_PLACE_SCRIPT)
        cls.coh = _load_module("cohercer_moe_place_oracle", COHERCER_SCRIPT)
        cls.x86_repack = cls.mp.X86_BASE_REPACK_TYPES | cls.mp.X86_AVX512_REPACK_TYPES
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        path = _write_gguf(
            Path(cls._tmp.name) / "inkling-synth.gguf",
            _inkling_kv_metadata(),
            _inkling_tensors(24),
        )
        gguf = cls.coh.read_gguf_model_tensors(path)
        cls.tensors = gguf["tensors"]
        cls.meta = gguf["metadata"]
        cls.expert_bytes = _expert_bytes(cls.tensors, 0, 24)
        cls.token_bytes = sum(
            int(t["nbytes"]) for t in cls.tensors if t["name"] == "token_embd.weight"
        )

    def _new(self, **overrides):
        params = {
            "n_cpu_moe": 24,
            "ngl": 99,
            "mmap": True,
            "lazy_mode": "auto",
            "xdna_types": self.mp.XDNA_WEIGHT_TYPES,
            "claim_mul_mat_id": True,
            "repack": True,
            "repack_types": self.x86_repack,
        }
        params.update(overrides)
        return self.mp.place_tensors(self.tensors, self.meta, **params)

    def test_claim_mul_mat_id_matches_legacy_xdna_host_exactly(self) -> None:
        old = self.coh.place_moe_tensors(
            self.tensors,
            24,
            n_slots=24,
            ngl=99,
            xdna_types=self.mp.XDNA_WEIGHT_TYPES,
            mmap=True,
        )
        new = self._new(claim_mul_mat_id=True)
        self.assertGreater(self.expert_bytes, 0)
        self.assertEqual(old["xdna_host"], self.expert_bytes)
        self.assertEqual(new["xdna_host_pinned"], old["xdna_host"])

    def test_dropped_claim_repacks_experts(self) -> None:
        new = self._new(claim_mul_mat_id=False, repack=True)
        self.assertEqual(new["xdna_host_pinned"], 0)
        self.assertEqual(new["cpu_repack_anon"], self.expert_bytes)
        self.assertEqual(new["cpu_file"], self.token_bytes)

    def test_dropped_claim_without_repack_moves_experts_to_cpu_file(self) -> None:
        new = self._new(claim_mul_mat_id=False, repack=False)
        self.assertEqual(new["xdna_host_pinned"], 0)
        self.assertEqual(new["cpu_repack_anon"], 0)
        self.assertEqual(new["cpu_file"], self.token_bytes + self.expert_bytes)


class HostRepackTypesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mp = _load_module("moe_place_host_types", MOE_PLACE_SCRIPT)

    def test_x86_base_without_avx512(self) -> None:
        got = self.mp.host_repack_types(cpuinfo_text=_X86_NO_AVX512, machine="x86_64")
        self.assertEqual(got, frozenset({"q4_0", "q4_k", "iq4_nl", "mxfp4"}))
        self.assertNotIn("q2_k", got)

    def test_x86_avx512_adds_q2_k(self) -> None:
        got = self.mp.host_repack_types(cpuinfo_text=_X86_AVX512, machine="x86_64")
        self.assertEqual(
            got, frozenset({"q4_0", "q4_k", "iq4_nl", "mxfp4", "q2_k"})
        )

    def test_amd64_alias(self) -> None:
        got = self.mp.host_repack_types(cpuinfo_text=_X86_AVX512, machine="amd64")
        self.assertIn("q2_k", got)

    def test_aarch64_neon_set(self) -> None:
        expected = frozenset(
            {"q4_0", "q4_k", "q2_k", "q5_k", "q6_k", "iq4_nl", "mxfp4", "q8_0", "q1_0"}
        )
        self.assertEqual(self.mp.host_repack_types(machine="aarch64"), expected)
        self.assertEqual(self.mp.host_repack_types(machine="arm64"), expected)

    def test_unknown_machine_has_no_repack(self) -> None:
        self.assertEqual(self.mp.host_repack_types(cpuinfo_text="", machine="riscv64"), frozenset())

    def test_cpuinfo_read_is_lazy(self) -> None:
        with mock.patch("builtins.open", mock.mock_open(read_data=_X86_AVX512)) as opened:
            got = self.mp.host_repack_types(machine="x86_64")
        self.assertIn("q2_k", got)
        opened.assert_called_once()


class X86CpuWeightPlacementTests(unittest.TestCase):
    """q6_k stays file-backed on x86; q4_k repacks; q2_k needs AVX-512."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mp = _load_module("moe_place_x86_types", MOE_PLACE_SCRIPT)

    def setUp(self) -> None:
        self.meta = {"general.architecture": "synthx", "synthx.block_count": 1}
        self.token = 1 * MIB
        self.q6k = 2 * MIB
        self.q4k = 3 * MIB
        self.q2k = 4 * MIB
        self.tensors = [
            {"name": "token_embd.weight", "type": "q8_0", "nbytes": self.token},
            {"name": "blk.0.ffn_up_exps.weight", "type": "q6_k", "nbytes": self.q6k},
            {"name": "blk.0.ffn_down_exps.weight", "type": "q4_k", "nbytes": self.q4k},
            {"name": "blk.0.ffn_gate_exps.weight", "type": "q2_k", "nbytes": self.q2k},
        ]

    def _place(self, cpuinfo_text: str) -> dict:
        repack_types = self.mp.host_repack_types(cpuinfo_text=cpuinfo_text, machine="x86_64")
        return self.mp.place_tensors(
            self.tensors,
            self.meta,
            n_cpu_moe=1,
            ngl=99,
            mmap=True,
            claim_mul_mat_id=False,
            repack=True,
            repack_types=repack_types,
        )

    def test_without_avx512(self) -> None:
        pools = self._place(_X86_NO_AVX512)
        self.assertEqual(pools["cpu_repack_anon"], self.q4k)
        self.assertEqual(pools["cpu_file"], self.token + self.q6k + self.q2k)

    def test_with_avx512(self) -> None:
        pools = self._place(_X86_AVX512)
        self.assertEqual(pools["cpu_repack_anon"], self.q4k + self.q2k)
        self.assertEqual(pools["cpu_file"], self.token + self.q6k)


class InputLayerSpellingTests(unittest.TestCase):
    """token_embd / per_layer_token_embd / tok_embd_per_layer / embd / .tok_embd."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mp = _load_module("moe_place_input_spellings", MOE_PLACE_SCRIPT)

    def setUp(self) -> None:
        self.nbytes = 1 * MIB
        names = (
            "token_embd.weight",
            "per_layer_token_embd.weight",
            "tok_embd_per_layer.weight",
            "embd.weight",
            "model.tok_embd.weight",
        )
        self.tensors = [
            {"name": name, "type": "q8_0", "nbytes": self.nbytes} for name in names
        ]
        self.meta = {"general.architecture": "synthx", "synthx.block_count": 1}
        self.expected = self.nbytes * len(names)

    def test_input_layers_never_reach_vulkan(self) -> None:
        pools = self.mp.place_tensors(
            self.tensors, self.meta, ngl=99, mmap=True, lazy_mode="off",
            repack=True, repack_types=frozenset({"q8_0"}),
        )
        self.assertEqual(pools["vulkan0"], 0)
        self.assertEqual(pools["vulkan_host"], 0)
        self.assertEqual(pools["cpu_repack_anon"], 0)
        self.assertEqual(pools["cpu_file"], self.expected)

    def test_input_layers_are_anon_without_mmap(self) -> None:
        pools = self.mp.place_tensors(
            self.tensors, self.meta, ngl=99, mmap=False, lazy_mode="off",
            repack=True, repack_types=frozenset({"q8_0"}),
        )
        self.assertEqual(pools["cpu_anon"], self.expected)
        self.assertEqual(pools["cpu_file"], 0)
        self.assertEqual(pools["lazy_file"], 0)


class LazyThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mp = _load_module("moe_place_lazy", MOE_PLACE_SCRIPT)

    def setUp(self) -> None:
        self.meta = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 1}
        self.name = "per_layer_token_embd.weight"

    def _place(self, nbytes: int, lazy_mode: str) -> dict:
        tensors = [{"name": self.name, "type": "iq4_nl", "nbytes": nbytes}]
        return self.mp.place_tensors(
            tensors, self.meta, ngl=99, mmap=True, lazy_mode=lazy_mode,
            repack=True, repack_types=frozenset({"iq4_nl"}),
        )

    def test_auto_lazy_needs_more_than_4_gib(self) -> None:
        self.assertEqual(self._place(4 * GIB, "auto")["lazy_file"], 0)
        self.assertEqual(self._place(4 * GIB + 1, "auto")["lazy_file"], 4 * GIB + 1)

    def test_on_is_unconditional_and_off_disables(self) -> None:
        self.assertEqual(self._place(1 * MIB, "on")["lazy_file"], 1 * MIB)
        self.assertEqual(self._place(5 * GIB, "off")["lazy_file"], 0)


if __name__ == "__main__":
    unittest.main()
