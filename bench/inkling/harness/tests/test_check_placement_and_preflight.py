"""Self-tests for check_placement.py and check_preflight.py."""

import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import check_placement as cpl  # noqa: E402
import check_preflight as cpf  # noqa: E402

LOG = """0.00.243.642 D ## SPLIT #2: CPU # 2 inputs
0.00.243.642 D node #136 (MUL_MAT_ID):    ffn_moe_gate_up-0 (  72K) [  CPU         ] use=2,c=1:0.00.243.643 D  blk.0.ffn_gate_up_ex ( 364M) [  CPU         ]
0.00.243.643 D node #138 (     SCALE):             node_138 (  36K) [  CPU         ] use=1,c=1:
0.00.243.650 D node #150 (MUL_MAT_ID):    ffn_moe_down-0 (  72K) [Vulka         ] use=2,c=1:
0.00.243.660 D node #151 (MUL_MAT_ID):    ffn_moe_gate_up-1 (  72K) [Vulka         ] use=2,c=1:
0.00.243.661 D node #152 (MUL_MAT_ID):    ffn_moe_down-1 (  72K) [Vulka         ] use=2,c=1:
"""


def _gguf_string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_fake_gguf(path, tensor_names, kv_pairs=True):
    """Write a minimal GGUF v3 header: string/u32/array metadata, then tensor infos."""
    out = bytearray(b"GGUF")
    out += struct.pack("<I", 3)
    out += struct.pack("<Q", len(tensor_names))
    kvs = 3 if kv_pairs else 0
    out += struct.pack("<Q", kvs)
    if kv_pairs:
        out += _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("inkling")
        out += _gguf_string("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
        out += _gguf_string("tokenizer.ggml.tokens") + struct.pack("<I", 9)
        out += struct.pack("<I", 8) + struct.pack("<Q", 2) + _gguf_string("a") + _gguf_string("bc")
    for name in tensor_names:
        out += _gguf_string(name) + struct.pack("<I", 2) + struct.pack("<QQ", 4, 8)
        out += struct.pack("<I", 0) + struct.pack("<Q", 0)
    with open(path, "wb") as handle:
        handle.write(bytes(out))


def _tensor_names(layers, kinds):
    names = ["token_embd.weight", "output.weight"]
    for layer in layers:
        names.append("blk.%d.attn_q.weight" % layer)
        for kind in kinds:
            name = "gate_up" if kind == "gate_up" else kind
            names.append("blk.%d.ffn_%s_exps.weight" % (layer, name))
            names.append("blk.%d.ffn_%s_exps.scale" % (layer, name))
    return names


def _node(kind, layer, backend, op="MUL_MAT_ID"):
    return "0.00.1 D node #1 (%s):    ffn_moe_%s-%d (  72K) [ %-11s ] use=2,c=1:\n" % (op, kind, layer, backend)


def _complete(rc=0):
    return "HARNESS_RUN_COMPLETE rc=%d\n" % rc


class PlacementTest(unittest.TestCase):
    INVENTORY = {0: ["down", "gate_up"], 1: ["down", "gate_up"], 2: ["down", "gate_up"]}

    def full_log(self, backend="Vulka", layers=(0, 1, 2), kinds=("gate_up", "down")):
        text = "".join(_node(kind, layer, backend) for layer in layers for kind in kinds)
        return text + _complete(0)

    def test_parses_backend_and_op(self):
        found = cpl.collect(_node("gate_up", 0, "CPU") + _node("down", 0, "Vulka"), "MUL_MAT_ID")
        self.assertEqual(found[0]["gate_up"], ["CPU"])
        self.assertEqual(found[0]["down"], ["Vulka"])

    def test_gguf_inventory_read_from_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.gguf")
            write_fake_gguf(path, _tensor_names([0, 1, 2], ["gate_up", "down"]))
            names = cpl.read_gguf_tensor_names(path)
            self.assertIn("blk.2.ffn_down_exps.weight", names)
            self.assertEqual(cpl.expected_inventory(names), self.INVENTORY)

    def test_inventory_ignores_scale_and_non_expert_tensors(self):
        names = ["blk.0.ffn_gate_up_exps.scale", "blk.0.attn_q.weight", "blk.0.ffn_down.weight"]
        self.assertEqual(cpl.expected_inventory(names), {})

    def test_inventory_keeps_split_gate_and_up_layers(self):
        names = ["blk.5.ffn_gate_exps.weight", "blk.5.ffn_up_exps.weight"]
        self.assertEqual(cpl.expected_inventory(names), {5: ["gate", "up"]})

    def test_gguf_not_gguf_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "x.gguf")
            with open(path, "wb") as handle:
                handle.write(b"NOPE" + b"\0" * 64)
            with self.assertRaises(ValueError):
                cpl.read_gguf_tensor_names(path)

    def test_all_vulkan_complete_log_passes(self):
        failures, lines = cpl.check(self.full_log(), "Vulkan0", self.INVENTORY)
        self.assertEqual(failures, [])
        self.assertEqual(len(lines), 3)
        self.assertTrue(all("OK" in line for line in lines))

    def test_cpu_node_fails_expected_vulkan(self):
        text = self.full_log().replace("[ Vulka", "[ CPU  ", 1)
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY)
        self.assertTrue(any("layer 0" in item and "CPU" in item for item in failures))

    def test_layer_beyond_19_is_checked(self):
        inventory = {layer: ["gate_up", "down"] for layer in range(24)}
        text = self.full_log(layers=range(20)) + _complete(0)
        failures, _ = cpl.check(text, "Vulkan0", inventory)
        self.assertTrue(any("layer 20" in item for item in failures))
        self.assertTrue(any("layer 23" in item for item in failures))

    def test_missing_expected_kind_fails(self):
        text = self.full_log(kinds=("down",))
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY)
        self.assertTrue(any("missing MUL_MAT_ID node for expert kind gate_up" in item for item in failures))

    def test_missing_layer_fails(self):
        text = self.full_log(layers=(0, 1))
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY)
        self.assertTrue(any("layer 2" in item for item in failures))

    def test_partial_log_without_marker_fails(self):
        text = self.full_log().replace(_complete(0), "")
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY)
        self.assertTrue(any("partial log" in item for item in failures))

    def test_marker_with_nonzero_rc_fails(self):
        text = self.full_log().replace(_complete(0), _complete(1))
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY)
        self.assertTrue(any("rc=1" in item for item in failures))

    def test_truncated_marker_fails(self):
        text = self.full_log().replace(_complete(0), "HARNESS_RUN_COMPLETE rc=")
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY)
        self.assertTrue(any("malformed" in item or "partial" in item for item in failures))

    def test_layer_subset_still_checks_that_layer(self):
        text = self.full_log(layers=(0,))
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY, layers=[0])
        self.assertEqual(failures, [])
        failures, _ = cpl.check(text, "Vulkan0", self.INVENTORY, layers=[1])
        self.assertTrue(failures)

    def test_empty_inventory_fails_closed(self):
        failures, _ = cpl.check(self.full_log(), "Vulkan0", {})
        self.assertTrue(failures)

    def test_no_records_fails_closed(self):
        failures, _ = cpl.check("no debug output" + _complete(0), "Vulkan0", self.INVENTORY)
        self.assertTrue(failures)

    def test_layer_list_parsing(self):
        self.assertEqual(cpl.parse_layers("0-3,7"), [0, 1, 2, 3, 7])

    def test_cli_fails_on_partial_log_and_passes_on_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = os.path.join(tmp, "m.gguf")
            write_fake_gguf(gguf, _tensor_names([0, 1, 2], ["gate_up", "down"]))
            log = os.path.join(tmp, "sched.log")
            with open(log, "w", encoding="utf-8") as handle:
                handle.write(self.full_log().replace(_complete(0), ""))
            self.assertEqual(cpl.main(["--log", log, "--expect", "Vulkan0", "--gguf", gguf]), 1)
            with open(log, "w", encoding="utf-8") as handle:
                handle.write(self.full_log())
            self.assertEqual(cpl.main(["--log", log, "--expect", "Vulkan0", "--gguf", gguf]), 0)

    def test_cli_missing_gguf_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "sched.log")
            with open(log, "w", encoding="utf-8") as handle:
                handle.write(self.full_log())
            self.assertEqual(cpl.main(["--log", log, "--expect", "Vulkan0", "--gguf", os.path.join(tmp, "no.gguf")]), 1)

    def test_real_stock_log_fails_when_present(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs", "diag_sched2_ngl99.log")
        if not os.path.isfile(path):
            self.skipTest("stock scheduler log not present")
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            failures, _ = cpl.check(handle.read(), "Vulkan0", {l: ["gate_up", "down"] for l in range(24)})
        self.assertTrue(failures, "stock NVFP4 experts are on CPU; the check must catch that")


def preflight_report(**overrides):
    report = {
        "schema": "cohercer/moe-preflight/v2",
        "applicable": True,
        "model_path": "/m/x.gguf",
        "architecture": "inkling",
        "ctx": 4096,
        "kv_type": "q8_0",
        "ngl": 99,
        "parallel": 1,
        "block_count": 24,
        "expert_layers": 24,
        "weights_bytes": 1,
        "expert_bytes": 1,
        "kv": {},
        "compute_margin_bytes": 1,
        "ram_margin_bytes": 1,
        "gtt_free_bytes": None,
        "mem_available_bytes": 1,
        "rows": [],
        "selected_n": 14,
        "best_effort_n": 14,
        "fits": True,
        "warnings": [],
    }
    report.update(overrides)
    return report


class PreflightTest(unittest.TestCase):
    def test_fits_with_rc0_valid(self):
        self.assertEqual(cpf.validate(json.dumps(preflight_report()), 0), [])

    def test_not_fits_with_rc2_valid(self):
        text = json.dumps(preflight_report(fits=False, selected_n=None))
        self.assertEqual(cpf.validate(text, 2), [])

    def test_rc_mismatch_rejected(self):
        self.assertTrue(cpf.validate(json.dumps(preflight_report(fits=False)), 0))
        self.assertTrue(cpf.validate(json.dumps(preflight_report()), 2))

    def test_bad_exit_code_rejected(self):
        self.assertTrue(cpf.validate(json.dumps(preflight_report()), 1))

    def test_not_json_rejected(self):
        self.assertTrue(cpf.validate("usage: cohercer ...", 0))

    def test_wrong_schema_rejected(self):
        self.assertTrue(cpf.validate(json.dumps(preflight_report(schema="x")), 0))

    def test_missing_key_rejected(self):
        report = preflight_report()
        del report["expert_bytes"]
        problems = cpf.validate(json.dumps(report), 0)
        self.assertTrue(any("expert_bytes" in item for item in problems))

    def test_non_applicable_rejected(self):
        self.assertTrue(cpf.validate(json.dumps(preflight_report(applicable=False)), 0))

    def test_bool_is_not_int(self):
        self.assertTrue(cpf.validate(json.dumps(preflight_report(ctx=True)), 0))


if __name__ == "__main__":
    unittest.main()
