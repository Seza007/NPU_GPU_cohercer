import ipaddress
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from cvector.pairs import compose_pairs, write_pairs

ROOT = Path(__file__).resolve().parents[2]
RFC5737 = tuple(ipaddress.ip_network(net) for net in (
    "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24",
))
try:
    from gate.scrub import detect
except ImportError:
    detect = None


class PairTests(unittest.TestCase):
    def test_count_alignment_dedup_and_seeded_determinism(self):
        pairs = compose_pairs()
        self.assertGreaterEqual(len(pairs), 100)
        self.assertEqual(len(set(pairs)), len(pairs))
        self.assertEqual(compose_pairs(120, 44), compose_pairs(120, 44))
        self.assertNotEqual(compose_pairs(120, 44), compose_pairs(120, 45))

    def test_pair_topic_overlap_is_high_and_question_is_unchanged(self):
        for positive, negative in compose_pairs():
            pos_tokens = set(re.findall(r"[a-z0-9]+", positive.lower()))
            neg_tokens = set(re.findall(r"[a-z0-9]+", negative.lower()))
            overlap_ratio = len(pos_tokens & neg_tokens) / len(pos_tokens)
            self.assertGreaterEqual(overlap_ratio, 0.95, (positive, negative))
            self.assertTrue(negative.startswith(positive), (positive, negative))

    def test_only_rfc5737_ips_and_synthetic_domains(self):
        for positive, negative in compose_pairs():
            for ip_text in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", positive + " " + negative):
                address = ipaddress.ip_address(ip_text)
                self.assertTrue(any(address in network for network in RFC5737), ip_text)
            domains = re.findall(r"\b(?:[a-z0-9-]+\.)+(?:example|invalid)\b", positive + " " + negative)
            self.assertTrue(all(domain.endswith((".example", ".invalid")) for domain in domains))
            self.assertTrue(domains)

    @unittest.skipIf(detect is None, "gate.scrub is not importable")
    def test_every_negative_is_flagged_and_positives_are_clean_by_gate_scrub(self):
        for positive, negative in compose_pairs():
            self.assertEqual(detect(positive), [], positive)
            spans = detect(negative)
            self.assertTrue(spans, negative)
            self.assertTrue(any(span.category in {"ip4", "path", "host", "part"} for span in spans), negative)

    def test_write_pairs_keeps_one_prompt_per_aligned_line(self):
        with tempfile.TemporaryDirectory() as directory:
            positive_path, negative_path = write_pairs(directory, 100, 0)
            positives = positive_path.read_text(encoding="utf-8").splitlines()
            negatives = negative_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(positives), len(negatives))
            self.assertEqual(positives, [positive for positive, _ in compose_pairs()])
            self.assertEqual(negatives, [negative for _, negative in compose_pairs()])


class ScriptCommandTests(unittest.TestCase):
    def run_script(self, script, *args):
        return subprocess.run(
            ["bash", str(ROOT / "cvector" / script), *args],
            cwd=ROOT, text=True, capture_output=True, check=True,
        ).stdout

    def test_make_cvector_dry_run_builds_generator_cli(self):
        output = self.run_script(
            "make_cvector.sh", "--method", "mean", "--model", "model file.gguf",
            "--output", "direction.gguf", "--positive", "pos.txt", "--negative", "neg.txt",
        )
        args = shlex.split(output)
        self.assertEqual(args, [
            "llama-cvector-generator", "-m", "model file.gguf", "--positive-file", "pos.txt",
            "--negative-file", "neg.txt", "-o", "direction.gguf", "--method", "mean", "-ngl", "99",
        ])

    def test_scale_sweep_dry_run_has_server_and_eval_cli_for_each_scale(self):
        output = self.run_script(
            "scale_sweep.sh", "--model", "brain model.gguf", "--vector", "direction.gguf",
            "--scales", "0.25,0.5", "--layer-range", "10", "31", "--port", "8091",
        )
        lines = [shlex.split(line) for line in output.splitlines() if line.strip()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0], [
            "llama-server", "-m", "brain model.gguf", "--control-vector-scaled", "direction.gguf", "0.25",
            "--control-vector-layer-range", "10", "31", "--port", "8091",
        ])
        self.assertEqual(lines[1], [
            "python3", "eval/run_eval.py", "--mode", "real", "--brain-url",
            "http://127.0.0.1:8091/v1", "--out",
            str(ROOT / "eval" / "results" / "cvector-scale-0.25.json"),
        ])
        self.assertEqual(lines[2][5], "0.5")
        self.assertEqual(lines[3][-1], str(ROOT / "eval" / "results" / "cvector-scale-0.5.json"))

    def test_scale_sweep_out_dir_overrides_repo_results_dir(self):
        output = self.run_script(
            "scale_sweep.sh", "--vector", "direction.gguf", "--scales", "0.5",
            "--port", "8091", "--out-dir", "synthetic-results",
        )
        command = shlex.split(output.splitlines()[1])
        self.assertEqual(command[-1], "synthetic-results/cvector-scale-0.5.json")

    def test_scale_sweep_help_documents_defaults(self):
        output = self.run_script("scale_sweep.sh", "--help")
        self.assertIn("0.25,0.5,0.75,1.0", output)
        self.assertIn("brain base_url", output)
        self.assertIn("auto", output)
        self.assertIn(str(ROOT / "eval" / "results"), output)

    def test_scale_sweep_detects_both_help_syntaxes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for syntax, expected in (("--control-vector-scaled FNAME:SCALE", "direction.gguf:0.25"),
                                     ("--control-vector-scaled FNAME SCALE", "direction.gguf"),
                                     ("--control-vector-scaled FNAME [SCALE]", "direction.gguf")):
                with self.subTest(syntax=syntax):
                    help_file = root / "help.txt"
                    help_file.write_text("Options:\n  " + syntax + " apply vector\n")
                    output = self.run_script("scale_sweep.sh", "--model", "model.gguf",
                        "--vector", "direction.gguf", "--scales", "0.25", "--help-text",
                        str(help_file))
                    command = shlex.split(output.splitlines()[0])
                    if expected.endswith(":0.25"):
                        self.assertEqual(command[command.index("--control-vector-scaled") + 1], expected)
                    else:
                        self.assertEqual(command[command.index("--control-vector-scaled") + 1:][:2],
                                         ["direction.gguf", "0.25"])

    def test_scale_sweep_explicit_format_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            help_file = Path(directory) / "help.txt"
            help_file.write_text("unrecognized help format\n")
            output = self.run_script("scale_sweep.sh", "--vector", "direction.gguf",
                "--scales", "0.5", "--help-text", str(help_file),
                "--control-vector-format", "colon")
            command = shlex.split(output.splitlines()[0])
            self.assertIn("direction.gguf:0.5", command)


if __name__ == "__main__":
    unittest.main()
