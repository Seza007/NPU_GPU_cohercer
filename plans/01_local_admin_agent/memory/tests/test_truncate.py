import unittest
import tempfile
from pathlib import Path

from memory import truncate


class TruncateTests(unittest.TestCase):
    def test_dedup_repeated_lines(self):
        text = "a\n" * 100
        out = truncate.truncate(text, byte_budget=200, head_lines=5, tail_lines=0)
        self.assertIn("[repeated 100x]", out)

    def test_keeps_error_lines(self):
        lines = ["ok"] * 20 + ["ERROR: something failed"] + ["ok"] * 20
        out = truncate.truncate("\n".join(lines))
        self.assertIn("ERROR: something failed", out)

    def test_enforces_byte_budget(self):
        text = "line\n" * 500
        out = truncate.truncate(text, byte_budget=200)
        self.assertLessEqual(len(out.encode("utf-8")), 200)

    def test_head_and_tail_kept(self):
        text = "\n".join(str(i) for i in range(100))
        out = truncate.truncate(text, byte_budget=10000)
        self.assertIn("0", out)
        self.assertIn("99", out)

    def test_large_build_log_ansi_repeats_and_utf8_budget(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "build.log"
            lines = [f"ordinary synthetic build line {i} — café" for i in range(120000)]
            lines[120] = "\x1b[31mERROR: synthetic failure — café\x1b[0m"
            lines[121:178] = ["same repeated output"] * 57
            path.write_text("\n".join(lines), encoding="utf-8")
            self.assertGreater(path.stat().st_size, 5_000_000)
            out = truncate.truncate(path.read_text(encoding="utf-8"), byte_budget=1500,
                head_lines=3, tail_lines=3, context_lines=60)
            self.assertLessEqual(len(out.encode("utf-8")), 1500)
            self.assertNotIn("\x1b[", out)
            self.assertIn("ERROR: synthetic failure", out)

    def test_repeat_count_and_multibyte_budget(self):
        out = truncate.truncate("雪\n" * 57, byte_budget=1000, head_lines=100, tail_lines=0)
        self.assertIn("[repeated 57x]", out)
        clipped = truncate.truncate("雪" * 100, byte_budget=7)
        self.assertLessEqual(len(clipped.encode("utf-8")), 7)
        self.assertTrue(clipped.encode("utf-8").decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
