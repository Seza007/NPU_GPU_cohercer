import os
import re
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from memory import state
from hands import failures


class StateTests(unittest.TestCase):
    def test_append_and_summary(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write("## Decisions\n\n## Facts\n\n## Failures\n\n## Open questions\n")
            path = f.name
        try:
            state.append_decision("Use SQLite for RAG.", path)
            state.append_fact("Aether runs on Python 3.14.", path)
            state.append_failure("Token estimate overshoot once.", path)
            state.append_open_question("Can we switch to a vector DB?", path)
            summary = state.summary(path)
            self.assertIn("Use SQLite for RAG.", summary)
            self.assertIn("Aether runs on Python 3.14.", summary)
            self.assertIn("Token estimate overshoot once.", summary)
            self.assertIn("Can we switch to a vector DB?", summary)
            self.assertEqual(len(re.findall(r"^## ", summary, re.M)), 4)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_missing_sections_unknown_sections_and_hands_format(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.md"
            path.write_text("## Custom\n\n- preserve this\n", encoding="utf-8")
            state.append_fact("a durable fact", path)
            failures.append_failure("synthetic failure entry", path)
            content = path.read_text(encoding="utf-8")
            self.assertIn("## Custom\n\n- preserve this", content)
            self.assertIn("## Facts", content)
            self.assertRegex(content, r"## Failures\n- \d{4}-\d\d-\d\dT[^\n]+ synthetic failure entry")
            self.assertIn("synthetic failure entry", state.summary(path))

    def test_concurrent_appends_and_bounded_summary(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.md"
            threads = [threading.Thread(target=state.append_fact, args=(f"fact-{i}", path)) for i in range(40)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            content = path.read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"fact-\d+", content)), 40)
            for i in range(100):
                state.append_fact("x" * 300, path)
            self.assertLessEqual(len(state.summary(path, max_chars=1000)), 1000)

    def test_temp_files_are_unique_and_do_not_clobber_foreign_writers(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.md"
            # A concurrent writer of the same process may have a temp file with
            # the old PID-only name; appending must not truncate or remove it.
            foreign = Path(td) / f".state.md.tmp.{os.getpid()}"
            foreign.write_text("foreign-writer", encoding="utf-8")
            with mock.patch(
                "memory.state.tempfile.mkstemp", wraps=tempfile.mkstemp
            ) as mkstemp:
                state.append_fact("first", path)
                state.append_fact("second", path)
            self.assertGreaterEqual(mkstemp.call_count, 2)
            self.assertEqual(
                {Path(call.kwargs["dir"]).resolve() for call in mkstemp.call_args_list},
                {Path(td).resolve()},
            )
            self.assertEqual(foreign.read_text(encoding="utf-8"), "foreign-writer")
            self.assertIn("first", path.read_text(encoding="utf-8"))

    def test_atomic_write_fsyncs_the_file_and_its_directory(self):
        real_fsync = os.fsync
        seen: list[bool] = []

        def recording_fsync(fd):
            seen.append(stat.S_ISDIR(os.fstat(fd).st_mode))
            return real_fsync(fd)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.md"
            with mock.patch("memory.state.os.fsync", side_effect=recording_fsync):
                state.append_fact("durable fact", path)
            self.assertIn(False, seen, "temporary file was not fsynced")
            self.assertIn(True, seen, "directory was not fsynced after replace")


if __name__ == "__main__":
    unittest.main()
