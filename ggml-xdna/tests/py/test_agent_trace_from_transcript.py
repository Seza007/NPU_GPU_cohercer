"""Tests for the transcript-to-trace converter (``from_transcript.py``).

The tests use synthetic Claude Code transcripts in temporary directories, so
they never read a real session or touch the network.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

GGML_XDNA_ROOT = Path(__file__).resolve().parents[2]
AGENT_TRACE_DIR = GGML_XDNA_ROOT / "bench" / "v3" / "moe" / "agent_trace"
CONVERT_SCRIPT = AGENT_TRACE_DIR / "from_transcript.py"
REPLAY_SCRIPT = AGENT_TRACE_DIR / "replay.py"


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _user(content):
    return {"type": "user", "message": {"role": "user", "content": content}}


def _assistant(content):
    return {"type": "assistant", "message": {"role": "assistant", "content": content}}


def _assistant_blocks(*blocks):
    return _assistant(list(blocks))


def _text(text: str):
    return {"type": "text", "text": text}


def _tool_use(name: str, **input_value):
    return {"type": "tool_use", "name": name, "input": input_value}


def _tool_result(content):
    return _user([{"type": "tool_result", "content": content}])


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ft = _load("agent_trace_from_transcript", CONVERT_SCRIPT)
        cls.replay = _load("agent_trace_replay", REPLAY_SCRIPT)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.transcripts = self.tmp / "transcripts"
        self.transcripts.mkdir()
        self.out = self.tmp / "out" / "trace.jsonl"

    def _write(self, events: list[dict], name: str = "s.jsonl") -> Path:
        path = self.transcripts / name
        path.write_text(
            "\n".join(json.dumps(event) for event in events) + "\n",
            encoding="utf-8",
        )
        return path

    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = self.ft.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def _convert(self, path: Path, *extra: str) -> tuple[int, str, str]:
        return self._run(
            ["--transcripts", str(path), "--out", str(self.out), *extra]
        )

    def _rows(self) -> list[dict]:
        return [
            json.loads(line)
            for line in self.out.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class StringContentTests(_Base):
    def test_string_content_becomes_prompt_and_target(self) -> None:
        self._write([
            _user("Find the bug in parser.py."),
            _assistant("I will read parser.py first."),
        ])
        rc, out, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 0, err)
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["target"], "I will read parser.py first.")
        self.assertIn("user:\nFind the bug in parser.py.", row["prompt"])
        self.assertEqual(
            row["n_predict"], min(256, (len(row["target"]) + 3) // 4)
        )
        self.assertIn("rows: 1", out)
        self.assertIn("mean overlap score:", out)
        self.assertIn("%", out)


class BlockContentTests(_Base):
    def test_tool_use_and_tool_result_are_rendered(self) -> None:
        self._write([
            _user([_text("Read src/math.py.")]),
            _assistant_blocks(_tool_use("Read", file_path="src/math.py")),
            _tool_result("def add(a, b):\n    return a - b\n"),
            _assistant_blocks(
                _text("Fix the operator."),
                _tool_use(
                    "Edit",
                    file_path="src/math.py",
                    old_string="return a - b",
                    new_string="return a + b",
                ),
            ),
        ])
        rc, _, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 0, err)
        rows = self._rows()
        self.assertEqual(len(rows), 2)

        edit_row = next(row for row in rows if "Fix the operator." in row["target"])
        self.assertIn("tool:\ndef add(a, b):", edit_row["prompt"])
        self.assertIn('"old_string": "return a - b"', edit_row["target"])
        self.assertIn('"new_string": "return a + b"', edit_row["target"])

        read_row = next(row for row in rows if "Read" in row["target"])
        self.assertIn("user:\nRead src/math.py.", read_row["prompt"])
        self.assertIn('"file_path": "src/math.py"', read_row["target"])


class OverlapTests(_Base):
    def test_ngram_overlap_counts_repeated_24_grams(self) -> None:
        code = " ".join(f"tok{index}" for index in range(30))
        score, repeated, total = self.ft.ngram_overlap(
            f"tool:\n{code}", f"Edit\n{code}"
        )
        self.assertGreater(repeated, 0)
        self.assertGreater(score, 0.0)
        self.assertEqual(total, len(f"Edit\n{code}".split()) - 24 + 1)

    def test_short_target_has_no_repeated_ngrams(self) -> None:
        score, repeated, total = self.ft.ngram_overlap("a b c", "a b c")
        self.assertEqual((score, repeated, total), (0.0, 0, 0))

    def test_echoed_code_is_ranked_above_a_short_target(self) -> None:
        code = "\n".join(
            f"value_{index} = compute({index}, {index + 1})" for index in range(12)
        )
        self._write([
            _user("Read src/calc.py."),
            _assistant_blocks(_tool_use("Read", file_path="src/calc.py")),
            _tool_result(code),
            _assistant_blocks(
                _tool_use(
                    "Edit",
                    file_path="src/calc.py",
                    old_string=code,
                    new_string=code.replace("value_0", "renamed_0"),
                )
            ),
            _assistant("Done."),
        ])
        rc, out, err = self._convert(self.transcripts / "*.jsonl", "--max-rows", "1")
        self.assertEqual(rc, 0, err)
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertGreater(row["overlap_score"], 0.0)
        self.assertGreaterEqual(row["repeated_ngrams"], 1)
        self.assertIn("value_0 = compute(0, 1)", row["target"])
        self.assertIn("value_0 = compute(0, 1)", row["prompt"])
        self.assertIn("rows with >=1 repeated 24-gram: 1/1 (100.0%)", out)
        self.assertIn("overlap distribution:", out)


class NPredictTests(_Base):
    def test_n_predict_uses_target_length(self) -> None:
        self._write([_user("go"), _assistant("x " * 50)])
        rc, _, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._rows()[0]["n_predict"], 25)

    def test_n_predict_is_capped_at_256(self) -> None:
        self._write([_user("go"), _assistant("word " * 600)])
        rc, _, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._rows()[0]["n_predict"], 256)


class RedactionHardeningTests(_Base):
    def test_pem_block_bearer_and_assigned_secrets(self) -> None:
        text = (
            "-----BEGIN OPENSSH PRIVATE KEY-----\nb3Blbn\nAAAA\n"
            "-----END OPENSSH PRIVATE KEY-----\n"
            "Authorization: Bearer abc.def-123456789\n"
            "API_KEY=hunter2secret\npassword: p4ssw0rd!x\n"
        )
        out = self.ft.redact_text(text, home="/nohome")
        for leaked in ("b3Blbn", "AAAA", "BEGIN OPENSSH", "abc.def-123456789",
                       "hunter2secret", "p4ssw0rd!x"):
            self.assertNotIn(leaked, out)
        self.assertIn("<PRIVATE-KEY-BLOCK>", out)

    def test_ordinary_code_identifiers_survive(self) -> None:
        code = (
            "tokens = tokenize(x)\n"
            "def password_hash(value):\n"
            "    token_count = len(tokens)\n"
            "secret_sauce = compute_secret(seed)\n"
            "the token budget is large\n"
        )
        self.assertEqual(self.ft.redact_text(code, home="/nohome"), code)

    def test_quoted_literal_and_env_secrets_redacted(self) -> None:
        out = self.ft.redact_text(
            'db_password = "hunter2hunter2"\nGITHUB_TOKEN: abcdef123456\n', home="/nohome"
        )
        self.assertNotIn("hunter2hunter2", out)
        self.assertNotIn("abcdef123456", out)

    def test_dict_tool_result_is_capped(self) -> None:
        big = {"data": "x" * (self.ft._FLATTEN_CAP_CHARS + 10)}
        self.assertLessEqual(len(self.ft._tool_result_text({"content": big})), self.ft._FLATTEN_CAP_CHARS)
        big_text = {"text": "y" * (self.ft._FLATTEN_CAP_CHARS + 10)}
        self.assertLessEqual(len(self.ft._tool_result_text({"content": big_text})), self.ft._FLATTEN_CAP_CHARS)

    def test_unterminated_pem_block_is_redacted_to_end(self) -> None:
        out = self.ft.redact_text("x\n-----BEGIN RSA PRIVATE KEY-----\nshort\n", home="/nohome")
        self.assertNotIn("short", out)

    def test_sidechain_events_are_skipped(self) -> None:
        side = _assistant("subagent reply")
        side["isSidechain"] = True
        path = self._write([_user("hello"), side])
        events, _skipped = self.ft.parse_transcript(path)
        self.assertEqual([e.role for e in events], ["user"])

    def test_non_text_tool_result_blocks_are_marked(self) -> None:
        text = self.ft._tool_result_text(
            {"content": [{"type": "image", "source": {}}, {"type": "text", "text": "ok"}]}
        )
        self.assertIn("[image omitted]", text)
        self.assertIn("ok", text)


class RedactionTests(_Base):
    def test_default_redacts_email_secrets_and_home(self) -> None:
        home = str(Path.home())
        secret = (
            "key sk-abcdefghijklmnopqrstuvwxyz012345 "
            "ghp_abcdefghijklmnopqrstuvwxyz "
            "AKIAABCDEFGHIJKLMNOP "
            "hex " + "a" * 40 + " "
            "b64 " + "Abcdef0123456789" * 3 + " "
            "b64letters " + "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo"
        )
        self._write([
            _user(f"Email alice@example.com and use {home}/project."),
            _assistant(secret),
        ])
        rc, _, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 0, err)
        row = self._rows()[0]
        combined = row["prompt"] + "\n" + row["target"]
        self.assertNotIn("alice@example.com", combined)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwxyz012345", combined)
        self.assertNotIn("ghp_abcdefghijklmnopqrstuvwxyz", combined)
        self.assertNotIn("AKIAABCDEFGHIJKLMNOP", combined)
        self.assertNotIn(home, combined)
        self.assertNotIn("a" * 40, combined)
        self.assertNotIn("Abcdef0123456789" * 3, combined)
        self.assertNotIn("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo", combined)
        self.assertIn("<EMAIL>", row["prompt"])
        self.assertIn("<HOME>", row["prompt"])
        self.assertIn("<SECRET>", row["target"])

    def test_no_redact_keeps_values(self) -> None:
        home = str(Path.home())
        self._write([
            _user(f"Email alice@example.com and use {home}/project."),
            _assistant("sk-abcdefghijklmnopqrstuvwxyz012345"),
        ])
        rc, _, err = self._convert(self.transcripts / "*.jsonl", "--no-redact")
        self.assertEqual(rc, 0, err)
        row = self._rows()[0]
        self.assertIn("alice@example.com", row["prompt"])
        self.assertIn(home, row["prompt"])
        self.assertEqual(row["target"], "sk-abcdefghijklmnopqrstuvwxyz012345")

    def test_redaction_is_idempotent(self) -> None:
        text = (
            f"alice@example.com {Path.home()} "
            "sk-abcdefghijklmnopqrstuvwxyz012345"
        )
        once = self.ft.redact_text(text)
        twice = self.ft.redact_text(once)
        self.assertEqual(once, twice)


class OutputPathTests(_Base):
    def test_refuses_output_inside_git_work_tree(self) -> None:
        path = self._write([_user("hi"), _assistant("hello")])
        repo = self.tmp / "repo"
        (repo / ".git").mkdir(parents=True)
        out = repo / "trace.jsonl"
        rc, _, err = self._run(["--transcripts", str(path), "--out", str(out)])
        self.assertEqual(rc, 1)
        self.assertIn("git work tree", err)
        self.assertFalse(out.exists())

    def test_allow_in_repo_writes_output(self) -> None:
        path = self._write([_user("hi"), _assistant("hello")])
        repo = self.tmp / "repo"
        (repo / ".git").mkdir(parents=True)
        out = repo / "trace.jsonl"
        rc, _, err = self._run([
            "--transcripts", str(path), "--out", str(out), "--allow-in-repo",
        ])
        self.assertEqual(rc, 0, err)
        self.assertTrue(out.exists())

    def test_out_is_required(self) -> None:
        path = self._write([_user("hi"), _assistant("hello")])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                self.ft.main(["--transcripts", str(path)])
        self.assertEqual(raised.exception.code, 2)


class InputSelectionTests(_Base):
    def test_glob_reads_multiple_transcripts(self) -> None:
        self._write([_user("one"), _assistant("first")], name="a.jsonl")
        self._write([_user("two"), _assistant("second")], name="b.jsonl")
        rc, out, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self._rows()), 2)
        self.assertIn("transcripts: 2 file(s)", out)

    def test_directory_reads_jsonl_files(self) -> None:
        self._write([_user("one"), _assistant("first")], name="a.jsonl")
        rc, _, err = self._convert(self.transcripts)
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self._rows()), 1)

    def test_malformed_lines_are_skipped(self) -> None:
        path = self.transcripts / "s.jsonl"
        path.write_text(
            "not json\n"
            + json.dumps(_user("hi")) + "\n"
            + json.dumps(_assistant("ok")) + "\n",
            encoding="utf-8",
        )
        rc, out, err = self._convert(path)
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self._rows()), 1)
        self.assertIn("1 malformed line(s) skipped", out)

    def test_max_rows_limits_output(self) -> None:
        self._write([
            _user("go"),
            _assistant("one"),
            _assistant("two"),
            _assistant("three"),
        ])
        rc, out, err = self._convert(self.transcripts / "*.jsonl", "--max-rows", "2")
        self.assertEqual(rc, 0, err)
        self.assertEqual(len(self._rows()), 2)
        self.assertIn("rows: 2", out)


class WindowTests(_Base):
    def test_window_chars_keeps_tail(self) -> None:
        text = "".join(f"line-{index} " for index in range(50))
        self._write([_user(text), _assistant("ok")])
        rc, _, err = self._convert(self.transcripts / "*.jsonl", "--window-chars", "40")
        self.assertEqual(rc, 0, err)
        prompt = self._rows()[0]["prompt"]
        self.assertLessEqual(len(prompt), 40)
        self.assertTrue(("user:\n" + text).endswith(prompt))

    def test_tool_results_are_truncated(self) -> None:
        self._write([
            _user("read"),
            _assistant_blocks(_tool_use("Read", file_path="x")),
            _tool_result("Z " * 2500),
            _assistant("done"),
        ])
        rc, _, err = self._convert(
            self.transcripts / "*.jsonl", "--tool-result-chars", "100"
        )
        self.assertEqual(rc, 0, err)
        row = next(row for row in self._rows() if row["target"] == "done")
        self.assertIn("Z " * 50, row["prompt"])
        self.assertNotIn("Z " * 51, row["prompt"])
        self.assertIn("...[truncated]", row["prompt"])


class ReplayCompatibilityTests(_Base):
    def test_rows_are_accepted_by_replay_loader(self) -> None:
        code = "\n".join(f"value_{index} = {index}" for index in range(10))
        self._write([
            _user("read"),
            _assistant_blocks(_tool_use("Read", file_path="src/x.py")),
            _tool_result(code),
            _assistant_blocks(_tool_use("Edit", old_string=code, new_string=code)),
        ])
        rc, _, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 0, err)
        rows = self._rows()
        entries = self.replay.load_trace(self.out)
        self.assertEqual(len(entries), len(rows))
        for entry in entries:
            self.assertTrue(entry["prompt"])
            self.assertIn("n_predict", entry)


class EmptyInputTests(_Base):
    def test_no_assistant_turns_errors(self) -> None:
        self._write([_user("only a prompt")])
        rc, _, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 1)
        self.assertIn("no assistant turns", err)
        self.assertFalse(self.out.exists())

    def test_no_transcripts_matched_errors(self) -> None:
        rc, _, err = self._convert(self.transcripts / "*.jsonl")
        self.assertEqual(rc, 1)
        self.assertIn("no transcript files matched", err)


if __name__ == "__main__":
    unittest.main()
