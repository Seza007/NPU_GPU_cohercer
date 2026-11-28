import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from array import array
from contextlib import closing

from memory.embed import EmbeddingClient
from memory.index import Index, _chunk_file
from memory.tests.fake_embeddings import start_server, vector_for


FIXTURES = Path(__file__).parent / "fixtures" / "synthetic_project"

QUESTIONS = [\
    ("How does a user authenticate in Aether?", "auth.py"),
    ("What function creates a shipment?", "api.py"),
    ("Where is the database URL configured?", "config.py"),
    ("How should secrets be deployed?", "deploy.md"),
    ("What build tool is used?", "Makefile"),
    ("What kind of platform is Aether Logistics?", "README.md"),
    ("Which file contains the API endpoints?", "api.py"),
    ("How do you run tests for the project?", "Makefile"),
    ("What is the project version?", "pyproject.toml"),
    ("Where is session refresh handled?", "auth.py"),
]


class IndexTests(unittest.TestCase):
    def client(self):
        def transport(url, data, timeout):
            payload = json.loads(data)
            texts = payload["input"]
            texts = [texts] if isinstance(texts, str) else texts
            return json.dumps({"data": [{"index": i, "embedding": vector_for(t)} for i, t in enumerate(texts)]}).encode()
        return EmbeddingClient("http://unused", "fake", transport=transport)

    def test_retrieval_answers_ten_questions(self):
        with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
            db_path = f.name
        try:
            client = self.client()
            index = Index(db_path, client)
            index.index_directories([FIXTURES], include=["*.py", "*.md", "*.toml", "Makefile"])
            # The brain gets the top-k chunks, so the answer must be in the top 3;
            # with this crude bag-of-words fake we also require >=8/10 at rank 1.
            rank1 = 0
            for question, expected_file in QUESTIONS:
                with self.subTest(question=question):
                    results = index.search(question, top_k=3)
                    self.assertTrue(results, f"no results for {question}")
                    paths = [Path(r["path"]).name for r in results]
                    self.assertIn(expected_file, paths)
                    rank1 += paths[0] == expected_file
            self.assertGreaterEqual(rank1, 8)
            index.close()
        finally:
            os.unlink(db_path)

    def test_incremental_reindex(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "doc.md"
            src.write_text("# Intro\n\nAlpha beta.\n")
            db_path = Path(tmpdir) / "index.sqlite"
            client = self.client()
            index = Index(db_path, client)
            count1 = index.index_directories([tmpdir], include=["*.md"])
            self.assertGreater(count1, 0)
            count2 = index.index_directories([tmpdir], include=["*.md"])
            self.assertEqual(count2, 0)
            src.write_text("# Intro\n\nAlpha beta gamma delta.\n")
            count3 = index.index_directories([tmpdir], include=["*.md"])
            self.assertGreater(count3, 0)
            index.close()

    def test_empty_deleted_binary_large_and_default_skips(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ok.md").write_text("useful content")
            (root / "empty.md").write_text("old content")
            (root / "bad.bin").write_bytes(b"a\x00b")
            (root / "large.txt").write_bytes(b"x" * 1025)
            for folder in (".git", "node_modules", ".venv", "build"):
                d = root / folder
                d.mkdir()
                (d / "hidden.md").write_text("must not index")
            db = root / "idx.sqlite"
            idx = Index(db, self.client())
            idx.index_directories([root], max_size=1024)
            (root / "empty.md").write_text("")
            (root / "ok.md").unlink()
            idx.index_directories([root], max_size=1024)
            with closing(sqlite3.connect(db)) as conn, conn:
                paths = [r[0] for r in conn.execute("SELECT DISTINCT path FROM chunks")]
            self.assertEqual(paths, [])
            idx.close()

    def test_include_glob_matches_basename_at_depth_and_exact_spans(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nested = root / "src"
            nested.mkdir()
            source = nested / "sample.py"
            source.write_text("# header\n\ndef known_function():\n    return 42\n")
            db = root / "idx.sqlite"
            idx = Index(db, self.client())
            idx.index_directories([root], include=["*.py"])
            result = idx.search("known function", top_k=1)[0]
            self.assertEqual((result["line_start"], result["line_end"]), (3, 4))
            idx.close()

    def test_empty_search_and_dimension_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            idx = Index(Path(td) / "idx.sqlite", self.client())
            self.assertEqual(idx.search("anything"), [])
            with closing(sqlite3.connect(idx.db_path)) as conn, conn:
                conn.execute(
                    "INSERT INTO chunks(path,mtime,content_hash,line_start,line_end,text,vector,norm) VALUES(?,?,?,?,?,?,?,?)",
                    ("x", 0, "h", 1, 1, "x", array("f", [1, 2]).tobytes(), 2 ** 0.5),
                )
            with self.assertRaisesRegex(RuntimeError, "dimension mismatch"):
                idx.search("anything")
            idx.close()

    def test_legacy_schema_migrates_norm_and_version(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "legacy.sqlite"
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute(
                    "CREATE TABLE chunks(id INTEGER PRIMARY KEY,path TEXT NOT NULL,mtime REAL NOT NULL,content_hash TEXT NOT NULL,line_start INTEGER NOT NULL,line_end INTEGER NOT NULL,text TEXT NOT NULL,vector BLOB NOT NULL)"
                )
                conn.execute(
                    "INSERT INTO chunks(path,mtime,content_hash,line_start,line_end,text,vector) VALUES(?,?,?,?,?,?,?)",
                    ("legacy.md", 0, "h", 1, 1, "legacy", array("f", [3, 4]).tobytes()),
                )
            idx = Index(db, self.client())
            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(conn.execute("SELECT norm FROM chunks").fetchone()[0], 5.0)
                self.assertEqual(conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0], "2")
            idx.close()

    def test_chunk_overlap_is_partial_and_spans_are_one_based(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "many.txt"
            src.write_text("\n".join(f"line {i}" for i in range(1, 91)))
            chunks = _chunk_file(src, max_lines=40, overlap=5)
            self.assertEqual(chunks[0][1:], (1, 40))
            self.assertEqual(chunks[1][1:], (36, 75))
            self.assertNotEqual(chunks[0][0], chunks[1][0])

    def test_http_fake_server(self):
        try:
            server, url = start_server()
        except PermissionError:
            self.skipTest("local sockets unavailable")
        try:
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "a.md"
                src.write_text("hello")
                idx = Index(Path(td) / "x.db", EmbeddingClient(url, "fake"))
                self.assertGreater(idx.index_directories([td], include=["*.md"]), 0)
                idx.close()
        finally:
            server.shutdown()
            server.server_close()

    def test_warm_and_warm_flag(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "docs"
            root.mkdir()
            (root / "doc1.md").write_text("# Doc 1\nContent alpha.\n")
            db = Path(td) / "idx.sqlite"
            client = self.client()

            # Index without warm=True initially
            idx = Index(db, client)
            count = idx.index_directories([root], include=["*.md"])
            self.assertGreater(count, 0)
            # index_directories automatically warms cache on change
            self.assertIsNotNone(idx._vector_cache)
            self.assertEqual(len(idx._vector_cache), count)
            idx.close()

            # Open with warm=True
            idx_warm = Index(db, client, warm=True)
            self.assertIsNotNone(idx_warm._vector_cache)
            self.assertEqual(len(idx_warm._vector_cache), count)
            # Calling warm again returns cached size immediately
            warmed_count = idx_warm.warm()
            self.assertEqual(warmed_count, count)
            idx_warm.close()

            # Open with warm=False (default)
            idx_cold = Index(db, client, warm=False)
            self.assertIsNone(idx_cold._vector_cache)
            warmed = idx_cold.warm()
            self.assertEqual(warmed, count)
            self.assertIsNotNone(idx_cold._vector_cache)
            idx_cold.close()

    def test_invalidation_on_reindex(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "docs"
            root.mkdir()
            doc = root / "doc.md"
            doc.write_text("# Title\nalpha query keyword\n")
            db = Path(td) / "idx.sqlite"
            client = self.client()

            with Index(db, client, warm=True) as idx:
                idx.index_directories([root], include=["*.md"])
                res1 = idx.search("alpha query keyword", top_k=1)
                self.assertTrue(res1)
                self.assertIn("alpha query keyword", res1[0]["text"])

                # Update the file content
                doc.write_text("# Title\nbeta replacement content\n")
                idx.index_directories([root], include=["*.md"])
                self.assertIsNotNone(idx._vector_cache)

                res2 = idx.search("beta replacement", top_k=1)
                self.assertTrue(res2)
                self.assertIn("beta replacement", res2[0]["text"])

    def test_invalidation_on_file_deletion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "docs"
            root.mkdir()
            f1 = root / "doc1.md"
            f2 = root / "doc2.md"
            f1.write_text("first unique topic")
            f2.write_text("second unique topic")
            db = Path(td) / "idx.sqlite"
            client = self.client()

            with Index(db, client, warm=True) as idx:
                idx.index_directories([root], include=["*.md"])
                self.assertEqual(len(idx._vector_cache), 2)

                # Delete f2
                f2.unlink()
                idx.index_directories([root], include=["*.md"])
                self.assertEqual(len(idx._vector_cache), 1)

                results = idx.search("second unique topic", top_k=5)
                paths = [Path(r["path"]).name for r in results]
                self.assertNotIn("doc2.md", paths)

    def test_invalidation_on_schema_migration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "docs"
            root.mkdir()
            (root / "doc.md").write_text("test content")
            db = Path(td) / "idx.sqlite"
            client = self.client()

            with Index(db, client, warm=True) as idx:
                idx.index_directories([root], include=["*.md"])
                self.assertIsNotNone(idx._vector_cache)
                old_version = idx._vector_cache_schema_version

                # Simulate schema version modification
                with closing(sqlite3.connect(db)) as conn, conn:
                    conn.execute("UPDATE metadata SET value='999' WHERE key='schema_version'")

                # Search should detect schema_version mismatch and attempt warm, raising unsupported
                with self.assertRaisesRegex(RuntimeError, "unsupported memory index schema version 999"):
                    idx.search("test")

    def test_invalidation_on_external_process_write_via_data_version(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "docs"
            root.mkdir()
            (root / "doc1.md").write_text("first text")
            db = Path(td) / "idx.sqlite"
            client = self.client()

            with Index(db, client, warm=True) as idx:
                idx.index_directories([root], include=["*.md"])
                self.assertEqual(len(idx._vector_cache), 1)
                res1 = idx.search("first text")
                self.assertEqual(len(res1), 1)
                self.assertEqual(Path(res1[0]["path"]).name, "doc1.md")

                # Second process writes directly to SQLite and commits
                vec = vector_for("second text")
                norm = sum(v * v for v in vec) ** 0.5
                norm_vec = [v / norm for v in vec] if norm > 0 else vec
                blob = array("f", norm_vec).tobytes()

                script = f"""
import sqlite3
c = sqlite3.connect({repr(str(db))})
c.execute(
    "INSERT INTO chunks (path, mtime, content_hash, line_start, line_end, text, vector, norm) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
    ("external_doc2.md", 0.0, "ext_hash", 1, 1, "second text", {repr(blob)}, 1.0)
)
c.commit()
c.close()
"""
                subprocess.run([sys.executable, "-c", script], check=True)

                # idx must detect PRAGMA data_version change on next search
                res2 = idx.search("second text", top_k=5)
                paths = [Path(r["path"]).name for r in res2]
                self.assertIn("external_doc2.md", paths)
                self.assertEqual(len(idx._vector_cache), 2)


if __name__ == "__main__":
    unittest.main()
