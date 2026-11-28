"""RAG index: walk directories, chunk files, store vectors, cosine search."""
from __future__ import annotations

import hashlib
import heapq
import math
import os
import re
import sqlite3
import struct
from array import array
from contextlib import closing
from pathlib import Path
from typing import Iterable

from common.config import load as _load_config
from memory.embed import EmbeddingClient

try:
    from math import sumprod as _sumprod
except ImportError:
    import operator

    def _sumprod(p, q):
        return sum(map(operator.mul, p, q))


CHUNK_LINES = 40
CHUNK_OVERLAP = 5
MAX_FILE_BYTES = 10 * 1024 * 1024
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "build", "dist", "target", "__pycache__"}
SCHEMA_VERSION = 2


def _is_binary(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            data = f.read(8192)
    except OSError:
        return True
    if not data:
        return False
    if b"\x00" in data:
        return True
    non_text = sum(1 for b in data if b < 32 and b not in (9, 10, 13))
    return non_text / len(data) > 0.3


def _matches(path: Path, patterns: list[str]) -> bool:
    # pathlib's match is relative-path based; also permit basename globs at any depth.
    return any(path.match(pat) or path.name == pat or Path(path.name).match(pat) for pat in patterns)


def _iter_files(
    dirs: Iterable[str | Path],
    include: list[str] | None,
    exclude: list[str] | None,
    max_size: int,
) -> Iterable[Path]:
    seen: set[Path] = set()
    for d in dirs:
        root = Path(d).resolve()
        if not root.is_dir() or root.name in SKIP_DIRS:
            continue
        for current, walk_dirs, names in os.walk(root, followlinks=False):
            walk_dirs[:] = [name for name in walk_dirs if name not in SKIP_DIRS and not (Path(current) / name).is_symlink()]
            for name in names:
                p = Path(current) / name
                if p.is_symlink() or not p.is_file():
                    continue
                if p in seen:
                    continue
                seen.add(p)
                try:
                    if p.stat().st_size > max_size:
                        continue
                except OSError:
                    continue
                if _is_binary(p):
                    continue
                rel = p.relative_to(root)
                if include and not _matches(rel, include):
                    continue
                if exclude and _matches(rel, exclude):
                    continue
                yield p


def _heading_level(line: str) -> int | None:
    m = re.match(r"^\s{0,3}(#{1,6})\s", line)
    if m:
        return len(m.group(1))
    return None


def _code_boundary(lines: list[str], idx: int) -> bool:
    line = lines[idx]
    if not line.strip():
        return True
    stripped = line.lstrip()
    if stripped.startswith("def ") or stripped.startswith("class "):
        return True
    if stripped.startswith("function ") or stripped.startswith("const "):
        return True
    return False


def _segment_boundaries(lines: list[str], is_markdown: bool) -> list[tuple[int, int]]:
    boundaries: list[int] = [0]
    if is_markdown:
        for i, line in enumerate(lines):
            if _heading_level(line) is not None:
                boundaries.append(i)
    else:
        for i in range(len(lines)):
            if _code_boundary(lines, i):
                boundaries.append(i)
    boundaries = sorted(set(boundaries))
    pairs: list[tuple[int, int]] = []
    for i in range(len(boundaries)):
        start = boundaries[i]
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(lines)
        if start < end:
            pairs.append((start, end))
    return pairs


def _window_chunks(
    lines: list[str], start: int, end: int, max_lines: int, overlap: int
) -> Iterable[tuple[str, int, int]]:
    if max_lines <= 0:
        raise ValueError("max_lines must be positive")
    overlap = min(max(0, overlap), max_lines - 1)
    step = max(1, max_lines - overlap)
    for i in range(start, end, step):
        j = min(i + max_lines, end)
        text = "\n".join(lines[i:j])
        yield text, i + 1, j
        if j >= end:
            break


def _chunk_file(path: Path, max_lines: int, overlap: int) -> list[tuple[str, int, int]]:
    if max_lines <= 0:
        raise ValueError("max_lines must be positive")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    if not lines:
        return []
    is_markdown = path.suffix.lower() in {".md", ".markdown"}
    segments = _segment_boundaries(lines, is_markdown)
    chunks: list[tuple[str, int, int]] = []
    for start, end in segments:
        if end - start <= max_lines:
            text = "\n".join(lines[start:end])
            chunks.append((text, start + 1, end))
        else:
            chunks.extend(_window_chunks(lines, start, end, max_lines, overlap))
    return chunks


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            mtime REAL NOT NULL,
            content_hash TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector BLOB NOT NULL,
            norm REAL NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")
    conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    version = conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
    current = int(version[0]) if version else 0
    if current > SCHEMA_VERSION:
        raise RuntimeError(f"unsupported memory index schema version {version[0]}")
    # Version 2 stores vector norms for cosine ranking. Migrate the initial
    # unversioned schema and any v1 database in place.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
    if "norm" not in columns:
        conn.execute("ALTER TABLE chunks ADD COLUMN norm REAL NOT NULL DEFAULT 0")
        for (rowid, blob) in conn.execute("SELECT id, vector FROM chunks"):
            conn.execute("UPDATE chunks SET norm=? WHERE id=?", (_vector_norm(_unpack(blob)), rowid))
    conn.execute(
        "INSERT INTO metadata(key,value) VALUES('schema_version',?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    except OSError:
        pass
    return h.hexdigest()


def _vector_norm(vec: list[float] | tuple[float, ...] | array) -> float:
    s = sum(v * v for v in vec)
    return math.sqrt(s) if s > 0 else 0.0


def _pack(vec: list[float] | tuple[float, ...] | array) -> bytes:
    return array("f", vec).tobytes()


def _unpack(blob: bytes) -> array:
    return array("f", blob)


class Index:
    def __init__(
        self,
        db_path: str | Path,
        embed_client: EmbeddingClient,
        warm: bool = False,
    ):
        self.db_path = Path(db_path).expanduser()
        self.embed_client = embed_client
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._vector_cache: list[tuple[int, tuple[float, ...]]] | None = None
        self._vector_cache_version: int | None = None
        self._vector_cache_schema_version: int | None = None
        self._conn: sqlite3.Connection | None = sqlite3.connect(
            self.db_path, check_same_thread=False
        )
        with self._conn:
            _init_db(self._conn)
        if warm:
            self.warm()

    def _ensure_conn(self) -> sqlite3.Connection:
        if not hasattr(self, "_conn") or self._conn is None:
            self._conn = sqlite3.connect(
                self.db_path, check_same_thread=False
            )
        return self._conn

    def close(self) -> None:
        if hasattr(self, "_conn") and self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def __enter__(self) -> Index:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def warm(self) -> int:
        """Pre-populate the in-memory vector cache if not already cached or invalidated."""
        conn = self._ensure_conn()
        version_row = conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
        schema_version = int(version_row[0]) if version_row else 0
        if schema_version > SCHEMA_VERSION:
            raise RuntimeError(f"unsupported memory index schema version {schema_version}")

        cur = conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone()
        if cur is None:
            self._vector_cache = []
            data_version_row = conn.execute("PRAGMA data_version").fetchone()
            self._vector_cache_version = data_version_row[0] if data_version_row else 0
            self._vector_cache_schema_version = schema_version
            return 0

        data_version_row = conn.execute("PRAGMA data_version").fetchone()
        data_version = data_version_row[0] if data_version_row else 0

        if (
            self._vector_cache is not None
            and self._vector_cache_version == data_version
            and self._vector_cache_schema_version == schema_version
        ):
            return len(self._vector_cache)

        cached_rows: list[tuple[int, tuple[float, ...]]] = []
        expected_dim: int | None = None
        fmt: str | None = None
        for cid, blob, norm in conn.execute("SELECT id, vector, norm FROM chunks"):
            dim = len(blob) // 4
            if expected_dim is None:
                expected_dim = dim
                fmt = f"{dim}f"
            elif dim != expected_dim:
                raise RuntimeError(
                    f"embedding dimension mismatch in index: {dim} != {expected_dim}"
                )
            assert fmt is not None
            if norm > 0 and abs(norm - 1.0) > 1e-5:
                inv_norm = 1.0 / norm
                vec = tuple(v * inv_norm for v in struct.unpack_from(fmt, blob))
            elif norm == 0:
                vec = (0.0,) * dim
            else:
                vec = struct.unpack_from(fmt, blob)
            cached_rows.append((cid, vec))

        self._vector_cache = cached_rows
        self._vector_cache_version = data_version
        self._vector_cache_schema_version = schema_version
        return len(cached_rows)

    def index_directories(
        self,
        dirs: Iterable[str | Path],
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        max_size: int = MAX_FILE_BYTES,
    ) -> int:
        files = list(_iter_files(dirs, include, exclude, max_size))
        conn = self._ensure_conn()
        inserted = 0
        deleted = 0
        with conn:
            for path in files:
                ins, del_count = self._index_file_with_deletes(conn, path)
                inserted += ins
                deleted += del_count
            all_paths = {str(p) for p in files}
            for row in conn.execute("SELECT DISTINCT path FROM chunks").fetchall():
                if row[0] not in all_paths:
                    cur = conn.execute("DELETE FROM chunks WHERE path=?", (row[0],))
                    deleted += cur.rowcount
        if inserted > 0 or deleted > 0:
            self._vector_cache = None
            self._vector_cache_version = None
            self._vector_cache_schema_version = None
            self.warm()
        return inserted

    def _index_file(self, conn: sqlite3.Connection, path: Path) -> int:
        ins, _ = self._index_file_with_deletes(conn, path)
        return ins

    def _index_file_with_deletes(self, conn: sqlite3.Connection, path: Path) -> tuple[int, int]:
        try:
            stat = path.stat()
            mtime = stat.st_mtime
        except OSError:
            return 0, 0
        cur = conn.execute(
            "SELECT mtime, content_hash FROM chunks WHERE path=? LIMIT 1",
            (str(path),),
        )
        row = cur.fetchone()
        if row is not None and row[0] == mtime:
            return 0, 0
        content_hash = _file_hash(path)
        if row is not None and row[1] == content_hash:
            conn.execute("UPDATE chunks SET mtime=? WHERE path=?", (mtime, str(path)))
            return 0, 0
        chunks = _chunk_file(path, CHUNK_LINES, CHUNK_OVERLAP)
        if not chunks:
            del_cur = conn.execute("DELETE FROM chunks WHERE path=?", (str(path),))
            return 0, del_cur.rowcount
        # Embed the file name with the chunk so path-style queries ("which file has
        # the API endpoints?") can match; the stored text stays the raw chunk.
        texts = [f"File: {path.name}\n{text}" for text, _, _ in chunks]
        # Let embedding failures propagate: a dead NPU endpoint must not look like
        # "nothing to index".
        vectors = self.embed_client.embed(texts)
        if len(vectors) != len(chunks):
            raise RuntimeError(f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks")
        if not vectors:
            del_cur = conn.execute("DELETE FROM chunks WHERE path=?", (str(path),))
            return 0, del_cur.rowcount
        dim = len(vectors[0])
        for v in vectors:
            if not isinstance(v, list) or len(v) != dim:
                raise RuntimeError("embedding dimension mismatch across returned vectors")
        # Validate vector width against any already-persisted vectors
        existing_row = conn.execute("SELECT vector FROM chunks LIMIT 1").fetchone()
        if existing_row is not None:
            existing_dim = len(existing_row[0]) // 4
            if dim != existing_dim:
                raise RuntimeError(
                    f"embedding dimension mismatch: incoming={dim}, index={existing_dim}"
                )
        del_cur = conn.execute("DELETE FROM chunks WHERE path=?", (str(path),))
        deleted_count = del_cur.rowcount
        for (text, line_start, line_end), vec in zip(chunks, vectors):
            norm = _vector_norm(vec)
            if norm > 0:
                inv = 1.0 / norm
                norm_vec = [v * inv for v in vec]
                stored_norm = 1.0
            else:
                norm_vec = [0.0] * dim
                stored_norm = 0.0
            conn.execute(
                """
                INSERT INTO chunks
                (path, mtime, content_hash, line_start, line_end, text, vector, norm)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(path),
                    mtime,
                    content_hash,
                    line_start,
                    line_end,
                    text,
                    _pack(norm_vec),
                    stored_norm,
                ),
            )
        return len(chunks), deleted_count

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if top_k <= 0:
            return []
        conn = self._ensure_conn()
        if conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None:
            return []
        qvec = self.embed_client.embed([query])[0]
        qnorm = _vector_norm(qvec)
        if qnorm == 0:
            return []

        data_version_row = conn.execute("PRAGMA data_version").fetchone()
        data_version = data_version_row[0] if data_version_row else 0
        version_row = conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
        schema_version = int(version_row[0]) if version_row else 0

        if (
            self._vector_cache is None
            or self._vector_cache_version != data_version
            or self._vector_cache_schema_version != schema_version
        ):
            self.warm()

        cached_rows = self._vector_cache
        if not cached_rows:
            return []

        index_dim = len(cached_rows[0][1])
        if len(qvec) != index_dim:
            raise RuntimeError(
                f"embedding dimension mismatch: query={len(qvec)}, index={index_dim}"
            )

        inv_qnorm = 1.0 / qnorm
        q_norm = [v * inv_qnorm for v in qvec]

        heap: list[tuple[float, int]] = []
        for chunk_id, vec in cached_rows:
            score = _sumprod(q_norm, vec)
            if len(heap) < top_k:
                heapq.heappush(heap, (score, chunk_id))
            elif score > heap[0][0]:
                heapq.heapreplace(heap, (score, chunk_id))

        top_entries = heapq.nlargest(top_k, heap)
        if not top_entries:
            return []
        top_ids = [e[1] for e in top_entries]
        score_by_id = {e[1]: e[0] for e in top_entries}

        placeholders = ",".join("?" for _ in top_ids)
        chunk_data: dict[int, tuple[str, int, int, str]] = {}
        for cid, path, line_start, line_end, text in conn.execute(
            f"SELECT id, path, line_start, line_end, text FROM chunks WHERE id IN ({placeholders})",
            top_ids,
        ):
            chunk_data[cid] = (path, line_start, line_end, text)

        results = []
        for cid in top_ids:
            if cid in chunk_data:
                path, line_start, line_end, text = chunk_data[cid]
                results.append(
                    {
                        "path": path,
                        "line_start": line_start,
                        "line_end": line_end,
                        "text": text,
                        "score": score_by_id[cid],
                    }
                )
        return results


def index_directories(
    dirs: Iterable[str | Path],
    embed_client: EmbeddingClient,
    db_path: str | Path | None = None,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> int:
    if db_path is None:
        db_path = _load_config()["paths"]["rag_index"]
    with Index(db_path, embed_client) as idx:
        return idx.index_directories(dirs, include, exclude)


def search_index(
    query: str,
    embed_client: EmbeddingClient,
    db_path: str | Path | None = None,
    top_k: int = 5,
    warm: bool = False,
) -> list[dict]:
    if db_path is None:
        db_path = _load_config()["paths"]["rag_index"]
    with Index(db_path, embed_client, warm=warm) as idx:
        return idx.search(query, top_k)
