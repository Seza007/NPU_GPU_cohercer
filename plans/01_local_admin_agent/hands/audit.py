"""Append-only JSONL audit writer with SHA-256 hash chain.

Each record includes a ``prev`` field that is the SHA-256 hex digest of the
*previous* record's bytes (the raw bytes as written to the file, excluding any
leading newline that was inserted to repair a torn tail).  The first record in
any file uses an all-zeros digest as the genesis sentinel.

Old records that pre-date the hash chain (no ``prev`` field) remain readable.
They may precede chained records; once a chained record appears, an unchained
record or malformed/torn line is rejected by ``AuditLog.verify()``.
"""
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
import fcntl
from pathlib import Path
from common.config import load

_GENESIS = "0" * 64  # sentinel prev-hash for the first record


class AuditLog:
    def __init__(self, path):
        self.path = Path(path).expanduser()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _last_record_bytes(self, fd):
        """Return bytes of the last complete JSONL record in *fd*, or b''.

        An unterminated tail is left in place for forensic visibility, but is
        ignored when selecting the predecessor for a subsequent append.
        """
        try:
            size = os.fstat(fd).st_size
            if size == 0:
                return b""

            def previous_newline(before):
                cursor = before
                while cursor > 0:
                    start = max(0, cursor - 65536)
                    chunk = os.pread(fd, cursor - start, start)
                    found = chunk.rfind(b"\n")
                    if found >= 0:
                        return start + found
                    cursor = start
                return -1

            # Ignore an unterminated tail when deriving the predecessor.  The
            # verifier reports it as corruption; writers preserve it on disk
            # and begin the next record on a new line.
            end = size
            if os.pread(fd, 1, size - 1) != b"\n":
                newline = previous_newline(size)
                if newline < 0:
                    return b""
                end = newline
            else:
                end -= 1
            while end > 0 and os.pread(fd, 1, end - 1) == b"\n":
                end -= 1
            if end == 0:
                return b""
            newline = previous_newline(end)
            start = newline + 1
            return os.pread(fd, end - start, start)
        except OSError:
            return b""

    def _prev_hash(self, fd):
        """Return the SHA-256 hex digest of the last record's bytes, or the genesis sentinel."""
        last = self._last_record_bytes(fd)
        if not last:
            return _GENESIS
        try:
            json.loads(last)  # only chain if it's a valid JSON object
        except (ValueError, TypeError):
            return _GENESIS
        return hashlib.sha256(last).hexdigest()

    # ------------------------------------------------------------------
    # Public API (signatures are stable)
    # ------------------------------------------------------------------

    def write(self, stage, request: dict | None, detail: dict, approved: bool | None):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        # O_RDWR so the last byte can be read under the lock (torn-tail check
        # and prev-hash derivation both need it).
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.fchmod(fd, 0o600)
            # Keep each JSONL record contiguous when multiple processes append.
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                size = os.fstat(fd).st_size
                # A previous short write or kill can leave an unterminated record.
                # Start a new line so this record is not glued onto the torn one.
                prefix = b"\n" if size > 0 and os.pread(fd, 1, size - 1) != b"\n" else b""

                # Derive the hash of the previous record *under the lock* so that
                # concurrent writers serialise and each sees the correct predecessor.
                prev = self._prev_hash(fd)

                record = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "stage": stage,
                    "request": request,
                    "detail": detail,
                    "approved": approved,
                    "prev": prev,
                }
                data = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                view = memoryview(prefix + data)
                try:
                    while view:
                        written = os.write(fd, view)
                        if written <= 0:
                            raise OSError(errno.EIO, "audit write made no progress")
                        view = view[written:]
                    os.fsync(fd)
                except BaseException:
                    # The caller sees the failure, so no partial record may stay on disk.
                    try:
                        os.ftruncate(fd, size)
                    except OSError:
                        pass
                    raise
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def verify(self):
        """Verify the hash chain.

        Returns True if every record's ``prev`` field matches the SHA-256 of the
        preceding record's bytes.  Returns False on the first broken link.

        Legacy records without ``prev`` are accepted before the first chained
        record and seed its predecessor hash. Malformed lines, torn tails, and
        unchained records after chaining begins are rejected.
        """
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return True  # empty file is trivially valid
        if not raw:
            return True
        # Every writer emits a final newline.  A missing newline is a torn or
        # truncated tail even when the remaining bytes happen to parse as JSON.
        if not raw.endswith(b"\n"):
            return False
        prev_hash = _GENESIS
        chain_started = False
        for line in raw[:-1].split(b"\n"):
            if not line:
                return False
            try:
                record = json.loads(line.decode("utf-8"))
            except (ValueError, TypeError, UnicodeDecodeError):
                return False
            if not isinstance(record, dict):
                return False
            if "prev" not in record:
                # Legacy records can precede chained records.  Once chaining
                # has begun, an unchained append is malformed and must fail.
                if chain_started:
                    return False
                prev_hash = hashlib.sha256(line).hexdigest()
                continue
            if record["prev"] != prev_hash:
                return False
            chain_started = True
            # The hash of this record is computed over its raw bytes (without
            # the trailing \n, matching _last_record_bytes).
            prev_hash = hashlib.sha256(line).hexdigest()
        return True


def default_audit(stage, request, detail, approved):
    AuditLog(load()["paths"]["audit_log"]).write(stage, request, detail, approved)
