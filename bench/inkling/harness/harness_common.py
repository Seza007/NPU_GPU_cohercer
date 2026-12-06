#!/usr/bin/env python3
"""Shared helpers for the Inkling C2 test-matrix harness.

Standard library only.  This module deliberately has no project imports so the
harness can run from a clean checkout or from a copied directory.

Memory rule: MemAvailable is never trusted from before a lock wait.  Model
commands call model_guard() after the model flock is held, immediately before
the model process starts.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
GUARD = HARNESS / "harness_guarded_run.sh"

MODEL_PATH = Path(
    os.environ.get(
        "INKLING_MODEL",
        "/home/eternal_whisker/models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf",
    )
)
MODEL_MIN_GIB = 17
MODEL_LOCK = "/tmp/inkling-model.lock"
NPU_LOCK = "/tmp/ggml-xdna-npu.lock"
MEMINFO = os.environ.get("HARNESS_MEMINFO", "/proc/meminfo")
SKIP_RC = 77

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def mem_available_bytes(path=None):
    """Return MemAvailable in bytes from meminfo, or None when unreadable."""
    try:
        with open(path or MEMINFO, "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def memory_guard(min_gib):
    """Return (ok, reason) for MemAvailable >= min_gib GiB.

    COOPERATIVE: this samples MemAvailable once.  It does not reserve memory,
    and processes outside the harness are not blocked by the model lock, so
    memory can be consumed after the check and before the model allocates.
    Call this only while the model lock is held (or from the runner's guard
    script), immediately before the model process starts.
    """
    avail = mem_available_bytes()
    if avail is None:
        return False, "cannot read MemAvailable from %s" % MEMINFO
    if avail < min_gib * 1024**3:
        return False, "MemAvailable %.2f GiB < %.2f GiB" % (avail / 1024**3, min_gib)
    return True, "MemAvailable %.2f GiB >= %.2f GiB" % (avail / 1024**3, min_gib)


def model_guard():
    """Memory check for the 16 GB Inkling model (call under the model lock)."""
    return memory_guard(MODEL_MIN_GIB)


def model_file_ok():
    if not MODEL_PATH.is_file():
        return False, "model not found: %s" % MODEL_PATH
    return True, ""


def acquire_model_lock():
    """Take the model flock, then check memory while holding it.

    Returns (handle_or_None, ok, reason).  The caller keeps the handle alive for
    the duration of the model runs.  When the matrix runner already holds the
    lock (INKLING_MATRIX_LOCK_HELD=1), no second lock is taken, but the caller
    must still call model_guard() before every model process.
    """
    ok, reason = model_file_ok()
    if not ok:
        return None, False, reason
    if os.environ.get("INKLING_MATRIX_LOCK_HELD") == "1":
        return None, True, "model lock held by matrix runner"
    try:
        import fcntl
    except ImportError:
        return None, False, "fcntl unavailable; cannot take %s" % MODEL_LOCK
    handle = open(MODEL_LOCK, "a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
    ok, reason = model_guard()
    if not ok:
        handle.close()
        return None, False, reason
    return handle, True, "lock %s held; %s" % (MODEL_LOCK, reason)


def strip_ansi(text):
    return ANSI_RE.sub("", text or "")


def run_capture(argv, env=None, cwd=None, timeout=1800.0):
    """Run argv, capture stdout+stderr as text, never raise on child failure."""
    child_env = os.environ.copy()
    if env:
        for key, value in env.items():
            if value is None:
                child_env.pop(key, None)
            else:
                child_env[str(key)] = str(value)
    started = time.time()
    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        return {
            "argv": list(argv),
            "rc": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "elapsed": time.time() - started,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        return {
            "argv": list(argv),
            "rc": 124,
            "stdout": out,
            "stderr": err,
            "elapsed": time.time() - started,
            "timed_out": True,
        }
    except OSError as exc:
        return {
            "argv": list(argv),
            "rc": 127,
            "stdout": "",
            "stderr": str(exc),
            "elapsed": time.time() - started,
            "timed_out": False,
        }


def generation_text(result):
    """Generated text of a llama-cli run: stdout only, normalised newlines.

    No stderr fallback: log lines must never be mistaken for generated text.
    """
    text = strip_ansi(result.get("stdout") or "")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def word_tokens(text):
    """Whitespace-delimited units (detokenised text, not token IDs)."""
    return re.findall(r"\S+", text or "")


def compare_texts(reference, candidate):
    ref_words = word_tokens(reference)
    cand_words = word_tokens(candidate)
    matcher = difflib.SequenceMatcher(a=ref_words, b=cand_words, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    total = max(len(ref_words), len(cand_words))
    first_diff = None
    for index, (left, right) in enumerate(zip(ref_words, cand_words)):
        if left != right:
            first_diff = index
            break
    if first_diff is None and len(ref_words) != len(cand_words):
        first_diff = min(len(ref_words), len(cand_words))
    char_ratio = difflib.SequenceMatcher(
        a=reference or "", b=candidate or "", autojunk=False
    ).ratio()
    diff_lines = list(
        difflib.unified_diff(
            ref_words,
            cand_words,
            fromfile="reference",
            tofile="candidate",
            lineterm="",
            n=2,
        )
    )
    return {
        "exact": reference == candidate,
        "matched": matched,
        "total": total,
        "ref_words": len(ref_words),
        "cand_words": len(cand_words),
        "word_ratio": (matched / total) if total else 1.0,
        "char_ratio": char_ratio,
        "first_diff_word": first_diff,
        "diff": diff_lines[:60],
    }


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False)
        handle.write("\n")


def print_skip(reason):
    print("SKIP: %s" % reason)
    return SKIP_RC


def print_header(title):
    print("=" * 78)
    print(title)
    print("=" * 78)


def shell_join(argv):
    """Minimal shell quoting for display."""
    import shlex

    return " ".join(shlex.quote(str(part)) for part in argv)


def tail(text, lines=40):
    chunks = (text or "").splitlines()
    return "\n".join(chunks[-lines:])
