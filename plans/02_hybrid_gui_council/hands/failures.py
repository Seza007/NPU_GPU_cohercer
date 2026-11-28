"""Append failure notes in the format consumed by memory.state.

The write goes through memory.state's flock-protected section writer, so a
concurrent memory writer and hands writer cannot lose each other's entries.
"""
from pathlib import Path

from memory import state as _state


def append_failure(text, path=None):
    target = Path(path).expanduser() if path is not None else None
    _state.append_failure(text, target)
