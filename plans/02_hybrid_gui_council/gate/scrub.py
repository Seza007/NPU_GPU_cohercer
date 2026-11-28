"""Deterministic scrub: detect and redact sensitive spans in text.

Detection is regex-based and intentionally over-eager: false positives are
preferred over data leaks. Detected spans are replaced with typed
placeholders:

  <IP>    IPv4, IPv6, CIDR
  <MAC>   MAC addresses
  <PATH>  Unix/Windows file paths
  <EMAIL> email addresses
  <HOST>  hostnames, FQDNs, URLs
  <PART>  part numbers and long hex strings
  <TOKEN> credentials and opaque tokens
  <UUID>  UUIDs
  <NAME>  denylist terms
"""

from __future__ import annotations

import html
import ipaddress
import re
import unicodedata
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote

from common.schemas import OutboundRequest

CATEGORY_PLACEHOLDER = {
    "ip": "<IP>",
    "ip4": "<IP>",
    "cidr": "<IP>",
    "ip6": "<IP>",
    "mac": "<MAC>",
    "userinfo": "<USER>",
    "path": "<PATH>",
    "email": "<EMAIL>",
    "host": "<HOST>",
    "url": "<HOST>",
    "part": "<PART>",
    "hex": "<PART>",
    "token": "<TOKEN>",
    "uuid": "<UUID>",
    "denylist": "<NAME>",
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    category: str
    text: str


# ---- regular expression builders -----------------------------------------

_IPV4 = (
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\."
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
)

_IPV4_NUMERIC = r"(?<![0-9A-Za-z])(?:0[xX][0-9a-fA-F]{8}|[0-9]{7,10})(?![0-9A-Za-z])"
_IPV4_OCTAL = r"(?<![0-9.])(?:0[0-7]{1,3}\.){3}0[0-7]{1,3}(?![0-9.])"
_IPV4_MAPPED = r"(?<![0-9A-Fa-f:])::[fF]{4}:" + _IPV4 + r"(?!\d|\.\d)"
_IP_V6_FULL = r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}(?![0-9A-Fa-f:])"
_IP_V6_COMPRESSED = r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?::(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?(?![0-9A-Fa-f:])"
_IPV6 = f"(?:{_IP_V6_FULL}|{_IP_V6_COMPRESSED})"

_CIDR = r"(?:" + _IPV4 + r")\/(?:3[0-2]|[12]?[0-9])"
_CIDR6 = r"(?<![0-9A-Fa-f:])[0-9A-Fa-f:]+/(?:12[0-8]|1[01][0-9]|[1-9]?[0-9])(?![0-9])"

_MAC = r"(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}|[0-9a-fA-F]{4}(?:\.[0-9a-fA-F]{4}){2}"
_DISGUISED_IP4 = re.compile(_IPV4_OCTAL)
_SPECIAL_IP4 = re.compile(_IPV4_NUMERIC)
_DATE = re.compile(r"(?:19|20|21)\d{2}-\d{2}-\d{2}")

# Redact SSH-style username@host userinfo while leaving the host's own
# category (IP/host) to the corresponding detector. Email matches take
# precedence by covering the complete address.
_USER_AT_HOST = r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+(?=@(?:[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\d{1,3}(?:\.\d{1,3}){3})(?::\d+)?(?:\b|/))"

# Bounded local part and DNS labels: an unbounded local part makes every
# non-matching start position re-scan the rest of the line (quadratic).
_EMAIL = (
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]{1,64}@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.){1,63}[A-Za-z]{2,63}"
)

_URL = r"https?:\/\/[^\s\"'<]+"

_HOST = r"(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.){1,63}[A-Za-z]{2,63}"

_PART = (
    r"\b[A-Z0-9]{2,}(?:[-_][A-Z0-9]{2,})+\b"
    r"|\b[A-Z]{1,4}\d{4,}\b"
    r"|\b\d{3,}[A-Z]{1,3}\d{1,6}\b"
)

_HEX = (
    r"\b(?:[0-9a-fA-F]{2}:){7,}[0-9a-fA-F]{2}\b"
    r"|\b[0-9a-fA-F]{32,}\b"
)

_JWT = r"(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{8,1024}\.[A-Za-z0-9_-]{8,2048}\.[A-Za-z0-9_-]{8,1024}(?![A-Za-z0-9_-])"
_LABELED_SECRET = re.compile(
    r"(?i)\b(?:[A-Z0-9_]*(?:PASSWORD|PASSWD|SECRET|TOKEN|API_KEY|AUTHORIZATION))\s*[:=]\s*(?:Bearer\s+)?[\"']?([^\s\"',;]{4,4096})"
)

# Base64 needs at least 24 characters and a digit or base64 punctuation
# (``+``/``/``/``=``); all-letter prose such as "Internationalization" stays
# intact.  Possessive quantifiers keep long runs linear, and the match includes
# ``=``/``==`` padding so no stray ``=`` is left behind after redaction.
_TOKEN = (r"(?<![A-Za-z0-9_-])(?:sk-[A-Za-z0-9_-]{16,256}|gh[pousr]_[A-Za-z0-9]{20,256}|"
          r"AKIA[A-Z0-9]{16}|[A-Za-z0-9_-]{32,4096})(?![A-Za-z0-9_+=/-])|"
          r"(?<![A-Za-z0-9+/])(?=[A-Za-z0-9+/])"
          r"(?=[A-Za-z0-9+/=]{24})"
          r"(?=[A-Za-z0-9+/=]*?[0-9+/=])"
          r"[A-Za-z0-9+/]++={0,2}+"
          r"(?![A-Za-z0-9+/=])")

_UUID = (
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}"
    r"-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

_TECH_SPEED_GRADE = re.compile(r"(?:DDR[45]|LPDDR5)-\d{3,5}|PCIe\s+Gen\d+\s+x\d+", re.I)

_UNIX_PATH = r"(?<![A-Za-z0-9])(?:~/|/)(?:[^\s.,;!?)]|[.,](?!\s|$)){1,1024}"
_WIN_PATH = r"[A-Za-z]:\\(?:[^\s.,;!?)]|[.,](?!\s|$)){1,1024}"
_UNC_PATH = r"\\\\(?:[^\s.,;!?)]|[.,](?!\s|$)){1,1024}"
_REL_PATH = r"(?:\./|\.\./)[^\s,;!?]{0,1024}(?:/[^\s,;!?]{0,256})*|[^/\s]{1,256}/[^/\s.,;!?]{1,256}(?:/[^\s.,;!?]{1,256})*"
_QUOTED_PATH = r"(?:\"(?:~/|/|[A-Za-z]:\\\\|\\\\\\\\)[^\"]{1,2048}\"|'(?:~/|/|[A-Za-z]:\\\\|\\\\\\\\)[^']{1,2048}')"
_PATH = f"(?:{_QUOTED_PATH}|{_UNIX_PATH}|{_WIN_PATH}|{_UNC_PATH}|{_REL_PATH})"


def _compile_builtin() -> list[tuple[str, re.Pattern]]:
    return [
        ("mac", re.compile(_MAC)),
        ("ip4", re.compile(_DISGUISED_IP4)),
        ("ip4", re.compile(_SPECIAL_IP4)),
        ("ip6", re.compile(_IPV4_MAPPED)),
        ("userinfo", re.compile(_USER_AT_HOST)),
        ("email", re.compile(_EMAIL)),
        ("url", re.compile(_URL)),
        ("cidr", re.compile(_CIDR)),
        ("cidr", re.compile(_CIDR6)),
        ("ip6", re.compile(_IPV6)),
        ("ip4", re.compile(r"(?<![\d.])" + _IPV4 + r"(?!\d|\.\d)")),
        ("uuid", re.compile(_UUID)),
        # Paths are more specific than the generic base64/token fallback;
        # keeping them first lets an identical-range tie stay a <PATH>.
        ("path", re.compile(_PATH)),
        ("token", re.compile(_JWT)),
        ("hex", re.compile(_HEX)),
        ("token", re.compile(_TOKEN)),
        ("part", re.compile(_PART)),
        ("host", re.compile(_HOST)),
    ]


_BUILTIN_PATTERNS: list[tuple[str, re.Pattern]] | None = None


def _builtin_patterns() -> list[tuple[str, re.Pattern]]:
    global _BUILTIN_PATTERNS
    if _BUILTIN_PATTERNS is None:
        _BUILTIN_PATTERNS = _compile_builtin()
    return _BUILTIN_PATTERNS


# ---- denylist helpers ----------------------------------------------------

_CONFUSABLES = str.maketrans({
    "а": "a", "А": "A", "с": "c", "С": "C", "е": "e", "Е": "E",
    "і": "i", "І": "I", "ј": "j", "Ј": "J", "о": "o", "О": "O",
    "р": "p", "Р": "P", "х": "x", "Х": "X", "у": "y", "У": "Y",
    "к": "k", "К": "K", "м": "m", "М": "M", "т": "t", "Т": "T",
    "в": "B", "Н": "H", "г": "r", "ο": "o", "Ο": "O",
})
_FORMAT_CHARS = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_DEFANGED_DOT = re.compile(r"\[\.\]|\(dot\)|(?<=\w)\s+dot\s+(?=\w)", re.IGNORECASE)
# Spelled-out " at " is an email separator only when a local-part-looking token
# precedes it and a dotted name with an alphabetic TLD follows.  A bare IP (or
# a path) on the right must stay text, otherwise "Server at 10.0.0.1" and
# "config is at /etc/x" would be re-spelled into a fake email address.
_DEFANGED_AT = re.compile(
    r"(?<=[A-Za-z0-9._%+\-])\s+at\s+"
    r"(?=[A-Za-z0-9][A-Za-z0-9\-.]{0,253}\.[A-Za-z]{2,63}(?![A-Za-z0-9\-]))",
    re.IGNORECASE,
)

_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]+);", re.IGNORECASE)
_PERCENT_ENCODED_RE = re.compile(r"(?:%[0-9a-f]{2})+", re.IGNORECASE)


class _IdentityMap:
    """Zero-allocation index-to-(start, end) mapping for uncanonicalized text."""
    __slots__ = ("_len",)

    def __init__(self, length: int) -> None:
        self._len = length

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int | slice):
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._len)
            return [(i, i + 1) for i in range(start, stop, step)]
        if idx < 0:
            idx += self._len
        if not (0 <= idx < self._len):
            raise IndexError("list index out of range")
        return (idx, idx + 1)


def _needs_canonicalization(text: str) -> bool:
    if not text.isascii():
        return True
    if "&" in text and _HTML_ENTITY_RE.search(text):
        return True
    if "%" in text and _PERCENT_ENCODED_RE.search(text):
        return True
    if "[.]" in text or "(dot)" in text or ("dot" in text.lower() and _DEFANGED_DOT.search(text)):
        return True
    if "at" in text.lower() and _DEFANGED_AT.search(text):
        return True
    return False


def _replace_mapped(
    text: str,
    mapping: list[tuple[int, int]],
    pattern: re.Pattern,
    replacement: str,
) -> tuple[str, list[tuple[int, int]]]:
    if not pattern.search(text):
        return text, mapping
    pieces: list[str] = []
    mapped: list[tuple[int, int]] = []
    cursor = 0
    for match in pattern.finditer(text):
        pieces.append(text[cursor:match.start()])
        mapped.extend(mapping[cursor:match.start()])
        pieces.append(replacement)
        start = mapping[match.start()][0]
        end = mapping[match.end() - 1][1]
        mapped.extend([(start, end)] * len(replacement))
        cursor = match.end()
    pieces.append(text[cursor:])
    mapped.extend(mapping[cursor:])
    return "".join(pieces), mapped


def _canonicalize_with_map(text: str) -> tuple[str, list[tuple[int, int]] | _IdentityMap]:
    if not _needs_canonicalization(text):
        return text, _IdentityMap(len(text))

    mapping = [(index, index + 1) for index in range(len(text))]

    if "&" in text and _HTML_ENTITY_RE.search(text):
        pieces: list[str] = []
        decoded_map: list[tuple[int, int]] = []
        cursor = 0
        for match in _HTML_ENTITY_RE.finditer(text):
            pieces.append(text[cursor:match.start()])
            decoded_map.extend(mapping[cursor:match.start()])
            value = html.unescape(match.group(0))
            pieces.append(value)
            decoded_map.extend([(match.start(), match.end())] * len(value))
            cursor = match.end()
        pieces.append(text[cursor:])
        decoded_map.extend(mapping[cursor:])
        text, mapping = "".join(pieces), decoded_map

    if "%" in text and _PERCENT_ENCODED_RE.search(text):
        pieces = []
        decoded_map = []
        cursor = 0
        for match in _PERCENT_ENCODED_RE.finditer(text):
            pieces.append(text[cursor:match.start()])
            decoded_map.extend(mapping[cursor:match.start()])
            value = unquote(match.group(0))
            pieces.append(value)
            start, end = mapping[match.start()][0], mapping[match.end() - 1][1]
            decoded_map.extend([(start, end)] * len(value))
            cursor = match.end()
        pieces.append(text[cursor:])
        decoded_map.extend(mapping[cursor:])
        text, mapping = "".join(pieces), decoded_map

    if not text.isascii():
        normalized: list[str] = []
        normalized_map: list[tuple[int, int]] = []
        index = 0
        L = len(text)
        while index < L:
            ch = text[index]
            if ch.isascii():
                run_start = index
                while index < L and text[index].isascii():
                    index += 1
                if index < L and unicodedata.combining(text[index]):
                    index -= 1
                if index > run_start:
                    normalized.append(text[run_start:index])
                    normalized_map.extend(mapping[run_start:index])
                    continue
            if _FORMAT_CHARS.fullmatch(ch):
                index += 1
                continue
            end = index + 1
            while end < L and unicodedata.combining(text[end]):
                end += 1
            cluster = text[index:end]
            value = unicodedata.normalize("NFKC", cluster).translate(_CONFUSABLES)
            span = (mapping[index][0], mapping[end - 1][1])
            normalized.append(value)
            normalized_map.extend([span] * len(value))
            index = end
        text = "".join(normalized)
        mapping = normalized_map

    if "[.]" in text or "(dot)" in text or ("dot" in text.lower() and _DEFANGED_DOT.search(text)):
        text, mapping = _replace_mapped(text, mapping, _DEFANGED_DOT, ".")
    if "at" in text.lower() and _DEFANGED_AT.search(text):
        text, mapping = _replace_mapped(text, mapping, _DEFANGED_AT, "@")
    return text, mapping


def _canonicalize(text: str) -> str:
    if not _needs_canonicalization(text):
        return text
    return _canonicalize_with_map(text)[0]


_PLACEHOLDER = re.compile(r"<(?:IP|MAC|USER|PATH|EMAIL|HOST|PART|TOKEN|UUID|NAME|REDACTED)>")


def _split_term(term: str) -> list[str]:
    """Split a denylist term into Unicode alphanumeric chunks."""
    normalized = _canonicalize(term)
    if not any(ch.isalnum() for ch in normalized):
        return []
    parts = re.split(r"[^\w]+", normalized, flags=re.UNICODE)
    chunks: list[str] = []
    for part in parts:
        if not part:
            continue
        current: list[str] = [part[0]]
        for ch in part[1:]:
            prev = current[-1]
            if (
                (ch.isupper() and prev[-1].islower())
                or (ch.isalpha() and prev[-1].isdigit())
                or (ch.isdigit() and prev[-1].isalpha())
            ):
                current.append(ch)
            else:
                current[-1] += ch
        chunks.extend(p.casefold() for p in current)
    return chunks


_DENYLIST_LEET_FOLD = str.maketrans({
    "1": "i", "!": "i", "|": "i", "l": "i",
    "0": "o", "3": "e", "4": "a", "@": "a",
    "5": "s", "$": "s", "7": "t",
})
_DENYLIST_FAST_TERM_LIMIT = 256


class _DenylistMatch:
    """Small match object implementing the part of ``re.Match`` used here."""

    def __init__(self, source: str, start: int, end: int):
        self.source, self.left, self.right = source, start, end

    def group(self, _index: int = 0) -> str:
        return self.source[self.left:self.right]

    def start(self) -> int:
        return self.left

    def end(self) -> int:
        return self.right


def _denylist_compact(value: str) -> str:
    """Casefold and remove separators while retaining the supported leet folds."""
    folded = unicodedata.normalize("NFKC", value).casefold().translate(_DENYLIST_LEET_FOLD)
    return "".join(ch for ch in folded if ch.isalnum())


def _denylist_folded_stream(source: str) -> tuple[list[str], list[int], list[int]]:
    """Fold text and preserve only the separators accepted by the matcher."""
    compact: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for index, char in enumerate(source):
        folded = char.casefold().translate(_DENYLIST_LEET_FOLD)
        alnum = [value for value in folded if value.isalnum()]
        if alnum:
            for value in alnum:
                compact.append(value)
                starts.append(index)
                ends.append(index + 1)
        elif char.isspace() or char in "._-":
            continue
        else:
            # Prevent a match from bridging punctuation that the old pattern
            # did not accept as a separator (for example #, /, or +).
            compact.append("\0")
            starts.append(index)
            ends.append(index + 1)
    return compact, starts, ends


class _DenylistMatcher:
    """Aho-Corasick matcher for all ordinary denylist terms in one pass."""

    def __init__(self, needles: Iterable[str]):
        # Parallel arrays avoid a per-node Python object for the 10k-term cache.
        self.transitions: list[dict[str, int]] = [{}]
        self.failures = [0]
        self.outputs: list[list[int]] = [[]]
        for needle in needles:
            state = 0
            for char in needle:
                next_state = self.transitions[state].get(char)
                if next_state is None:
                    next_state = len(self.transitions)
                    self.transitions[state][char] = next_state
                    self.transitions.append({})
                    self.failures.append(0)
                    self.outputs.append([])
                state = next_state
            if len(needle) not in self.outputs[state]:
                self.outputs[state].append(len(needle))

        from collections import deque
        queue = deque(self.transitions[0].values())
        while queue:
            state = queue.popleft()
            for char, child in self.transitions[state].items():
                queue.append(child)
                fallback = self.failures[state]
                while fallback and char not in self.transitions[fallback]:
                    fallback = self.failures[fallback]
                self.failures[child] = self.transitions[fallback].get(char, 0)

    def finditer(self, source: str):
        compact, starts, ends = _denylist_folded_stream(source)

        found: list[_DenylistMatch] = []
        state = 0
        for index, char in enumerate(compact):
            if char == "\0":
                state = 0
                continue
            while state and char not in self.transitions[state]:
                state = self.failures[state]
            state = self.transitions[state].get(char, 0)
            output_state = state
            while output_state:
                for size in self.outputs[output_state]:
                    compact_start = index - size + 1
                    start, end = starts[compact_start], ends[index]
                    if ((start == 0 or not _denylist_word_char(source[start - 1])) and
                            (end == len(source) or not _denylist_word_char(source[end]))):
                        found.append(_DenylistMatch(source, start, end))
                output_state = self.failures[output_state]
        return iter(sorted(found, key=lambda match: (match.start(), -match.end())))


def _denylist_word_char(char: str) -> bool:
    return char == "_" or char.isalnum()


class _DenylistLongMatcher:
    """One bounded literal regex over the separator-stripped folded text."""

    def __init__(self, needles: Iterable[str]):
        pattern = "(?:" + "|".join(re.escape(needle) for needle in sorted(set(needles), key=len, reverse=True)) + ")"
        self.pattern = re.compile(pattern)

    def finditer(self, source: str):
        compact, starts, ends = _denylist_folded_stream(source)
        folded_source = "".join(compact)
        found = []
        for match in self.pattern.finditer(folded_source):
            compact_start, compact_end = match.span()
            start, end = starts[compact_start], ends[compact_end - 1]
            if ((start == 0 or not _denylist_word_char(source[start - 1])) and
                    (end == len(source) or not _denylist_word_char(source[end]))):
                found.append(_DenylistMatch(source, start, end))
        return iter(found)


@lru_cache(maxsize=32)
def _denylist_patterns_cached(terms: tuple[str, ...]):
    alternatives: list[str] = []
    needles: set[str] = set()
    long_needles: set[str] = set()
    substitutions = {"a": "a4@", "e": "e3", "i": "i1!|l", "l": "l1!|i", "o": "o0", "s": "s5$", "t": "t7"}
    for term in terms:
        canonical = _canonicalize(term)
        chunks = _split_term(canonical)
        if not chunks:
            continue
        plain = all(ch.isalnum() or ch in " \t\r\n._-" for ch in canonical)
        needle = _denylist_compact(canonical)
        if plain and needle and len(needle) <= _DENYLIST_FAST_TERM_LIMIT:
            needles.add(needle)
            continue
        if plain and needle:
            # Long terms stay bounded to one literal-regex alternative over
            # compact input, so separators and leet folds need no expansion.
            long_needles.add(needle)
            continue
        if sum(ch.isalnum() for ch in canonical) < 2 and not canonical.isalnum():
            alternatives.append(re.escape(canonical))
            continue
        encoded_chunks = []
        for chunk in chunks:
            encoded_chunks.append(["[" + re.escape(substitutions[c]) + "]" if c in substitutions else re.escape(c) for c in chunk])
        whole = r"[\s._\-]*".join(item for chunk in encoded_chunks for item in chunk)
        alternatives.append(r"(?<!\w)(?:" + whole + r")(?!\w)")
        # Regex-like punctuation also protects each literal name component.
        if re.search(r"[^\w\s.\-]", canonical, flags=re.UNICODE):
            for encoded in encoded_chunks:
                alternatives.append(r"(?<!\w)(?:" + r"[\s._\-]*".join(encoded) + r")(?!\w)")

    patterns = []
    if needles:
        patterns.append(("denylist", _DenylistMatcher(needles)))
    if long_needles:
        patterns.append(("denylist", _DenylistLongMatcher(long_needles)))
    if alternatives:
        combined = "(?:" + "|".join(alternatives) + ")"
        patterns.append(("denylist", re.compile(combined, re.IGNORECASE | re.UNICODE)))
    return tuple(patterns)


def _denylist_patterns(terms: Iterable[str]) -> list[tuple[str, re.Pattern]]:
    return list(_denylist_patterns_cached(tuple(terms)))


def load_denylist(path: str) -> list[str]:
    """Load a denylist file: one term per line, ``#`` comments ignored."""
    p = Path(path).expanduser()
    try:
        with p.open("r", encoding="utf-8-sig", newline=None) as source:
            terms = []
            for line in source:
                term = re.split(r"(?<!\S)#", line, maxsplit=1)[0].strip()
                if term and not term.startswith("#"):
                    terms.append(term)
            return terms
    except FileNotFoundError:
        warnings.warn(
            f"configured denylist not found: {p}; using an empty denylist",
            UserWarning,
            stacklevel=2,
        )
        return []


# ---- detection and redaction --------------------------------------------

def _resolve_spans(spans: list[Span]) -> list[Span]:
    """Return non-overlapping spans, keeping earlier/higher-priority ones."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.start, -s.end))
    result: list[Span] = [ordered[0]]
    for span in ordered[1:]:
        last = result[-1]
        if span.start >= last.end:
            result.append(span)
    return result


@lru_cache(maxsize=32)
def _part_pattern(patterns: tuple[str, ...]) -> re.Pattern:
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns))


def detect(
    text: str,
    denylist: list[str] | None = None,
    part_patterns: list[str] | None = None,
) -> list[Span]:
    """Return sorted, non-overlapping spans detected in *text*."""
    normalized, offset_map = _canonicalize_with_map(text)
    is_identity = isinstance(offset_map, _IdentityMap) or offset_map is None
    patterns = _builtin_patterns()
    if denylist or part_patterns:
        patterns = list(patterns)
        if denylist:
            patterns.extend(_denylist_patterns(denylist))
        if part_patterns:
            patterns.append(("part", _part_pattern(tuple(part_patterns))))

    all_spans: list[Span] = []
    placeholder_ranges = [m.span() for m in _PLACEHOLDER.finditer(normalized)] if "<" in normalized else []
    if ":" in normalized or "=" in normalized:
        for match in _LABELED_SECRET.finditer(normalized):
            start, end = match.span(1)
            if not any(start < right and left < end for left, right in placeholder_ranges):
                if is_identity:
                    all_spans.append(Span(start, end, "token", text[start:end]))
                else:
                    original_start, original_end = offset_map[start][0], offset_map[end - 1][1]
                    all_spans.append(Span(original_start, original_end, "token", text[original_start:original_end]))

    has_at = "@" in normalized
    has_dot = "." in normalized
    has_slash = "/" in normalized or "\\" in normalized
    has_colon = ":" in normalized
    has_dash = "-" in normalized
    map_len = len(normalized) if is_identity else len(offset_map)

    for category, pattern in patterns:
        if category in ("email", "userinfo") and not has_at:
            continue
        if category == "url" and "://" not in normalized:
            continue
        if category == "cidr" and not has_slash:
            continue
        if category == "uuid" and not has_dash:
            continue
        if category == "ip6" and not has_colon:
            continue
        if category == "path" and not has_slash:
            continue
        if category == "host" and not has_dot:
            continue

        for m in pattern.finditer(normalized):
            value = m.group(0)
            if placeholder_ranges and any(m.start() < end and start < m.end() for start, end in placeholder_ranges):
                continue
            if category == "part" and (_TECH_SPEED_GRADE.fullmatch(value) or _DATE.fullmatch(value)):
                continue
            if category == "path" and value.casefold() == "http/2":
                continue
            if category == "ip6":
                try:
                    ipaddress.ip_address(value)
                except ValueError:
                    continue
            if category == "ip4":
                try:
                    if value.lower().startswith("0x"):
                        ipaddress.IPv4Address(int(value, 16))
                    elif "." not in value:
                        ipaddress.IPv4Address(int(value, 10))
                    # Dotted quads that matched the strict octet pattern are always
                    # redacted, whatever the notation (zero-padded decimal, octal,
                    # mixed): failing open here leaks the address.
                except (ValueError, ipaddress.AddressValueError):
                    continue
            if category == "cidr" and ":" in value:
                try:
                    ipaddress.ip_network(value, strict=False)
                except ValueError:
                    continue
            if m.start() >= map_len or m.end() > map_len:
                continue
            if value.startswith("::ffff:") and "." in value:
                category = "ip6"
            if is_identity:
                start = m.start()
                end = m.end()
            else:
                start = offset_map[m.start()][0]
                end = offset_map[m.end() - 1][1]
            all_spans.append(Span(start, end, category, text[start:end]))

    return _resolve_spans(all_spans)


def redact(text: str, spans: list[Span]) -> str:
    """Replace *spans* with their typed placeholders."""
    out: list[str] = []
    pos = 0
    for span in sorted(spans, key=lambda s: s.start):
        if span.start < pos:
            continue
        out.append(text[pos:span.start])
        out.append(CATEGORY_PLACEHOLDER.get(span.category, "<REDACTED>"))
        pos = span.end
    out.append(text[pos:])
    return "".join(out)


def scrub(
    text: str,
    denylist: list[str] | None = None,
    part_patterns: list[str] | None = None,
) -> tuple[str, list[Span]]:
    """Detect and redact sensitive spans in *text*."""
    spans = detect(text, denylist=denylist, part_patterns=part_patterns)
    return redact(text, spans), spans


def scrub_request(
    request: OutboundRequest,
    denylist: list[str] | None = None,
    part_patterns: list[str] | None = None,
) -> tuple[OutboundRequest, list[Span]]:
    """Scrub every string field of an *OutboundRequest*."""
    hits: list[Span] = []

    redacted_abstract, spans = scrub(request.abstract_setup, denylist=denylist, part_patterns=part_patterns)
    hits.extend(spans)

    redacted_question, spans = scrub(request.question, denylist=denylist, part_patterns=part_patterns)
    hits.extend(spans)

    redacted_constraints: list[str] = []
    for constraint in request.constraints:
        redacted, spans = scrub(constraint, denylist=denylist, part_patterns=part_patterns)
        redacted_constraints.append(redacted)
        hits.extend(spans)

    return (
        OutboundRequest(
            problem_class=request.problem_class,
            abstract_setup=redacted_abstract,
            question=redacted_question,
            constraints=redacted_constraints,
        ),
        hits,
    )
