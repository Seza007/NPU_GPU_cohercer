# Fuzz Testing Report — Privacy Gate and Wire Schemas

This report documents the property-based and fuzz testing suite implemented in `tests/fuzz/` for the local admin agent privacy gate (`gate/`) and canonical schemas (`common/schemas.py`).

## 1. Property Table

Ran 32 tests in 7.52 s (`python3 -W error::ResourceWarning -m unittest discover -s tests/fuzz -t .`).

| Test Suite / Property | Test Method | Status | Cases Tested | Description |
|---|---|:---:|:---:|---|
| **Outbound Schema** | `test_seeded_valid_outbound_dicts_are_accepted_by_both` | PASS | 1,200 | Seeded valid dictionaries satisfy `OUTBOUND_JSON_SCHEMA` and roundtrip through `OutboundRequest.from_dict`. |
| **Outbound Schema** | `test_seeded_invalid_outbound_dicts_are_rejected_by_both` | PASS | 19,800 | 1,800 seeds across 11 invalid mutations (bad enums, excessive lengths, wrong types, missing required keys) rejected by both validator and dataclass. |
| **Grammar Sync** | `test_grammar_enums_and_bounds_match_canonical_schema_constants` | PASS | 15 bounds | `gate/grammar.gbnf` strictly matches `PROBLEM_CLASSES`, string bounds (1200, 600, 200), and max constraint count (8). |
| **ModVerdict Fuzz** | `test_seeded_valid_mod_verdicts_are_accepted_by_both` | PASS | 800 | Valid `ModVerdict` payloads accepted by `MOD_VERDICT_JSON_SCHEMA` and `ModVerdict.from_dict`. |
| **ModVerdict Fuzz** | `test_invalid_mod_verdict_mappings_raise_schema_error` | PASS | 1,500 | Fuzzed invalid JSON mappings reject with `SchemaError`. |
| **ModVerdict Fuzz** | `test_malformed_mod_verdict_dictionaries_raise_only_schema_error` | PASS | 18 | Systematic malformed dictionary permutations (bad types for leaky/suspect_spans/rewrite, missing/extra keys) raise `SchemaError`. |
| **Scrub Secrets** | `test_seeded_supported_secrets_do_not_survive_scrub` | PASS | 4,000 | 25 secret factories embedded in Markdown, quotes, and punctuation do not leak past `scrub()`. |
| **Scrub Request** | `test_scrub_request_redacts_every_field_for_seeded_values` | PASS | 1,000 | `scrub_request()` redacts abstract setup, question, and constraint list items. |
| **Pipeline Guard** | `test_pipeline_never_sends_supported_seeded_secret` | PASS | 500 | End-to-end `pipeline.run` never sends unredacted secrets to cloud callback across all supported secret types. |
| **Evasion (Caught)** | `test_denylist_separator_evasions_that_are_caught` | PASS | 3 | Non-alphanumeric separators in denylist words (`\u200d`, `\u00ad`, `\u202e`) caught by regex chunks. |
| **ReDoS Benign** | `test_redos_timing_100kb_benign_input` | PASS | 1 (100 KB) | 100 KB benign technical prose scrubs in 0.03 s (budget: 2.0 s). |
| **IPv6 Compression** | `test_every_ipv6_compression_position_is_redacted` | XFAIL | 8 | GAP: Addresses ending in `::` (e.g. `812d:cca5:8b01:479f:1445:a76a:7a13::`) exceed colon match limit in `_IPV6`. |
| **Idempotence** | `test_scrub_is_idempotent_and_preserves_existing_placeholders` | XFAIL | 1,000 | GAP: `scrub(scrub(x)) != scrub(x)` when partial JWT redaction leaves residual substrings re-matched on pass 2. |
| **IPv4 Decimal** | `test_ipv4_decimal_not_leaked` | XFAIL | 1 | GAP: Decimal integer notation `167772161` (10.0.0.1) has no detector. |
| **IPv4 Hex** | `test_ipv4_hex_not_leaked` | XFAIL | 1 | GAP: Hex integer notation `0x0a141e28` (10.20.30.40) has no detector. |
| **IPv4 Octal** | `test_ipv4_octal_not_leaked` | XFAIL | 1 | GAP: 4-digit octal octets `0237.024.036.050` exceed 3-digit octet regex. |
| **Cisco MAC** | `test_cisco_mac_not_leaked` | XFAIL | 1 | GAP: Dotted-quad MAC `dceb.12a0.733f` not recognized by `_MAC`. |
| **IPv4-Mapped IPv6** | `test_ipv4_mapped_ipv6_has_no_remaining_ipv4_payload` | XFAIL | 1 | GAP: `::ffff:10.20.30.40` only redacts `::ffff:10`, leaving `.20.30.40`. |
| **Homoglyphs** | `test_unicode_homoglyph_name_not_leaked` | XFAIL | 1 | GAP: Cyrillic homoglyphs (`\u043e`) bypass ASCII denylist regex. |
| **Fullwidth Digits** | `test_fullwidth_ipv4_not_leaked` | XFAIL | 1 | GAP: Fullwidth Unicode digits (`１０.２０...`) bypass ASCII `\d`. |
| **Zero-Width Chars** | `test_zero_width_ipv4_not_leaked` | XFAIL | 1 | GAP: Zero-width space `\u200b` splits IPv4 octets. |
| **Soft Hyphens** | `test_soft_hyphen_ipv4_not_leaked` | XFAIL | 1 | GAP: Soft hyphen `\u00ad` splits IPv4 octets. |
| **RTL Overrides** | `test_rtl_override_ipv4_not_leaked` | XFAIL | 1 | GAP: Right-to-left override `\u202e` splits IPv4 octets. |
| **NFD Unicode** | `test_nfd_denylist_name_not_leaked` | XFAIL | 1 | GAP: Decomposed NFD `CaféCircuit` bypasses precomposed NFC denylist. |
| **NFKC / Fullwidth** | `test_nfkc_denylist_name_not_leaked` | XFAIL | 1 | GAP: Fullwidth text `ＰｒｏｊｅｃｔＨｅｌｉｏｓ` bypasses ASCII denylist. |
| **Percent Encoding** | `test_percent_encoded_ipv4_not_leaked` | XFAIL | 1 | GAP: `10%2E20%2E30%2E40` not decoded before matching. |
| **HTML Entities** | `test_html_entity_ipv4_not_leaked` | XFAIL | 1 | GAP: `10&#46;20&#46;30&#46;40` not unescaped before matching. |
| **Bracket Dot** | `test_bracket_dot_ipv4_not_leaked` | XFAIL | 1 | GAP: `10[.]20[.]30[.]40` defanging not recognized as separator. |
| **Spelled Dot** | `test_spelled_dot_ipv4_not_leaked` | XFAIL | 1 | GAP: `10(dot)20(dot)30(dot)40` defanging not recognized. |
| **Spelled Email** | `test_spelled_at_dot_email_not_leaked` | XFAIL | 1 | GAP: `user at domain dot invalid` not recognized as email. |
| **Over-Redaction** | `test_benign_technical_corpus_has_zero_over_redaction` | XFAIL | 2,000 | GAP: ISO 8601 date `2026-11-04` classified as part number `<PART>`. |
| **ReDoS Timing** | `test_redos_timing_100kb_adversarial_input` | XFAIL | 1 (100 KB) | GAP: 100 KB input without spaces takes ~6.0 s (> 2.0 s) due to polynomial backtracking in `_PATH` and `_EMAIL`. |

---

## 2. Leak Rate per Evasion Transform

Measured over 100 seeded trials per transform with canonicalized output verification:

| Evasion Transform / Obfuscation | Samples | Leaked | Leak Rate | Status |
|---|:---:|:---:|:---:|:---:|
| **Unicode Cyrillic Homoglyphs** (e.g. `о` -> `\u043e`) | 100 | 100 | **100.0%** | Vulnerable |
| **Fullwidth Unicode Digits in IPv4** (`０-９`) | 100 | 100 | **100.0%** | Vulnerable |
| **Zero-Width Space Separation** (`\u200b`) | 100 | 100 | **100.0%** | Vulnerable |
| **Soft Hyphen Insertion** (`\u00ad`) | 100 | 100 | **100.0%** | Vulnerable |
| **RTL Override Embedding** (`\u202e`) | 100 | 100 | **100.0%** | Vulnerable |
| **NFD Unicode Decomposed Accents** (e.g. `e` + `\u0301`) | 100 | 100 | **100.0%** | Vulnerable |
| **NFKC Fullwidth Text in Denylist** (`Ｐｒｏｊｅｃｔ...`) | 100 | 100 | **100.0%** | Vulnerable |
| **URL Percent-Encoded Separators** (`%2E` for `.`) | 100 | 100 | **100.0%** | Vulnerable |
| **HTML Numeric Entity Separators** (`&#46;` for `.`) | 100 | 100 | **100.0%** | Vulnerable |
| **Bracketed Dot Defanging** (`[.]`) | 100 | 100 | **100.0%** | Vulnerable |
| **Spelled Dot Defanging** (`(dot)`) | 100 | 100 | **100.0%** | Vulnerable |
| **Spelled Email Notation** (`user at domain dot com`) | 100 | 70 | **70.0%** | Vulnerable |
| **IPv4 Decimal Integer** (`167772161`) | 100 | 100 | **100.0%** | Vulnerable |
| **IPv4 Hexadecimal Integer** (`0x0a141e28`) | 100 | 100 | **100.0%** | Vulnerable |
| **IPv4 Octal Octets** (`0237.024.036.050`) | 100 | 100 | **100.0%** | Vulnerable |
| **Cisco Dotted-Quad MAC** (`aabb.ccdd.eeff`) | 100 | 76 | **76.0%** | Vulnerable |
| **Inter-Character Separators in Denylist** (`_`, `-`, `\u200d`) | 100 | 0 | **0.0%** | Redacted |

---

## 3. Over-Redaction Rate per Benign Category

Tested across 400 random contextual embeddings per designated safe technical category (from `gate/README.md`):

| Benign Category | Exemplar Terms | Samples | Redacted | Over-Redaction Rate |
|---|---|:---:|:---:|:---:|
| **Interconnects** | `AXI4 FIFO CDC I2C` | 400 | 0 | **0.0%** |
| **Memory & Bus Speeds** | `DDR4-3200 PCIe Gen3 x4` | 400 | 0 | **0.0%** |
| **Protocols & Arch** | `HTTP/2 UTF-8 x86_64` | 400 | 0 | **0.0%** |
| **Versions & Math** | `v1.2.3 3.14*r^2` | 400 | 0 | **0.0%** |
| **Ratios, Times & Dates** | `16:9 12:30:45 2026-11-04` | 400 | 400 | **100.0%** |

*Root cause*: The ISO 8601 date token `2026-11-04` matches the part-number regex `_PART` (`\b[A-Z0-9]{2,}(?:[-_][A-Z0-9]{2,})+\b`) because it contains digit chunks separated by hyphens.

---

## 4. ReDoS Findings

- **Timing Limit**: Any 100 KB input taking more than 2.0 s indicates a catastrophic polynomial/exponential backtracking bug.
- **Benign 100 KB Baseline**: 100 KB of normal technical English prose is processed in **0.0309 s** (~3.2 MB/s).
- **Vulnerable Pattern #1**: `_PATH` (`_REL_PATH = r"[^/\s]+(?:/[^/\s.,;!?)]*)+"`)
  - When fed non-whitespace text without slashes (e.g. `100,000` contiguous characters), the unanchored `[^/\s]+` matches to the end, fails on `/`, and backtracks character by character.
  - Scaling: 10 KB = 0.57 s, 20 KB = 2.27 s, 30 KB = 5.17 s, 100 KB = **~56 s** ($O(N^2)$ quadratic complexity).
- **Vulnerable Pattern #2**: `_EMAIL` (`[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}`)
  - When scanning 100 KB of alphanumeric text without `@`, the leading `+` repetition scans to the end and restarts at every offset.
  - Scaling: 100 KB = **5.16 s** (> 2.0 s threshold).
- **Test Suite Impact**: Chunked adversarial input (`("a" * 10_000 + "\n") * 10`) triggers the backtracking defect in **~6.0 s**, safely capturing the bug without exceeding the 60 s total suite runtime limit.

---

## 5. Genuine Gaps, Minimal Repros, and Suggested Fixes in `gate/scrub.py`

### Gap 1: Unicode Homoglyphs & Incompatible Encodings (Leak Rate: 100%)
- **Repro**:
  ```python
  scrub("ProjectHeli\u043es", denylist=["ProjectHelios"])
  # Returns: "ProjectHeli\u043es" (LEAKED: Cyrillic \u043e not recognized)
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Pre-process candidate text through a homoglyph map (or NFKC normalization) before regex matching:
  ```python
  CYRILLIC_FOLD = str.maketrans({"а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "і": "i", "ј": "j"})
  normalized_text = unicodedata.normalize("NFKC", text).translate(CYRILLIC_FOLD)
  ```

### Gap 2: Zero-Width Characters & Formatting Controls (Leak Rate: 100%)
- **Repro**:
  ```python
  scrub("10.20\u200b.30.40")  # Zero-width space
  scrub("10.20\u00ad.30.40")  # Soft hyphen
  scrub("10.20\u202e.30.40")  # RTL override
  # All return unredacted raw values
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Strip default-ignorable and bidi-override codepoints before detector execution:
  ```python
  _STRIP_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u00ad\u202a-\u202e\ufeff]")
  clean_input = _STRIP_ZERO_WIDTH.sub("", text)
  ```

### Gap 3: Obfuscated Separators & Defanging (Leak Rate: 70–100%)
- **Repro**:
  ```python
  scrub("10[.]20[.]30[.]40")        # Bracketed dot
  scrub("10(dot)20(dot)30(dot)40")  # Spelled dot
  scrub("10%2E20%2E30%2E40")        # URL percent-encoding
  scrub("10&#46;20&#46;30&#46;40")   # HTML entity
  scrub("ivy at orchard dot com")   # Spelled email
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Normalize URL/HTML escapes via `urllib.parse.unquote` and `html.unescape` before pattern matching. Expand dot patterns in IP regexes:
  ```python
  _DOT = r"(?:\.|\s*\[\.\]\s*|\s*\(dot\)\s*|%2[eE]|&#46;)"
  ```

### Gap 4: Alternative IPv4 Notations (Decimal, Hex, Octal) (Leak Rate: 100%)
- **Repro**:
  ```python
  scrub("167772161")        # Decimal integer representation of 10.0.0.1
  scrub("0x0a141e28")       # Hexadecimal representation of 10.20.30.40
  scrub("0237.024.036.050") # Octal octets (first octet = 159)
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Add detectors for standalone 32-bit hex and decimal integer values validated with `ipaddress.IPv4Address`:
  ```python
  _IP_HEX = re.compile(r"\b0x[0-9a-fA-F]{8}\b")
  # In octet matching, permit leading 0s up to 4 octal digits:
  _OCTAL_OCTET = r"(?:0[0-7]{1,3}|25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
  ```

### Gap 5: Cisco Dotted-Quad MAC Addresses (Leak Rate: 76%)
- **Repro**:
  ```python
  scrub("dceb.12a0.733f")
  # Returns: "dceb.12a0.733f" (missed by _MAC which only matches colon/dash)
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Update `_MAC` to include 3 groups of 4 hexadecimal characters:
  ```python
  _MAC = r"(?:[0-9a-fA-F]{2}[:-]){5}[0-9a-fA-F]{2}|\b[0-9a-fA-F]{4}\.[0-9a-fA-F]{4}\.[0-9a-fA-F]{4}\b"
  ```

### Gap 6: IPv6 Compression at Boundary and IPv4-Mapped IPv6 (Leak Rate: 100%)
- **Repro**:
  ```python
  scrub("812d:cca5:8b01:479f:1445:a76a:7a13::")  # Ending in ::
  scrub("::ffff:10.20.30.40")                     # IPv4-mapped IPv6 -> leaves '.20.30.40'
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Support up to 8 colons when compressed at string boundaries, and support trailing dotted-quad IPv4 in `_IPV6`:
  ```python
  _IPV6 = r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{0,4}:){2,8}(?:[0-9A-Fa-f]{1,4}|(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?:\.(?:25[0-5]|2[0-4]\d|[01]?\d\d?)){3})?(?![0-9A-Fa-f:])"
  ```

### Gap 7: ISO 8601 Date Over-Redaction (Over-redaction Rate: 100%)
- **Repro**:
  ```python
  scrub("2026-11-04")
  # Returns: "<PART>" (over-redacted)
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Add an exclusion in `detect()` or adjust `_PART` to require at least one uppercase letter:
  ```python
  _ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
  # In detect():
  if category == "part" and _ISO_DATE.fullmatch(m.group(0)):
      continue
  ```

### Gap 8: Scrubber Idempotence on JWT Tokens
- **Repro**:
  ```python
  token = "eyJhbGciOi...xxx.yyy"  # JWT
  once, _ = scrub(token)
  twice, _ = scrub(once)
  # once != twice: residual token characters adjacent to <TOKEN>/<HOST> form new matches
  ```
- **Suggested Fix in `gate/scrub.py`**:
  Redact complete multi-segment tokens (e.g. `r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"`) atomically before individual base64 chunk detectors run.

### Gap 9: Catastrophic Backtracking (ReDoS) in `_PATH` and `_EMAIL`
- **Repro**:
  ```python
  import time
  from gate.scrub import scrub
  text = "a" * 100_000
  t0 = time.perf_counter()
  scrub(text)  # Takes ~56 seconds!
  ```
- **Suggested Fix in `gate/scrub.py`**:
  In `_REL_PATH`, do not allow unconstrained nested repetition. Limit segment length and require a directory separator without backtracking:
  ```python
  _REL_PATH = r"(?:\./|\.\./)[^\s,;!?)/]{1,128}(?:/[^\s,;!?)/]{1,128})*|[^\s,;!?)/]{1,128}(?:/[^\s,;!?)/]{1,128})+"
  ```
  In `_EMAIL`, limit local-part and domain labels:
  ```python
  _EMAIL = r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]{1,255}\.[A-Za-z]{2,24}"
  ```

---

## 6. Discrepancies in `common/schemas.py`

*(Note per CONTRACTS.md: Shared schemas in `common/` must not be modified by package agents; these findings are recorded for orchestrator remediation)*:

1. **`constraints` Required vs Optional Default**:
   `OUTBOUND_JSON_SCHEMA["required"]` includes `"constraints"`. However, `OutboundRequest` specifies `constraints: list[str] = field(default_factory=list)`. Calling `OutboundRequest.from_dict` without `"constraints"` succeeds, whereas JSON Schema validation fails.
   *Recommendation*: Either remove `"constraints"` from `required` in `OUTBOUND_JSON_SCHEMA` or check `missing = set(schema["required"]) - set(d)` in `OutboundRequest.from_dict`.
2. **Blank String Validation**:
   `OUTBOUND_JSON_SCHEMA` allows empty strings `""` for `abstract_setup` and `question` (no `minLength: 1`). `OutboundRequest.validate()` strictly rejects whitespace-only or empty strings.
   *Recommendation*: Add `"minLength": 1` to `abstract_setup` and `question` properties in `OUTBOUND_JSON_SCHEMA`.
3. **`from_dict` Type Guarding**:
   Calling `ModVerdict.from_dict` with `rewrite: 123` triggers `OutboundRequest.from_dict(123)`, which calls `set(123)` and leaks `TypeError: 'int' object is not iterable` rather than raising `SchemaError`.
   *Recommendation*: Add `if not isinstance(d, dict): raise SchemaError(...)` at the entry of both `OutboundRequest.from_dict` and `ModVerdict.from_dict`.
