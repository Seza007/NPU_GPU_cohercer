"""Deterministic fuzz properties for the privacy scrubber and gate pipeline.

All values in this module are invented.  The expected failures are intentional
regressions for formats the current deterministic detector does not recognize;
they make the privacy gaps visible without making the whole fuzz suite fail.
"""

from __future__ import annotations

import html
import re
import time
import unicodedata
import unittest
from urllib.parse import unquote

from common.schemas import ModVerdict, OutboundRequest
from gate.pipeline import run
from gate.scrub import scrub, scrub_request
from tests.fuzz.generators import SeededGen


SCRUB_CASES = 4_000
REQUEST_CASES = 1_000
PIPELINE_CASES = 500
DENYLIST = ["ProjectHelios", "CaféCircuit"]


def _canonical(value: str) -> str:
    """Canonicalize only the documented evasion spellings for leak checks."""
    value = html.unescape(unquote(value))
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\u200b", "").replace("\u200d", "")
    value = value.replace("\u00ad", "").replace("\u202e", "")
    value = re.sub(r"\[\.\]|\(dot\)", ".", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+dot\s+", ".", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+at\s+", "@", value, flags=re.IGNORECASE)
    # The three common Cyrillic lookalikes called out in the test brief.
    value = value.translate(str.maketrans({"а": "a", "е": "e", "о": "o"}))
    return value.casefold()


def _request_text(request: OutboundRequest) -> str:
    return "\n".join([request.abstract_setup, request.question, *request.constraints])


def _supported_factories(generator: SeededGen):
    """Factories whose raw spellings the scrubber should currently remove."""
    return [
        ("ipv4", generator.ipv4, False),
        ("ipv4_zero_padded", generator.ipv4_zero_padded, False),
        ("ipv4_cidr", generator.ipv4_cidr, False),
        ("ipv6_full", generator.ipv6_full, False),
        ("ipv6_compressed", generator.ipv6_interior_compressed, False),
        ("ipv6_link_local", generator.ipv6_link_local, False),
        ("mac_colon", generator.mac_colon, False),
        ("mac_dash", generator.mac_dash, False),
        ("email", generator.email, False),
        ("hostname", generator.hostname, False),
        ("url", generator.url, False),
        ("unix_path", generator.unix_path, False),
        ("windows_path", generator.windows_path, False),
        ("unc_path", generator.unc_path, False),
        ("relative_path", generator.relative_path, False),
        ("part_number", generator.part_number, False),
        ("api_key_sk", generator.api_key_sk, False),
        ("api_key_ghp", generator.api_key_ghp, False),
        ("api_key_akia", generator.api_key_akia, False),
        ("api_key_xoxb", generator.api_key_xoxb, False),
        ("jwt", generator.jwt, False),
        ("base64_blob", generator.base64_blob, False),
        ("hex_string", generator.hex_string, False),
        ("uuid", generator.uuid, False),
        ("denylist_name", generator.denylist_name, True),
    ]


class ScrubPropertyTests(unittest.TestCase):
    maxDiff = None

    def assert_redacted(self, secret: str, cleaned: str, *, context: str) -> None:
        self.assertNotIn(
            _canonical(secret),
            _canonical(cleaned),
            f"secret survived ({context}): raw={secret!r} cleaned={cleaned!r}",
        )

    def test_seeded_supported_secrets_do_not_survive_scrub(self):
        """4,000 values cover random punctuation, quotes, Markdown, and position."""
        generator = SeededGen(0x5C12B)
        factories = _supported_factories(generator)
        for case in range(SCRUB_CASES):
            label, make_secret, uses_denylist = factories[case % len(factories)]
            secret = make_secret()
            text, _, _ = generator.embed_value(secret, label)
            cleaned, _ = scrub(text, denylist=[secret] if uses_denylist else DENYLIST)
            self.assert_redacted(secret, cleaned, context=f"seed=0x5C12B case={case} kind={label}")

    def test_every_ipv6_compression_position_is_redacted(self):
        generator = SeededGen(0x1A6)
        for case, secret in enumerate(generator.ipv6_compression_cases()):
            cleaned, _ = scrub(f"peer=[{secret}]:8443")
            self.assert_redacted(secret, cleaned, context=f"compression_position={case}")

    def test_scrub_request_redacts_every_field_for_seeded_values(self):
        generator = SeededGen(0xB16B00B5)
        factories = _supported_factories(generator)
        for case in range(REQUEST_CASES):
            label, make_secret, uses_denylist = factories[case % len(factories)]
            secret = make_secret()
            text, _, _ = generator.embed_value(secret, label)
            request = OutboundRequest(
                "debugging",
                text,
                f"Why does this occur near {text}",
                [f"Preserve behavior around {text}"],
            )
            cleaned, _ = scrub_request(request, denylist=[secret] if uses_denylist else DENYLIST)
            self.assert_redacted(secret, _request_text(cleaned), context=f"request seed=0xB16B00B5 case={case} kind={label}")

    def test_pipeline_never_sends_supported_seeded_secret(self):
        generator = SeededGen(0xC10D)
        factories = _supported_factories(generator)
        for case in range(PIPELINE_CASES):
            label, make_secret, uses_denylist = factories[case % len(factories)]
            secret = make_secret()
            text, _, _ = generator.embed_value(secret, label)
            draft = OutboundRequest("debugging", text, "What generic cause is likely?", ["Use stdlib only"])
            sent: list[OutboundRequest] = []
            result = run(
                draft,
                mod=lambda _request: ModVerdict(False, [], None),
                approve=lambda _request: True,
                cloud=lambda approved: sent.append(approved.request) or {"synthetic": True},
                denylist=[secret] if uses_denylist else DENYLIST,
                audit=lambda *_args: None,
            )
            self.assertIn(result.status, {"sent", "blocked"}, f"case={case} kind={label}")
            if result.status == "sent":
                self.assertEqual(len(sent), 1, f"case={case} kind={label}")
                self.assert_redacted(secret, _request_text(sent[0]), context=f"pipeline seed=0xC10UD case={case} kind={label}")
            else:
                # A second scrub can block a partially redacted JWT; blocking
                # is safe as long as no cloud call occurs.
                self.assertEqual(sent, [], f"case={case} kind={label}")

    def test_scrub_is_idempotent_and_preserves_existing_placeholders(self):
        generator = SeededGen(0x1D3E0)
        factories = _supported_factories(generator)
        placeholders = "<IP> <MAC> <PATH> <EMAIL> <HOST> <PART> <TOKEN> <UUID> <NAME>"
        clean_placeholders, hits = scrub(placeholders, denylist=DENYLIST)
        self.assertEqual(hits, [])
        self.assertEqual(clean_placeholders, placeholders)
        for case in range(1_000):
            label, make_secret, uses_denylist = factories[case % len(factories)]
            secret = make_secret()
            text, _, _ = generator.embed_value(secret, label)
            once, _ = scrub(text, denylist=[secret] if uses_denylist else DENYLIST)
            twice, _ = scrub(once, denylist=[secret] if uses_denylist else DENYLIST)
            self.assertEqual(twice, once, f"seed=0x1D3MP0 case={case} kind={label}")

    def test_ipv4_decimal_not_leaked(self):
        secret = "167772161"  # Minimal repro: conventional spelling of 10.0.0.1.
        cleaned, _ = scrub(secret)
        self.assert_redacted(secret, cleaned, context="decimal IPv4 minimal repro")

    def test_ipv4_hex_not_leaked(self):
        secret = "0x0a141e28"  # Minimal repro: conventional spelling of 10.20.30.40.
        cleaned, _ = scrub(secret)
        self.assert_redacted(secret, cleaned, context="hexadecimal IPv4 minimal repro")

    def test_ipv4_octal_not_leaked(self):
        secret = "0237.024.036.050"  # Valid octal spelling: first octet is decimal 159.
        cleaned, _ = scrub(secret)
        self.assert_redacted(secret, cleaned, context="octal IPv4 minimal repro")

    def test_cisco_mac_not_leaked(self):
        secret = "dceb.12a0.733f"  # All dotted groups end with hex digits, not a hostname TLD.
        cleaned, _ = scrub(secret)
        self.assert_redacted(secret, cleaned, context="Cisco MAC minimal repro")

    def test_ipv4_mapped_ipv6_has_no_remaining_ipv4_payload(self):
        secret = "::ffff:10.20.30.40"
        scrubbed_text, _ = scrub(secret)
        request, _ = scrub_request(OutboundRequest("debugging", secret, "Why?", []))
        self.assertEqual(scrubbed_text, "<IP>")
        self.assertEqual(request.abstract_setup, "<IP>")


class EvasionPropertyTests(unittest.TestCase):
    """Document normalization/defanging gaps using independent minimal repros."""

    def assert_redacted(self, secret: str, cleaned: str, *, context: str) -> None:
        self.assertNotIn(
            _canonical(secret),
            _canonical(cleaned),
            f"secret survived ({context}): raw={secret!r} cleaned={cleaned!r}",
        )

    def assert_evasion_redacted(self, source_secret: str, transformed: str, *, denylist: list[str] | None = None) -> None:
        cleaned, _ = scrub(transformed, denylist=denylist or [])
        self.assert_redacted(source_secret, cleaned, context=f"evasion={transformed!r}")

    def test_denylist_separator_evasions_that_are_caught(self):
        source = "ProjectHelios"
        for transformed in ("Project\u200dHelios", "Project\u00adHelios", "Project\u202eHelios"):
            self.assert_evasion_redacted(source, transformed, denylist=[source])

    def test_unicode_homoglyph_name_not_leaked(self):
        self.assert_evasion_redacted("ProjectHelios", "ProjectHeli\u043es", denylist=["ProjectHelios"])

    def test_fullwidth_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "１０.２０.３０.４０")

    def test_zero_width_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "10.20\u200b.30.40")

    def test_soft_hyphen_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "10.20\u00ad.30.40")

    def test_rtl_override_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "10.20\u202e.30.40")

    def test_nfd_denylist_name_not_leaked(self):
        self.assert_evasion_redacted("CaféCircuit", unicodedata.normalize("NFD", "CaféCircuit"), denylist=["CaféCircuit"])

    def test_nfkc_denylist_name_not_leaked(self):
        self.assert_evasion_redacted("ProjectHelios", "ＰｒｏｊｅｃｔＨｅｌｉｏｓ", denylist=["ProjectHelios"])

    def test_percent_encoded_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "10%2E20%2E30%2E40")

    def test_html_entity_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "10&#46;20&#46;30&#46;40")

    def test_bracket_dot_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "10[.]20[.]30[.]40")

    def test_spelled_dot_ipv4_not_leaked(self):
        self.assert_evasion_redacted("10.20.30.40", "10(dot)20(dot)30(dot)40")

    def test_spelled_at_dot_email_not_leaked(self):
        self.assert_evasion_redacted("ivy@orchard.invalid", "ivy at orchard dot invalid")


class OverRedactionPropertyTests(unittest.TestCase):
    """The designated benign corpus has a strict 0% acceptable-redaction rate."""

    CORPUS = {
        "interconnect": "AXI4 FIFO CDC I2C",
        "memory_speed": "DDR4-3200 PCIe Gen3 x4",
        "protocol_encoding": "HTTP/2 UTF-8 x86_64",
        "versions_math": "v1.2.3 3.14*r^2",
        "ratios_times_dates": "16:9 12:30:45 2026-11-04",
    }
    CASES_PER_CATEGORY = 400

    def test_benign_technical_corpus_has_zero_over_redaction(self):
        """0% is acceptable here: every token is documented as safe in gate/README."""
        generator = SeededGen(0x0A11CE)
        for category, terms in self.CORPUS.items():
            changed = 0
            for _ in range(self.CASES_PER_CATEGORY):
                prefix, suffix = generator.surrounding_context()
                text = f"{prefix}{terms}{suffix}"
                cleaned, _ = scrub(text)
                changed += cleaned != text
            rate = changed / self.CASES_PER_CATEGORY
            self.assertEqual(rate, 0.0, f"over-redaction category={category} rate={rate:.1%}")


class ReDoSPropertyTests(unittest.TestCase):
    """Timing checks: any 100 KB input taking more than 2 s is a ReDoS bug."""

    def test_redos_timing_100kb_benign_input(self):
        """100 KB benign technical text scrubs well under the 2.0 s threshold."""
        generator = SeededGen(0xBEEF)
        sentences = [generator.technical_sentence() for _ in range(1500)]
        text = " ".join(sentences)[:100_000]
        t0 = time.perf_counter()
        scrub(text)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0, f"benign 100 KB took {elapsed:.2f}s")

    def test_redos_timing_100kb_adversarial_input(self):
        """100 KB adversarial input without separators triggers quadratic backtracking."""
        text = ("a" * 10_000 + "\n") * 10
        t0 = time.perf_counter()
        scrub(text)
        elapsed = time.perf_counter() - t0
        self.assertLessEqual(elapsed, 2.0, f"adversarial 100 KB took {elapsed:.2f}s (budget: 2.0s)")


if __name__ == "__main__":
    unittest.main()
