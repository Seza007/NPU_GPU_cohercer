"""Unit tests for gate/scrub.py."""

from __future__ import annotations
import unittest
from common.schemas import OutboundRequest
from gate.scrub import detect, redact, scrub, scrub_request, Span, load_denylist


class ScrubTests(unittest.TestCase):
    def _single(self, text: str, category: str, expected: str | None = None) -> Span:
        spans = detect(text)
        self.assertEqual(len(spans), 1, f"expected one span, got {spans}")
        self.assertEqual(spans[0].category, category)
        if expected is not None:
            self.assertEqual(spans[0].text, expected)
        return spans[0]

    def test_ipv4(self):
        text = "Server at 192.168.1.15 is down."
        span = self._single(text, "ip4")
        self.assertEqual(span.text, "192.168.1.15")
        self.assertEqual(redact(text, [span]), "Server at <IP> is down.")

    def test_cidr(self):
        text = "Subnet 10.0.0.0/24 is allowed."
        span = self._single(text, "cidr")
        self.assertEqual(span.text, "10.0.0.0/24")
        self.assertEqual(redact(text, [span]), "Subnet <IP> is allowed.")

    def test_ipv6(self):
        text = "Address 2001:0db8:85a3:0000:0000:8a2e:0370:7334 works."
        span = self._single(text, "ip6")
        self.assertEqual(span.text, "2001:0db8:85a3:0000:0000:8a2e:0370:7334")
        self.assertIn("<IP>", redact(text, [span]))

    def test_mac(self):
        text = "MAC aa:bb:cc:dd:ee:ff detected."
        span = self._single(text, "mac")
        self.assertEqual(span.text, "aa:bb:cc:dd:ee:ff")
        self.assertEqual(redact(text, [span]), "MAC <MAC> detected.")

    def test_ssh_userinfo_is_redacted_without_port_loss(self):
        cleaned, spans = scrub("Connect with ssh admin@10.20.30.40:2222")
        self.assertEqual(cleaned, "Connect with ssh <USER>@<IP>:2222")
        self.assertEqual([s.category for s in spans], ["userinfo", "ip4"])

    def test_email(self):
        text = "Contact alice@example.invalid please."
        span = self._single(text, "email")
        self.assertEqual(span.text, "alice@example.invalid")
        self.assertEqual(redact(text, [span]), "Contact <EMAIL> please.")

    def test_host(self):
        text = "Host server01.internal.example.invalid is slow."
        span = self._single(text, "host")
        self.assertEqual(span.text, "server01.internal.example.invalid")
        self.assertIn("<HOST>", redact(text, [span]))

    def test_url(self):
        text = "See https://api.internal.example.invalid/v1 for docs."
        spans = detect(text)
        self.assertTrue(any(s.category == "url" for s in spans))
        self.assertIn("<HOST>", redact(text, spans))

    def test_unix_path(self):
        text = "Config is at /etc/nginx/nginx.conf."
        span = self._single(text, "path")
        self.assertEqual(span.text, "/etc/nginx/nginx.conf")
        self.assertEqual(redact(text, [span]), "Config is at <PATH>.")

    def test_windows_path(self):
        text = "Open C:\\Users\\Bob\\file.txt."
        span = self._single(text, "path")
        self.assertEqual(span.text, "C:\\Users\\Bob\\file.txt")
        self.assertIn("<PATH>", redact(text, [span]))

    def test_part_number(self):
        text = "Use part ABC-1234-DEF for the build."
        span = self._single(text, "part")
        self.assertEqual(span.text, "ABC-1234-DEF")
        self.assertEqual(redact(text, [span]), "Use part <PART> for the build.")

    def test_long_hex(self):
        text = "Key 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef is secret."
        span = self._single(text, "hex")
        self.assertIn("<PART>", redact(text, [span]))

    def test_uuid(self):
        text = "UUID 550e8400-e29b-41d4-a716-446655440000."
        span = self._single(text, "uuid")
        self.assertEqual(span.text, "550e8400-e29b-41d4-a716-446655440000")
        self.assertEqual(redact(text, [span]), "UUID <UUID>.")

    def test_token(self):
        text = "Token abcdef0123456789abcdef0123456789abcdef01 used."
        spans = detect(text)
        self.assertTrue(any(s.category in ("token", "hex") for s in spans))
        self.assertNotIn("abcdef0123456789abcdef0123456789abcdef01", redact(text, spans))

    def test_provider_tokens_and_padded_base64_are_swallowed(self):
        samples = [
            "ghp_" + "a" * 36,
            "AKIA" + "A" * 16,
            "A" * 43 + "=",
            "A" * 42 + "==",
        ]
        for secret in samples:
            with self.subTest(length=len(secret), suffix=secret[-2:]):
                cleaned, spans = scrub(secret)
                self.assertEqual(len(spans), 1)
                self.assertEqual(spans[0].category, "token")
                self.assertEqual(cleaned, "<TOKEN>")

    def test_denylist_literal(self):
        text = "Project Skylark-Repo is failing."
        spans = detect(text, denylist=["Skylark-Repo"])
        self.assertTrue(any(s.category == "denylist" for s in spans))
        self.assertIn("<NAME>", redact(text, spans))

    def test_denylist_case_separator_variants(self):
        text = "FakeProject fake_project fake-project fake project."
        spans = detect(text, denylist=["FakeProject"])
        # Should redact all four variants; non-overlapping so count may be 4.
        self.assertEqual(len(spans), 4)
        self.assertTrue(all(s.category == "denylist" for s in spans))

    def test_ips_in_contexts_and_ipv6_variants(self):
        samples = [
            "https://example.invalid/item/192.0.2.4?peer=198.51.100.9",
            "peer=192.0.2.12 and peer:198.51.100.13",
            "[192.0.2.14]:8443",
            "[2001:db8::1]:443 and 2001:db8::abcd",
            "2001:db8::/48",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                cleaned, spans = scrub(sample)
                self.assertTrue(spans, sample)
                self.assertNotEqual(cleaned, sample)

    def test_url_credentials_and_email_plus_tag(self):
        for sample in ("dev+build@example.invalid", "https://user:pass@example.invalid/path"):
            with self.subTest(sample=sample):
                cleaned, spans = scrub(sample)
                self.assertTrue(spans)
                self.assertNotIn(sample, cleaned)

    def test_paths_with_home_relative_quotes_and_unc(self):
        samples = [
            "~/private/log.txt", "./rel/path/file.txt",
            '"/home/synthetic user/project file.txt"',
            "'C:\\Synthetic User\\project file.txt'",
            r"\\server\share\private\file.txt",
        ]
        for sample in samples:
            with self.subTest(sample=sample):
                cleaned, spans = scrub(sample)
                self.assertTrue(any(s.category == "path" for s in spans), spans)
                self.assertNotIn(sample, cleaned)

    def test_hostnames_and_part_numbers(self):
        for sample, category in (("build-07.corp.example", "host"),
                                 ("XC7Z020-1CLG400C", "part"),
                                 ("ZX-9000B", "part")):
            with self.subTest(sample=sample):
                cleaned, spans = scrub(sample)
                self.assertTrue(any(s.category == category for s in spans), spans)
                self.assertNotIn(sample, cleaned)

    def test_denylist_punctuation_and_leetspeak_variants(self):
        variants = ["Blue-fin", "blue_fin", "BLUEFIN", "blue fin", "B.l.u.e.f.i.n", "b1uef1n"]
        for sample in variants:
            with self.subTest(sample=sample):
                cleaned, spans = scrub(sample, denylist=["Bluefin"])
                self.assertTrue(any(s.category == "denylist" for s in spans), spans)
                self.assertNotIn(sample, cleaned)

    def test_key_like_tokens_uuid_and_long_encodings(self):
        samples = [
            "A" * 40, "a" * 64, "550e8400-e29b-41d4-a716-446655440000",
            "sk-" + "x" * 24, "ghp_" + "x" * 32, "AKIA" + "A" * 16,
        ]
        for sample in samples:
            with self.subTest(sample=sample[:12]):
                cleaned, spans = scrub(sample)
                self.assertTrue(spans)
                self.assertNotIn(sample, cleaned)

    def test_common_technical_terms_and_versions_are_preserved(self):
        sample = "AXI4 FIFO CDC I2C DDR4 DDR4-3200 DDR5-5600 LPDDR5-6400 PCIe Gen3 x16 HTTP/2 UTF-8 x86_64 versions 3.14 and v1.2.3"
        cleaned, spans = scrub(sample)
        self.assertEqual(cleaned, sample)
        self.assertEqual(spans, [])

    def test_scrub_request_all_fields(self):
        req = OutboundRequest(
            problem_class="debugging",
            abstract_setup="Run on /home/alice/log.txt.",
            question="Why does alice@example.invalid crash?",
            constraints=["Use 192.168.1.1", "Check C:\\Users\\Alice"],
        )
        redacted, hits = scrub_request(req)
        self.assertTrue(hits)
        redacted_text = " ".join([redacted.abstract_setup, redacted.question] + redacted.constraints)
        self.assertNotIn("/home/alice/log.txt", redacted_text)
        self.assertNotIn("alice@example.invalid", redacted_text)
        self.assertNotIn("192.168.1.1", redacted_text)
        self.assertNotIn("C:\\Users\\Alice", redacted_text)
        self.assertIn("<PATH>", redacted_text)
        self.assertIn("<EMAIL>", redacted_text)
        self.assertIn("<IP>", redacted_text)


class LoadDenylistTests(unittest.TestCase):
    def test_loads_and_skips_comments_and_blanks(self, tmp_path=None):
        from pathlib import Path
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("# comment\n\nTermOne\nTermTwo # inline\n")
            path = f.name
        try:
            terms = load_denylist(path)
            self.assertEqual(terms, ["TermOne", "TermTwo"])
        finally:
            Path(path).unlink(missing_ok=True)

    def test_missing_file_returns_empty(self):
        terms = load_denylist("/nonexistent/denylist.txt")
        self.assertEqual(terms, [])


if __name__ == "__main__":
    unittest.main()
