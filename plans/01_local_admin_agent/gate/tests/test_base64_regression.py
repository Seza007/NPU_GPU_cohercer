import base64
import unittest

from gate.scrub import scrub


class Base64RegressionTests(unittest.TestCase):
    """Padded/short base64 must not slip through (orchestrator probe, 2026-11-04)."""

    def test_padded_base64_of_secret_names_redacted(self):
        for secret in ["secret-project-name-here-long", "kestrel-dynamics", "orca7-tapeout-plan"]:
            enc = base64.b64encode(secret.encode()).decode()
            with self.subTest(enc=enc):
                out, _ = scrub(f"blob {enc} end")
                self.assertNotIn(enc.rstrip("="), out)
                self.assertNotIn("=", out.replace("blob", ""))

    def test_ordinary_words_survive(self):
        text = "Internationalization of the CDC FIFO over PCIe Gen3 x4 with DDR5-6400"
        self.assertEqual(scrub(text)[0], text)


if __name__ == "__main__":
    unittest.main()
