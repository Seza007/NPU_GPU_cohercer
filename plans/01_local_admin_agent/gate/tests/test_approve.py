import unittest
from unittest.mock import patch

from common.schemas import OutboundRequest
from gate.approve import prompt


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        self.request = OutboundRequest("algorithm", "generic setup", "generic question", [])

    def test_non_tty_denies(self):
        with patch("sys.stdin.isatty", return_value=False), patch("builtins.input", return_value="yes"):
            self.assertFalse(prompt(self.request))

    def test_only_exact_yes_approves(self):
        for answer in ("no", "YES", "yes ", " yes", "y"):
            with self.subTest(answer=answer), patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value=answer):
                self.assertFalse(prompt(self.request))
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="yes"):
            self.assertTrue(prompt(self.request))


if __name__ == "__main__":
    unittest.main()
