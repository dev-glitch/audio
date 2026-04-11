from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "orangepi"))

import check_orangepi_defaults as defaults_check  # noqa: E402


class OrangePiDefaultsTests(unittest.TestCase):
    def test_defaults_are_aligned(self) -> None:
        issues = defaults_check.check_defaults()
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main()
